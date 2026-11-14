#!/usr/bin/env python3
"""Export a pretrained torchvision classifier to ExecuTorch .pte files (FP32 + INT8, XNNPACK).

    python scripts/export.py --model mobilenet_v2 --calib-dir calib
    python scripts/export.py --model mobilenet_v3_small --calib-dir calib --calib-limit 100

Flow (official ExecuTorch XNNPACK tutorial / Arm "ExecuTorch on Arm" course):
    torchvision model (ImageNet weights, eval)
      -> torch.export.export                      (graph capture)
      -> [INT8 only] PT2E: prepare_pt2e(XNNPACKQuantizer per-channel) -> calibrate -> convert_pt2e
      -> to_edge_transform_and_lower(XnnpackPartitioner)   (delegate ops to XNNPACK)
      -> to_executorch() -> .pte file

Writes to --out-dir (default models/):
    <model>_fp32.pte, <model>_int8.pte
    <model>_<variant>_delegation.json / .txt   (how many ops run inside XNNPACK)
    export_manifest.json                        (versions, sizes, sanity-check results)

Runs on the laptop only (needs torchvision). The Pi only needs the .pte files.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import _bootstrap

_bootstrap.ensure(("numpy", "PIL", "torch", "torchvision", "executorch", "torchao"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torchvision.models as tvm  # noqa: E402

from drybin.preprocess import PreprocessSpec, list_images, load_rgb, preprocess_views  # noqa: E402

# PT2E quantization moved from torch.ao to torchao in recent releases: support both.
try:
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
    PT2E_SOURCE = "torchao.quantization.pt2e"
except ImportError:  # older torch / executorch
    from torch.ao.quantization.quantize_pt2e import convert_pt2e, prepare_pt2e
    PT2E_SOURCE = "torch.ao.quantization"

from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner  # noqa: E402
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (  # noqa: E402
    XNNPACKQuantizer, get_symmetric_quantization_config)
from executorch.devtools.backend_debug import get_delegation_info  # noqa: E402
from executorch.exir import to_edge_transform_and_lower  # noqa: E402

MODELS = {
    "mobilenet_v2": (tvm.mobilenet_v2, tvm.MobileNet_V2_Weights.IMAGENET1K_V1),
    "mobilenet_v3_small": (tvm.mobilenet_v3_small, tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1),
    "resnet18": (tvm.resnet18, tvm.ResNet18_Weights.IMAGENET1K_V1),
    "resnet50": (tvm.resnet50, tvm.ResNet50_Weights.IMAGENET1K_V2),
    "efficientnet_b0": (tvm.efficientnet_b0, tvm.EfficientNet_B0_Weights.IMAGENET1K_V1),
}


def preprocess_spec(name: str) -> PreprocessSpec:
    """The exact eval transform torchvision documents for these weights."""
    t = MODELS[name][1].transforms()
    return PreprocessSpec(resize=int(t.resize_size[0]), crop=int(t.crop_size[0]),
                          mean=tuple(t.mean), std=tuple(t.std),
                          interpolation=str(t.interpolation.value).lower())


def load_model(name: str) -> torch.nn.Module:
    ctor, weights = MODELS[name]
    return ctor(weights=weights).eval()


def calibration_batches(calib_dir: Path, limit: int, spec: PreprocessSpec = PreprocessSpec()) -> list[torch.Tensor]:
    files = []
    for d in (calib_dir, calib_dir / "images"):
        if d.is_dir():
            files += list_images(d)
    files = sorted(set(files))[:limit]
    if not files:
        raise SystemExit(f"No calibration images found in {calib_dir}. INT8 needs 50-100 non-test images.")
    if len(files) < 50:
        print(f"WARNING: only {len(files)} calibration images (50-100 recommended)")
    return [torch.from_numpy(preprocess_views(load_rgb(f), spec)[0]) for f in files]


def delegation_summary(edge_program) -> dict:
    gm = edge_program.exported_program().graph_module
    info = get_delegation_info(gm)
    total = info.num_delegated_nodes + info.num_non_delegated_nodes
    per_op = {k: {"delegated": v.delegated, "non_delegated": v.non_delegated}
              for k, v in sorted(info.delegation_by_operator.items())}
    return {
        "delegated_subgraphs": info.num_delegated_subgraphs,
        "delegated_nodes": info.num_delegated_nodes,
        "non_delegated_nodes": info.num_non_delegated_nodes,
        "delegated_pct": round(100.0 * info.num_delegated_nodes / total, 2) if total else 0.0,
        "non_delegated_ops": {k: v["non_delegated"] for k, v in per_op.items() if v["non_delegated"]},
        "per_operator": per_op,
        "summary_text": info.get_summary(),
    }


def lower_and_save(ep, out: Path) -> dict:
    edge = to_edge_transform_and_lower(ep, partitioner=[XnnpackPartitioner()])
    deleg = delegation_summary(edge)
    exec_prog = edge.to_executorch()
    out.write_bytes(exec_prog.buffer)
    return deleg


def run_pte(path: Path, x: torch.Tensor) -> np.ndarray:
    from executorch.runtime import Runtime
    method = Runtime.get().load_program(str(path)).load_method("forward")
    return method.execute([x])[0].detach().numpy().reshape(-1)


def export(name: str, calib_dir: Path, limit: int, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_model(name)
    spec = preprocess_spec(name)
    sample = (torch.randn(1, 3, spec.crop, spec.crop),)
    results = {}

    # ---------------- FP32 ----------------
    t0 = time.time()
    fp32_path = out_dir / f"{name}_fp32.pte"
    ep = torch.export.export(model, sample)
    deleg = lower_and_save(ep, fp32_path)
    results["fp32"] = {"path": fp32_path.name, "export_s": round(time.time() - t0, 1), "delegation": deleg}
    print(f"[{name}] FP32 -> {fp32_path} ({fp32_path.stat().st_size / 1e6:.2f} MB), "
          f"{deleg['delegated_pct']}% of ops delegated to XNNPACK")

    # ---------------- INT8 (PT2E static, per-channel symmetric weights) ----------------
    t0 = time.time()
    int8_path = out_dir / f"{name}_int8.pte"
    batches = calibration_batches(calib_dir, limit, spec)
    quantizer = XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True))
    captured = torch.export.export(model, sample).module()
    prepared = prepare_pt2e(captured, quantizer)
    with torch.no_grad():
        for x in batches:
            prepared(x)
    quantized = convert_pt2e(prepared)
    ep_q = torch.export.export(quantized, sample)
    deleg = lower_and_save(ep_q, int8_path)
    results["int8"] = {"path": int8_path.name, "export_s": round(time.time() - t0, 1),
                       "calibration_images": len(batches), "delegation": deleg}
    print(f"[{name}] INT8 -> {int8_path} ({int8_path.stat().st_size / 1e6:.2f} MB), "
          f"{deleg['delegated_pct']}% delegated, calibrated on {len(batches)} images")

    # ---------------- sanity check: .pte vs eager PyTorch on a calibration image -------------
    x = batches[0]
    with torch.no_grad():
        ref = model(x).numpy().reshape(-1)
    for variant, path in (("fp32", fp32_path), ("int8", int8_path)):
        out = run_pte(path, x)
        r = results[variant]
        r["size_bytes"] = path.stat().st_size
        r["max_abs_diff_vs_eager"] = float(np.abs(out - ref).max())
        r["top1_matches_eager"] = bool(out.argmax() == ref.argmax())
        r["top5_overlap_vs_eager"] = len(set(np.argsort(-out)[:5]) & set(np.argsort(-ref)[:5]))
        print(f"[{name}] {variant}: top-1 matches eager={r['top1_matches_eager']}, "
              f"top-5 overlap={r['top5_overlap_vs_eager']}/5, max|diff|={r['max_abs_diff_vs_eager']:.4f}")
        if variant == "fp32" and r["max_abs_diff_vs_eager"] > 1e-2:
            raise SystemExit(f"FP32 .pte disagrees with eager model (max diff {r['max_abs_diff_vs_eager']})")

    for variant in ("fp32", "int8"):
        (out_dir / f"{name}_{variant}.json").write_text(json.dumps({
            "kind": "imagenet", "source": f"torchvision {name} {MODELS[name][1]}",
            "precision": variant, "preprocess": spec.__dict__}, indent=2) + "\n")
        d = results[variant]["delegation"]
        (out_dir / f"{name}_{variant}_delegation.json").write_text(
            json.dumps({k: v for k, v in d.items() if k != "summary_text"}, indent=2) + "\n")
        lines = [f"{name} {variant}", d["summary_text"].strip(), f"Delegated: {d['delegated_pct']}%",
                 "", f"{'operator':55s} {'delegated':>9s} {'not':>5s}"]
        lines += [f"{op:55s} {c['delegated']:9d} {c['non_delegated']:5d}" for op, c in d["per_operator"].items()]
        (out_dir / f"{name}_{variant}_delegation.txt").write_text("\n".join(lines) + "\n")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="mobilenet_v2", choices=sorted(MODELS))
    ap.add_argument("--calib-dir", default=str(_bootstrap.ROOT / "calib"),
                    help="folder of NON-test images for INT8 calibration (50-100)")
    ap.add_argument("--calib-limit", type=int, default=100)
    ap.add_argument("--out-dir", default=str(_bootstrap.ROOT / "models"))
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    torch.manual_seed(0)
    res = export(a.model, Path(a.calib_dir), a.calib_limit, out_dir)

    import executorch
    from importlib.metadata import version
    manifest_path = out_dir / "export_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for v in ("fp32", "int8"):
        res[v]["delegation"] = {k: res[v]["delegation"][k] for k in
                                ("delegated_pct", "delegated_nodes", "non_delegated_nodes",
                                 "delegated_subgraphs", "non_delegated_ops")}
    manifest[a.model] = {
        "weights": MODELS[a.model][1].name if hasattr(MODELS[a.model][1], "name") else str(MODELS[a.model][1]),
        "variants": res,
        "quantization": "PT2E static INT8, XNNPACKQuantizer symmetric per-channel weights, "
                        f"per-tensor activations (PT2E from {PT2E_SOURCE})",
        "exported_on": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "versions": {p: version(p) for p in ("executorch", "torch", "torchvision", "torchao")},
        "date": time.strftime("%Y-%m-%d"),
    }
    _ = executorch
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Updated {manifest_path}")


if __name__ == "__main__":
    main()
