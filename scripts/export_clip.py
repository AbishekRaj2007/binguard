#!/usr/bin/env python3
"""Export a pretrained CLIP image encoder to ExecuTorch (.pte) for zero-shot waste sorting.

    python scripts/export_clip.py --model MobileCLIP2-S0 --pretrained dfndr2b --id mobileclip2_s0
    python scripts/export_clip.py ... --int8        # also try PT2E INT8 (kept only if it agrees with FP32)

Writes models/<id>_fp32.pte (+ <id>_int8.pte) and a sidecar models/<id>_<variant>.json with
kind=clip_image, clip_id and the exact preprocessing. Only the IMAGE encoder goes to the Pi; the
text side is turned into a small .npz of embeddings on the laptop by scripts/clip_text.py.
No training: weights come from open_clip (Apple MobileCLIP / OpenCLIP checkpoints).
Laptop only (needs: pip install -r requirements-clip.txt).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap

_bootstrap.ensure(("numpy", "PIL", "torch", "executorch", "open_clip", "timm"))

import numpy as np  # noqa: E402
import open_clip  # noqa: E402
import torch  # noqa: E402

from drybin.preprocess import PreprocessSpec, list_images, load_rgb, preprocess_views  # noqa: E402

try:
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e
except ImportError:
    from torch.ao.quantization.quantize_pt2e import convert_pt2e, prepare_pt2e
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner  # noqa: E402
from executorch.backends.xnnpack.quantizer.xnnpack_quantizer import (  # noqa: E402
    XNNPACKQuantizer, get_symmetric_quantization_config)
from executorch.devtools.backend_debug import get_delegation_info  # noqa: E402
from executorch.exir import to_edge_transform_and_lower  # noqa: E402
from executorch.runtime import Runtime  # noqa: E402


def load_clip(name: str, pretrained: str):
    model, _, pre = open_clip.create_model_and_transforms(name, pretrained=pretrained)
    model.eval()
    try:   # MobileCLIP / FastViT: fold the multi-branch training blocks into single convs
        from timm.utils.model import reparameterize_model
        model = reparameterize_model(model)
    except Exception as e:  # noqa: BLE001
        print(f"(no reparameterisation: {e})")
    t = pre.transforms
    resize = t[0].size if isinstance(t[0].size, int) else t[0].size[0]
    crop = t[1].size[0] if isinstance(t[1].size, (tuple, list)) else t[1].size
    norm = [x for x in t if x.__class__.__name__ == "Normalize"][0]
    interp = str(getattr(t[0], "interpolation", "bilinear")).split(".")[-1].lower()
    spec = PreprocessSpec(resize=int(resize), crop=int(crop), mean=tuple(float(v) for v in norm.mean),
                          std=tuple(float(v) for v in norm.std),
                          interpolation="bicubic" if "bicubic" in interp else "bilinear")
    return model, spec


def lower(ep, out: Path) -> float:
    edge = to_edge_transform_and_lower(ep, partitioner=[XnnpackPartitioner()])
    info = get_delegation_info(edge.exported_program().graph_module)
    out.write_bytes(edge.to_executorch().buffer)
    tot = info.num_delegated_nodes + info.num_non_delegated_nodes
    return round(100 * info.num_delegated_nodes / tot, 2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="MobileCLIP2-S0")
    ap.add_argument("--pretrained", default="dfndr2b")
    ap.add_argument("--id", default="mobileclip2_s0", help="short id used in file names")
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--calib-dir", default=str(_bootstrap.ROOT / "calib" / "images"))
    ap.add_argument("--out-dir", default=str(_bootstrap.ROOT / "models"))
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    model, spec = load_clip(a.model, a.pretrained)
    enc = model.visual.eval()
    calib = [torch.from_numpy(preprocess_views(load_rgb(f), spec)[0]) for f in list_images(a.calib_dir)[:100]]
    x = calib[0]
    with torch.no_grad():
        ref = torch.cat([enc(c) for c in calib[:20]])
    ref = torch.nn.functional.normalize(ref, dim=-1)

    variants = [("fp32", None)] + ([("int8", "int8")] if a.int8 else [])
    for variant, _ in variants:
        path = out_dir / f"{a.id}_{variant}.pte"
        ep = torch.export.export(enc, (x,))
        if variant == "int8":
            q = XNNPACKQuantizer().set_global(get_symmetric_quantization_config(is_per_channel=True))
            prepared = prepare_pt2e(ep.module(), q)
            with torch.no_grad():
                for c in calib:
                    prepared(c)
            ep = torch.export.export(convert_pt2e(prepared), (x,))
        deleg = lower(ep, path)
        m = Runtime.get().load_program(str(path)).load_method("forward")
        got = torch.nn.functional.normalize(torch.cat([m.execute([c])[0] for c in calib[:20]]), dim=-1)
        cos = float((got * ref).sum(-1).mean())
        print(f"{path.name}: {path.stat().st_size / 1e6:.2f} MB, {deleg}% delegated, "
              f"mean cosine vs eager on 20 calib images = {cos:.4f}")
        side = {"kind": "clip_image", "clip_id": a.id, "open_clip": [a.model, a.pretrained],
                "precision": variant, "embedding_dim": int(ref.shape[-1]),
                "logit_scale": float(model.logit_scale.exp()), "preprocess": spec.__dict__,
                "delegated_pct": deleg, "cosine_vs_eager": round(cos, 4)}
        (out_dir / f"{a.id}_{variant}.json").write_text(json.dumps(side, indent=2) + "\n")
    _ = np


if __name__ == "__main__":
    main()
