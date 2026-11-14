// Minimal ExecuTorch C++ runner (no Python, no PyTorch): measures the real deployment footprint.
//
//   drybin_runner <model.pte> [input.bin] [--iters N] [--warmup N] [--size S]
//
// input.bin = raw float32 NCHW tensor (1x3xSxS), e.g. written by cpp/check.py from a real image.
// Without it a zero tensor is used (fine for timing). Prints one JSON line: load time, latency
// median / p95 of Module::forward(), peak RSS (VmHWM on Linux / Raspberry Pi), output top-5.
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

using executorch::extension::Module;
using executorch::extension::from_blob;
using executorch::runtime::Error;
using Clock = std::chrono::steady_clock;

static double peak_rss_mb(std::string* source) {
  std::ifstream f("/proc/self/status");
  std::string line;
  while (std::getline(f, line)) {
    if (line.rfind("VmHWM:", 0) == 0) {
      *source = "VmHWM";
      return std::atof(line.c_str() + 6) / 1024.0;
    }
  }
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  *source = "getrusage";
#ifdef __APPLE__
  return ru.ru_maxrss / 1e6;  // bytes on macOS
#else
  return ru.ru_maxrss / 1024.0;  // KiB on Linux
#endif
}

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s model.pte [input.bin] [--iters N] [--warmup N] [--size S]\n", argv[0]);
    return 2;
  }
  std::string model = argv[1], input_path;
  int iters = 50, warmup = 5, size = 224;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
    else if (a == "--warmup" && i + 1 < argc) warmup = std::atoi(argv[++i]);
    else if (a == "--size" && i + 1 < argc) size = std::atoi(argv[++i]);
    else input_path = a;
  }
  std::string src;
  const double rss_start = peak_rss_mb(&src);

  std::vector<float> input(3 * size * size, 0.0f);
  if (!input_path.empty()) {
    std::ifstream f(input_path, std::ios::binary);
    f.read(reinterpret_cast<char*>(input.data()), input.size() * sizeof(float));
    if (f.gcount() != static_cast<std::streamsize>(input.size() * sizeof(float))) {
      std::fprintf(stderr, "input %s must hold exactly 1x3x%dx%d float32 values\n", input_path.c_str(), size, size);
      return 1;
    }
  }

  auto t0 = Clock::now();
  Module module(model, Module::LoadMode::Mmap);
  if (module.load_method("forward") != Error::Ok) {
    std::fprintf(stderr, "failed to load method 'forward' from %s\n", model.c_str());
    return 1;
  }
  const double load_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  auto tensor = from_blob(input.data(), {1, 3, size, size});

  std::vector<float> out;
  std::vector<double> times;
  for (int i = 0; i < warmup + iters; ++i) {
    auto s = Clock::now();
    auto res = module.forward(tensor);
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - s).count();
    if (!res.ok()) {
      std::fprintf(stderr, "forward failed (error %d)\n", static_cast<int>(res.error()));
      return 1;
    }
    if (i >= warmup) times.push_back(ms);
    if (i == warmup + iters - 1) {
      const auto& t = res->at(0).toTensor();
      const float* p = t.const_data_ptr<float>();
      out.assign(p, p + t.numel());
    }
  }
  std::sort(times.begin(), times.end());
  auto q = [&](double f) { return times[std::min(times.size() - 1, static_cast<size_t>(f * (times.size() - 1) + 0.5))]; };
  std::vector<int> idx(out.size());
  std::iota(idx.begin(), idx.end(), 0);
  const int k = std::min<int>(5, out.size());
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return out[a] > out[b]; });

  const double peak = peak_rss_mb(&src);
  std::printf("{\"model\": \"%s\", \"load_ms\": %.2f, \"iters\": %d, \"median_ms\": %.3f, \"p95_ms\": %.3f, "
              "\"min_ms\": %.3f, \"peak_rss_mb\": %.1f, \"rss_at_start_mb\": %.1f, \"rss_source\": \"%s\", "
              "\"output_size\": %zu, \"top5\": [",
              model.c_str(), load_ms, iters, q(0.5), q(0.95), times.front(), peak, rss_start, src.c_str(), out.size());
  for (int i = 0; i < k; ++i) std::printf("%s%d", i ? ", " : "", idx[i]);
  std::printf("]}\n");
  return 0;
}
