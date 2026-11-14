// Minimal ExecuTorch C++ runner (no Python, no PyTorch): measures the real deployment footprint.
//
//   drybin_runner <model.pte> [input.bin] [--iters N] [--warmup N] [--size S]
//   drybin_runner --serve <model.pte> [--size S]     (persistent: see serve() below)
//
// input.bin = raw float32 NCHW tensor (1x3xSxS), e.g. written by cpp/check.py from a real image.
// Without it a zero tensor is used (fine for timing). Prints one JSON line: load time, latency
// median / p95 of Module::forward(), peak RSS (VmHWM on Linux / Raspberry Pi), output top-5.
#include <executorch/extension/module/module.h>
#include <executorch/extension/tensor/tensor.h>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <sys/resource.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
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
#ifdef _WIN32
  *source = "unavailable";
  return 0.0;
#else
  struct rusage ru;
  getrusage(RUSAGE_SELF, &ru);
  *source = "getrusage";
#endif
#if defined(_WIN32)
#elif defined(__APPLE__)
  return ru.ru_maxrss / 1e6;  // bytes on macOS
#else
  return ru.ru_maxrss / 1024.0;  // KiB on Linux
#endif
}

// --serve: keep the model loaded and answer requests on stdin/stdout (used by the web app, no PyTorch).
//   startup  -> "DBOK"                      (after loading + warm-up)
//   request  <- "DBRQ" int32 n, n x float32 (n = 3*S*S, NCHW; n = 0 means exit)
//   response -> "DBRS" int32 status, double infer_ms, double peak_rss_mb, int32 m, m x float32
static bool read_all(void* p, size_t n) { return std::fread(p, 1, n, stdin) == n; }
static void write_all(const void* p, size_t n) { std::fwrite(p, 1, n, stdout); }

static int serve(const std::string& model, int size, int warmup) {
#ifdef _WIN32
  _setmode(_fileno(stdin), _O_BINARY);
  _setmode(_fileno(stdout), _O_BINARY);
#endif
  Module module(model, Module::LoadMode::Mmap);
  if (module.load_method("forward") != Error::Ok) {
    std::fprintf(stderr, "failed to load method 'forward' from %s\n", model.c_str());
    return 1;
  }
  const size_t expect = static_cast<size_t>(3) * size * size;
  std::vector<float> input(expect, 0.0f);
  auto tensor = from_blob(input.data(), {1, 3, size, size});
  for (int i = 0; i < warmup; ++i) {
    if (!module.forward(tensor).ok()) {
      std::fprintf(stderr, "warm-up forward failed\n");
      return 1;
    }
  }
  write_all("DBOK", 4);
  std::fflush(stdout);
  std::string src;
  for (;;) {
    char magic[4];
    int32_t n = 0;
    if (!read_all(magic, 4) || std::memcmp(magic, "DBRQ", 4) != 0 || !read_all(&n, 4) || n == 0) return 0;
    int32_t status = 0, m = 0;
    double ms = 0.0;
    std::vector<float> out;
    if (n < 0 || static_cast<size_t>(n) != expect) {
      std::vector<char> skip(n > 0 ? static_cast<size_t>(n) * sizeof(float) : 0);
      if (!skip.empty() && !read_all(skip.data(), skip.size())) return 1;
      std::fprintf(stderr, "request has %d floats, expected %zu (1x3x%dx%d)\n", n, expect, size, size);
      status = 2;
    } else {
      if (!read_all(input.data(), expect * sizeof(float))) return 1;
      auto s = Clock::now();
      auto res = module.forward(tensor);
      ms = std::chrono::duration<double, std::milli>(Clock::now() - s).count();
      if (!res.ok()) {
        std::fprintf(stderr, "forward failed (error %d)\n", static_cast<int>(res.error()));
        status = 1;
      } else {
        const auto& t = res->at(0).toTensor();
        const float* p = t.const_data_ptr<float>();
        out.assign(p, p + t.numel());
        m = static_cast<int32_t>(out.size());
      }
    }
    const double peak = peak_rss_mb(&src);
    write_all("DBRS", 4);
    write_all(&status, 4);
    write_all(&ms, 8);
    write_all(&peak, 8);
    write_all(&m, 4);
    if (m) write_all(out.data(), out.size() * sizeof(float));
    std::fflush(stdout);
  }
}

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--serve") {
      std::string model;
      int size = 224, warmup = 3;
      for (int j = 1; j < argc; ++j) {
        std::string a = argv[j];
        if (a == "--serve") continue;
        if (a == "--size" && j + 1 < argc) size = std::atoi(argv[++j]);
        else if (a == "--warmup" && j + 1 < argc) warmup = std::atoi(argv[++j]);
        else model = a;
      }
      if (model.empty() || size <= 0) {
        std::fprintf(stderr, "usage: %s --serve model.pte [--size S] [--warmup N]\n", argv[0]);
        return 2;
      }
      return serve(model, size, warmup);
    }
  }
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
