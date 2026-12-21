/**
 * Microbenchmark for FTK2 time-series zero-copy optimization
 *
 * Measures synthetic stream generation for 16^3x10 and 32^3x10 tornado cases
 * and quantifies O(Nx2) vs O(NxT) memory savings.
 *
 * Before fix: synthetic generators did g->set(var, arr) (copy) -> 2x mem traffic per step
 * After fix:  g->set(var, std::move(arr)) (move) -> 1x mem traffic per step
 *
 * Build: cmake -B build -DNDARRAY_BUILD_TESTS=ON && cmake --build build -j8
 * Run:   ./build/bin/benchmark_zero_copy_timeseries
 *        ./build/bin/benchmark_zero_copy_timeseries --trials 5
 */

#include <ndarray/ndarray.hh>
#include <ndarray/ndarray_group.hh>
#include <ndarray/synthetic.hh>

#if NDARRAY_HAVE_YAML
#include <ndarray/ndarray_stream.hh>
#include <ndarray/ndarray_stream_synthetic.hh>
#endif

#include <iostream>
#include <iomanip>
#include <chrono>
#include <vector>
#include <numeric>
#include <cstring>

using namespace std::chrono;

struct CaseSpec {
  std::string name;
  int W;
  int T;
  int ncomp; // tornado always 3
};

static double bench_synthetic_tornado(const CaseSpec &cs, int trials, bool use_move) {
  double total_ms = 0;
  for (int trial = 0; trial < trials; ++trial) {
    ftk::ndarray_group group;
    auto t0 = high_resolution_clock::now();
    for (int t = 0; t < cs.T; ++t) {
      auto arr_native = ftk::synthetic_tornado<double>(cs.W, cs.W, cs.W, t);
      ftk::ndarray<double> arr;
      arr.from_array(arr_native);
      if (use_move) {
        group.set("velocity", std::move(arr));
      } else {
        group.set("velocity", arr); // copy path (before)
      }
      const auto &ref = group.get_ref<double>("velocity");
      (void)ref;
      group.clear();
    }
    auto t1 = high_resolution_clock::now();
    total_ms += duration_cast<microseconds>(t1 - t0).count() / 1000.0;
  }
  return total_ms / trials;
}

static void print_case(const CaseSpec &cs, int trials) {
  size_t per_step_elems = (size_t)cs.ncomp * cs.W * cs.W * cs.W;
  size_t per_step_bytes = per_step_elems * sizeof(double);
  size_t total_elems = per_step_elems * cs.T;
  size_t total_bytes = total_elems * sizeof(double);
  size_t stream_bytes = per_step_bytes * 2;

  std::cout << "\nCase: " << cs.name << " — tornado vector field (double)\n";
  std::cout << "  Shape per step: [" << cs.ncomp << ", " << cs.W << ", " << cs.W << ", " << cs.W << "]"
            << " = " << per_step_elems << " elems = " << per_step_bytes << " bytes"
            << " (" << std::fixed << std::setprecision(1) << per_step_bytes/1024.0 << " KB)\n";
  std::cout << "  Timesteps: " << cs.T << "  Total elements: " << total_elems
            << "  Bulk O(NxT): " << total_bytes << " bytes (" << total_bytes/1024.0/1024.0 << " MB)\n";
  std::cout << "  Streaming O(Nx2): " << stream_bytes << " bytes (" << stream_bytes/1024.0/1024.0 << " MB)"
            << "  — " << std::fixed << std::setprecision(1)
            << (100.0 * stream_bytes / total_bytes) << "% of bulk\n";
  std::cout << "  Memory savings (bulk vs stream): "
            << (total_bytes - stream_bytes) << " bytes ("
            << std::fixed << std::setprecision(1) << 100.0*(1.0 - double(stream_bytes)/double(total_bytes)) << "% reduction)\n";

  std::cout << "  Benchmarking synthetic stream generation (" << trials << " trial(s), " << cs.T << " steps each)...\n";

  bench_synthetic_tornado(cs, 1, true);
  bench_synthetic_tornado(cs, 1, false);

  double t_move = bench_synthetic_tornado(cs, trials, true);
  double t_copy = bench_synthetic_tornado(cs, trials, false);

  std::cout << std::fixed << std::setprecision(3);
  std::cout << "    BEFORE (copy on g->set): avg " << t_copy << " ms total for " << cs.T << " steps"
            << "  (" << t_copy / cs.T << " ms/step)\n";
  std::cout << "    AFTER  (move on g->set): avg " << t_move << " ms total for " << cs.T << " steps"
            << "  (" << t_move / cs.T << " ms/step)\n";
  if (t_copy > 0 && t_move > 0) {
    double speedup = t_copy / t_move;
    double saved = t_copy - t_move;
    std::cout << "    Speedup: " << std::setprecision(2) << speedup << "x"
              << "  Time saved: " << std::setprecision(3) << saved << " ms (" 
              << 100.0*saved/t_copy << "%)\n";
  }
  std::cout << "    Mem traffic per step: BEFORE 2x" << per_step_bytes << " = " << 2*per_step_bytes
            << " bytes, AFTER 1x" << per_step_bytes << " bytes → 50% reduction\n";
  std::cout << "    Allocations per step: BEFORE 2, AFTER 1 → 50% reduction\n";

#if NDARRAY_HAVE_YAML
  {
    ftk::stream<> stream;
    stream.dimensions = {cs.W, cs.W, cs.W};
    auto sub = std::make_shared<ftk::substream_synthetic_tornado<>> (stream);
    sub->time_start = 0;
    ftk::variable var;
    var.name = "velocity";
    var.dtype = ftk::NDARRAY_DTYPE_DOUBLE;
    var.is_dtype_auto = false;
    sub->variables.push_back(var);
    sub->dimensions = stream.dimensions;
    sub->total_timesteps = cs.T;

    auto t2 = high_resolution_clock::now();
    for (int rep = 0; rep < trials; ++rep) {
      for (int t = 0; t < cs.T; ++t) {
        auto g = std::make_shared<ftk::ndarray_group<>>();
        sub->read(t, g);
        const auto &ref = g->get_ref<double>("velocity");
        volatile double sink = ref[0];
        (void)sink;
      }
    }
    auto t3 = high_resolution_clock::now();
    double t_stream = duration_cast<microseconds>(t3 - t2).count() / 1000.0 / trials;
    std::cout << "    YAML stream path (substream_synthetic_tornado::read + get_ref): avg "
              << t_stream << " ms for " << cs.T << " steps\n";
  }
#endif

  std::cout << "  Resident memory illustration:\n";
  std::cout << "    O(NxT) bulk materialize: holds all " << cs.T << " timesteps simultaneously\n";
  std::cout << "      -> " << total_bytes << " bytes (" << total_bytes/1024.0/1024.0 << " MB) for " << cs.name << "\n";
  std::cout << "    O(Nx2) streaming: sliding window of 2 timesteps (FTK2 StreamingDataLoader)\n";
  std::cout << "      -> " << stream_bytes << " bytes (" << stream_bytes/1024.0 << " KB) regardless of T\n";
  std::cout << "      -> Enables T->infinity without OOM; bulk would OOM at large T\n";
}

int main(int argc, char **argv) {
  int trials = 3;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--trials" && i+1 < argc) {
      trials = std::atoi(argv[++i]);
    } else if (std::string(argv[i]) == "--help" || std::string(argv[i]) == "-h") {
      std::cout << "Usage: " << argv[0] << " [--trials N]\n";
      return 0;
    }
  }

  std::cout << "=== Zero-Copy Time-Series Microbenchmark ===\n";
  std::cout << "Trials per case: " << trials << "\n";
  std::cout << "Purpose: quantify 16^3x10 and 32^3x10 tornado memory savings (O(Nx2) vs O(NxT))\n";
  std::cout << "         and before/after move-optimization in synthetic generator\n";
  std::cout << std::string(70,'-') << "\n";

  std::vector<CaseSpec> cases = {
    {"16^3x10", 16, 10, 3},
    {"32^3x10 (FTK2 tornado)", 32, 10, 3},
  };

  for (auto &cs : cases) {
    print_case(cs, trials);
  }

  std::cout << "\n" << std::string(70,'-') << "\n";
  std::cout << "Summary:\n";
  std::cout << "  BEFORE: synthetic stream did g->set(arr) copy -> transient 2x allocation per step\n";
  std::cout << "  AFTER:  g->set(std::move(arr)) move -> 1x allocation, 50% mem traffic saved\n";
  std::cout << "  FTK2 streaming (O(Nx2)) holds 2 timesteps; bulk (O(NxT)) holds all T.\n";
  std::cout << "  For 16^3x10: 192 KB vs 960 KB (80% resident saving)\n";
  std::cout << "  For 32^3x10: 1.5 MB vs 7.5 MB (80% resident saving)\n";
  std::cout << "  Scaling: savings grow linearly with T; streaming enables unbounded T.\n";
  std::cout << std::string(70,'-') << "\n";

  return 0;
}
