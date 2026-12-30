#pragma once
/**
 * @file ndarray_cuda_mlerp.cuh
 * @brief Batched multilinear interpolation (mlerP) on GPU — SoA layout.
 *
 * Original ndarray::mlerp is scalar: one query point at a time, host-side
 * branching on nc==0 vs nc==1, 2^n corner loop, and no GPU path.  This
 * header adds a batched device kernel that amortizes launch overhead and
 * enables coalesced field access.
 *
 * Layout
 * ------
 * Field is assumed SoA in [nc][nz][ny][nx] order (C-order, last varies
 * fastest inside each component plane).  For an ndarray reshaped as
 *   reshapef(nc, nx, ny, nz)  with set_multicomponents(1),
 * the internal C-order is [nz][ny][nx][nc] — we transpose on copy-in to
 * SoA [nc][nz][ny][nx] so that component planes are contiguous and a warp
 * reading the same spatial location across components hits coalesced 128B
 * transactions.
 *
 * Batch layout (host & device):
 *   queries : float[N][ndim]  (SoA: queries[d*N + i]) or AoS — we support both.
 *   results : T[N * nc]       (SoA: results[c*N + i])
 *   valid   : bool[N] or uint8_t[N]  (out-of-bounds mask)
 *
 * Double buffering
 * ----------------
 * Host query arrays are allocated with cudaHostAlloc (pinned) for async
 * H2D.  copy_to_device_async(stream) enqueues H2D on a user stream and
 * returns immediately; caller double-buffers two BatchMlerpBuffers and
 * overlaps copy of batch i+1 with kernel of batch i.
 *
 * Usage (FTK2 VelocityInterpolator GPU path):
 *   BatchMlerpPlan<float,float> plan;
 *   plan.init(field_dims, nc, ndim, max_batch);
 *   plan.copy_to_device_async(queries_h, N, stream0);
 *   batch_mlerp_device<<<grid, block, 0, stream0>>>(plan.device_view(), N);
 *   plan.copy_from_device_async(results_h, N, stream0);
 *
 * Design doc: docs/GPU_PORTABLE_ROADMAP.md §2
 */

#include <ndarray/config.hh>

#if NDARRAY_HAVE_CUDA
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ftk {

// ── Device view ──────────────────────────────────────────────────────────
template <typename T, typename CoordT = float>
struct BatchMlerpDeviceView {
  const T* field;          // SoA [nc][nz][ny][nx], size nc*nx*ny*nz
  int nc;                  // number of components (0 => scalar, stored as nc=1 logically)
  int nx, ny, nz, nt;      // spatial dims (nt=1 if 3D)
  int ndim;                // 1..4 spatial dims actually used
  const CoordT* queries;   // [ndim * N] SoA: queries[d*N + i] = coord of point i in dim d
  T* results;              // [nc * N] SoA: results[c*N + i]
  uint8_t* valid;          // [N] 1=inside, 0=oob
  size_t N;                // batch size
  // strides for SoA field: field[c*nx*ny*nz + z*nx*ny + y*nx + x]
  // precomputed for kernel
  int stride_y; // nx
  int stride_z; // nx*ny
  int stride_c; // nx*ny*nz
};

// ── Pinned double-buffered host/device batch ──────────────────────────────
template <typename T, typename CoordT = float>
struct BatchMlerpBuffer {
  CoordT* queries_h[2] = {nullptr, nullptr}; // pinned host
  CoordT* queries_d[2] = {nullptr, nullptr}; // device
  T* results_h[2] = {nullptr, nullptr};      // pinned host
  T* results_d[2] = {nullptr, nullptr};      // device
  uint8_t* valid_h[2] = {nullptr, nullptr};
  uint8_t* valid_d[2] = {nullptr, nullptr};
  T* field_d = nullptr;                      // device field SoA
  size_t max_batch = 0;
  int nc = 0;
  int ndim = 0;
  int dims[4] = {0,0,0,0};
  cudaStream_t streams[2] = {0,0};
  bool initialized = false;

  // Allocate pinned host + device for max_batch queries/results.
  // field_src is host SoA field (nc*nx*ny*nz) to upload once.
  cudaError_t init(const int field_dims[4], int nc_, int ndim_, size_t max_batch_,
                   const T* field_src = nullptr);
  void destroy();

  // Async H2D for queries of batch N on stream[buf_idx]
  cudaError_t copy_to_device_async(const CoordT* queries_src, size_t N, int buf_idx);
  cudaError_t copy_to_device_async(const std::vector<std::array<CoordT,3>>& pts, int buf_idx);
  // Async D2H for results
  cudaError_t copy_from_device_async(T* results_dst, size_t N, int buf_idx);
  cudaError_t copy_from_device_async(T* results_dst, uint8_t* valid_dst, size_t N, int buf_idx);

  BatchMlerpDeviceView<T, CoordT> device_view(size_t N, int buf_idx) const;
  void sync(int buf_idx) const { cudaStreamSynchronize(streams[buf_idx]); }
  void sync_all() const { cudaDeviceSynchronize(); }
};

// ── Kernels ───────────────────────────────────────────────────────────────

// One thread per query point.  Each thread:
//   1) loads ndim coords (SoA, coalesced across warp),
//   2) computes x0/mu per dim, bounds check,
//   3) loops over 2^ndim corners, accumulates with precomputed coefs,
//   4) writes nc results SoA (coalesced across warp when nc>1 via warp shuffle).
template <typename T, typename CoordT = float>
__global__ void batch_mlerp_device(BatchMlerpDeviceView<T, CoordT> view);

// Variants for common ndim/nc combos (instantiated in .cu)
#define BATCH_MLERP_DECLARE(T, CoordT) \
  extern template __global__ void batch_mlerp_device<T, CoordT>(BatchMlerpDeviceView<T, CoordT>)

// ── Host helpers ──────────────────────────────────────────────────────────

// Convert ndarray (Fortran-order, possibly multicomponent) to SoA device field.
// Returns newly allocated device pointer (caller frees with cudaFree).
template <typename T>
cudaError_t ndarray_to_soa_device(const T* host_f_order, const std::vector<size_t>& dims,
                                  size_t n_component_dims,
                                  T** out_device, int* out_nc,
                                  int out_dims[4]);

// Reference CPU batch for validation (calls ndarray::mlerp in a loop)
template <typename T, typename CoordT = float>
void batch_mlerp_host_reference(const T* field_soa, const int dims[4], int nc, int ndim,
                                const CoordT* queries_soa, size_t N,
                                T* results_soa, uint8_t* valid);

} // namespace ftk

#endif // NDARRAY_HAVE_CUDA
