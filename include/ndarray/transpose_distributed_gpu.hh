#ifndef _NDARRAY_TRANSPOSE_DISTRIBUTED_GPU_HH
#define _NDARRAY_TRANSPOSE_DISTRIBUTED_GPU_HH

#if NDARRAY_HAVE_MPI && NDARRAY_HAVE_CUDA

#include <ndarray/ndarray.hh>
#include <ndarray/transpose_distributed.hh>
#include <ndarray/transpose_cuda.hh>
#include <ndarray/error.hh>
#include <mpi.h>
#include <cuda_runtime.h>
#include <vector>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ftk {
namespace detail {

/**
 * @file transpose_distributed_gpu.hh
 * @brief GPU+MPI distributed transpose (multi-GPU clusters)
 *
 * IMPLEMENTATION NOTE — CPU STAGING:
 * Current implementation **stages pack/unpack through CPU memory** even when
 * GPU-aware MPI is available. That is, extraction of the transposed region
 * and scatter into the output are performed on the host using the shared
 * helpers pack_transposed_region()/unpack_transposed_region() from
 * transpose_distributed.hh, then copied to/from device with cudaMemcpy.
 * Only the MPI communication step can use GPU pointers directly (if
 * GPU-aware MPI is detected).
 *
 * Why: true GPU-direct pack/unpack requires custom CUDA kernels that map
 * global lattice coordinates to device memory offsets. Those kernels are not
 * yet implemented (see TODO stubs below).
 *
 * This is intentional and documented: the header reuses the CPU helpers for
 * correctness and stability. Future optimization will replace the staging with
 * the TODO kernels without changing the public API.
 *
 * @see STABILIZATION_PLAN.md — Issues 1, 4, 5
 */

// ---------------------------------------------------------------------------
// GPU-aware MPI detection
// ---------------------------------------------------------------------------

/**
 * @brief Check if MPI implementation supports GPU-aware communication
 *
 * GPU-aware MPI allows passing device pointers directly to MPI functions.
 * Supported by OpenMPI with CUDA support, MVAPICH2-GDR, Cray MPI, etc.
 * Detection is compile-time only; conservative fallback is false → CPU staging.
 */
inline bool is_cuda_aware_mpi() {
#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
  return true;
#elif defined(OPEN_MPI) && defined(OMPI_HAVE_MPI_EXT_CUDA) && OMPI_HAVE_MPI_EXT_CUDA
  return true;
#else
  return false;
#endif
}

// ---------------------------------------------------------------------------
// Future GPU packing/unpacking kernels (stubs)
// ---------------------------------------------------------------------------

#ifdef __CUDACC__
// TODO(GPU+MPI): Implement true device-side pack/unpack kernels.
// These would avoid the CPU staging currently used in Phases 3 and 5 below.
// Prototype for future work:
//
// template <typename T>
// __global__ void pack_transposed_region_kernel(
//     const T* __restrict__ d_input, T* __restrict__ d_packed,
//     const size_t* __restrict__ input_strides,
//     const size_t* __restrict__ region_starts,
//     const size_t* __restrict__ region_sizes,
//     const size_t* __restrict__ axes,
//     size_t n_elems, int ndim);
//
// template <typename T>
// __global__ void unpack_transposed_region_kernel(
//     T* __restrict__ d_output, const T* __restrict__ d_packed,
//     const size_t* __restrict__ output_strides,
//     const size_t* __restrict__ region_starts,
//     const size_t* __restrict__ region_sizes,
//     size_t n_elems, int ndim);
//
// Until implemented, pack_transposed_region() / unpack_transposed_region()
// from transpose_distributed.hh are reused via host staging. See
// transpose_distributed_gpu() Phases 3 and 5.
#endif // __CUDACC__

// Consolidated validation for GPU+MPI path (reuses distributed checks + CUDA nd limit)
inline void validate_transpose_axes_gpu_mpi(size_t nd, const std::vector<size_t>& axes) {
  // Reuse distributed validation for size/unique/range
  validate_transpose_axes_distributed(nd, axes);
  // CUDA N-D kernel limit (16 dims) applies to GPU+MPI path as well
  if (nd > TRANSPOSE_CUDA_MAX_ND) {
    throw invalid_operation("transpose_distributed_gpu: nd=" + std::to_string(nd) +
                            " exceeds GPU kernel limit of " + std::to_string(TRANSPOSE_CUDA_MAX_ND) +
                            " (CPU fallback available via plain distributed transpose)");
  }
}

// ---------------------------------------------------------------------------
// Main GPU+MPI transpose
// ---------------------------------------------------------------------------

/**
 * @brief Transpose distributed array with GPU acceleration
 *
 * Handles transpose of arrays that are both distributed across MPI ranks and
 * stored on GPU devices. Currently **pack/unpack always stages through CPU**
 * (see file header). Two logical modes exist for communication:
 *  1. GPU-aware MPI (if detected): MPI_Isend/Irecv receive device pointers.
 *     Pack still stages CPU→GPU before send; unpack stages GPU→CPU after recv.
 *  2. CPU staging (fallback): entire array copied host→distributed transpose→host→device.
 *
 * Both modes are correct; mode 1 saves one host round-trip for communication
 * but not for pack/unpack. True GPU-direct pack/unpack requires the TODO kernels.
 *
 * Error handling: validates axes (size, duplicates, range, nd>16), checks input
 * is on CUDA device, checks MPI initialization via rank/nprocs queries, and
 * throws std::runtime_error with context on CUDA OOM / MPI failures.
 */
template <typename T, typename StoragePolicy>
ndarray<T, StoragePolicy> transpose_distributed_gpu(const ndarray<T, StoragePolicy>& input,
                                                     const std::vector<size_t>& axes) {
  const size_t nd = input.nd();
  if (nd == 0) return input;
  if (nd == 1) {
    validate_transpose_axes_gpu_mpi(nd, axes);
    return input;
  }

  // Validate axes + distributed constraints
  validate_transpose_axes_gpu_mpi(nd, axes);
  validate_distributed_transpose(input, axes);

  // Verify input is on GPU
  if (!input.is_on_device() || input.get_device_type() != NDARRAY_DEVICE_CUDA) {
    throw device_error(ERR_NOT_BUILT_WITH_CUDA,
                      "transpose_distributed_gpu: input must be on CUDA device (is_on_device=" +
                      std::to_string(input.is_on_device()) + ")");
  }
  if (!input.get_devptr()) {
    throw invalid_operation("transpose_distributed_gpu: input has null device pointer");
  }
  if (input.nelem() == 0) {
    // Empty local core: still need to create output with correct distribution, but skip comm
  }

  // Get distribution info
  const lattice& old_global = input.global_lattice();
  const lattice& old_local_core = input.local_core();
  const lattice_partitioner& old_part = input.partitioner();
  const std::vector<size_t>& old_decomp = input.decomp_pattern();
  const std::vector<size_t>& old_ghost = input.ghost_widths();

  MPI_Comm comm = input.comm();
  int rank = input.rank();
  int nprocs = input.nprocs();
  int device_id = input.get_device_id();

  // Basic MPI sanity: rank/nprocs should be consistent with comm
  if (rank < 0 || rank >= nprocs) {
    throw invalid_operation("transpose_distributed_gpu: invalid MPI rank " + std::to_string(rank) +
                            " / nprocs " + std::to_string(nprocs));
  }

  // Compute new distribution
  std::vector<size_t> new_global_dims(nd);
  std::vector<size_t> new_decomp(nd);
  std::vector<size_t> new_ghost(nd);

  for (size_t i = 0; i < nd; i++) {
    new_global_dims[i] = old_global.size(axes[i]);
    new_decomp[i] = old_decomp[axes[i]];
    new_ghost[i] = old_ghost[axes[i]];
  }

  // Create output array with new distribution
  ndarray<T, StoragePolicy> output;
  try {
    output.decompose(comm, new_global_dims, nprocs, new_decomp, new_ghost);
  } catch (const std::exception& e) {
    throw std::runtime_error(std::string("transpose_distributed_gpu: failed to decompose output: ") + e.what());
  }

  const lattice& new_local_core = output.local_core();
  const lattice_partitioner& new_part = output.partitioner();

  // Move output to same GPU
  try {
    output.to_device(NDARRAY_DEVICE_CUDA, device_id);
  } catch (const std::exception& e) {
    throw std::runtime_error(std::string("transpose_distributed_gpu: failed to allocate GPU output: ") + e.what());
  }

  // Determine if we can use GPU-aware MPI
  const bool use_cuda_aware = is_cuda_aware_mpi();

  if (!use_cuda_aware) {
    // CPU staging path: safe, compatible — input CPU → distributed transpose → GPU
    ndarray<T, StoragePolicy> input_cpu = input;
    try {
      input_cpu.to_host();
    } catch (const std::exception& e) {
      throw std::runtime_error(std::string("transpose_distributed_gpu (CPU staging): to_host failed: ") + e.what());
    }

    auto output_cpu = transpose_distributed(input_cpu, axes);

    // Copy back to GPU
    const size_t n_elems = output_cpu.nelem();
    if (n_elems > 0) {
      T* d_output = static_cast<T*>(output.get_devptr());
      if (!d_output) throw invalid_operation("transpose_distributed_gpu: output device pointer null after to_device");
      // Use output (distributed) devptr, not output_cpu's data length? They match by construction.
      CUDA_CHECK(cudaMemcpy(d_output, output_cpu.data(),
                           n_elems * sizeof(T), cudaMemcpyHostToDevice));
    }

    output.set_multicomponents(input.multicomponents());
    output.set_has_time(input.has_time());
    return output;
  }

  // GPU-aware MPI path: MPI uses device pointers, but pack/unpack still CPU-staged
  // (see file header — TODO kernels). This saves the global gather/scatter round-trip
  // but not the per-region pack/unpack.

  std::vector<T*> send_buffers_gpu(nprocs, nullptr);
  std::vector<T*> recv_buffers_gpu(nprocs, nullptr);
  std::vector<size_t> send_counts(nprocs, 0);
  std::vector<size_t> recv_counts(nprocs, 0);
  std::vector<lattice> recv_regions(nprocs);

  // Phase 1: Compute send/recv sizes
  for (int target_rank = 0; target_rank < nprocs; target_rank++) {
    const lattice& target_new_core = new_part.get_core(target_rank);
    lattice target_needs_old = inverse_permute_lattice(target_new_core, axes);
    lattice send_region = compute_intersection(old_local_core, target_needs_old);
    if (send_region.n() > 0) send_counts[target_rank] = send_region.n();
  }

  for (int source_rank = 0; source_rank < nprocs; source_rank++) {
    const lattice& source_old_core = old_part.get_core(source_rank);
    lattice i_need_old = inverse_permute_lattice(new_local_core, axes);
    lattice recv_region_old = compute_intersection(source_old_core, i_need_old);
    if (recv_region_old.n() > 0) {
      recv_regions[source_rank] = permute_lattice(recv_region_old, axes);
      recv_counts[source_rank] = recv_region_old.n();
    }
  }

  // Phase 2: Allocate GPU buffers (with OOM handling via CUDA_CHECK)
  for (int r = 0; r < nprocs; r++) {
    if (send_counts[r] > 0) {
      CUDA_CHECK(cudaMalloc(&send_buffers_gpu[r], send_counts[r] * sizeof(T)));
    }
    if (recv_counts[r] > 0) {
      CUDA_CHECK(cudaMalloc(&recv_buffers_gpu[r], recv_counts[r] * sizeof(T)));
    }
  }

  // Phase 3: Pack data — CURRENTLY CPU-STAGED (TODO: GPU kernel)
  // Reuses pack_transposed_region() from transpose_distributed.hh for correctness.
  // Future replacement: launch pack_transposed_region_kernel<<<...>>> directly on d_input.
  for (int target_rank = 0; target_rank < nprocs; target_rank++) {
    if (send_counts[target_rank] > 0) {
      const lattice& target_new_core = new_part.get_core(target_rank);
      lattice target_needs_old = inverse_permute_lattice(target_new_core, axes);
      lattice send_region = compute_intersection(old_local_core, target_needs_old);
      std::vector<T> temp_buffer;
      try {
        pack_transposed_region(input, send_region, axes, temp_buffer);
      } catch (const std::exception& e) {
        // Cleanup before rethrow
        for (int rr = 0; rr < nprocs; rr++) {
          if (send_buffers_gpu[rr]) cudaFree(send_buffers_gpu[rr]);
          if (recv_buffers_gpu[rr]) cudaFree(recv_buffers_gpu[rr]);
        }
        throw std::runtime_error(std::string("transpose_distributed_gpu: pack failed for target_rank ") +
                                 std::to_string(target_rank) + ": " + e.what());
      }
      CUDA_CHECK(cudaMemcpy(send_buffers_gpu[target_rank], temp_buffer.data(),
                           temp_buffer.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
  }

  // Phase 4: GPU-aware MPI communication (device pointers)
  MPI_Datatype mpi_type = get_mpi_type<T>();
  size_t type_size = (mpi_type == MPI_BYTE) ? sizeof(T) : 1;
  std::vector<MPI_Request> requests;
  requests.reserve(2 * nprocs);

  for (int source_rank = 0; source_rank < nprocs; source_rank++) {
    if (recv_counts[source_rank] > 0 && source_rank != rank) {
      MPI_Request req;
      MPI_CHECK(MPI_Irecv(recv_buffers_gpu[source_rank],
                recv_counts[source_rank] * type_size,
                mpi_type,
                source_rank, 0, comm, &req),
                "transpose_distributed_gpu: MPI_Irecv (GPU-aware) failed");
      requests.push_back(req);
    }
  }

  for (int target_rank = 0; target_rank < nprocs; target_rank++) {
    if (send_counts[target_rank] > 0 && target_rank != rank) {
      MPI_Request req;
      MPI_CHECK(MPI_Isend(send_buffers_gpu[target_rank],
                send_counts[target_rank] * type_size,
                mpi_type,
                target_rank, 0, comm, &req),
                "transpose_distributed_gpu: MPI_Isend (GPU-aware) failed");
      requests.push_back(req);
    }
  }

  // Handle self-copy on GPU
  if (send_counts[rank] > 0) {
    CUDA_CHECK(cudaMemcpy(recv_buffers_gpu[rank], send_buffers_gpu[rank],
                         send_counts[rank] * sizeof(T), cudaMemcpyDeviceToDevice));
  }

  if (requests.size() > 0) {
    MPI_CHECK(MPI_Waitall(requests.size(), requests.data(), MPI_STATUSES_IGNORE),
              "transpose_distributed_gpu: MPI_Waitall failed");
  }

  // Phase 5: Unpack received data — CURRENTLY CPU-STAGED (TODO: GPU kernel)
  // Future: unpack_transposed_region_kernel<<<...>>> writing directly to d_output.
  for (int source_rank = 0; source_rank < nprocs; source_rank++) {
    if (recv_counts[source_rank] > 0) {
      std::vector<T> temp_recv(recv_counts[source_rank]);
      CUDA_CHECK(cudaMemcpy(temp_recv.data(), recv_buffers_gpu[source_rank],
                           recv_counts[source_rank] * sizeof(T), cudaMemcpyDeviceToHost));
      try {
        unpack_transposed_region(output, recv_regions[source_rank], temp_recv);
      } catch (const std::exception& e) {
        for (int rr = 0; rr < nprocs; rr++) {
          if (send_buffers_gpu[rr]) cudaFree(send_buffers_gpu[rr]);
          if (recv_buffers_gpu[rr]) cudaFree(recv_buffers_gpu[rr]);
        }
        throw std::runtime_error(std::string("transpose_distributed_gpu: unpack failed for source_rank ") +
                                 std::to_string(source_rank) + ": " + e.what());
      }
    }
  }

  // Phase 6: Cleanup GPU buffers
  for (int r = 0; r < nprocs; r++) {
    if (send_buffers_gpu[r]) CUDA_CHECK(cudaFree(send_buffers_gpu[r]));
    if (recv_buffers_gpu[r]) CUDA_CHECK(cudaFree(recv_buffers_gpu[r]));
  }

  output.set_multicomponents(input.multicomponents());
  output.set_has_time(input.has_time());

  return output;
}

} // namespace detail
} // namespace ftk

#endif // NDARRAY_HAVE_MPI && NDARRAY_HAVE_CUDA
#endif // _NDARRAY_TRANSPOSE_DISTRIBUTED_GPU_HH
