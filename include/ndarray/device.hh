#ifndef _NDARRAY_DEVICE_HH
#define _NDARRAY_DEVICE_HH

#include <ndarray/config.hh>
#include <memory>
#include <cstring>

#if NDARRAY_HAVE_CUDA
#include <cuda_runtime.h>
#include <ndarray/ndarray_cuda.hh>
#endif

#if NDARRAY_HAVE_SYCL
#include <sycl/sycl.hpp>
#endif

namespace ftk {

enum {
  NDARRAY_DEVICE_HOST,
  NDARRAY_DEVICE_CUDA,
  NDARRAY_DEVICE_HIP,
  NDARRAY_DEVICE_SYCL
};

/**
 * @brief RAII wrapper for device memory pointers
 *
 * Automatically frees device memory when the object is destroyed,
 * preventing memory leaks. Supports CUDA, HIP, and SYCL backends.
 */
class device_ptr {
public:
  device_ptr() : ptr_(nullptr), device_type_(NDARRAY_DEVICE_HOST), device_id_(0) {}

  ~device_ptr() {
    free();
  }

  // Disable copy, enable move
  device_ptr(const device_ptr&) = delete;
  device_ptr& operator=(const device_ptr&) = delete;

  device_ptr(device_ptr&& other) noexcept
    : ptr_(other.ptr_), device_type_(other.device_type_), device_id_(other.device_id_)
#if NDARRAY_HAVE_SYCL
    , sycl_queue_(other.sycl_queue_)
#endif
  {
    other.ptr_ = nullptr;
    other.device_type_ = NDARRAY_DEVICE_HOST;
  }

  device_ptr& operator=(device_ptr&& other) noexcept {
    if (this != &other) {
      free();
      ptr_ = other.ptr_;
      device_type_ = other.device_type_;
      device_id_ = other.device_id_;
#if NDARRAY_HAVE_SYCL
      sycl_queue_ = other.sycl_queue_;
#endif
      other.ptr_ = nullptr;
      other.device_type_ = NDARRAY_DEVICE_HOST;
    }
    return *this;
  }

  // Allocate device memory (sync)
  void allocate(size_t bytes, int device_type, int device_id = 0) {
    free(); // Free any existing allocation

    device_type_ = device_type;
    device_id_ = device_id;

    if (device_type == NDARRAY_DEVICE_CUDA) {
#if NDARRAY_HAVE_CUDA
      CUDA_CHECK(cudaSetDevice(device_id));
      CUDA_CHECK(cudaMalloc(&ptr_, bytes));
#endif
    } else if (device_type == NDARRAY_DEVICE_SYCL) {
#if NDARRAY_HAVE_SYCL
      // For SYCL, allocation requires a queue - defer to allocate_sycl()
      throw std::runtime_error("Use allocate_sycl() for SYCL device allocation");
#endif
    }
  }

  // Pinned host staging allocation (cudaHostAlloc) for async H2D
  static void* allocate_pinned(size_t bytes) {
#if NDARRAY_HAVE_CUDA
    void* p = nullptr;
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count)==cudaSuccess && dev_count>0) {
      if (cudaHostAlloc(&p, bytes, cudaHostAllocDefault)==cudaSuccess) return p;
    }
#endif
    // fallback aligned
    void* q = nullptr;
    if (posix_memalign(&q, 64, bytes)!=0) throw std::bad_alloc();
    return q;
  }
  static void free_pinned(void* p) {
    if(!p) return;
#if NDARRAY_HAVE_CUDA
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, p)==cudaSuccess && attr.type==cudaMemoryTypeHost) {
      cudaFreeHost(p); return;
    }
#endif
    std::free(p);
  }

  // Async copy to device using provided stream (cudaStream_t as void*)
  void copy_to_device_async(const void* host_ptr, size_t bytes, int device_type, int device_id=0, void* stream_ptr=nullptr) {
    allocate(bytes, device_type, device_id);
#if NDARRAY_HAVE_CUDA
    if (device_type==NDARRAY_DEVICE_CUDA) {
      CUDA_CHECK(cudaSetDevice(device_id));
      cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
      if (stream) CUDA_CHECK(cudaMemcpyAsync(ptr_, host_ptr, bytes, cudaMemcpyHostToDevice, stream));
      else CUDA_CHECK(cudaMemcpy(ptr_, host_ptr, bytes, cudaMemcpyHostToDevice));
      return;
    }
#endif
    // fallback sync memcpy if no CUDA
    std::memcpy(ptr_, host_ptr, bytes);
  }

#if NDARRAY_HAVE_SYCL
  // SYCL-specific allocation that requires a queue
  void allocate_sycl(size_t bytes, sycl::queue& q, int device_id = 0) {
    free();

    device_type_ = NDARRAY_DEVICE_SYCL;
    device_id_ = device_id;
    sycl_queue_ = &q;

    ptr_ = sycl::malloc_device(bytes, q);
  }
#endif

  // Free device memory
  void free() {
    if (ptr_ != nullptr) {
      if (device_type_ == NDARRAY_DEVICE_CUDA) {
#if NDARRAY_HAVE_CUDA
        CUDA_CHECK(cudaSetDevice(device_id_));
        CUDA_CHECK(cudaFree(ptr_));
#endif
      } else if (device_type_ == NDARRAY_DEVICE_SYCL) {
#if NDARRAY_HAVE_SYCL
        if (sycl_queue_ != nullptr) {
          sycl::free(ptr_, *sycl_queue_);
        }
#endif
      }
      ptr_ = nullptr;
      device_type_ = NDARRAY_DEVICE_HOST;
    }
  }

  // Access raw pointer
  void* get() { return ptr_; }
  const void* get() const { return ptr_; }

  // Check if allocated
  bool is_allocated() const { return ptr_ != nullptr; }

  // Get device info
  int device_type() const { return device_type_; }
  int device_id() const { return device_id_; }

  // Reset to null without freeing (for cases where ownership is transferred)
  void release() {
    ptr_ = nullptr;
    device_type_ = NDARRAY_DEVICE_HOST;
  }

private:
  void* ptr_;
  int device_type_;
  int device_id_;
#if NDARRAY_HAVE_SYCL
  sycl::queue* sycl_queue_ = nullptr;
#endif
};

}

#endif
