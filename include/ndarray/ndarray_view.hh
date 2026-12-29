#ifndef _NDARRAY_NDARRAY_VIEW_HH
#define _NDARRAY_NDARRAY_VIEW_HH

#include <ndarray/config.hh>
#include <ndarray/device.hh>
#include <ndarray/lattice.hh>
#include <vector>
#include <memory>
#include <cstring>
#include <span>
#include <type_traits>
#include <algorithm>
#include <numeric>

namespace ftk {

// Forward declare ndarray for friendship
template <typename T, typename StoragePolicy> struct ndarray;

/**
 * @brief Pinned host allocator for async DMA staging
 *
 * Uses cudaHostAlloc when CUDA is available, otherwise falls back to
 * aligned std::allocator. Provides zero-copy staging for
 * copy_to_device_async() and prefetch pipelines.
 */
template <typename T>
struct pinned_allocator {
  using value_type = T;
  using pointer = T*;
  using const_pointer = const T*;
  using reference = T&;
  using const_reference = const T&;
  using size_type = size_t;
  using difference_type = ptrdiff_t;

  pinned_allocator() noexcept = default;
  template <typename U> pinned_allocator(const pinned_allocator<U>&) noexcept {}
  template <typename U> struct rebind { using other = pinned_allocator<U>; };

  T* allocate(size_t n) {
    if (n == 0) return nullptr;
    size_t bytes = n * sizeof(T);
#if NDARRAY_HAVE_CUDA
    // Try pinned allocation; fallback to malloc on failure or no device
    void* ptr = nullptr;
    int dev_count = 0;
    cudaError_t e = cudaGetDeviceCount(&dev_count);
    if (e == cudaSuccess && dev_count > 0) {
      cudaError_t ae = cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault);
      if (ae == cudaSuccess && ptr) return static_cast<T*>(ptr);
    }
#endif
    // Fallback: aligned allocation for SIMD
    void* p = nullptr;
#if defined(_ISOC11_SOURCE) || (__cplusplus >= 201703L)
    p = std::aligned_alloc(64, ((bytes + 63)/64)*64);
    if (!p) throw std::bad_alloc();
#else
    if (posix_memalign(&p, 64, bytes) != 0) throw std::bad_alloc();
#endif
    return static_cast<T*>(p);
  }

  void deallocate(T* p, size_t) noexcept {
    if (!p) return;
#if NDARRAY_HAVE_CUDA
    // cudaFreeHost works for both cudaHostAlloc and is safe to try;
    // but we need to detect which allocator was used. We attempt
    // cudaFreeHost and if it fails, fall back to free.
    // Simpler: try to query pointer attributes.
    cudaPointerAttributes attr{};
    cudaError_t e = cudaPointerGetAttributes(&attr, p);
    if (e == cudaSuccess && attr.type == cudaMemoryTypeHost) {
      cudaFreeHost(p);
      return;
    }
#endif
    std::free(p);
  }

  bool operator==(const pinned_allocator&) const noexcept { return true; }
  bool operator!=(const pinned_allocator&) const noexcept { return false; }
};

template <typename T>
using pinned_vector = std::vector<T, pinned_allocator<T>>;

/**
 * @brief Non-owning strided multi-dimensional view (mdspan layout_stride)
 *
 * Mirrors C++23 std::mdspan with layout_stride. Holds:
 *   - span<T> (T* + size)
 *   - dims (extents)
 *   - strides (layout_stride, C-order by default, matching ndarray::s)
 *   - device_ptr (optional device pointer for GPU views)
 *
 * Zero-copy: slice_view()/subarray_view() return this type with adjusted
 * pointer/strides, no allocation. Provides contiguous fast-path detection
 * for memcpy, mlerp, and transposed_view caching.
 */
template <typename T>
struct ndarray_view {
  // Core mdspan-like state
  T* data_ = nullptr;
  size_t size_ = 0; // total elements
  std::vector<size_t> dims_; // C-order dims (last varies fastest)
  std::vector<size_t> strides_; // C-order strides (s in ndarray_base)
  int device_type_ = NDARRAY_DEVICE_HOST;
  int device_id_ = 0;
  void* devptr_ = nullptr;

  // Keepalive for parent storage (non-owning but can hold shared ownership)
  std::shared_ptr<void> keepalive_;

  // Cached transposed view (lazy)
  mutable std::shared_ptr<ndarray_view<T>> transposed_cache_;

  ndarray_view() = default;

  ndarray_view(T* ptr, const std::vector<size_t>& dims,
               const std::vector<size_t>& strides,
               int dev_type = NDARRAY_DEVICE_HOST, int dev_id = 0, void* dptr = nullptr)
    : data_(ptr), dims_(dims), strides_(strides),
      device_type_(dev_type), device_id_(dev_id), devptr_(dptr)
  {
    size_ = dims_.empty() ? 0 : std::accumulate(dims_.begin(), dims_.end(), size_t(1), std::multiplies<size_t>());
  }

  // span access (C++17 compat: raw pointer + size)
  T* span_data() const { return data_; }
  size_t span_size() const { return size_; }

  // Basic properties
  size_t nd() const { return dims_.size(); }
  size_t nelem() const { return size_; }
  size_t size() const { return size_; }
  bool empty() const { return size_ == 0; }
  const std::vector<size_t>& dims() const { return dims_; }
  const std::vector<size_t>& strides() const { return strides_; }
  T* data() { return data_; }
  const T* data() const { return data_; }
  int device_type() const { return device_type_; }

  // Indexing helpers (C-order)
  inline size_t indexc(const std::vector<size_t>& idx) const {
    size_t off = 0;
    for (size_t i = 0; i < idx.size(); ++i) off += idx[i] * strides_[i];
    return off;
  }
  inline size_t indexf(const std::vector<size_t>& idx) const {
    std::vector<size_t> rev(idx.rbegin(), idx.rend());
    return indexc(rev);
  }

  // Fortran-order access (first varies fastest) = C view with reversed strides
  // ndarray::f([i,j,k]) maps to C index j*s[0]+i*s[1]... so we expose both
  T& f(const std::vector<size_t>& idx) { return data_[indexf(idx)]; }
  const T& f(const std::vector<size_t>& idx) const { return data_[indexf(idx)]; }
  T& f(const size_t* idx) { std::vector<size_t> v(idx, idx+nd()); return f(v); }
  const T& f(const size_t* idx) const { std::vector<size_t> v(idx, idx+nd()); return f(v); }
  T& f(size_t i0) { return data_[i0 * strides_.back()]; }
  const T& f(size_t i0) const { return data_[i0 * strides_.back()]; }
  T& f(size_t i0, size_t i1) { return data_[i0*strides_.back() + i1*strides_[nd()-2]]; }
  const T& f(size_t i0, size_t i1) const { return data_[i0*strides_.back() + i1*strides_[nd()-2]]; }
  T& f(size_t i0, size_t i1, size_t i2) { return data_[i0*strides_[2] + i1*strides_[1] + i2*strides_[0]]; }
  const T& f(size_t i0, size_t i1, size_t i2) const { return data_[i0*strides_[2] + i1*strides_[1] + i2*strides_[0]]; }

  // C-order access (last varies fastest)
  T& c(const std::vector<size_t>& idx) { return data_[indexc(idx)]; }
  const T& c(const std::vector<size_t>& idx) const { return data_[indexc(idx)]; }
  T& c(size_t i0) { return data_[i0*strides_[0]]; }
  const T& c(size_t i0) const { return data_[i0*strides_[0]]; }
  T& c(size_t i0, size_t i1) { return data_[i0*strides_[0]+i1*strides_[1]]; }
  const T& c(size_t i0, size_t i1) const { return data_[i0*strides_[0]+i1*strides_[1]]; }

  T& operator[](size_t i) { return data_[i]; }
  const T& operator[](size_t i) const { return data_[i]; }

  // Contiguity check: true if strides correspond to contiguous C-order
  bool is_contiguous() const {
    if (dims_.empty()) return true;
    size_t expected = 1;
    for (int i = (int)dims_.size()-1; i >= 0; --i) {
      if (strides_[i] != expected) return false;
      expected *= dims_[i];
    }
    return true;
  }

  // Check if a sub-slice defined by starts/sizes is contiguous in parent
  bool is_contiguous_slice(const std::vector<size_t>& starts, const std::vector<size_t>& sizes) const {
    // Contiguous if slice covers full extent of inner (last) dimensions without gaps
    // For C-order, if we slice contiguous trailing dims fully and only vary outer dims, we can memcpy blocks
    // Fast path: slicing last dimension fully => still contiguous if outer is contiguous
    // Simplest: if all strides are contiguous and slice is full in last dim, contiguous
    if (!is_contiguous()) return false;
    // Additional: if slice sizes match dims for all but first dim, it's contiguous blocks
    // For general case, true only if slice is contiguous memory range
    // We approximate: contiguous if offset+nelem forms single span
    size_t slice_nelem = std::accumulate(sizes.begin(), sizes.end(), size_t(1), std::multiplies<size_t>());
    // Compute start offset and end offset
    size_t start_off = 0;
    for (size_t i = 0; i < starts.size(); ++i) start_off += starts[i] * strides_[i];
    size_t end_off = start_off;
    // End is starts + sizes -1
    for (size_t i = 0; i < sizes.size(); ++i) end_off += (sizes[i]-1) * strides_[i];
    // Contiguous if end - start +1 == slice_nelem
    return (end_off - start_off + 1 == slice_nelem);
  }

  // Create sub-view via lattice (zero-copy)
  ndarray_view<T> slice_view(const lattice& l) const;
  ndarray_view<T> slice_view(const std::vector<size_t>& starts, const std::vector<size_t>& sizes) const;
  ndarray_view<T> subarray_view(const lattice& l) const { return slice_view(l); }

  // Transposed view (cached) - reverses dims/strides without copy
  const ndarray_view<T>& transposed_view() const {
    if (!transposed_cache_) {
      transposed_cache_ = std::make_shared<ndarray_view<T>>();
      transposed_cache_->data_ = data_;
      transposed_cache_->size_ = size_;
      transposed_cache_->dims_ = dims_;
      transposed_cache_->strides_ = strides_;
      std::reverse(transposed_cache_->dims_.begin(), transposed_cache_->dims_.end());
      std::reverse(transposed_cache_->strides_.begin(), transposed_cache_->strides_.end());
      transposed_cache_->device_type_ = device_type_;
      transposed_cache_->device_id_ = device_id_;
      transposed_cache_->devptr_ = devptr_;
      transposed_cache_->keepalive_ = keepalive_;
    }
    return *transposed_cache_;
  }

  // Multilinear interpolation (mlerp) on view - mirrors ndarray::mlerp
  // x is spatial coords in view's index space (size = nd() - n_component_dims)
  template <typename F=float>
  bool mlerp(const F x[], T v[], size_t n_component_dims = 0) const {
    const size_t n = nd() - n_component_dims;
    const size_t nc = n_component_dims;
    if (n > 12) return false;
    int x0[12]; F mu[12];
    for (size_t i = 0; i < n; ++i) {
      if (x[i] < 0 || x[i] >= (F)dims_[nc+i] - 1) return false;
      x0[i] = (int)std::floor(x[i]);
      mu[i] = x[i] - x0[i];
    }
    if (nc == 0) v[0]=F(0);
    else if (nc == 1) for (size_t i=0;i<dims_[0];++i) v[i]=0;
    else return false;
    for (size_t cur=0; cur<(size_t(1)<<n); ++cur){
      bool b[12]; for(size_t i=0;i<n;++i) b[i]=(cur>>i)&1;
      F coef=1; size_t verts[12];
      for(size_t i=0;i<n;++i){ verts[nc+i]=x0[i]+b[i]; coef *= b[i]?mu[i]:(F(1)-mu[i]);}
      if(nc==0){
        size_t off=0; for(size_t i=0;i<n;++i) off+=verts[nc+i]*strides_[nc+i];
        v[0]+=coef*data_[off];
      } else if(nc==1){
        for(size_t k=0;k<dims_[0];++k){ verts[0]=k; size_t off=0; for(size_t i=0;i<nd();++i) off+=verts[i]*strides_[i]; v[k]+=coef*data_[off];}
      }
    }
    return true;
  }

  // Copy to contiguous buffer if needed, else alias
  void copy_to_contiguous(T* dst) const {
    if (is_contiguous()) {
      std::memcpy(dst, data_, size_*sizeof(T));
    } else {
      // Strided copy via iteration
      // Use simple nested loop via linear index mapping
      // For performance, handle common 3D/4D cases
      for (size_t i=0;i<size_;++i){
        // Map linear i to multi-index via strides inverse (slow path)
        // For non-contiguous, we need to decode; use generic but okay for fallback
        size_t rem=i; size_t off=0;
        for(int d=(int)nd()-1; d>=0; --d){ size_t coord=rem % dims_[d]; rem/=dims_[d]; off+=coord*strides_[d]; }
        dst[i]=data_[off];
      }
    }
  }

  // Assignment to owning ndarray (deep copy via contiguous fast path)
  template <typename StoragePolicy>
  void copy_to_ndarray(ndarray<T, StoragePolicy>& out) const;
};

// Slice view implementations (need lattice)
template <typename T>
inline ndarray_view<T> ndarray_view<T>::slice_view(const std::vector<size_t>& starts, const std::vector<size_t>& sizes) const {
  // starts/sizes in C-order (matching dims_ which is C-order internally)
  // Compute offset via strides
  size_t off = 0;
  for (size_t i=0;i<starts.size();++i) off += starts[i]*strides_[i];
  std::vector<size_t> new_strides = strides_;
  // Adjust for sliced dims: keep same strides, new dims = sizes
  ndarray_view<T> v;
  v.data_ = data_ + off;
  v.dims_ = sizes;
  v.strides_ = new_strides;
  v.size_ = sizes.empty()?0:std::accumulate(sizes.begin(), sizes.end(), size_t(1), std::multiplies<size_t>());
  v.device_type_ = device_type_;
  v.device_id_ = device_id_;
  v.devptr_ = devptr_ ? (static_cast<char*>(devptr_)+off*sizeof(T)) : nullptr;
  v.keepalive_ = keepalive_;
  return v;
}

template <typename T>
inline ndarray_view<T> ndarray_view<T>::slice_view(const lattice& l) const {
  // lattice stores starts/sizes in its own order (which is C-order after refactor)
  // l.sizes() corresponds to C-order dims slice
  // l.starts() offset
  return slice_view(l.starts(), l.sizes());
}

} // namespace ftk

#endif
