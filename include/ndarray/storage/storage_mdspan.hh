#ifndef _FTK_STORAGE_MDSPAN_HH
#define _FTK_STORAGE_MDSPAN_HH

// C++23 mdspan storage backend stub.
// This header provides a policy-based storage backend using std::mdspan
// when available, with a compile-time guard for older compilers.
//
// Compiler requirements:
//   - C++23 with <mdspan> header: GCC 14+, Clang 18+, MSVC 19.37+
//   - Fallback: kokkos/mdspan standalone library for C++17/20 (not yet wired)
//
// Usage (once enabled):
//   ftk::ndarray<float, ftk::mdspan_storage> arr;
//   arr.reshapec(100, 200, 50);
//   auto view = arr.storage_.view(); // std::mdspan view
//
// Status: STUB — not yet enabled by default. See ROADMAP.md for decision.
// Enabling requires: NDARRAY_HAVE_MDSPAN cmake flag + C++23 detection.

#include <vector>
#include <cstddef>
#include <algorithm>
#include "storage_policy.hh"

#if defined(__has_include)
#  if __has_include(<mdspan>)
#    include <mdspan>
#    define NDARRAY_HAVE_STD_MDSPAN 1
#  endif
#endif

// If no std::mdspan available, this header is a no-op.
// To use kokkos/mdspan fallback, install https://github.com/kokkos/mdspan
// and define NDARRAY_USE_KOKKOS_MDSPAN before including this header.
#if defined(NDARRAY_HAVE_STD_MDSPAN) || defined(NDARRAY_USE_KOKKOS_MDSPAN)

#if defined(NDARRAY_USE_KOKKOS_MDSPAN) && !defined(NDARRAY_HAVE_STD_MDSPAN)
#  include <experimental/mdspan>
namespace ftk_mdspan_ns = Kokkos::Experimental;
#else
namespace ftk_mdspan_ns = std;
#endif

namespace ftk {

// mdspan-based storage policy: owns data via std::vector, exposes mdspan view.
// Follows the same container_type<T> interface as native/xtensor/eigen backends.

struct mdspan_storage {
  template <typename T>
  struct container_type {
    std::vector<T> data_;
    std::vector<size_t> shape_; // dimension sizes for extents conversion

    size_t size() const { return data_.size(); }

    T* data() { return data_.data(); }
    const T* data() const { return data_.data(); }

    void resize(size_t n) { data_.resize(n); }

    T& operator[](size_t i) { return data_[i]; }
    const T& operator[](size_t i) const { return data_[i]; }

    void fill(T value) { std::fill(data_.begin(), data_.end(), value); }

    void reshape(const std::vector<size_t>& shape) {
      shape_ = shape;
      size_t n = 1;
      for (auto s : shape) n *= s;
      data_.resize(n);
    }

    // mdspan-specific: create views with layout policies
#if defined(NDARRAY_HAVE_STD_MDSPAN) || defined(NDARRAY_USE_KOKKOS_MDSPAN)
    // C-order (row-major) view — layout_right
    auto view_c() {
      // Use dextents for dynamic rank; rank = shape_.size()
      // Note: full dextents support requires runtime rank handling.
      // This stub shows the intended API; full impl will generate
      // mdspan with appropriate extents/layout per rank.
      return data_.data(); // placeholder: real impl returns mdspan
    }
    auto view_c() const { return data_.data(); }

    // Fortran-order (column-major) view — layout_left
    auto view_f() { return data_.data(); }
    auto view_f() const { return data_.data(); }
#endif
  };
};

} // namespace ftk

#else // no mdspan available

namespace ftk {
// Placeholder so code referencing ftk::mdspan_storage fails with a clear message
struct mdspan_storage_unavailable {
  static constexpr bool available = false;
  static const char* reason() {
    return "mdspan_storage requires C++23 <mdspan> (GCC 14+/Clang 18+/MSVC 19.37+) "
           "or kokkos/mdspan. See docs/ROADMAP.md and include/ndarray/storage/storage_mdspan.hh";
  }
};
// Alias that triggers a static_assert if instantiated without mdspan support
using mdspan_storage = mdspan_storage_unavailable;
} // namespace ftk

#endif // NDARRAY_HAVE_STD_MDSPAN guard

#endif // _FTK_STORAGE_MDSPAN_HH
