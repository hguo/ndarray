/**
 * VTK zero-copy path test and benchmark (follow-up to docs/ZERO_COPY_INVENTORY.md)
 *
 * Probes GetVoidPointer(0) + typed memcpy fast path when VTK dtype matches
 * ndarray dtype. Benchmarks against legacy GetTuple per-element loop for 32^3 case.
 *
 * Build: cmake -S . -B ./build && cmake --build ./build -j8
 * Run:   ./build/bin/test_vtk_zerocopy
 */

#include <ndarray/ndarray.hh>
#include <iostream>
#include <chrono>
#include <cmath>
#include <cassert>
#include <cstring>

#if NDARRAY_HAVE_VTK
#include <vtkSmartPointer.h>
#include <vtkImageData.h>
#include <vtkDataArray.h>
#include <vtkPointData.h>
#include <vtkDoubleArray.h>
#include <vtkFloatArray.h>
#include <vtkIntArray.h>
#endif

#define TEST_ASSERT(cond, msg) do { \
  if (!(cond)) { std::cerr << "FAILED: " << msg << " at " << __FILE__ << ":" << __LINE__ << std::endl; return 1; } \
} while(0)

#define TEST_SECTION(name) std::cout << "  Testing: " << name << std::endl

#if NDARRAY_HAVE_VTK

// Legacy GetTuple loop for benchmarking old path explicitly
template <typename T>
void legacy_vtk_copy(vtkDataArray* da, ftk::ndarray<T>& arr) {
  const int nc = da->GetNumberOfComponents();
  const int ne = da->GetNumberOfTuples();
  for (int i = 0; i < ne; i++) {
    double *tuple = da->GetTuple(i);
    for (int j = 0; j < nc; j++)
      arr[i*nc+j] = static_cast<T>(tuple[j]);
  }
}

int test_try_vtk_zero_copy_path_match() {
  TEST_SECTION("try_vtk_zero_copy_path dtype match (32^3 double vector)");

  const int W = 32;
  const int nc = 3;
  const int ne = W*W*W;

  // Create VTK image 32^3 with 3 components double
  vtkSmartPointer<vtkImageData> vti = vtkSmartPointer<vtkImageData>::New();
  vti->SetDimensions(W, W, W);
  vti->AllocateScalars(VTK_DOUBLE, nc);
  // Fill with deterministic pattern
  for (int k = 0; k < W; k++) for (int j = 0; j < W; j++) for (int i = 0; i < W; i++) {
    double *ptr = static_cast<double*>(vti->GetScalarPointer(i,j,k));
    int idx = i + j*W + k*W*W;
    for (int c = 0; c < nc; c++) ptr[c] = double(idx*nc + c) * 0.1 + 1.0;
  }
  vti->GetPointData()->GetScalars()->SetName("velocity");

  vtkSmartPointer<vtkDataArray> da = vti->GetPointData()->GetScalars();

  // Convert via ndarray path (should take fast memcpy)
  ftk::ndarray<double> arr;
  arr.from_vtk_image_data(vti, "velocity");

  TEST_ASSERT(arr.nd() == 4, "nd mismatch");
  TEST_ASSERT(arr.shapef(0) == 3, "nc mismatch");
  TEST_ASSERT(arr.shapef(1) == (size_t)W, "W mismatch");
  TEST_ASSERT(arr.size() == (size_t)ne*nc, "size mismatch");

  // Verify data matches VTK source
  for (int k = 0; k < W; k++) for (int j = 0; j < W; j++) for (int i = 0; i < W; i++) {
    int idx = i + j*W + k*W*W;
    for (int c = 0; c < nc; c++) {
      double expected = double(idx*nc + c) * 0.1 + 1.0;
      double got = arr.f(c,i,j,k);
      if (std::abs(got - expected) > 1e-9) {
        std::cerr << "mismatch at c="<<c<<" i="<<i<<" j="<<j<<" k="<<k<<" got "<<got<<" exp "<<expected<<std::endl;
        return 1;
      }
    }
  }

  // Also test helper directly returns true for matching dtype
  ftk::ndarray<double> arr2;
  arr2.reshapef(nc, W, W, W);
  arr2.set_multicomponents(1);
  bool ok = ftk::try_vtk_zero_copy_path(da, arr2);
  TEST_ASSERT(ok, "try_vtk_zero_copy_path should succeed for double->double");
  // arr2 should match arr
  for (size_t i = 0; i < arr.size(); i++) TEST_ASSERT(arr[i]==arr2[i], "helper memcpy mismatch");

  std::cout << "    -(dtype match fast path verified)\n";
  return 0;
}

int test_try_vtk_zero_copy_path_mismatch() {
  TEST_SECTION("try_vtk_zero_copy_path dtype mismatch fallback");

  const int W = 8;
  const int nc = 1;
  vtkSmartPointer<vtkImageData> vti = vtkSmartPointer<vtkImageData>::New();
  vti->SetDimensions(W,W,1);
  vti->AllocateScalars(VTK_DOUBLE, nc);
  for (int j=0;j<W;j++) for(int i=0;i<W;i++) {
    double *ptr = static_cast<double*>(vti->GetScalarPointer(i,j,0));
    *ptr = double(i+j*W);
  }
  vti->GetPointData()->GetScalars()->SetName("scalar");
  vtkSmartPointer<vtkDataArray> da = vti->GetPointData()->GetScalars();

  // Try to use helper for float ndarray reading double VTK -> should fail (dtype mismatch)
  ftk::ndarray<float> arr_float;
  arr_float.reshapef(W,W);
  arr_float.set_multicomponents(0);
  // Ensure da is double, arr is float -> vtk_dtype_matches<float> should be false for VTK_DOUBLE
  bool ok = ftk::try_vtk_zero_copy_path(da, arr_float);
  TEST_ASSERT(!ok, "try_vtk_zero_copy_path should fail for float <- double mismatch");

  // Reading via float ndarray should still succeed via GetTuple fallback and produce correct cast
  ftk::ndarray<float> arr2;
  arr2.from_vtk_image_data(vti, "scalar");
  for (int j=0;j<W;j++) for(int i=0;i<W;i++) {
    float expected = float(i+j*W);
    TEST_ASSERT(std::abs(arr2.f(i,j)-expected)<1e-6, "mismatch in fallback cast");
  }

  // Also test int -> int match succeeds, double->int fails
  vtkSmartPointer<vtkImageData> vti_int = vtkSmartPointer<vtkImageData>::New();
  vti_int->SetDimensions(W,W,1);
  vti_int->AllocateScalars(VTK_INT, nc);
  for (int j=0;j<W;j++) for(int i=0;i<W;i++) {
    int *ptr = static_cast<int*>(vti_int->GetScalarPointer(i,j,0));
    *ptr = i+j*W;
  }
  vti_int->GetPointData()->GetScalars()->SetName("intscalar");
  vtkSmartPointer<vtkDataArray> da_int = vti_int->GetPointData()->GetScalars();
  ftk::ndarray<int> arr_int;
  arr_int.reshapef(W,W);
  bool ok2 = ftk::try_vtk_zero_copy_path(da_int, arr_int);
  TEST_ASSERT(ok2, "int->int should succeed");

  ftk::ndarray<double> arr_dbl;
  arr_dbl.reshapef(W,W);
  bool ok3 = ftk::try_vtk_zero_copy_path(da_int, arr_dbl);
  TEST_ASSERT(!ok3, "int->double should fail");

  std::cout << "    - mismatch fallback verified\n";
  return 0;
}

int test_roundtrip_scalar_and_vector() {
  TEST_SECTION("VTK round-trip scalar & vector (double/float/int) exactness");

  // Double vector 32^3 -> VTK -> ndarray double should be bit-exact via memcpy
  {
    const int W=16;
    ftk::ndarray<double> orig;
    orig.reshapef(3,W,W,W);
    orig.set_multicomponents(1);
    for (size_t i=0;i<orig.size();i++) orig[i]=double(i)*0.25+0.5;
    auto vti = orig.to_vtk_image_data("vel");
    ftk::ndarray<double> loaded;
    loaded.from_vtk_image_data(vti, "vel");
    TEST_ASSERT(loaded.size()==orig.size(),"size mismatch double vector");
    for (size_t i=0;i<orig.size();i++) TEST_ASSERT(loaded[i]==orig[i],"double vector roundtrip mismatch");
  }
  // Float scalar 32^3
  {
    const int W=32;
    ftk::ndarray<float> orig;
    orig.reshapef(W,W,W);
    for (size_t i=0;i<orig.size();i++) orig[i]=float(i)*0.1f;
    auto vti = orig.to_vtk_image_data("scalar");
    ftk::ndarray<float> loaded;
    loaded.from_vtk_image_data(vti, "scalar");
    for (size_t i=0;i<orig.size();i++) TEST_ASSERT(loaded[i]==orig[i],"float scalar roundtrip mismatch");
  }
  // Int scalar
  {
    const int W=16;
    ftk::ndarray<int> orig;
    orig.reshapef(W,W);
    for (size_t i=0;i<orig.size();i++) orig[i]=int(i);
    auto vti = orig.to_vtk_image_data("intfield");
    ftk::ndarray<int> loaded;
    loaded.from_vtk_image_data(vti, "intfield");
    for (size_t i=0;i<orig.size();i++) TEST_ASSERT(loaded[i]==orig[i],"int roundtrip mismatch");
  }
  std::cout << "    - round-trip verified\n";
  return 0;
}

int benchmark_32cube() {
  TEST_SECTION("Benchmark 32^3 vector (786432 bytes) GetTuple vs GetVoidPointer memcpy");

  const int W = 32;
  const int nc = 3;
  const int ne = W*W*W;
  const int niters = 200; // enough for stable timing

  // Create VTI once
  vtkSmartPointer<vtkImageData> vti = vtkSmartPointer<vtkImageData>::New();
  vti->SetDimensions(W,W,W);
  vti->AllocateScalars(VTK_DOUBLE, nc);
  for (int k=0;k<W;k++) for(int j=0;j<W;j++) for(int i=0;i<W;i++) {
    double *ptr = static_cast<double*>(vti->GetScalarPointer(i,j,k));
    int idx = i+j*W+k*W*W;
    for(int c=0;c<nc;c++) ptr[c]=double(idx*nc+c);
  }
  vti->GetPointData()->GetScalars()->SetName("velocity");
  vtkSmartPointer<vtkDataArray> da = vti->GetPointData()->GetScalars();

  // Prepare destination arrays (pre-allocated)
  ftk::ndarray<double> arr_fast, arr_slow;
  arr_fast.reshapef(nc,W,W,W); arr_fast.set_multicomponents(1);
  arr_slow.reshapef(nc,W,W,W); arr_slow.set_multicomponents(1);

  // Warmup
  for(int r=0;r<5;r++){ ftk::try_vtk_zero_copy_path(da, arr_fast); legacy_vtk_copy(da, arr_slow); }

  // Benchmark fast path (GetVoidPointer + memcpy)
  auto t0 = std::chrono::high_resolution_clock::now();
  for(int iter=0; iter<niters; iter++) {
    bool ok = ftk::try_vtk_zero_copy_path(da, arr_fast);
    if(!ok){ std::cerr<<"fast path unexpectedly failed\n"; return 1; }
    // prevent optimization: touch one element
    volatile double sink = arr_fast[0]; (void)sink;
  }
  auto t1 = std::chrono::high_resolution_clock::now();
  double fast_ms = std::chrono::duration<double, std::milli>(t1-t0).count();

  // Benchmark legacy GetTuple loop
  auto t2 = std::chrono::high_resolution_clock::now();
  for(int iter=0; iter<niters; iter++) {
    legacy_vtk_copy(da, arr_slow);
    volatile double sink = arr_slow[0]; (void)sink;
  }
  auto t3 = std::chrono::high_resolution_clock::now();
  double slow_ms = std::chrono::duration<double, std::milli>(t3-t2).count();

  // Verify equality
  for(size_t i=0;i<arr_fast.size();i++) if(arr_fast[i]!=arr_slow[i]){ std::cerr<<"fast vs slow mismatch\n"; return 1; }

  double fast_per = fast_ms / niters;
  double slow_per = slow_ms / niters;
  double speedup = slow_ms / fast_ms;
  size_t nbytes = (size_t)ne*nc*sizeof(double); // 786432

  std::cout << "    Bytes per op: " << nbytes << " (" << nbytes/1024.0 << " KB)\n";
  std::cout << "    Iters: " << niters << "\n";
  std::cout << "    Fast (GetVoidPointer+memcpy): " << fast_ms << " ms total, "
            << fast_per*1000 << " us/op\n";
  std::cout << "    Slow (GetTuple loop):         " << slow_ms << " ms total, "
            << slow_per*1000 << " us/op\n";
  std::cout << "    Speedup: " << speedup << "x  Saved: " << (slow_ms-fast_ms) << " ms total ("
            << 100.0*(slow_ms-fast_ms)/slow_ms << "%)\n";

  // Also output machine-readable line for docs
  std::cout << "    [RESULT] W=32 nc=3 ne="<<ne<<" bytes="<<nbytes
            << " fast_us="<<fast_per*1000<<" slow_us="<<slow_per*1000
            << " speedup="<<speedup<<"\n";

  return 0;
}

#endif

int main(int argc, char** argv) {
  // Note: VTK tests do not require MPI; avoid MPI_Init/Finalize to prevent
  // OFI finalize abort on macOS CI (utun poll). Keep MPI include for compat.
  (void)argc; (void)argv;
  std::cout << "=== VTK Zero-Copy Path Test & Benchmark ===\n\n";
#if NDARRAY_HAVE_VTK
  int rc=0;
  rc |= test_try_vtk_zero_copy_path_match();
  rc |= test_try_vtk_zero_copy_path_mismatch();
  rc |= test_roundtrip_scalar_and_vector();
  rc |= benchmark_32cube();
  if(rc==0) std::cout << "\n=== All VTK zero-copy tests passed ===\n";
  else std::cout << "\n=== Some VTK zero-copy tests FAILED ===\n";
  return rc;
#else
  std::cout << "VTK support not enabled. Skipping.\n";
  return 0;
#endif
}
