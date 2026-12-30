#include <ndarray/ndarray_cuda_mlerp.cuh>
#include <ndarray/ndarray_cuda.hh>

#if NDARRAY_HAVE_CUDA

#include <cuda_runtime.h>
#include <cmath>
#include <cstring>

namespace ftk {

// ── Kernel: one thread per query ─────────────────────────────────────────

template <typename T, typename CoordT>
__global__ void batch_mlerp_device(BatchMlerpDeviceView<T, CoordT> view) {
  size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= view.N) return;

  const int ndim = view.ndim;
  const int nc = view.nc > 0 ? view.nc : 1;
  const int eff_nc = view.nc == 0 ? 1 : view.nc;

  // Load query coords (SoA: queries[d*N + tid])
  CoordT x[4];
  for (int d = 0; d < ndim; ++d) x[d] = view.queries[d * view.N + tid];

  // Bounds check + compute x0/mu
  int x0[4];
  CoordT mu[4];
  bool oob = false;
  for (int d = 0; d < ndim; ++d) {
    int dim_size;
    if (d == 0) dim_size = view.nx;
    else if (d == 1) dim_size = view.ny;
    else if (d == 2) dim_size = view.nz;
    else dim_size = view.nt;
    if (x[d] < CoordT(0) || x[d] >= CoordT(dim_size - 1)) { oob = true; break; }
    x0[d] = (int)floorf((float)x[d]);
    mu[d] = x[d] - CoordT(x0[d]);
    // clamp for safety at upper boundary due to fp error
    if (x0[d] >= dim_size - 1) { x0[d] = dim_size - 2; mu[d] = CoordT(1); }
    if (x0[d] < 0) { x0[d] = 0; mu[d] = CoordT(0); }
  }

  if (oob) {
    view.valid[tid] = 0;
    for (int c = 0; c < eff_nc; ++c) view.results[c * view.N + tid] = T(0);
    return;
  }
  view.valid[tid] = 1;

  // Initialize results to 0
  for (int c = 0; c < eff_nc; ++c) view.results[c * view.N + tid] = T(0);

  // Iterate over 2^ndim corners — unrolled for ndim<=3 common case
  const int n_corners = 1 << ndim;
  for (int corner = 0; corner < n_corners; ++corner) {
    // coefficient = prod_d (b[d] ? mu[d] : 1-mu[d])
    CoordT coef = CoordT(1);
    int verts[4];
    for (int d = 0; d < ndim; ++d) {
      int b = (corner >> d) & 1;
      verts[d] = x0[d] + b;
      coef *= b ? mu[d] : (CoordT(1) - mu[d]);
    }
    if (coef == CoordT(0)) continue;

    // Map verts[d] to SoA linear index within one component plane
    // SoA layout: field[c*stride_c + z*stride_z + y*stride_y + x]
    // For ndim==1: idx = verts[0]
    // For ndim==2: idx = verts[0] + verts[1]*nx
    // For ndim==3: idx = verts[0] + verts[1]*nx + verts[2]*nx*ny
    int spatial_idx = 0;
    if (ndim >= 1) spatial_idx += verts[0];
    if (ndim >= 2) spatial_idx += verts[1] * view.stride_y;
    if (ndim >= 3) spatial_idx += verts[2] * view.stride_z;
    if (ndim >= 4) spatial_idx += verts[3] * view.stride_z * view.nz; // nt stride

    for (int c = 0; c < eff_nc; ++c) {
      int idx = c * view.stride_c + spatial_idx;
      T val = view.field[idx];
      view.results[c * view.N + tid] += T(coef * CoordT(val));
    }
  }
}

// Explicit instantiations
template __global__ void batch_mlerp_device<float, float>(BatchMlerpDeviceView<float, float>);
template __global__ void batch_mlerp_device<double, float>(BatchMlerpDeviceView<double, float>);
template __global__ void batch_mlerp_device<double, double>(BatchMlerpDeviceView<double, double>);
template __global__ void batch_mlerp_device<float, double>(BatchMlerpDeviceView<float, double>);

// ── Buffer management ─────────────────────────────────────────────────────

template <typename T, typename CoordT>
cudaError_t BatchMlerpBuffer<T, CoordT>::init(const int field_dims[4], int nc_, int ndim_,
                                              size_t max_batch_, const T* field_src) {
  nc = nc_; ndim = ndim_; max_batch = max_batch_;
  for (int i = 0; i < 4; ++i) dims[i] = field_dims[i];
  int nx = dims[0], ny = dims[1], nz = dims[2];
  size_t field_elems = (size_t)(nc > 0 ? nc : 1) * (size_t)nx * (size_t)ny * (size_t)nz;
  if (field_dims[3] > 1) field_elems *= (size_t)field_dims[3];

  for (int b = 0; b < 2; ++b) {
    cudaError_t e;
    e = cudaHostAlloc((void**)&queries_h[b], max_batch * ndim * sizeof(CoordT), cudaHostAllocDefault);
    if (e != cudaSuccess) return e;
    e = cudaMalloc((void**)&queries_d[b], max_batch * ndim * sizeof(CoordT));
    if (e != cudaSuccess) return e;
    int eff_nc = nc == 0 ? 1 : nc;
    e = cudaHostAlloc((void**)&results_h[b], max_batch * eff_nc * sizeof(T), cudaHostAllocDefault);
    if (e != cudaSuccess) return e;
    e = cudaMalloc((void**)&results_d[b], max_batch * eff_nc * sizeof(T));
    if (e != cudaSuccess) return e;
    e = cudaHostAlloc((void**)&valid_h[b], max_batch * sizeof(uint8_t), cudaHostAllocDefault);
    if (e != cudaSuccess) return e;
    e = cudaMalloc((void**)&valid_d[b], max_batch * sizeof(uint8_t));
    if (e != cudaSuccess) return e;
    e = cudaStreamCreate(&streams[b]);
    if (e != cudaSuccess) return e;
  }
  if (field_elems > 0) {
    cudaError_t e = cudaMalloc((void**)&field_d, field_elems * sizeof(T));
    if (e != cudaSuccess) return e;
    if (field_src) {
      e = cudaMemcpy(field_d, field_src, field_elems * sizeof(T), cudaMemcpyHostToDevice);
      if (e != cudaSuccess) return e;
    }
  }
  initialized = true;
  return cudaSuccess;
}

template <typename T, typename CoordT>
void BatchMlerpBuffer<T, CoordT>::destroy() {
  for (int b = 0; b < 2; ++b) {
    if (queries_h[b]) cudaFreeHost(queries_h[b]);
    if (queries_d[b]) cudaFree(queries_d[b]);
    if (results_h[b]) cudaFreeHost(results_h[b]);
    if (results_d[b]) cudaFree(results_d[b]);
    if (valid_h[b]) cudaFreeHost(valid_h[b]);
    if (valid_d[b]) cudaFree(valid_d[b]);
    if (streams[b]) cudaStreamDestroy(streams[b]);
    queries_h[b]=queries_d[b]=nullptr;
    results_h[b]=results_d[b]=nullptr;
    valid_h[b]=valid_d[b]=nullptr;
    streams[b]=0;
  }
  if (field_d) cudaFree(field_d);
  field_d=nullptr;
  initialized=false;
}

template <typename T, typename CoordT>
cudaError_t BatchMlerpBuffer<T, CoordT>::copy_to_device_async(const CoordT* queries_src, size_t N, int buf_idx) {
  if (N > max_batch) return cudaErrorInvalidValue;
  // copy into pinned host then async H2D
  std::memcpy(queries_h[buf_idx], queries_src, N * ndim * sizeof(CoordT));
  return cudaMemcpyAsync(queries_d[buf_idx], queries_h[buf_idx],
                         N * ndim * sizeof(CoordT), cudaMemcpyHostToDevice, streams[buf_idx]);
}

template <typename T, typename CoordT>
cudaError_t BatchMlerpBuffer<T, CoordT>::copy_from_device_async(T* results_dst, size_t N, int buf_idx) {
  int eff_nc = nc == 0 ? 1 : nc;
  cudaError_t e = cudaMemcpyAsync(results_h[buf_idx], results_d[buf_idx],
                                  N * eff_nc * sizeof(T), cudaMemcpyDeviceToHost, streams[buf_idx]);
  if (e != cudaSuccess) return e;
  e = cudaStreamSynchronize(streams[buf_idx]);
  if (e != cudaSuccess) return e;
  std::memcpy(results_dst, results_h[buf_idx], N * eff_nc * sizeof(T));
  return cudaSuccess;
}

template <typename T, typename CoordT>
cudaError_t BatchMlerpBuffer<T, CoordT>::copy_from_device_async(T* results_dst, uint8_t* valid_dst, size_t N, int buf_idx) {
  int eff_nc = nc == 0 ? 1 : nc;
  cudaError_t e = cudaMemcpyAsync(results_h[buf_idx], results_d[buf_idx],
                                  N * eff_nc * sizeof(T), cudaMemcpyDeviceToHost, streams[buf_idx]);
  if (e != cudaSuccess) return e;
  e = cudaMemcpyAsync(valid_h[buf_idx], valid_d[buf_idx], N * sizeof(uint8_t),
                      cudaMemcpyDeviceToHost, streams[buf_idx]);
  if (e != cudaSuccess) return e;
  e = cudaStreamSynchronize(streams[buf_idx]);
  if (e != cudaSuccess) return e;
  std::memcpy(results_dst, results_h[buf_idx], N * eff_nc * sizeof(T));
  if (valid_dst) std::memcpy(valid_dst, valid_h[buf_idx], N * sizeof(uint8_t));
  return cudaSuccess;
}

template <typename T, typename CoordT>
BatchMlerpDeviceView<T, CoordT> BatchMlerpBuffer<T, CoordT>::device_view(size_t N, int buf_idx) const {
  BatchMlerpDeviceView<T, CoordT> v{};
  v.field = field_d;
  v.nc = nc;
  v.nx = dims[0]; v.ny = dims[1]; v.nz = dims[2]; v.nt = dims[3] > 0 ? dims[3] : 1;
  v.ndim = ndim;
  v.queries = queries_d[buf_idx];
  v.results = results_d[buf_idx];
  v.valid = valid_d[buf_idx];
  v.N = N;
  v.stride_y = dims[0];
  v.stride_z = dims[0] * dims[1];
  v.stride_c = dims[0] * dims[1] * dims[2] * (dims[3] > 1 ? dims[3] : 1);
  return v;
}

// Explicit instantiations for buffer
template struct BatchMlerpBuffer<float, float>;
template struct BatchMlerpBuffer<double, float>;
template struct BatchMlerpBuffer<double, double>;
template struct BatchMlerpBuffer<float, double>;

// ── ndarray → SoA helper ──────────────────────────────────────────────────
template <typename T>
cudaError_t ndarray_to_soa_device(const T* host_f_order, const std::vector<size_t>& dims,
                                  size_t n_component_dims,
                                  T** out_device, int* out_nc, int out_dims[4]) {
  size_t nc = 1;
  for (size_t i = 0; i < n_component_dims; ++i) nc *= dims[i];
  size_t spatial_start = n_component_dims;
  size_t ndim = dims.size() - n_component_dims;
  for (int i = 0; i < 4; ++i) out_dims[i] = 1;
  for (size_t i = 0; i < ndim && i < 4; ++i) out_dims[i] = (int)dims[spatial_start + i];
  *out_nc = (n_component_dims == 0) ? 0 : (int)nc;

  // host_f_order is Fortran-order: index = c0 + nc*(x + nx*(y+ny*z))
  // SoA target: field[c*spatial + z*nx*ny + y*nx + x]
  size_t spatial_elems = 1;
  for (size_t i = spatial_start; i < dims.size(); ++i) spatial_elems *= dims[i];
  size_t total = (n_component_dims == 0 ? 1 : nc) * spatial_elems;
  std::vector<T> soa(total);

  if (n_component_dims == 0) {
    // scalar: dims are already spatial, Fortran-order matches C-order for 1D?
    // For ndim-D, need to transpose f-order to SoA (which is same as f-order for scalar)
    // Actually SoA for scalar is just [nz][ny][nx] with x fastest — same as f-order with x first.
    for (size_t i = 0; i < total; ++i) soa[i] = host_f_order[i];
  } else {
    // vector: host_f[c + nc*(x+nx*(y+ny*z))], target SoA[c*spatial + z*nx*ny + y*nx + x]
    int nx = out_dims[0], ny = out_dims[1], nz = out_dims[2];
    for (int c = 0; c < (int)nc; ++c) {
      for (int z = 0; z < nz; ++z) for (int y = 0; y < ny; ++y) for (int x = 0; x < nx; ++x) {
        size_t f_idx = c + (size_t)nc * (x + (size_t)nx * (y + (size_t)ny * z));
        size_t soa_idx = (size_t)c * spatial_elems + z*(size_t)nx*ny + y*(size_t)nx + x;
        soa[soa_idx] = host_f_order[f_idx];
      }
    }
  }
  cudaError_t e = cudaMalloc((void**)out_device, total * sizeof(T));
  if (e != cudaSuccess) return e;
  return cudaMemcpy(*out_device, soa.data(), total * sizeof(T), cudaMemcpyHostToDevice);
}

template cudaError_t ndarray_to_soa_device<float>(const float*, const std::vector<size_t>&, size_t, float**, int*, int[4]);
template cudaError_t ndarray_to_soa_device<double>(const double*, const std::vector<size_t>&, size_t, double**, int*, int[4]);

// ── Host reference ─────────────────────────────────────────────────────────
template <typename T, typename CoordT>
void batch_mlerp_host_reference(const T* field_soa, const int dims[4], int nc, int ndim,
                                const CoordT* queries_soa, size_t N,
                                T* results_soa, uint8_t* valid) {
  int nx = dims[0], ny = dims[1], nz = dims[2];
  int eff_nc = nc == 0 ? 1 : nc;
  int stride_y = nx, stride_z = nx*ny, stride_c = nx*ny*nz;
  for (size_t i = 0; i < N; ++i) {
    CoordT x[4];
    for (int d = 0; d < ndim; ++d) x[d] = queries_soa[d * N + i];
    bool oob = false;
    int x0[4]; CoordT mu[4];
    for (int d = 0; d < ndim; ++d) {
      int ds = dims[d];
      if (x[d] < 0 || x[d] >= ds-1) { oob = true; break; }
      x0[d] = (int)std::floor((double)x[d]);
      mu[d] = x[d] - x0[d];
    }
    if (oob) {
      if (valid) valid[i]=0;
      for (int c=0;c<eff_nc;++c) results_soa[c*N+i]=T(0);
      continue;
    }
    if (valid) valid[i]=1;
    for (int c=0;c<eff_nc;++c) results_soa[c*N+i]=T(0);
    int n_corners = 1<<ndim;
    for (int corner=0; corner<n_corners; ++corner) {
      CoordT coef=1;
      int verts[4];
      for (int d=0; d<ndim; ++d){ int b=(corner>>d)&1; verts[d]=x0[d]+b; coef*= b? mu[d] : (CoordT(1)-mu[d]); }
      if (coef==0) continue;
      int si=0;
      if (ndim>=1) si+=verts[0];
      if (ndim>=2) si+=verts[1]*stride_y;
      if (ndim>=3) si+=verts[2]*stride_z;
      for (int c=0;c<eff_nc;++c) results_soa[c*N+i]+= T(coef * CoordT(field_soa[c*stride_c+si]));
    }
  }
}
template void batch_mlerp_host_reference<float,float>(const float*, const int[4], int,int,const float*,size_t,float*,uint8_t*);
template void batch_mlerp_host_reference<double,float>(const double*, const int[4], int,int,const float*,size_t,double*,uint8_t*);
template void batch_mlerp_host_reference<double,double>(const double*, const int[4], int,int,const double*,size_t,double*,uint8_t*);

} // namespace ftk
#endif
