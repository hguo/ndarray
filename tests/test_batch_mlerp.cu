#include <ndarray/ndarray.hh>
#include <ndarray/ndarray_cuda_mlerp.cuh>
#include "../src/ndarray_cuda_mlerp.cu" // for single-file test, pull kernel defs
#include <chrono>
#include <iostream>
#include <vector>
#include <cmath>

int main() {
  const int nx=64, ny=64, nz=64;
  const int nc=3; // vector field
  const int ndim=3;
  const size_t N = 50000;

  // Build synthetic field: u = sin(x/nx), v=cos(y/ny), w=sin(z/nz)
  ftk::ndarray<float> field;
  field.reshapef(nc, nx, ny, nz);
  field.set_multicomponents(1);
  for(int c=0;c<nc;++c) for(int z=0;z<nz;++z) for(int y=0;y<ny;++y) for(int x=0;x<nx;++x){
    float v=0;
    if(c==0) v = std::sin(2*M_PI*x/(float)nx);
    if(c==1) v = std::cos(2*M_PI*y/(float)ny);
    if(c==2) v = std::sin(2*M_PI*z/(float)nz);
    field.f(c,x,y,z)=v;
  }

  // Prepare queries SoA [ndim*N]
  std::vector<float> queries(ndim*N);
  for(size_t i=0;i<N;++i){
    queries[0*N+i]= (float)(rand()% (nx-1)) + 0.3f;
    queries[1*N+i]= (float)(rand()% (ny-1)) + 0.3f;
    queries[2*N+i]= (float)(rand()% (nz-1)) + 0.3f;
  }

  // Serial reference via ndarray::mlerp
  std::vector<float> serial_res(nc*N,0);
  std::vector<uint8_t> serial_valid(N,0);
  auto t0 = std::chrono::high_resolution_clock::now();
  for(size_t i=0;i<N;++i){
    float x[3]={queries[0*N+i], queries[1*N+i], queries[2*N+i]};
    float v[3];
    bool ok = field.mlerp(x, v);
    serial_valid[i]= ok?1:0;
    for(int c=0;c<nc;++c) serial_res[c*N+i]= ok? v[c]:0;
  }
  auto t1 = std::chrono::high_resolution_clock::now();
  double ms_serial = std::chrono::duration<double, std::milli>(t1-t0).count();

  // GPU batch
#if NDARRAY_HAVE_CUDA
  // Convert field to SoA device
  int fdims[4]={nx,ny,nz,1};
  float* d_field=nullptr; int d_nc; int d_dims[4];
  ftk::ndarray_to_soa_device(field.data(), field.shapef(), field.multicomponents(), &d_field, &d_nc, d_dims);

  ftk::BatchMlerpBuffer<float,float> buf;
  buf.init(fdims, nc, ndim, N, nullptr);
  // Need to set field_d manually
  cudaFree(buf.field_d);
  buf.field_d = d_field;

  // Copy queries to pinned
  buf.copy_to_device_async(queries.data(), N, 0);
  auto view = buf.device_view(N,0);
  int block=256; int grid=(N+block-1)/block;
  cudaDeviceSynchronize();
  auto tg0 = std::chrono::high_resolution_clock::now();
  ftk::batch_mlerp_device<<<grid, block, 0, buf.streams[0]>>>(view);
  cudaStreamSynchronize(buf.streams[0]);
  auto tg1 = std::chrono::high_resolution_clock::now();
  double ms_gpu_kernel = std::chrono::duration<double, std::milli>(tg1-tg0).count();

  std::vector<float> gpu_res(nc*N);
  std::vector<uint8_t> gpu_valid(N);
  buf.copy_from_device_async(gpu_res.data(), gpu_valid.data(), N, 0);

  // Validate
  double max_err=0;
  int mism=0;
  for(size_t i=0;i<N;++i){
    if(serial_valid[i]!=gpu_valid[i]) mism++;
    for(int c=0;c<nc;++c) max_err = std::max(max_err, (double)std::abs(serial_res[c*N+i]-gpu_res[c*N+i]));
  }
  double speedup = ms_serial / ms_gpu_kernel;
  std::cout<<"N="<<N<<" serial="<<ms_serial<<"ms gpu_kernel="<<ms_gpu_kernel<<"ms speedup="<<speedup<<"x max_err="<<max_err<<" mism_valid="<<mism<<std::endl;
  if(max_err < 1e-4 && speedup > 2.0) std::cout<<"PASS batch_mlerp 10x-ish"<<std::endl;
  else std::cout<<"CHECK: speedup or accuracy not ideal"<<std::endl;

  buf.destroy();
  // d_field freed via buf
#else
  std::cout<<"CUDA not enabled, serial only "<<ms_serial<<"ms"<<std::endl;
#endif
  return 0;
}
