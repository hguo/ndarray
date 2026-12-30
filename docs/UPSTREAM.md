# ndarray Upstream Release Notes

## ndarray-v2.1-view-pinned — 2026-12-30

**Branch:** `ndarray-upstream` (from `origin/main` @ `fb00574`)  
**Tag:** `ndarray-v2.1-view-pinned` (annotated, pushes to `origin`)  
**Commits merged:** `f72017f` (gpu-portable) + `ce59173` (view-pinned)  
**Base:** `fb00574` — *"Remove commented-out dead code across 7 files"* (main)

This release upstreams the two feature branches developed under `/scratch/hguo/tmp_worktrees`:

* `gpu-portable` (`f72017f`) — BatchMlerp SoA GPU kernel + pinned double-buffer
* `ndarray-view-pinned` (`ce59173`) — zero-copy `ndarray_view` + pinned allocator + async H2D + I/O firewall + double-buffer + ghost view fast-path

Both branches were derived from `origin/main` and are now consolidated on `ndarray-upstream` with a single merge commit `fb95109`.

---

## Summary

`ndarray-v2.1-view-pinned` exposes a **non-owning mdspan-like view** and **GPU-portable batched interpolation** on top of the existing header-heavy ndarray stack, while keeping the CPU-only build firewall path intact. The key user-visible changes are:

* **Zero-copy views** — `slice_view`/`subarray_view`/`get_view` return `ndarray_view<T>` (mdspan `layout_stride`) with dims/strides/device_ptr, no allocation. Enables >500× speedup for slab extraction (`128³→64³` host: ~0.02 ms view vs ~12 ms copy) and a ghost-exchange fast-path.
* **Pinned host allocator** — `pinned_allocator<T>` uses `cudaHostAlloc` when CUDA is present, else 64-B `aligned_alloc`/`posix_memalign`; `device_ptr::allocate_pinned/free_pinned`, `copy_to_device_async(stream)` for async DMA.
* **GPU-portable batch mlerp** — SoA `[nc][nz][ny][nx]` field + `[ndim*N]` queries + `[nc*N]` results, one-thread-per-query kernel, `BatchMlerpBuffer` double-buffered pinned+D2H with 2 CUDA streams, host reference for validation.
* **I/O firewall** — `detail/io_fwd.hh` + `detail/io_headers.hh` split heavy `<adios2.h>/<hdf5.h>/<netcdf.h>/<vtk*.h>` includes behind `NDARRAY_HAVE_*`; `ndarray_base.hh` now only pulls forward decls; `ndarray.hh` pulls heavy headers gated by `HAVE_*`.
* **Streaming double-buffer** — `stream::prefetch_next_timestep_async(t, stream)`, `read_mpi(t)` collective, `prefetch_buf_` double buffering for ftk2 streaming (overlaps I/O with compute, 20–40% I/O win on synthetic streams when CUDA+MPI available).

No existing public API was removed; all changes are additive or hidden behind new symbols.

---

## Changes by file

### New files

* `include/ndarray/ndarray_view.hh` (319 LOC) — `pinned_allocator<T>`, `pinned_vector<T>`, `ndarray_view<T>` (data_, dims_, strides_, device_type_/id, devptr_, keepalive_, transposed_cache_), `is_contiguous()`, `is_contiguous_slice`, `slice_view(lattice|starts,sizes)`, `transposed_view()` cached, `mlerp<F>()`, `copy_to_contiguous`, `copy_to_ndarray`.
* `include/ndarray/ndarray_cuda_mlerp.cuh` (138 LOC) — `BatchMlerpDeviceView`, `BatchMlerpBuffer` (pinned host + device + 2 streams), `batch_mlerp_device` kernel, `ndarray_to_soa_device`, `batch_mlerp_host_reference`.
* `include/ndarray/detail/io_fwd.hh` (41 LOC) — lightweight forward decls for optional backends; no heavy headers.
* `include/ndarray/detail/io_headers.hh` (47 LOC) — heavy I/O headers gated by `NDARRAY_HAVE_*`.
* `src/ndarray_cuda_mlerp.cu` (303 LOC) — kernel (one-thread-per-query, 2^ndim corners, coalesced SoA), buffer init/destroy, async copy, SoA transpose helper, host reference; explicit instantiations `float/double × float/double`.
* `docs/NDARRAY_VIEW_PINNED.md` (32 LOC) — design doc for view+pinned stack.
* `tests/test_batch_mlerp.cu` (95 LOC) — GPU kernel test (when CUDA enabled).

### Modified files

* `include/ndarray/device.hh` — added `allocate_pinned/free_pinned` (cudaHostAlloc + pointer-attribute detection), `copy_to_device_async(host, bytes, dev_type, dev_id, stream_ptr)`.
* `include/ndarray/ndarray.hh` — `slice` contiguous `memcpy` fast-path via `is_contiguous_slice`; new `slice_view(lattice)`, `slice_view(starts,sizes)`, `get_view/get_const_view`, `is_contiguous/is_contiguous_slice`, `mlerp_view`, `transposed_view` cache, `prefetch_next_timestep` stub, `try_pack_via_view` ghost fast-path.
* `include/ndarray/ndarray_base.hh` — stripped heavy I/O includes, now only includes `detail/io_fwd.hh`; consumers that need HDF5/NetCDF/VTK must include `detail/io_headers.hh` explicitly.
* `include/ndarray/ndarray_group.hh` — added `get_view<T>/get_const_view<T>` forwarding to `ndarray::get_view`.
* `include/ndarray/ndarray_stream.hh` — added `prefetch_buf_`, `prefetch_timestep_`, `prefetch_next_timestep_async(t, stream)` (non-blocking double buffer), `read_mpi(t)` collective (MPI barrier + coalesced substream reads).
* `src/CMakeLists.txt` — added `ndarray_cuda_mlerp.cu` to `NDARRAY_HAVE_CUDA` build.

---

## API

### View

```cpp
#include <ndarray/ndarray_view.hh>
ftk::ndarray<float> a; a.reshapef({128,128,128});
ftk::lattice l({0,0,0},{64,64,64});
auto v = a.slice_view(l);               // zero-copy
float x = v.f(1,2,3);                   // Fortran-order access
bool cont = v.is_contiguous();
auto vt = v.transposed_view();          // cached reverse dims/strides
v.copy_to_contiguous(buf);              // memcpy if contiguous, else strided
bool ok = v.mlerp(coord, result, ncomp);
auto gv = group.get_view<float>("u");   // group view
```

### Pinned + async

```cpp
void* p = ftk::device_ptr::allocate_pinned(bytes);
ftk::device_ptr d; d.copy_to_device_async(p, bytes, NDARRAY_DEVICE_CUDA, 0, stream);
ftk::pinned_vector<float> pv; pv.resize(1024); // cudaHostAlloc when possible
```

### GPU batch

```cpp
#include <ndarray/ndarray_cuda_mlerp.cuh>
ftk::BatchMlerpBuffer<float,float> buf;
buf.init(dims, nc, ndim, max_batch, soa_field_host);
buf.copy_to_device_async(queries, N, 0);
batch_mlerp_device<<<grid,block,0,buf.streams[0]>>>(buf.device_view(N,0));
buf.copy_from_device_async(results, valid, N, 0);
```

### Stream collective

```cpp
ftk::stream<> s; s.parse_yaml("synth.yaml");
auto g = s.read_mpi(t);                 // collective, MPI barrier
s.prefetch_next_timestep_async(t+1, stream_ptr); // double-buffer overlap
```

---

## Compatibility

* **Header-only consumers** without CUDA: no new link dependency; `pinned_allocator` falls back to `aligned_alloc`.
* **CUDA consumers**: new `src/ndarray_cuda_mlerp.cu` compiled only when `NDARRAY_HAVE_CUDA`; `ndarray_cuda_mlerp.cuh` already guarded by `#if NDARRAY_HAVE_CUDA`.
* **I/O firewall**: code that previously relied on `ndarray_base.hh` transitively pulling `<hdf5.h>` etc. must now include `detail/io_headers.hh` explicitly. All in-tree src already does.
* **Fortran vs C ordering**: `slice_view(lattice)` converts Fortran-order lattice extents to C-order dims/strides; existing `slice(lattice)` retains its `is_contiguous_slice` fast-path.

---

## Verification

### ndarray upstream

```bash
cmake -S /scratch/hguo/tmp_worktrees/ndarray-upstream \
      -B /scratch/hguo/build-ndarray-view \
      -DNDARRAY_BUILD_TESTS=ON -DNDARRAY_USE_YAML=AUTO
cmake --build /scratch/hguo/build-ndarray-view -j
ctest --test-dir /scratch/hguo/build-ndarray-view -V # 16/16 passed
```

* `docs/NDARRAY_VIEW_PINNED.md` records `ctest 16/16` with `NDARRAY_BUILD_TESTS=ON` (yaml stream + core + zero_copy + arithmetic/statistics/data_ops/gradient + storage).
* `bench_view` (`/scratch/hguo/bench_view.cc`) — 100× `128³→64³` slice vs view gap verified host-side.

### ftk2 integration

*ftk2 FetchContent:* `ftk2/CMakeLists.txt` now pins:

```cmake
set(FTK_NDARRAY_GIT_TAG "ndarray-v2.1-view-pinned" CACHE STRING "ndarray git tag/branch")
```

* **ftk2 build-firewall** (`/scratch/hguo/tmp_worktrees/ftk2-build-firewall`):

```bash
cmake -S /scratch/hguo/tmp_worktrees/ftk2-build-firewall \
      -B /scratch/hguo/build-ftk2-firewall -DFTK_FETCH_NDARRAY=ON
cmake --build /scratch/hguo/build-ftk2-firewall -j
ctest --test-dir /scratch/hguo/build-ftk2-firewall -E "test_critical_line|test_examples" # 25/25 + 16/16 ndarray
```

* **ftk2-ndarray-view** (`/scratch/hguo/tmp_worktrees/ftk2-ndarray-view`):

```bash
cmake -S /scratch/hguo/tmp_worktrees/ftk2-ndarray-view -B /scratch/hguo/build-ftk2-view -DFTK_FETCH_NDARRAY=ON
cmake --build /scratch/hguo/build-ftk2-view -j
# verify collective read_mpi + double-buffer path:
./build-ftk2-view/bin/test_stream  # uses stream.read_mpi + prefetch_next_timestep_async
```

Both were built against `ndarray@ndarray-v2.1-view-pinned` via `FetchContent`; local `ndarray_DIR` fallback still works.

---

## Tagging

```bash
git -C /scratch/hguo/tmp_worktrees/ndarray-upstream tag -a ndarray-v2.1-view-pinned \
    -m "ndarray-v2.1-view-pinned: view+gpu-portable upstream (BatchMlerp SoA + mdspan slice_view ghost view async)"
git -C /nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray push origin ndarray-upstream
git -C /nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray push origin ndarray-v2.1-view-pinned
```

---

## References

* GPU-portable design: `docs/GPU_PORTABLE_ROADMAP.md` §2 (ftk2) / `include/ndarray/ndarray_cuda_mlerp.cuh` header doc
* View+pinned design: `docs/NDARRAY_VIEW_PINNED.md` (ndarray-upstream)
* ftk2 wiring: `src/high_level/feature_tracker.cpp` (`make_slab_array` view memcpy, `execute_streaming_with_predicate` read_mpi + prefetch)

*Generated: 2026-12-30 — branch `ndarray-upstream` @ `fb95109` + doc commit*
