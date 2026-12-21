# ndarray Roadmap

This document outlines planned features and improvements for future releases.

**Last updated**: 2026-12-20
**Current version**: v0.0.3-alpha
**Maintenance mode**: see [docs/archive/MAINTENANCE-MODE.md](docs/archive/MAINTENANCE-MODE.md)

---

## FTK2-Driven Priorities

These priorities are driven by FTK2 integration needs. See [docs/FTK2_INTEGRATION.md](docs/FTK2_INTEGRATION.md) and [FTK2 docs/NDARRAY_INTEGRATION.md](../ftk2/docs/NDARRAY_INTEGRATION.md) for the full integration picture.

### 1. Streaming / Incremental Stitching

| Item | Status | Notes |
|------|--------|-------|
| `stream::total_timesteps()` + `stream::read(t)` with YAML `stream:` config | **Done** | Core sliding-window API in `ndarray_stream.hh` |
| `timesteps_per_file` / multi-file stitching (NetCDF unlimited dim) | **Done** | `ndarray_stream_netcdf.hh`, `HDF5_TIMESTEPS_PER_FILE.md` |
| Synthetic streaming (`format: synthetic`) for FTK2 testing | **Done** | 19 YAML examples, `SYNTHETIC_STREAMS_SUMMARY.md` |
| Binary / ADIOS2 / HDF5 streaming | **Done** | `ndarray_stream_{binary,hdf5,adios2}.hh` |
| FTK2 `StreamingDataLoader` + `execute_streaming()` (2 timesteps in memory) | **Done in FTK2** | `HIGH_LEVEL_API_PROGRESS.md` Phase 1; ndarray provides the stream primitives |
| Incremental union-find stitching across slabs (O(N_spatial) memory) | **Next** | FTK2 Phase 2-3 in `STREAMING_EXECUTION.md`; may need ndarray `is_optional`/`is_static` refinements |
| Checkpointing + progress callbacks | **Next** | Partial in FTK2 `feature_tracker.hpp`; ndarray side done (no extra I/O needed) |

### 2. VTU / VTK Time Series

| Item | Status | Notes |
|------|--------|-------|
| `format: vti` (VTK ImageData) input | **Done** | `ndarray_stream_vtk.hh` (`substream_vti`) |
| `format: vtu_resample` → regular grid (VTU → lattice resampling) | **Done** | `substream_vtu_resample` with `resample_dims` |
| `format: vtu` / native unstructured VTU time series | **Next** | Requested by FTK2 for XGC/MPAS without resampling; requires connectivity extraction |
| `vti_output` writer | **Done** | `substream_vti_o` |
| Time-varying connectivity (deforming mesh) | **Deferred** | FTK2 Milestone 4; low priority, research track |

Reference YAML patterns are in [docs/FTK2_INTEGRATION.md](docs/FTK2_INTEGRATION.md#vtu-time-series).

### 3. Format Auto-Detection

| Item | Status | Notes |
|------|--------|-------|
| `file_extension()` / `file_extension(filename, format)` with `format: auto` dispatch | **Done** | `include/ndarray/util.hh` — `format == "auto" \|\| format.empty()` → probe by extension |
| `read_netcdf_auto` / auto-detect parallel vs serial I/O | **Done** | `PHASE3_IO_AUTO_DETECTION.md` (archived), `ndarray.hh` docstrings |
| Distributed auto-detection (MPI rank/size probe) | **Done** | `ndarray_stream.hh` constructor queries `MPI_Initialized`/`Comm_rank` |
| Uniform `format: auto` for stream substreams (infer from `filenames:` glob) | **Next** | Currently per-file; stream-level auto would simplify FTK2 YAML |

### 4. Zero-Copy & FTK2 Ergonomics

| Item | Status | Notes |
|------|--------|-------|
| `ndarray_group::get_ref<T>(key)` zero-copy accessor | **Done** | `ZERO_COPY_OPTIMIZATION.md`, `VECTOR_CONVERSION.md` |
| `possible_names` / `h5_name` / `nc_name` / `name_patterns` aliasing | **Done** | `ndarray_stream.hh:variable::parse_yaml` |
| `is_optional` / `is_enabled` / `is_static` per substream + variable | **Done** | `ndarray_stream.hh`, `OPTIONAL_YAML.md` |
| `is_optional` semantics for binary (ignored) documented | **Done** | Comment in `ndarray_stream.hh:variable::is_optional` |

---

## Future Features

### C++23 mdspan Storage Backend

**Status**: Stub landed — deferred to v0.1.0+
**Priority**: Medium-Low (FTK2 does not require it)
**Decision (2026-12-20)**: A header-only stub is now at `include/ndarray/storage/storage_mdspan.hh` with compile guards. Full implementation is deferred because:
- FTK2 priorities (streaming/VTU/auto-detection) are higher.
- C++23 `<mdspan>` requires GCC 14+/Clang 18+/MSVC 19.37+; AppleClang 21 still lacks it.
- A `kokkos/mdspan` fallback is possible but adds a dependency.
- The policy-based design already accommodates it with zero API breakage when enabled.

#### What the stub provides
- `ftk::mdspan_storage::container_type<T>` with `data()`/`size()`/`resize()`/`fill()`/`reshape()` + `view_c()`/`view_f()` placeholders.
- Graceful degradation: without `<mdspan>` it exposes `mdspan_storage_unavailable` with a diagnostic `reason()`.
- Documents ownership model: `std::vector<T>` owns data, `std::mdspan` is a non-owning view.

#### Remaining tasks (when prioritized)
1. **CMake**: `ndarray_option(USE_MDSPAN …)` + C++23/`__has_include(<mdspan>)` probe + `NDARRAY_HAVE_MDSPAN`.
2. **Extents/layouts**: `std::dextents` + `layout_right` (C) / `layout_left` (Fortran) / `layout_stride`.
3. **API**: `arr.to_mdspan()` / `arr.from_mdspan(view)` interop helpers.
4. **Tests/CI**: `test_storage_backends.cpp` pattern + C++23 CI job.
5. **Docs**: update `STORAGE_BACKENDS.md` + examples.

For full design, compiler matrix, and ownership notes, see git history of this section (pre-2026-12-20).

---

## Other Potential Features

### API Stabilization → v1.0.0
- Remove deprecated methods or bump to v2.0
- Commit to stable API contract
- Production validation with real users

### Build System Simplification
- Reduce CMake complexity (currently ~512 lines)
- Modularize optional dependencies
- Improve configuration messages

### Performance Optimization
- Benchmark suite expansion
- SIMD optimizations for operations
- Lazy evaluation for expressions

### Extended GPU Support
- Additional compute kernels (stencils, reductions)
- Multi-GPU support
- GPU-aware MPI improvements

---

## How to read this roadmap vs FTK2

- **ndarray** owns: stream I/O, format handling, zero-copy, storage backends.
- **FTK2** owns: mesh extrusion, predicates, tracking/stitching, output writers.
- Cross-repo docs: ndarray [FTK2_INTEGRATION.md](docs/FTK2_INTEGRATION.md) ↔ FTK2 [NDARRAY_INTEGRATION.md](../ftk2/docs/NDARRAY_INTEGRATION.md).

**Last Updated**: 2026-12-20
**Current Version**: v0.0.3-alpha
