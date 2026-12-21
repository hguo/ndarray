# FTK2 Integration Guide for ndarray

**Last updated**: 2026-12-20
**Companion doc**: [FTK2 `docs/NDARRAY_INTEGRATION.md`](../../ftk2/docs/NDARRAY_INTEGRATION.md) (FTK2-side architecture, 5-layer plan)

This guide explains how FTK2 consumes ndarray — stream YAML, synthetic formats, VTU patterns, and zero-copy — with **copy-pastable YAML snippets** that match `ftk2/examples/output_*.yaml` and `exact_pv_highlevel.yaml`.

---

## 1. How FTK2 uses ndarray

```
YAML (stream:) ──► ftk::stream::parse_yaml() ──► stream.read(t) ──► ndarray_group
                                                                    │
                                              get_ref<T>(key) ──────┤ zero-copy
                                                                    │
                                              FTK2 FeatureTracker ──┘
                                                ├── preprocess (scalar→gradient, paired→concat)
                                                ├── SimplicialEngine (extruded mesh)
                                                └── OutputWriter (vtp/vtu/json/text/binary/hdf5)
```

- **ndarray owns**: I/O, format dispatch, time stitching, `get_ref()` zero-copy, storage backends.
- **FTK2 owns**: mesh extrusion, predicates (CP/levelset/fiber/ExactPV/TDGL), stitching, writers.
- **Contract**: FTK2 never handles file formats directly — it calls `stream.read(t)` and `g->get_ref<T>(name)`.

---

## 2. Stream YAML — the common shape

Every FTK2 high-level YAML has this structure:

```yaml
tracking:
  feature: <critical_points|levelsets|fibers|exact_parallel_vectors|...>
  dimension: <2|3>          # optional if auto-derived from data (high-level API)
  input:   { type, variables/field_type/vector_u/vector_v }
  data:    { source: stream, stream: { substreams: [...] } }
  mesh:    { type: regular|unstructured, ... }
  execution: { backend: cpu|cuda, precision: float|double }
  output:  { filename, format, ... }
```

The `data.stream` block is **ndarray's stream YAML** inlined. FTK2 forwards it to `ftk::stream::parse_yaml()`. Reference: `ndarray_stream.hh`, `ndarray_group_stream.hh`, `GETTING_STARTED.md#Working with Time Series`.

### Minimal synthetic stream (scalar → gradient → critical points)

Adapted from `ftk2/examples/output_vtp.yaml` and `critical_point_scalar.yaml`:

```yaml
# Synthetic scalar stitched as a time series via ndarray stream
data:
  source: stream
  stream:
    substreams:
      - name: woven
        format: synthetic
        dimensions: [16, 16]   # spatial dims; time comes from timesteps
        timesteps: 5
        delta: 0.25             # woven pattern speed
        vars:
          - name: scalar
            dtype: float64
```

Full FTK2 wrapper (copy-pastable):

```yaml
# examples/output_vtp.yaml pattern — VTP output with statistics sidecar
tracking:
  feature: critical_points
  dimension: 2
  input:
    type: scalar
    variables: [scalar]
    field_type: gradient        # FTK2 computes ∇scalar via finite differences
  data:
    source: stream
    stream:
      substreams:
        - name: woven
          format: synthetic
          dimensions: [16, 16]
          timesteps: 5
          delta: 0.25
          vars:
            - name: scalar
              dtype: float64
  mesh:
    type: regular
  execution:
    backend: cpu
    precision: double
  output:
    filename: /tmp/ftk2_output.vtp
    format: vtp
    statistics: /tmp/ftk2_output_stats.json
```

### ExactPV high-level (paired vectors → 6-component concat)

Adapted from `ftk2/examples/exact_pv_highlevel.yaml`:

```yaml
# ExactPV: two vector fields U and V, predicate is V×W = 0 (exact integer SoS)
tracking:
  feature: exact_parallel_vectors   # aliases: exact_pv, epv, parallel_vectors
  dimension: 3
  input:
    type: paired_vectors
    vector_u: velocity      # first field — 3 components
    vector_v: vorticity     # second field — 3 components (e.g. ω = ∇×v)
  data:
    source: stream
    stream:
      dimensions: [16, 16, 16]
      substreams:
        - name: pv_fields
          format: synthetic
          synthetic:
            name: tornado   # produces velocity; vorticity derived analytically
            n_timesteps: 3
          vars:
            - name: velocity
              components: [v0, v1, v2]
            - name: vorticity
              components: [w0, w1, w2]
  mesh:
    type: regular
  execution:
    backend: cpu
    precision: double
  output:
    type: traced
    format: vtp
    filename: exactpv_highlevel_results.vtp
    statistics: exactpv_highlevel_stats.json
```

FTK2 internally concatenates `[3,nx,ny,nz,nt] × 2 → [6,nx,ny,nz,nt]` (`uv`) and dispatches `ExactPVPredicate<T>`.

### Sliced / JSON / text outputs (same stream, different writer)

```yaml
# Sliced — one file per timestep (matches ftk2/examples/output_sliced.yaml)
output:
  type: sliced
  filename: /tmp/ftk2_slice-%04d.vtp   # %04d expanded per timestep
  format: vtp

# JSON (matches output_json.yaml)
output:
  filename: /tmp/ftk2_output.json
  format: json
  statistics: /tmp/ftk2_output_stats.json

# Text/CSV (matches output_text.yaml)
output:
  filename: /tmp/ftk2_output.txt
  format: text
```

---

## 3. Synthetic formats (ndarray `format: synthetic`)

ndarray provides these `synthetic.name` values (see `SYNTHETIC_STREAMS_SUMMARY.md` and `ndarray_stream_synthetic.hh`):

| `synthetic.name` | FTK2 feature | Dimensions |
|-------------------|--------------|------------|
| `woven` | critical points via gradient (scalar) | 2D scalar |
| `moving_extremum` / `moving_maximum` / `moving_minimum` | critical points | 2D/3D scalar |
| `merger` | levelsets / critical points | 2D scalar |
| `double_gyre` | critical points / FTLE | 2D vector |
| `moving_ramp` / `moving_dual_ramp` | levelsets | 3D scalar |
| `tornado` / `abc_flow` | critical points / ExactPV | 3D vector |

YAML shape for synthetic substreams:

```yaml
substreams:
  - name: my_data
    format: synthetic
    synthetic:
      name: tornado          # or woven, double_gyre, etc.
      n_timesteps: 10        # total timesteps
      # name-specific params: delta, scaling_factor, etc.
    dimensions: [32, 32, 32] # spatial lattice
    vars:
      - name: velocity
        components: [u, v, w]
```

---

## 4. VTU time series

### VTU resampled to regular grid (done)

Uses ndarray `substream_vtu_resample` (requires `NDARRAY_HAVE_VTK`).

```yaml
# Regular-grid tracking from VTU via resampling (matches FTK2 NDARRAY_INTEGRATION.md § Layer 3)
data:
  source: stream
  stream:
    substreams:
      - name: flow
        format: vtu_resample
        filenames: "flow_*.vtu"        # glob
        resample_dims: [128, 128, 64]   # target regular dims
        vars:
          - name: velocity
            components: [u, v, w]

mesh:
  type: regular   # resampled dims become the mesh
```

### Native unstructured VTU (next — not yet in ndarray)

```yaml
# Intended shape for native VTU without resampling (FTK2 extracts connectivity)
substreams:
  - name: vtu_series
    format: vtu
    filenames: "data/simulation_t*.vtu"
    vars:
      - name: velocity
        components: [velocity_x, velocity_y, velocity_z]
        vtu_name: Velocity
mesh:
  type: unstructured
  mesh_file: data/base_mesh.vtu   # optional; else from first VTU
```

See `ROADMAP.md` § VTU Time Series for status and `ftk2/examples/unstructured_vtu_series.yaml`.

---

## 5. Format auto-detection

ndarray's `util.hh:file_extension()` probes extensions; `ndarray_stream.hh` handles per-format dispatch. `format: auto` is supported in `file_extension(filename, format)`:

```cpp
// util.hh
if (format == "auto" || format.empty())
  return file_extension(filename); // probe by extension
```

In stream YAML, `format:` is currently per-substream. Stream-level `format: auto` (infer from `filenames:` globs) is a planned convenience — FTK2 YAML unchanged.

For file I/O outside streams, ndarray auto-detects via extension and serial/parallel probe (`read_netcdf_auto`, `PHASE3_IO_AUTO_DETECTION.md`).

---

## 6. Zero-copy via `get_ref()`

FTK2 hot loops use `get_ref()` — no allocation, no copy.

```cpp
#include <ndarray/ndarray_group_stream.hh>

ftk::stream s;
s.parse_yaml("config.yaml");

for (int t = 0; t < s.total_timesteps() - 1; t++) {
  auto g0 = s.read(t);
  auto g1 = s.read(t + 1);

  // Zero-copy — const reference into the group's storage
  const auto& u0 = g0->get_ref<float>("velocity");
  const auto& u1 = g1->get_ref<float>("velocity");

  // FTK2 feeds the extruded slab; no copy of field data
  engine.feed(slab_mesh, {&u0, &u1});
}

// For writes, use set():
// g->set("temperature", arr);  // group owns arr

// Optional variables — check first:
// if (g->has("optional_var"))
//   const auto& v = g->get_ref<double>("optional_var");
```

**Rules**:
- `get_ref<T>(key)` throws `std::runtime_error` if key absent — guard with `has(key)` or `is_optional` in YAML.
- `get<T>(key)` / `get_arr<T>(key)` copy — avoid in hot loops.
- Single `stream.read(t)` holds only timestep `t`'s data; FTK2's `StreamingDataLoader` keeps 2 timesteps for O(N_spatial) memory.

See `ZERO_COPY_OPTIMIZATION.md` and `VECTOR_CONVERSION.md` for benchmarks and migration.

---

## 7. Variable aliasing

Handle datasets that use different names for the same quantity:

```yaml
vars:
  - name: temperature
    possible_names: [temperature, temp, T]   # tried in order
    nc_name: temp                            # NetCDF-specific alias
    h5_name: temperature                     # HDF5-specific alias
  - name: velocity
    name_patterns: ["time*_avg_velocity"]    # wildcard
```

Defined in `ndarray_stream.hh:variable::parse_yaml`.

---

## 8. Cross-repo doc map

| Topic | ndarray doc | FTK2 doc |
|-------|-------------|----------|
| Stream YAML reference | `ndarray_stream.hh` header + `GETTING_STARTED.md` | `NDARRAY_INTEGRATION.md` Layers 2-3 |
| Synthetic catalog | `SYNTHETIC_STREAMS_SUMMARY.md` + `yaml_exampls/` | `NDARRAY_INTEGRATION.md` Phase 1 |
| VTU / VTK | `ROADMAP.md` § VTU, `ndarray_stream_vtk.hh` | `NDARRAY_INTEGRATION.md` Layer 3, `unstructured_vtu_series.yaml` |
| Zero-copy | `ZERO_COPY_OPTIMIZATION.md`, `VECTOR_CONVERSION.md` | `NDARRAY_INTEGRATION.md` § Memory |
| Streaming / stitching | `TIME_DIMENSION.md`, `ROADMAP.md` § Streaming | `STREAMING_EXECUTION.md`, `HIGH_LEVEL_API_PROGRESS.md` |
| Format detection | `util.hh`, `archive/PHASE3_IO_AUTO_DETECTION.md` | `NDARRAY_INTEGRATION.md` § Config |
| Storage backends | `STORAGE_BACKENDS.md`, `storage_mdspan.hh` | — |

---

## 9. Quick checklist for FTK2 users

- [ ] Start from one of the three YAML snippets in §2 (or `ftk2/examples/*.yaml`).
- [ ] Set `format: synthetic` for testing, then swap to `netcdf`/`h5`/`adios2`/`vtu_resample` with `filenames:`.
- [ ] Use `get_ref()` in any custom C++ that reads from `stream.read(t)`.
- [ ] For VTU resampling, set `resample_dims` and `type: regular` mesh.
- [ ] For large runs, use FTK2 streaming mode (`execute_streaming()`) — 2 timesteps in memory.

*Questions? File issues at `github.com/hguo/ndarray` (ndarray I/O) or `github.com/hguo/ftk2` (tracking logic).*
