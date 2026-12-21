#ifndef _NDARRAY_NDARRAY_GROUP_STREAM_HH
#define _NDARRAY_NDARRAY_GROUP_STREAM_HH

/**
 * @file ndarray_group_stream.hh
 * @brief Unified header for time-varying scientific data streams
 *
 * This is a convenience header that includes all stream-related functionality.
 * For faster compilation, you can include only the specific format headers you need:
 *
 * - ndarray_stream.hh - Core stream classes
 * - ndarray_stream_netcdf.hh - NetCDF support
 * - ndarray_stream_hdf5.hh - HDF5 support
 * - ndarray_stream_adios2.hh - ADIOS2 support
 * - ndarray_stream_vtk.hh - VTK support
 * - ndarray_stream_binary.hh - Binary file support
 * - ndarray_stream_synthetic.hh - Synthetic data generation
 */

#include <ndarray/config.hh>

#if NDARRAY_HAVE_YAML

// Core stream classes
#include <ndarray/ndarray_stream.hh>

// Format-specific substreams
#include <ndarray/ndarray_stream_synthetic.hh>
#include <ndarray/ndarray_stream_binary.hh>

#if NDARRAY_HAVE_NETCDF
#include <ndarray/ndarray_stream_netcdf.hh>
#endif

#if NDARRAY_HAVE_HDF5
#include <ndarray/ndarray_stream_hdf5.hh>
#endif

#if NDARRAY_HAVE_ADIOS2
#include <ndarray/ndarray_stream_adios2.hh>
#endif

#if NDARRAY_HAVE_VTK
#include <ndarray/ndarray_stream_vtk.hh>
#endif

namespace ftk {

/**
 * @brief Create substream from YAML configuration
 *
 * Factory function that creates the appropriate substream type based on
 * the "format" field in the YAML configuration.
 *
 * Supported formats:
 * - "synthetic" - Synthetic data generation
 *   - name: "woven" - 2D woven pattern
 *   - name: "moving_extremum" / "moving_maximum" / "moving_minimum" - Moving critical point
 *   - name: "double_gyre" - 2D double gyre flow
 *   - name: "merger" - 2D merging blobs
 *   - name: "moving_ramp" - Moving linear ramp
 *   - name: "tornado" - 3D tornado flow
 * - "binary" - Raw binary files
 * - "netcdf" - NetCDF files (requires NDARRAY_HAVE_NETCDF)
 * - "h5" - HDF5 files (requires NDARRAY_HAVE_HDF5)
 * - "adios2" - ADIOS2 BP files (requires NDARRAY_HAVE_ADIOS2)
 * - "vti" - VTK ImageData files (requires NDARRAY_HAVE_VTK)
 * - "vtu_resample" - VTU resampled to regular grid (requires NDARRAY_HAVE_VTK)
 * - "vti_output" - VTI output (requires NDARRAY_HAVE_VTK)
 */
template <typename StoragePolicy>
inline void stream<StoragePolicy>::new_substream_from_yaml(YAML::Node y)
{
  std::shared_ptr<substream<StoragePolicy>> sub;

  std::string name;
  if (auto yname = y["name"])
    name = yname.as<std::string>();

  std::string format;
  bool is_auto_format = false;
  if (auto yformat = y["format"]) {
    format = yformat.as<std::string>();
    if (format == "auto" || format == "autodetect") is_auto_format = true;
  }

  auto create_sub_by_format = [&](const std::string& fmt) -> std::shared_ptr<substream<StoragePolicy>> {
    std::shared_ptr<substream<StoragePolicy>> s;
    if (fmt == "synthetic") {
      if (name == "woven")
        s.reset(new substream_synthetic_woven<StoragePolicy>(*this));
      else if (name == "moving_extremum" || name == "moving_maximum" || name == "moving_minimum")
        s.reset(new substream_synthetic_moving_extremum<StoragePolicy>(*this));
      else if (name == "double_gyre")
        s.reset(new substream_synthetic_double_gyre<StoragePolicy>(*this));
      else if (name == "merger")
        s.reset(new substream_synthetic_merger<StoragePolicy>(*this));
      else if (name == "moving_ramp")
        s.reset(new substream_synthetic_moving_ramp<StoragePolicy>(*this));
      else if (name == "tornado")
        s.reset(new substream_synthetic_tornado<StoragePolicy>(*this));
      else
        throw stream_error(ERR_STREAM_SYNTHETIC_CONFIG,
          "Unknown synthetic stream name '" + name + "' in substream '" + name + "'. "
          "Supported: woven, moving_extremum/moving_maximum/moving_minimum, double_gyre, merger, moving_ramp, tornado. "
          "Hint: check 'name:' field matches one of the above.");
    }
    else if (fmt == "binary")
      s.reset(new substream_binary<StoragePolicy>(*this));
    else if (fmt == "netcdf") {
#if NDARRAY_HAVE_NETCDF
      s.reset(new substream_netcdf<StoragePolicy>(*this));
#else
      throw feature_not_available(ERR_NOT_BUILT_WITH_NETCDF,
        "NetCDF support not enabled (NDARRAY_HAVE_NETCDF=0) but substream '" + name + "' requests format 'netcdf'. Hint: rebuild with -DNDARRAY_USE_NETCDF=ON.");
#endif
    }
    else if (fmt == "h5") {
#if NDARRAY_HAVE_HDF5
      s.reset(new substream_h5<StoragePolicy>(*this));
#else
      throw feature_not_available(ERR_NOT_BUILT_WITH_HDF5,
        "HDF5 support not enabled (NDARRAY_HAVE_HDF5=0) but substream '" + name + "' requests format 'h5'. Hint: rebuild with -DNDARRAY_USE_HDF5=ON.");
#endif
    }
    else if (fmt == "adios2") {
#if NDARRAY_HAVE_ADIOS2
      s.reset(new substream_adios2<StoragePolicy>(*this));
#else
      throw feature_not_available(ERR_NOT_BUILT_WITH_ADIOS2, "ADIOS2 support not enabled in this build. Substream '" + name + "' requests format 'adios2'. Hint: rebuild with -DNDARRAY_USE_ADIOS2=ON.");
#endif
    }
    else if (fmt == "vti" || fmt == "vtu_resample" || fmt == "vti_output") {
#if NDARRAY_HAVE_VTK
      if (fmt == "vti")
        s.reset(new substream_vti<StoragePolicy>(*this));
      else if (fmt == "vtu_resample")
        s.reset(new substream_vtu_resample<StoragePolicy>(*this));
      else if (fmt == "vti_output")
        s.reset(new substream_vti_o<StoragePolicy>(*this));
#else
      throw feature_not_available(ERR_NOT_BUILT_WITH_VTK, "VTK support not enabled but substream '" + name + "' requests format '" + fmt + "'. Hint: rebuild with -DNDARRAY_USE_VTK=ON.");
#endif
    }
    else
      throw stream_error(ERR_STREAM_FORMAT,
        "Unknown stream format: '" + fmt + "' in substream '" + name + "'. Supported: synthetic, binary, netcdf, h5, adios2, vti, vtu_resample, vti_output, auto. Hint: check 'format:' spelling.");
    return s;
  };

  if (!is_auto_format && !format.empty()) {
    sub = create_sub_by_format(format);
  } else if (format.empty()) {
    throw stream_error(ERR_STREAM_FORMAT, "Missing 'format:' field in substream '" + name + "'. Hint: add format: synthetic|netcdf|h5|binary|adios2|vti|vtu_resample|auto.");
  }
  // for auto format, sub stays null until filenames collected and magic detected

  // Temporarily store filename pattern(s) if auto, else use sub's fields
  std::vector<std::string> tmp_filenames;
  std::string tmp_pattern;

  auto collect_filenames_into = [&](std::vector<std::string>& out, std::string& pattern_out) {
    if (auto yfilenames = y["filenames"]) {
      if (yfilenames.IsScalar()) {
        pattern_out = path_prefix.empty() ? yfilenames.as<std::string>() : path_prefix + "/" + yfilenames.as<std::string>();
        out = glob(pattern_out);
        fprintf(stderr, "input substream '%s', filename_pattern=%s, found %zu files.\n",
            name.c_str(), pattern_out.c_str(), out.size());
      } else if (yfilenames.IsSequence()) {
        for (auto i = 0; i < yfilenames.size(); i ++) {
          const std::string mypattern = path_prefix.empty() ? yfilenames[i].as<std::string>() :
            path_prefix + "/" + yfilenames[i].as<std::string>();
          if (pattern_out.empty()) pattern_out = mypattern;
          const auto filenames = glob(mypattern);
          out.insert(out.end(), filenames.begin(), filenames.end());
          fprintf(stderr, "input substream '%s', found %zu files.\n",
              name.c_str(), out.size());
        }
      }
    }
  };

  if (is_auto_format) {
    collect_filenames_into(tmp_filenames, tmp_pattern);
    // Detect format via magic bytes on first file (or extension fallback)
    std::string detected_format;
    if (!tmp_filenames.empty()) {
      int ext = detect_format_via_magic(tmp_filenames[0]);
      if (ext == FILE_EXT_NETCDF) detected_format = "netcdf";
      else if (ext == FILE_EXT_HDF5) detected_format = "h5";
      else {
        // fallback to extension
        int ext2 = file_extension(tmp_filenames[0]);
        if (ext2 == FILE_EXT_NETCDF) detected_format = "netcdf";
        else if (ext2 == FILE_EXT_HDF5) detected_format = "h5";
        else if (ext2 == FILE_EXT_BIN) detected_format = "binary";
        else if (ext2 == FILE_EXT_BP) detected_format = "adios2";
        else if (ext2 == FILE_EXT_VTI) detected_format = "vti";
        else if (ext2 == FILE_EXT_VTU || ext2 == FILE_EXT_PVTU) detected_format = "vtu_resample";
        else detected_format = "netcdf"; // default guess
      }
      fprintf(stderr, "[ndarray] auto-detected format '%s' for substream '%s' via magic bytes (file: %s)\n",
        detected_format.c_str(), name.c_str(), tmp_filenames[0].c_str());
    } else {
      throw stream_error(ERR_STREAM_EMPTY,
        "Auto-detection failed for substream '" + name + "': no files matched pattern '" + tmp_pattern + "'. Hint: check filenames / path_prefix.");
    }
    sub = create_sub_by_format(detected_format);
    format = detected_format;
    sub->filenames = tmp_filenames;
    sub->filename_pattern = tmp_pattern;
  }

  sub->name = name;

  if (auto yvars = y["vars"]) {
    for (auto i = 0; i < yvars.size(); i ++) {
      variable var;
      var.parse_yaml(yvars[i]);
#if NDARRAY_HAVE_MPI
      if (this->variable_dist_types.count(var.name)) {
        var.dist_type = this->variable_dist_types[var.name];
      }
      if (this->variable_decompositions.count(var.name)) {
        var.has_custom_decomposition = true;
        var.custom_decomp = this->variable_decompositions[var.name];
      }
#endif
      sub->variables.push_back(var);
    }
  }

  if (!is_auto_format) {
    if (auto yfilenames = y["filenames"]) {
      if (yfilenames.IsScalar()) {
        sub->filename_pattern = path_prefix.empty() ? yfilenames.as<std::string>() :
          path_prefix + "/" + yfilenames.as<std::string>();
        if (sub->direction() == SUBSTREAM_DIR_INPUT) {
          sub->filenames = glob(sub->filename_pattern);
          fprintf(stderr, "input substream '%s', filename_pattern=%s, found %zu files.\n",
              sub->name.c_str(), sub->filename_pattern.c_str(), sub->filenames.size());
        }
      }
      else if (yfilenames.IsSequence()) {
        for (auto i = 0; i < yfilenames.size(); i ++) {
          const std::string mypattern = path_prefix.empty() ? yfilenames[i].as<std::string>() :
            path_prefix + "/" + yfilenames[i].as<std::string>();
          if (sub->direction() == SUBSTREAM_DIR_INPUT) {
            const auto filenames = glob(mypattern);
            sub->filenames.insert(sub->filenames.end(), filenames.begin(), filenames.end());
          }
          fprintf(stderr, "input substream '%s', found %zu files.\n",
              sub->name.c_str(), sub->filenames.size());
        }
      }
    }
    // For file-based formats, if extension mismatches magic, warn and suggest
    if (!sub->filenames.empty() && (format=="netcdf" || format=="h5")) {
      int detected = detect_format_via_magic(sub->filenames[0]);
      int requested = (format=="netcdf"? FILE_EXT_NETCDF : FILE_EXT_HDF5);
      if (detected != FILE_EXT_NULL && detected != requested) {
        std::string hint = suggest_fix_for_format_mismatch(detected, requested, sub->filenames[0]);
        if (!hint.empty()) warn(hint);
      }
    }
  }

  if (auto yopt = y["optional"])
    sub->is_optional = yopt.as<bool>();

  if (auto yenabled = y["enabled"])
    sub->is_enabled = yenabled.as<bool>();

  if (auto ystatic = y["static"])
    sub->is_static = ystatic.as<bool>();

  if (sub->require_input_files() && sub->filenames.empty()) {
    const std::string msg = "cannot find any files associated with substream " + sub->name + ", pattern=" + sub->filename_pattern
      + ". Hint: check 'filenames:' path, 'path_prefix:' (" + this->path_prefix + "), and that files exist (use ls/glob). "
      + "If files are intentionally missing, set 'optional: true'.";
    if (sub->is_optional) {
      warn(msg);
      sub->is_enabled = false;
    } else
      throw stream_error(ERR_STREAM_EMPTY, msg);
  }

  if (auto ydimensions = y["dimensions"]) {
      for (auto i = 0; i < ydimensions.size(); i ++)
        sub->dimensions.push_back(ydimensions[i].as<int>());
      for (auto &var : sub->variables)
        var.dimensions = this->dimensions;
  }

  if (this->has_dimensions()) {
    warn("Overriding substream's dimensions with the stream's dimensions");
    sub->dimensions = this->dimensions;
    for (auto &var : sub->variables)
      var.dimensions = this->dimensions;
  }

  // Validate timesteps not zero for non-static if already known (synthetic will validate further)
  // File-based will be validated after initialize (NetCDF may have 0 if no unlimited dim)

  if (sub->is_enabled)
    sub->initialize(y);

  // Post-initialize validation: non-static substream should have >0 timesteps
  if (sub->is_enabled && !sub->is_static && sub->total_timesteps == 0) {
    std::string msg = "Substream '" + sub->name + "' (format '" + format + "') has total_timesteps==0 after initialization. ";
    if (format=="netcdf") msg += "NetCDF files have no unlimited dimension or length 0. Hint: check ncdump -h for UNLIMITED dim, ensure data was written.";
    else if (format=="h5") msg += "HDF5 total_timesteps = files * timesteps_per_file = 0. Hint: check filenames matched and timesteps_per_file >0.";
    else if (format=="synthetic") msg += "Synthetic timesteps is 0. Hint: set timesteps: N with N>=1.";
    else msg += "Hint: check substream config (dimensions, timesteps, filenames).";
    if (sub->is_optional) { warn(msg); sub->is_enabled=false; }
    else throw stream_error(ERR_STREAM_TIMESTEPS_ZERO, msg);
  }

  substreams.push_back(sub);
}


} // namespace ftk

#endif // NDARRAY_HAVE_YAML

// =============================================================================
// Distributed Memory Support (when MPI is enabled)
// =============================================================================
//
// Distributed memory functionality is implemented directly in ndarray.hh
// through the ndarray::set_distributed() API. No separate distributed_ndarray
// class is needed.

#endif // _NDARRAY_NDARRAY_GROUP_STREAM_HH
