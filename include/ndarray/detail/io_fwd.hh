#ifndef _NDARRAY_DETAIL_IO_FWD_HH
#define _NDARRAY_DETAIL_IO_FWD_HH

// Lightweight forward declarations for optional I/O backends.
// Heavy headers (<adios2.h>, <hdf5.h>, <netcdf.h>, <vtk*.h>) are NOT
// included here; they are pulled only by src/ or by explicit
// include/ndarray/detail/io_headers.hh when NDARRAY_HAVE_* is set.
// This keeps compile firewall small for the common no-I/O path.

#include <ndarray/config.hh>

// MPI fwd (already in config.hh)
#if NDARRAY_HAVE_MPI
#include <mpi.h>
#endif

// ADIOS2 fwd
#if NDARRAY_HAVE_ADIOS2
namespace adios2 { class ADIOS; class IO; class Engine; template<typename T> class Variable; }
#endif

// HDF5 fwd
#if NDARRAY_HAVE_HDF5
using hid_t = int64_t; // matches H5I.h; lightweight alias, real header included in .cc
#endif

// VTK fwd
#if NDARRAY_HAVE_VTK
template <typename T> class vtkSmartPointer;
class vtkDataArray;
class vtkImageData;
class vtkUnstructuredGrid;
class vtkAbstractArray;
#endif

// NetCDF fwd: constants only, real header in io_headers.hh
#if NDARRAY_HAVE_NETCDF
// nc_type etc. will be included only in io_headers.hh
#endif

#endif
