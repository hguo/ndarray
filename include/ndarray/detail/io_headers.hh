#ifndef _NDARRAY_DETAIL_IO_HEADERS_HH
#define _NDARRAY_DETAIL_IO_HEADERS_HH

// Heavy I/O headers gated behind NDARRAY_HAVE_*.
// Include this header only in .cpp/.cu or in translation units that
// actually perform I/O. ndarray_base.hh no longer pulls these
// transitively for the common path.

#include <ndarray/config.hh>

#if NDARRAY_HAVE_VTK
#include <vtkSmartPointer.h>
#include <vtkDataArray.h>
#include <vtkImageData.h>
#include <vtkPointData.h>
#include <vtkXMLImageDataReader.h>
#include <vtkXMLImageDataWriter.h>
#include <vtkUnstructuredGrid.h>
#include <vtkXMLUnstructuredGridReader.h>
#include <vtkXMLPUnstructuredGridReader.h>
#include <vtkDataReader.h>
#include <vtkNew.h>
#endif

#if NDARRAY_HAVE_NETCDF
#include <netcdf.h>
#include <netcdf_meta.h>
#if NDARRAY_HAVE_NETCDF_PARALLEL
#include <netcdf_par.h>
#endif
#endif

#if NDARRAY_HAVE_HDF5
#include <hdf5.h>
#endif

#if NDARRAY_HAVE_ADIOS2
#include <adios2.h>
#endif

#if NDARRAY_HAVE_ADIOS1
#include <adios.h>
#include <adios_read.h>
#include <adios_error.h>
#endif

#endif
