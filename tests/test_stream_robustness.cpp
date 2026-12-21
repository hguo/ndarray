/**
 * Regression tests for stream/IO robustness (FTK2 workloads)
 * - bad synthetic configs produce clear error messages with hints
 * - missing variable / shape mismatch / empty stream paths
 * - format auto-detection via magic bytes
 */
#include <ndarray/ndarray_group_stream.hh>
#include <iostream>
#include <cassert>
#include <fstream>
#include <cstdio>
#if NDARRAY_HAVE_MPI
#include <mpi.h>
#endif

#define TEST_ASSERT(cond, msg) do { if(!(cond)){ std::cerr<<"FAILED: "<<msg<<" at "<<__FILE__<<":"<<__LINE__<<std::endl; return 1; } } while(0)
#define TEST_SECTION(name) std::cout<<"  Testing: "<<name<<std::endl

static void write_yaml(const std::string& path, const std::string& body){
  std::ofstream f(path);
  f<<body;
  f.close();
}
static bool contains(const std::string& hay, const std::string& needle){
  return hay.find(needle)!=std::string::npos;
}

int main(int argc, char** argv){
#if NDARRAY_HAVE_MPI
  MPI_Init(&argc,&argv);
#endif
  std::cout<<"=== Stream Robustness Regression Tests ==="<<std::endl;

  // Test 1: synthetic timesteps=0 should throw with hint
  {
    TEST_SECTION("synthetic timesteps=0 error message");
    write_yaml("test_rob_timesteps0.yaml",
      "stream:\n"
      "  name: test\n"
      "  substreams:\n"
      "    - name: woven\n"
      "      format: synthetic\n"
      "      dimensions: [16, 16]\n"
      "      timesteps: 0\n"
      "      vars:\n"
      "        - name: scalar\n"
      "          dtype: float32\n");
    try{
      ftk::stream s; s.parse_yaml("test_rob_timesteps0.yaml");
      std::cerr<<"FAILED: expected exception for timesteps=0"<<std::endl; return 1;
    } catch(const ftk::stream_error& e){
      std::string msg=e.what();
      std::cout<<"    caught: "<<msg<<std::endl;
      TEST_ASSERT(contains(msg,"timesteps") || contains(msg,"TIMESTEPS_ZERO") || contains(msg,"must be >0"),
        "error should mention timesteps");
      TEST_ASSERT(contains(msg,"Hint") || contains(msg,"hint") || contains(msg,"timesteps:"),
        "error should contain hint/suggested fix");
      std::cout<<"    PASSED"<<std::endl;
    } catch(const std::exception& e){
      std::cerr<<"FAILED wrong exception: "<<e.what()<<std::endl; return 1;
    }
    std::remove("test_rob_timesteps0.yaml");
  }

  // Test 2: synthetic missing dimensions should throw with hint
  {
    TEST_SECTION("synthetic missing dimensions error message");
    write_yaml("test_rob_nodims.yaml",
      "stream:\n"
      "  name: test\n"
      "  substreams:\n"
      "    - name: tornado\n"
      "      format: synthetic\n"
      "      timesteps: 5\n"
      "      vars:\n"
      "        - name: wind\n"
      "          dtype: float32\n");
    try{
      ftk::stream s; s.parse_yaml("test_rob_nodims.yaml");
      std::cerr<<"FAILED: expected exception for missing dimensions"<<std::endl; return 1;
    } catch(const ftk::stream_error& e){
      std::string msg=e.what();
      std::cout<<"    caught: "<<msg<<std::endl;
      TEST_ASSERT(contains(msg,"dimensions"), "should mention dimensions");
      TEST_ASSERT(contains(msg,"tornado") || contains(msg,"synthetic"), "should mention substream/type");
      std::cout<<"    PASSED"<<std::endl;
    } catch(const std::exception& e){
      std::cerr<<"FAILED wrong exception: "<<e.what()<<std::endl; return 1;
    }
    std::remove("test_rob_nodims.yaml");
  }

  // Test 3: tornado with 2D should report 3D requirement
  {
    TEST_SECTION("synthetic tornado 2D config error (expects 3D)");
    write_yaml("test_rob_tornado2d.yaml",
      "stream:\n"
      "  name: test\n"
      "  substreams:\n"
      "    - name: tornado\n"
      "      format: synthetic\n"
      "      dimensions: [16, 16]\n"
      "      timesteps: 5\n"
      "      vars:\n"
      "        - name: wind\n"
      "          dtype: float64\n");
    try{
      ftk::stream s; s.parse_yaml("test_rob_tornado2d.yaml");
      std::cerr<<"FAILED: expected exception for tornado 2D"<<std::endl; return 1;
    } catch(const ftk::stream_error& e){
      std::string msg=e.what();
      std::cout<<"    caught: "<<msg<<std::endl;
      TEST_ASSERT(contains(msg,"3D"), "should mention 3D requirement");
      TEST_ASSERT(contains(msg,"tornado"), "should mention tornado");
      std::cout<<"    PASSED"<<std::endl;
    }
    std::remove("test_rob_tornado2d.yaml");
  }

  // Test 4: double_gyre with 3D should report 2D requirement
  {
    TEST_SECTION("synthetic double_gyre 3D config error (expects 2D)");
    write_yaml("test_rob_gyre3d.yaml",
      "stream:\n"
      "  name: test\n"
      "  substreams:\n"
      "    - name: double_gyre\n"
      "      format: synthetic\n"
      "      dimensions: [16, 16, 16]\n"
      "      timesteps: 5\n"
      "      vars:\n"
      "        - name: vel\n"
      "          dtype: float64\n");
    try{
      ftk::stream s; s.parse_yaml("test_rob_gyre3d.yaml");
      std::cerr<<"FAILED: expected exception for double_gyre 3D"<<std::endl; return 1;
    } catch(const ftk::stream_error& e){
      std::string msg=e.what();
      std::cout<<"    caught: "<<msg<<std::endl;
      TEST_ASSERT(contains(msg,"2D"), "should mention 2D requirement");
      std::cout<<"    PASSED"<<std::endl;
    }
    std::remove("test_rob_gyre3d.yaml");
  }

  // Test 5: empty stream read should throw with hint
  {
    TEST_SECTION("empty stream read error message");
    write_yaml("test_rob_empty.yaml",
      "stream:\n"
      "  name: empty\n"
      "  substreams:\n"
      "    - name: woven\n"
      "      format: synthetic\n"
      "      dimensions: [8, 8]\n"
      "      timesteps: 0\n"
      "      vars:\n"
      "        - name: scalar\n"
      "          dtype: float32\n");
    bool parse_failed=false;
    try{ ftk::stream s; s.parse_yaml("test_rob_empty.yaml"); }
    catch(const ftk::stream_error&){ parse_failed=true; std::cout<<"    parse correctly failed for timesteps=0"<<std::endl; }
    // Also test read on truly empty stream (no substreams time-varying)
    // Create a yaml with only static substream -> total_timesteps 0
    write_yaml("test_rob_static_only.yaml",
      "stream:\n"
      "  name: static_only\n"
      "  substreams:\n"
      "    - name: woven\n"
      "      format: synthetic\n"
      "      dimensions: [8, 8]\n"
      "      timesteps: 1\n"
      "      static: true\n"
      "      vars:\n"
      "        - name: scalar\n"
      "          dtype: float32\n");
    try{
      ftk::stream s; s.parse_yaml("test_rob_static_only.yaml");
      TEST_ASSERT(s.total_timesteps()==0, "static-only should have 0 timesteps");
      auto g=s.read(0);
      std::cerr<<"FAILED: expected exception for empty stream read"<<std::endl; return 1;
    } catch(const ftk::stream_error& e){
      std::string msg=e.what();
      std::cout<<"    caught empty read: "<<msg<<std::endl;
      TEST_ASSERT(contains(msg,"empty") || contains(msg,"0 timesteps"), "should mention empty");
      std::cout<<"    PASSED"<<std::endl;
    }
    std::remove("test_rob_empty.yaml");
    std::remove("test_rob_static_only.yaml");
  }

#if NDARRAY_HAVE_NETCDF
  // Test 6: missing variable should include filename and hint
  {
    TEST_SECTION("NetCDF missing variable error with filename/hint");
    // create a NetCDF file with var 'temperature'
    int ncid, varid, dimids[3];
    const size_t nx=4, ny=4;
    nc_create("test_rob_nc.nc", NC_CLOBBER, &ncid);
    nc_def_dim(ncid, "time", NC_UNLIMITED, &dimids[0]);
    nc_def_dim(ncid, "y", ny, &dimids[1]);
    nc_def_dim(ncid, "x", nx, &dimids[2]);
    nc_def_var(ncid, "temperature", NC_FLOAT, 3, dimids, &varid);
    nc_enddef(ncid);
    {
      std::vector<float> data(nx*ny, 1.0f);
      size_t start[3]={0,0,0}, count[3]={1,ny,nx};
      nc_put_vara_float(ncid, varid, start, count, data.data());
    }
    nc_close(ncid);
    write_yaml("test_rob_missing_var.yaml",
      "stream:\n"
      "  name: test\n"
      "  substreams:\n"
      "    - name: nc_data\n"
      "      format: netcdf\n"
      "      filenames: [test_rob_nc.nc]\n"
      "      vars:\n"
      "        - name: pressure\n"
      "          dtype: float32\n");
    try{
      ftk::stream s; s.parse_yaml("test_rob_missing_var.yaml");
      auto g=s.read(0);
      std::cerr<<"FAILED: expected missing variable exception"<<std::endl; return 1;
    } catch(const ftk::stream_error& e){
      std::string msg=e.what();
      std::cout<<"    caught: "<<msg<<std::endl;
      TEST_ASSERT(contains(msg,"pressure") || contains(msg,"missing"), "should mention variable");
      TEST_ASSERT(contains(msg,"test_rob_nc.nc") || contains(msg,"filename"), "should mention filename");
      TEST_ASSERT(contains(msg,"Hint") || contains(msg,"hint") || contains(msg,"ncdump"), "should have hint");
      std::cout<<"    PASSED"<<std::endl;
    }
    std::remove("test_rob_nc.nc");
    std::remove("test_rob_missing_var.yaml");
  }

  // Test 7: format auto-detection fallback (netcdf via magic when extension ambiguous)
  {
    TEST_SECTION("format auto-detection via magic bytes (netcdf)");
    // reuse NetCDF file but rename to .dat (ambiguous)
    int ncid, varid, dimids[3];
    const size_t nx=4, ny=4;
    nc_create("test_rob_auto.dat", NC_CLOBBER, &ncid);
    nc_def_dim(ncid, "time", NC_UNLIMITED, &dimids[0]);
    nc_def_dim(ncid, "y", ny, &dimids[1]);
    nc_def_dim(ncid, "x", nx, &dimids[2]);
    nc_def_var(ncid, "scalar", NC_FLOAT, 3, dimids, &varid);
    nc_enddef(ncid);
    {
      std::vector<float> data(nx*ny, 2.0f);
      size_t start[3]={0,0,0}, count[3]={1,ny,nx};
      nc_put_vara_float(ncid, varid, start, count, data.data());
    }
    nc_close(ncid);
    write_yaml("test_rob_auto.yaml",
      "stream:\n"
      "  name: test\n"
      "  substreams:\n"
      "    - name: auto_nc\n"
      "      format: auto\n"
      "      filenames: [test_rob_auto.dat]\n"
      "      vars:\n"
      "        - name: scalar\n"
      "          dtype: float32\n");
    try{
      ftk::stream s; s.parse_yaml("test_rob_auto.yaml");
      TEST_ASSERT(s.total_timesteps()==1, "auto-detected netcdf should have 1 timestep");
      auto g=s.read(0);
      TEST_ASSERT(g->has("scalar"), "should have scalar after auto detection");
      std::cout<<"    auto-detected netcdf correctly, timesteps="<<s.total_timesteps()<<std::endl;
      std::cout<<"    PASSED"<<std::endl;
    } catch(const std::exception& e){
      std::cerr<<"FAILED auto detection: "<<e.what()<<std::endl; return 1;
    }
    std::remove("test_rob_auto.dat");
    std::remove("test_rob_auto.yaml");
  }
#endif

#if NDARRAY_HAVE_HDF5
  // Test 8: HDF5 auto-detection and missing variable harness
  {
    TEST_SECTION("format auto-detection via magic bytes (hdf5) and missing var hint");
    // create HDF5 file
    {
      hid_t fid = H5Fcreate("test_rob_auto_h5.dat", H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
      hsize_t dims[2]={4,4};
      hid_t sid = H5Screate_simple(2,dims,NULL);
      hid_t did = H5Dcreate2(fid,"mydata",H5T_IEEE_F64LE,sid,H5P_DEFAULT,H5P_DEFAULT,H5P_DEFAULT);
      std::vector<double> data(16, 3.14);
      H5Dwrite(did,H5T_NATIVE_DOUBLE,H5S_ALL,H5S_ALL,H5P_DEFAULT,data.data());
      H5Dclose(did); H5Sclose(sid); H5Fclose(fid);
    }
    write_yaml("test_rob_auto_h5.yaml",
      "stream:\n"
      "  name: test\n"
      "  substreams:\n"
      "    - name: auto_h5\n"
      "      format: auto\n"
      "      filenames: [test_rob_auto_h5.dat]\n"
      "      vars:\n"
      "        - name: mydata\n"
      "          dtype: float64\n");
    try{
      ftk::stream s; s.parse_yaml("test_rob_auto_h5.yaml");
      TEST_ASSERT(s.total_timesteps()==1, "auto h5 should have 1 timestep");
      auto g=s.read(0);
      TEST_ASSERT(g->has("mydata"), "auto hdf5 should have mydata");
      std::cout<<"    auto-detected hdf5 correctly"<<std::endl;
    } catch(const std::exception& e){
      std::cerr<<"FAILED h5 auto: "<<e.what()<<std::endl; return 1;
    }
    // Now test missing var hint for HDF5
    write_yaml("test_rob_missing_h5.yaml",
      "stream:\n"
      "  name: test\n"
      "  substreams:\n"
      "    - name: h5_data\n"
      "      format: h5\n"
      "      filenames: [test_rob_auto_h5.dat]\n"
      "      vars:\n"
      "        - name: no_such_var\n"
      "          dtype: float64\n");
    try{
      ftk::stream s; s.parse_yaml("test_rob_missing_h5.yaml");
      auto g=s.read(0);
      std::cerr<<"FAILED expected missing h5 var"<<std::endl; return 1;
    } catch(const ftk::stream_error& e){
      std::string msg=e.what();
      std::cout<<"    caught h5 missing: "<<msg<<std::endl;
      TEST_ASSERT(contains(msg,"no_such_var"), "should mention var name");
      TEST_ASSERT(contains(msg,"h5dump") || contains(msg,"Hint"), "should have hint");
      std::cout<<"    PASSED"<<std::endl;
    }
    std::remove("test_rob_auto_h5.dat");
    std::remove("test_rob_auto_h5.yaml");
    std::remove("test_rob_missing_h5.yaml");
  }
#endif

  std::cout<<"\n=== All Robustness Tests Passed ==="<<std::endl;
#if NDARRAY_HAVE_MPI
  // Workaround macOS OFI finalize bug: ignore error
  MPI_Errhandler_set(MPI_COMM_WORLD, MPI_ERRORS_RETURN);
  int ret = MPI_Finalize();
  if (ret != MPI_SUCCESS) {
    // bypass OFI poll failure on utun; exit cleanly
    _exit(0);
  }
#endif
  return 0;
}
