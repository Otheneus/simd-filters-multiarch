set(CMAKE_SYSTEM_NAME Linux)
set(CMAKE_SYSTEM_PROCESSOR riscv64)
set(CMAKE_C_COMPILER riscv64-linux-gnu-gcc-14)    # GCC >= 14 for the RVV 1.0 intrinsics
set(CMAKE_CXX_COMPILER riscv64-linux-gnu-g++-14)
# QEMU CPU with the V extension; vector length is configurable to test the VLA code paths:
#   cmake -DSIF_QEMU_RISCV_CPU=rv64,v=true,vext_spec=v1.0,vlen=128 ...    (or v=false for a non-vector CPU)
if(NOT DEFINED SIF_QEMU_RISCV_CPU)
  set(SIF_QEMU_RISCV_CPU "rv64,v=true,vext_spec=v1.0,vlen=256")
endif()
set(CMAKE_CROSSCOMPILING_EMULATOR qemu-riscv64 -cpu ${SIF_QEMU_RISCV_CPU} -L /usr/riscv64-linux-gnu)
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
