cmake_minimum_required(VERSION 3.29)
project(nvbit_summary LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)
include("${CMAKE_CURRENT_SOURCE_DIR}/../.sota_src/nvbit_1.8.2/tools/cmake/NVBitTool.cmake")
add_nvbit_tool(nvbit_summary)
nvbit_add_tool_kernel(nvbit_summary
  SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/tool_func/flush_channel.cu"
  MAIN_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/nvbit_summary.cu"
  BIN2C_NAME flush_channel_bin)
