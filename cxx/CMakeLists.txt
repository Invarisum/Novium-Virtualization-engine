cmake_minimum_required(VERSION 3.16)
project(novium_virt_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(${CMAKE_SOURCE_DIR}/include)

add_library(novium_virt_cpp STATIC
  nve_dma.cc
  nve_kvcache.cc
)

target_include_directories(novium_virt_cpp PUBLIC ${CMAKE_SOURCE_DIR}/include)
