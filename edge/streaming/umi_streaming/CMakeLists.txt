cmake_minimum_required(VERSION 3.16)
project(umi_stream LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(umi_stream STATIC
    src/umi_dagger_batch.cpp
    src/umi_dagger_sample_ring.cpp
    src/umi_dagger_sendq.cpp
    src/umi_dagger_224.cpp
    src/umi_dagger_cloud_ws.cpp
    src/umi_dagger_stream.cpp
)

target_include_directories(umi_stream PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include/umi/stream
)

target_compile_options(umi_stream PRIVATE -Wall -Wextra)

find_package(Threads REQUIRED)
find_package(OpenSSL REQUIRED)
target_link_libraries(umi_stream PUBLIC Threads::Threads OpenSSL::SSL OpenSSL::Crypto)

find_package(PkgConfig QUIET)
if (PkgConfig_FOUND)
    pkg_check_modules(GST QUIET IMPORTED_TARGET gstreamer-1.0 gstreamer-app-1.0)
endif()

if (GST_FOUND)
    target_compile_definitions(umi_stream PRIVATE UMI_HAVE_GSTREAMER=1)
    target_link_libraries(umi_stream PUBLIC PkgConfig::GST)
    message(STATUS "GStreamer found: 224x224 encoding enabled")
else()
    message(WARNING "GStreamer not found: 224x224 encoding disabled (stub). "
                    "Install gstreamer1.0-dev and gstreamer1.0-plugins-base1.0-dev, "
                    "plus the Rockchip MPP plugin for mpph264enc.")
endif()
