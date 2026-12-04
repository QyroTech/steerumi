cmake_minimum_required(VERSION 3.22.1)

project(stream_native)

# Native part of the streaming pipeline: the 224² pad + scale + RGB→YUV transform.
# Loaded from Kotlin by NativeScaler via System.loadLibrary("stream_native").
add_library(
    stream_native
    SHARED
    stream_scale.cpp
)

find_library(log-lib log)

target_link_libraries(
    stream_native
    ${log-lib}
)
