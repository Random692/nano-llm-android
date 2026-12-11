cmake_minimum_required(VERSION 3.22.1)
project("nanollm")

add_library(
    nanollm
    SHARED
    nano_llm_jni.c
)

target_compile_options(nanollm PRIVATE -O3 -ffast-math -Wall)

find_library(log-lib log)
target_link_libraries(nanollm ${log-lib} m)
