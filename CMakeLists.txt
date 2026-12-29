cmake_minimum_required(VERSION 3.22)
project(cybr_grass LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(CYBR_GRASS_BUILD_CUDA "Build CUDA aerial renderer and PBD canopy solver" ON)

add_executable(cybr_grass_camera cuda/camera.cpp)
set_target_properties(cybr_grass_camera PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

if(CYBR_GRASS_BUILD_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            set(CMAKE_CUDA_ARCHITECTURES 89)
        endif()

        function(add_grass_cuda_target TARGET_NAME SOURCE_FILE)
            add_executable(${TARGET_NAME} ${SOURCE_FILE})
            target_include_directories(${TARGET_NAME} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/cuda")
            target_compile_options(${TARGET_NAME} PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>
            )
            set_target_properties(${TARGET_NAME} PROPERTIES
                RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
            )
        endfunction()

        add_grass_cuda_target(cybr_grass_sward cuda/sward.cu)

        add_grass_cuda_target(cybr_grass_crosswind cuda/sward.cu)
        target_compile_definitions(cybr_grass_crosswind PRIVATE CROSSWIND)

        add_grass_cuda_target(cybr_grass_shock cuda/sward.cu)
        target_compile_definitions(cybr_grass_shock PRIVATE CROSSWIND SHOCK)

        add_grass_cuda_target(cybr_grass_fold cuda/sward.cu)
        target_compile_definitions(cybr_grass_fold PRIVATE CROSSWIND FOLD)

        add_grass_cuda_target(cybr_grass_pbd cuda/canopy_pbd.cu)
    else()
        message(WARNING "CUDA compiler not found; building cybr_grass_camera only.")
    endif()
endif()
