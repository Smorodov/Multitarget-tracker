cmake_minimum_required(VERSION 3.16)

project(MTTracking VERSION 2.0.0)

set_property(GLOBAL PROPERTY USE_FOLDERS ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# Build options (roadmap M20-M22)
# ---------------------------------------------------------------------------
option(MT_NATIVE "Tune the build for the build machine CPU (-march=native / /arch:AVX2). OFF keeps Release portable" OFF)
if (MSVC)
    option(MT_SHARED "Build mtracking/mdetection as shared libraries" OFF)
else()
    option(MT_SHARED "Build mtracking/mdetection as shared libraries" ON)
endif()

if (MT_SHARED)
    set(MT_LIBRARY_TYPE SHARED)
else()
    set(MT_LIBRARY_TYPE STATIC)
endif()

# MT_SHARED: public symbols are exported explicitly with MT_API
# (MT_SHARED_EXPORTS for the library targets, MT_SHARED for consumers);
# CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS is no longer used (roadmap M2, 2.0).

find_package(Threads REQUIRED)
find_package(OpenMP)

# ---------------------------------------------------------------------------
# Compiler flags: append, never wipe or FORCE user-provided flags (roadmap M20).
# ---------------------------------------------------------------------------
if (CMAKE_COMPILER_IS_GNUCXX)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -pedantic-errors")
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -g")
    if (MT_NATIVE)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=native -mtune=native -funroll-loops")
    endif()
elseif (MSVC)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /EHsc /W4 /utf-8")
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} /fp:fast")
    if (MT_NATIVE)
        set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} /arch:AVX2")
    endif()

    add_definitions(-D_USE_MATH_DEFINES -DNOMINMAX)
endif()

# ---------------------------------------------------------------------------
# Sanitizers (roadmap M0): a Debug build instrumented with AddressSanitizer
# and UndefinedBehaviorSanitizer, used by .github/workflows/sanitizers.yml.
# GCC/Clang only; when OFF nothing changes.
# ---------------------------------------------------------------------------
option(MT_SANITIZERS "Build with AddressSanitizer and UndefinedBehaviorSanitizer (GCC/Clang)" OFF)
if (MT_SANITIZERS)
    if (MSVC)
        message(FATAL_ERROR "MT_SANITIZERS requires GCC or Clang")
    endif()
    set(MT_SANITIZE_FLAGS "-fsanitize=address,undefined -fno-omit-frame-pointer -g")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${MT_SANITIZE_FLAGS}")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fsanitize=address,undefined")
    set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -fsanitize=address,undefined")
    set(CMAKE_MODULE_LINKER_FLAGS "${CMAKE_MODULE_LINKER_FLAGS} -fsanitize=address,undefined")
    message(STATUS "MT_SANITIZERS: -fsanitize=address,undefined enabled")
endif()

# Keep the outputs of the conventional in-repo build tree (cmake -B build)
# in <repo>/build. Do NOT re-set CMAKE_BINARY_DIR for other (out-of-source)
# build trees: manually re-pointing it makes every build write into the same
# directory and mix artifacts configured with different options (e.g. the
# SILENT_WORK=ON python-wheel build vs the normal tree) - roadmap H16.
if (CMAKE_BINARY_DIR STREQUAL "${CMAKE_SOURCE_DIR}/build")
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
endif()

FIND_PACKAGE(OpenCV REQUIRED)

option(SILENT_WORK "Remove all imshow and waitKey functions?" OFF)
if (SILENT_WORK)
    add_definitions(-DSILENT_WORK)
endif(SILENT_WORK)

include(CheckIncludeFileCXX)
check_include_file_cxx(filesystem HAVE_FILESYSTEM)
if(HAVE_FILESYSTEM)
    message("Founded filesystem header")
else(HAVE_FILESYSTEM)
    add_definitions(-DHAVE_EXPERIMENTAL_FILESYSTEM)
    message("Do not found filesystem header")
endif(HAVE_FILESYSTEM)

option(BUILD_EXAMPLES "Should compiled examples (motion detection, pedestrians, faces, DNNs etc)?" ON)
option(BUILD_CARS_COUNTING "Should compiled Cars counting example?" OFF)
option(USE_GEOGRAPHICLIB "Should be used GeographicLib for local cartesian (ENU) geo calculations?" OFF)

if (USE_GEOGRAPHICLIB)
    find_package(GeographicLib CONFIG REQUIRED)
    add_definitions(-DUSE_GEOGRAPHICLIB)
endif(USE_GEOGRAPHICLIB)

# ---------------------------------------------------------------------------
# RuCLIP (optional): object classification in the motion example.
# The library is a standalone package (see C:/work/clip/ruclip/RuCLIP) built with
# the TensorRT backend. Point CMake at the installed package with either
#   -DruCLIP_DIR=<prefix>/lib/cmake/ruCLIP
# or -DCMAKE_PREFIX_PATH=<prefix>. When USE_CLIP is OFF nothing is linked or
# compiled in.
# ---------------------------------------------------------------------------
option(USE_CLIP "Enable RuCLIP object classification (requires installed ruCLIP package)" OFF)
if (USE_CLIP)
    find_package(ruCLIP CONFIG REQUIRED)
    add_definitions(-DUSE_CLIP)
endif(USE_CLIP)

# ---------------------------------------------------------------------------
# VSR post-processing (optional): re-score/refine track classes with a
# closed-set classifier on raw or VSR-restored object crops (demo pipeline,
# see example/TrackPostProcessor.*). Requires the external vsr_inference
# package (target vsr::vsr_inference) plus TensorRT/CUDA. Point CMake at the
# install prefix with -DVSR_INFERENCE_DIR=<prefix>; only wired into the
# example app, so it has no effect unless BUILD_EXAMPLES is ON.
# ---------------------------------------------------------------------------
option(USE_VSR "Enable classifier/VSR track post-processing (requires installed vsr_inference package)" OFF)

if (BUILD_EXAMPLES)
    add_subdirectory(example)
endif(BUILD_EXAMPLES)

option(BUILD_MOT_EVAL "Should compiled the MOT benchmark metrics tool (mot_eval)?" ON)
if (BUILD_MOT_EVAL)
    add_subdirectory(tools)
endif(BUILD_MOT_EVAL)


option(BUILD_ASYNC_DETECTOR "Should compiled async example with low fps Detector?" OFF)
if (BUILD_ASYNC_DETECTOR)
    add_subdirectory(async_detector)
endif(BUILD_ASYNC_DETECTOR)

option(BUILD_ONNX_TENSORRT "Should compiled TensorRT binding for ONNX models?" OFF)
if (BUILD_ONNX_TENSORRT)
    add_subdirectory(src/Detector/tensorrt_onnx)
    add_definitions(-DBUILD_ONNX_TENSORRT)
endif(BUILD_ONNX_TENSORRT)

option(MTRACKER_PYTHON "Build mtracking Python bindings?" OFF)
if(MTRACKER_PYTHON)
    set(NUMPY_INCLUDE_DIR "" CACHE FILEPATH "Path to numpy header if cmake can't find them.")
    if (NUMPY_INCLUDE_DIR)
      message( " *** NUMPY_INCLUDE_DIR : ${NUMPY_INCLUDE_DIR}" )
      if(NOT EXISTS "${NUMPY_INCLUDE_DIR}/numpy/ndarrayobject.h")
          message(SEND_ERROR "Can't find numpy/ndarrayobject.h in ${NUMPY_INCLUDE_DIR}")
      endif()
      include_directories(${NUMPY_INCLUDE_DIR})
    endif()

    set(PYBIND11_LTO_CXX_FLAGS "")
    set(PYBIND11_PYTHON_VERSION 3)

    add_subdirectory(thirdparty/pybind11)
endif(MTRACKER_PYTHON)


add_subdirectory(thirdparty)
add_subdirectory(src)

option(MT_BUILD_TESTS "Build the in-tree tests (gmc_tests)" OFF)
if (MT_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()


# Create CMake config files for distribution
set(INCLUDE_INSTALL_DIR include)
set(LIB_INSTALL_DIR lib)

install(EXPORT MTTrackingExports
    FILE ${PROJECT_NAME}Targets.cmake
    NAMESPACE ${PROJECT_NAME}::
    DESTINATION ${LIB_INSTALL_DIR}/${PROJECT_NAME}/cmake
)

include(CMakePackageConfigHelpers)

set(CONFIG_FILENAME ${PROJECT_NAME}Config.cmake)

# Static libraries leak their PRIVATE dependencies into the link interface as
# $<LINK_ONLY:...>; the package config must therefore find them as well.
set(MT_OPENMP_USED ${OpenMP_CXX_FOUND})

configure_package_config_file(${CONFIG_FILENAME}.in
    ${CMAKE_CURRENT_BINARY_DIR}/${CONFIG_FILENAME}
    INSTALL_DESTINATION ${LIB_INSTALL_DIR}/${PROJECT_NAME}/cmake
    PATH_VARS INCLUDE_INSTALL_DIR LIB_INSTALL_DIR)

write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}ConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion )

install(FILES ${CMAKE_CURRENT_BINARY_DIR}/${CONFIG_FILENAME}
              ${CMAKE_CURRENT_BINARY_DIR}/${PROJECT_NAME}ConfigVersion.cmake
        DESTINATION ${LIB_INSTALL_DIR}/${PROJECT_NAME}/cmake )
