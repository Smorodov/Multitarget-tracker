cmake_minimum_required(VERSION 3.16)

add_executable(gmc_tests gmc_tests.cpp)

target_link_libraries(gmc_tests PRIVATE mtracking)

target_include_directories(gmc_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/src
    ${CMAKE_SOURCE_DIR}/src/mtracking
    ${CMAKE_SOURCE_DIR}/src/Tracker
    ${CMAKE_SOURCE_DIR}/thirdparty)

# Keep the test translation unit ABI-compatible with the tracker library:
# track.h / Kalman.h change their layout under these compile definitions.
if (USE_OCV_UKF)
    target_compile_definitions(gmc_tests PRIVATE USE_OCV_UKF)
endif()
if (USE_OCV_KCF)
    target_compile_definitions(gmc_tests PRIVATE USE_OCV_KCF)
endif()
if (HAVE_OPENCV_CONTRIB)
    target_compile_definitions(gmc_tests PRIVATE HAVE_OPENCV_CONTRIB)
endif()
if (USE_OCV_EMBEDDINGS)
    target_compile_definitions(gmc_tests PRIVATE USE_OCV_EMBEDDINGS)
endif()
if (USE_GEOGRAPHICLIB)
    target_compile_definitions(gmc_tests PRIVATE USE_GEOGRAPHICLIB)
endif()

if (OpenMP_CXX_FOUND)
    target_link_libraries(gmc_tests PRIVATE OpenMP::OpenMP_CXX)
endif()

add_test(NAME gmc_tests COMMAND gmc_tests)
