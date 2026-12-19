cmake_minimum_required(VERSION 3.16)

project(mtracking)

set(main_sources
             ../mtracking/defines.h
             ../mtracking/object_types.h)

set(tracker_sources
             BaseTracker.cpp
             track.cpp
             Kalman.cpp
             MetricKalmanFilter.cpp
             TrackerSettings.cpp
             ShortPathCalculator.cpp
             HungarianAlg/HungarianAlg.cpp
             LAPJV_algorithm/lap.cpp
             byte_track/BYTETracker.cpp
             byte_track/KalmanFilter.cpp
             byte_track/lapjv.cpp
             byte_track/STrack.cpp
             GlobalMotionCompensation.cpp
             GmcTracker.cpp)

set(tracker_headers
             BaseTracker.h
             ShortPathCalculator.h
             track.h
             trajectory.h
             Kalman.h
             MetricKalmanFilter.h
             TrackerSettings.h
             HungarianAlg/HungarianAlg.h
             LAPJV_algorithm/lap.h
             EmbeddingsCalculator.hpp
             byte_track/BYTETracker.h
             byte_track/KalmanFilter.h
             byte_track/lapjv.h
             byte_track/STrack.h
             GlobalMotionCompensation.h
             GmcTracker.h)

# Public API (installed, self-contained). Internal headers below (track.h,
# Kalman.h, ShortPathCalculator.h, EmbeddingsCalculator.hpp, HungarianAlg/,
# LAPJV_algorithm/, byte_track/) are implementation details and are not
# installed (roadmap M2, phase 3).
set(public_headers
             BaseTracker.h
             TrackerSettings.h
             trajectory.h
             ../mtracking/DetectorSettings.h
             ../mtracking/Export.h
             ../mtracking/Mtracking.h
             ../mtracking/defines.h
             ../mtracking/object_types.h)

SOURCE_GROUP("Src" FILES ${main_sources})
SOURCE_GROUP("Tracker" FILES ${tracker_sources} ${tracker_headers})

include(CheckIncludeFileCXX)
check_include_file_cxx(opencv2/bgsegm.hpp HAVE_OPENCV_CONTRIB)
if(HAVE_OPENCV_CONTRIB)
    add_definitions(-DHAVE_OPENCV_CONTRIB)

    option(USE_OCV_KCF "Should use the KCF tracker from opencv_contrib for collisions resolving?" ON)

else(HAVE_OPENCV_CONTRIB)

    option(USE_OCV_KCF "Should use the KCF tracker from opencv_contrib for collisions resolving?" OFF)

endif(HAVE_OPENCV_CONTRIB)

option(USE_OCV_UKF "Should use the Unscented Kalman Filter from opencv_contrib?" OFF)

if(USE_OCV_UKF)
    add_definitions(-DUSE_OCV_UKF)
else()
    remove_definitions(-DUSE_OCV_UKF)
endif(USE_OCV_UKF)

if(USE_OCV_KCF)
    add_definitions(-DUSE_OCV_KCF)
else()
    remove_definitions(-DUSE_OCV_KCF)
endif(USE_OCV_KCF)

option(USE_OCV_EMBEDDINGS "Should use the embeddings from opencv_dnn + OpenVINO?" ON)
if(USE_OCV_EMBEDDINGS)
    add_definitions(-DUSE_OCV_EMBEDDINGS)
else()
    remove_definitions(-DUSE_OCV_EMBEDDINGS)
endif(USE_OCV_EMBEDDINGS)


include_directories(${PROJECT_SOURCE_DIR})
include_directories(${PROJECT_SOURCE_DIR}/../src)
include_directories(${PROJECT_SOURCE_DIR}/../mtracking)
include_directories(${PROJECT_SOURCE_DIR}/../../thirdparty)

add_library(${PROJECT_NAME} ${MT_LIBRARY_TYPE}
    ${main_sources}
    ${tracker_sources})

if (MT_SHARED)
    target_compile_definitions(${PROJECT_NAME} PRIVATE MT_SHARED_EXPORTS)
    target_compile_definitions(${PROJECT_NAME} INTERFACE MT_SHARED)
endif()

# OpenCV types appear in the public headers, so it is a PUBLIC dependency;
# inih and the threading/OpenMP runtimes stay private (roadmap M21, M22).
target_link_libraries(${PROJECT_NAME}
    PUBLIC
        ${OpenCV_LIBS}
        mtracking_core
    PRIVATE
        inih
        Threads::Threads)

if (OpenMP_CXX_FOUND)
    target_link_libraries(${PROJECT_NAME} PRIVATE OpenMP::OpenMP_CXX)
endif()

# Headers are installed flat into include/<project>; expose that root to
# consumers of the exported CMake package (roadmap 4.4).
target_include_directories(${PROJECT_NAME} INTERFACE
    $<INSTALL_INTERFACE:include>)

set_target_properties(${PROJECT_NAME} PROPERTIES PUBLIC_HEADER "${public_headers}")
install(TARGETS ${PROJECT_NAME}
        EXPORT MTTrackingExports
        ARCHIVE DESTINATION lib
        LIBRARY DESTINATION lib
        RUNTIME DESTINATION bin
        PUBLIC_HEADER DESTINATION include/${PROJECT_NAME})

set_target_properties(${PROJECT_NAME} PROPERTIES FOLDER "libs")
