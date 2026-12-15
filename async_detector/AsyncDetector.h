#pragma once

#include <iostream>
#include <vector>
#include <map>
#include <thread>
#include <mutex>
#include <chrono>
#include <atomic>
#include <condition_variable>

#include "BaseDetector.h"
#include "BaseTracker.h"
#include "motResultsWriter.h"

#include "spdlog/spdlog.h"
#include "spdlog/async.h"
#include "spdlog/sinks/stdout_color_sinks.h"
#include "spdlog/sinks/basic_file_sink.h"
#include "spdlog/sinks/rotating_file_sink.h"

// ----------------------------------------------------------------------

///
/// \brief The FrameInfo class
///
struct FrameInfo
{
	cv::Mat m_frame;
    cv::UMat m_clFrame;
	regions_t m_regions;
	std::vector<TrackingObject> m_tracks;
    time_point_t m_frameTimeStamp;
	int64 m_dt = 0;
	int64 m_detectDt = 0;   // detector time for this frame, clock ticks
	int64 m_trackDt = 0;    // tracker time for this frame, clock ticks
	size_t m_frameInd = 0;

	static constexpr int StateNotProcessed = 0;
	static constexpr int StateInProcess = 1;
	static constexpr int StateCompleted = 2;
	static constexpr int StateSkipped = 3;

    std::atomic<int> m_inDetector; // 0 - not in Detector, 1 - detector started processing, 2 - objects was detected, 3 - detector skip this frame
    std::atomic<int> m_inTracker;  // 0 - not in Tracker, 1 - tracker started processing, 2 - objects was tracked

    FrameInfo(size_t frameInd)
        : m_frameInd(frameInd), m_inDetector(StateNotProcessed), m_inTracker(StateNotProcessed)
    {
    }
};

#include "Queue.h"

// ----------------------------------------------------------------------

///
/// \brief The AsyncDetector class
///
class AsyncDetector
{
public:
    AsyncDetector(const cv::CommandLineParser& parser);
    ~AsyncDetector() = default;

    void Process();

private:
    std::string m_showLogsLevel = "info";
    std::atomic<float> m_fps{ 25.f };

    std::string m_inFile;
    std::string m_outFile;
    int m_startFrame = 0;
    int m_endFrame = 0;
    int m_finishDelay = 0;
    bool m_noShow = false;
    std::atomic<int> m_framesCount{ 0 };
    std::vector<cv::Scalar> m_colors;

	FramesQueue m_framesQue;

    TrackerSettings m_trackerSettings;
    bool m_trackerSettingsLoaded = false;

	MOTResultsWriter m_motResultsWriter;

	void DrawData(frame_ptr frameInfo, int framesCounter, int currTime);

    config_t BuildDetectorConfig() const;

    static void CaptureThread(std::string fileName, int startFrame, std::atomic<int>* framesCount, std::atomic<float>* fps, FramesQueue* framesQue, std::atomic<bool>* stopFlag,
                              const config_t& detectorConfig, const TrackerSettings& trackerSettingsPrototype, bool trackerSettingsLoaded, MOTResultsWriter* resultsWriter);
    static void DetectThread(const config_t& config, cv::Mat firstFrame, FramesQueue* framesQue, std::atomic<bool>* stopFlag);
	static void TrackingThread(const TrackerSettings& settings, FramesQueue* framesQue, float fps, std::atomic<bool>* stopFlag, MOTResultsWriter* resultsWriter);

    std::shared_ptr<spdlog::logger> m_logger;
};
