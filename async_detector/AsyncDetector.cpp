#include "AsyncDetector.h"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "util/Draw.h"
#include "util/Logger.h"
#include "util/Palette.h"

///
/// \brief AsyncDetector::AsyncDetector
/// \param parser
///
AsyncDetector::AsyncDetector(const cv::CommandLineParser& parser)
{
    m_inFile = parser.get<std::string>(0);
    m_outFile = parser.get<std::string>("out");
    m_showLogsLevel = parser.get<std::string>("show_logs");
    m_startFrame = parser.get<int>("start_frame");
    m_endFrame = parser.get<int>("end_frame");
    m_finishDelay = parser.get<int>("end_delay");

    m_colors = mtutil::DefaultPalette();

    m_logger = mtutil::CreateLogger("traffic", m_showLogsLevel);
}

///
/// \brief AsyncDetector::Process
///
void AsyncDetector::Process()
{
    double freq = cv::getTickFrequency();
    int64 allTime = 0;

    std::atomic<bool> stopFlag{ false };

    std::thread thCapture(CaptureThread, m_inFile, m_startFrame, &m_framesCount, &m_fps, &m_framesQue, &stopFlag);

#ifndef SILENT_WORK
    cv::namedWindow("Video", cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
    cv::waitKey(1);
#endif

	cv::VideoWriter writer;

    int framesCounter = m_startFrame + 1;

    for (; !stopFlag.load();)
    {
        // Show frame after detecting and tracking
        frame_ptr processedFrame = m_framesQue.GetFirstProcessedFrame();
        if (!processedFrame)
        {
            stopFlag.store(true);
            break;
        }

        // Detection + tracking time of this frame, measured inside the worker
        // threads. The old code timed the wait in the queue instead (roadmap M19).
        const int64 processDt = processedFrame->m_detectDt + processedFrame->m_trackDt;
        allTime += processDt;
        int currTime = cvRound(1000 * processDt / freq);

        DrawData(processedFrame, framesCounter, currTime);

		if (!m_outFile.empty())
		{
			if (!writer.isOpened())
				writer.open(m_outFile, cv::VideoWriter::fourcc('H', 'F', 'Y', 'U'), m_fps.load(), processedFrame->m_frame.size(), true);
			if (writer.isOpened())
				writer << processedFrame->m_frame;
		}

#ifndef SILENT_WORK
        cv::imshow("Video", processedFrame->m_frame);

		int waitTime = 1;// std::max<int>(1, cvRound(1000 / m_fps - currTime));
        int k = cv::waitKey(waitTime);
        if (k == 27)
            break;
#else
        //std::this_thread::sleep_for(std::chrono::milliseconds(1));
#endif

        ++framesCounter;
        if (m_endFrame && framesCounter > m_endFrame)
        {
            m_logger->info("Process: riched last {} frame", m_endFrame);
            break;
        }
    }

    m_logger->info("Stopping threads...");
    stopFlag.store(true);
    m_framesQue.SetBreak(true);

    if (thCapture.joinable())
        thCapture.join();

    m_logger->info("algorithms time = {}", allTime / freq);
#ifndef SILENT_WORK
	cv::waitKey(m_finishDelay);
#endif
}

///
/// \brief AsyncDetector::DrawData
/// \param frameinfo
///
void AsyncDetector::DrawData(frame_ptr frameInfo, int framesCounter, int currTime)
{
    int id = frameInfo->m_inDetector.load();
    if (id != FrameInfo::StateNotProcessed && id != FrameInfo::StateSkipped)
        m_logger->info("Frame {0} ({1}): ({2}) detects= {3}, tracks = {4}, time = {5}", framesCounter, m_framesCount.load(), id, frameInfo->m_regions.size(), frameInfo->m_tracks.size(), currTime);
    else
        m_logger->info("Frame {0} ({1}): tracks = {2}, time = {3}", framesCounter, m_framesCount.load(), frameInfo->m_tracks.size(), currTime);

    for (const auto& track : frameInfo->m_tracks)
    {
        if (track.m_isStatic)
        {
            mtutil::DrawTrackBox(frameInfo->m_frame, track, 2);
            mtutil::DrawTrackTrace(frameInfo->m_frame, track, m_colors, true);
        }
        else if (track.IsRobust(1,                       // Minimal trajectory size
                                0.3f,                    // Minimal ratio raw_trajectory_points / trajectory_length
                                cv::Size2f(0.1f, 8.0f))) // Min and max ratio: width / height
        {
            mtutil::DrawTrackBox(frameInfo->m_frame, track, 1);
            mtutil::DrawTrackTrace(frameInfo->m_frame, track, m_colors, true);
            mtutil::DrawTrackLabel(frameInfo->m_frame, track,
                                   TypeConverter::Type2Str(track.m_type), 0.5,
                                   cv::FONT_HERSHEY_SIMPLEX);
        }
    }
}

///
/// \brief AsyncDetector::CaptureThread
/// \param fileName
/// \param framesQue
/// \param stopFlag
///
void AsyncDetector::CaptureThread(std::string fileName, int startFrame, std::atomic<int>* framesCount, std::atomic<float>* fps, FramesQueue* framesQue, std::atomic<bool>* stopFlag)
{
    cv::VideoCapture capture;
    if (fileName.size() == 1)
        capture.open(atoi(fileName.c_str()));
    else
        capture.open(fileName);

    if (!capture.isOpened())
    {
        stopFlag->store(true);
        framesQue->SetBreak(true);
        std::cerr << "Can't open " << fileName << std::endl;
        return;
    }
    framesCount->store(cvRound(capture.get(cv::CAP_PROP_FRAME_COUNT)));
    capture.set(cv::CAP_PROP_POS_FRAMES, startFrame);

    time_point_t startTimeStamp = std::chrono::system_clock::now();

    fps->store(std::max(1.f, (float)capture.get(cv::CAP_PROP_FPS)));
	int frameHeight = cvRound(capture.get(cv::CAP_PROP_FRAME_HEIGHT));

    // Detector
    config_t detectorConfig;

#ifdef _WIN32
    std::string pathToModel = "../../data/";
#else
    std::string pathToModel = "../data/";
#endif

#if 0
	detectorConfig.emplace("modelConfiguration", pathToModel + "yolov3-tiny.cfg");
	detectorConfig.emplace("modelBinary", pathToModel + "yolov3-tiny.weights");
	detectorConfig.emplace("net_type", "YOLOV3");
#else
    // Legacy Darknet YOLOv4 is not supported by the ONNX/TensorRT backend,
    // use an exported ONNX model instead.
    detectorConfig.emplace("modelConfiguration", pathToModel + "coco/yolo11s.onnx");
    detectorConfig.emplace("modelBinary", pathToModel + "coco/yolo11s.onnx");
    detectorConfig.emplace("net_type", "YOLOV11");
#endif
    detectorConfig.emplace("classNames", pathToModel + "coco/coco.names");
    detectorConfig.emplace("confidenceThreshold", "0.3");
    detectorConfig.emplace("maxCropRatio", "3.0");
	
#if 1
    detectorConfig.emplace("white_list", "person");
    detectorConfig.emplace("white_list", "car");
    detectorConfig.emplace("white_list", "bicycle");
    detectorConfig.emplace("white_list", "motorbike");
    detectorConfig.emplace("white_list", "bus");
    detectorConfig.emplace("white_list", "truck");
#endif

    // Tracker
    const int minStaticTime = 5;

    TrackerSettings trackerSettings;
	trackerSettings.SetDistance(tracking::DistCenters);
    trackerSettings.m_kalmanType = tracking::KalmanLinear;
    trackerSettings.m_filterGoal = tracking::FilterRect;
    trackerSettings.m_lostTrackType = tracking::TrackCSRT; // Use KCF tracker for collisions resolving. Used if m_filterGoal == tracking::FilterRect
    trackerSettings.m_matchType = tracking::MatchHungrian;
    trackerSettings.m_dt = 0.2f;                           // Delta time for Kalman filter
    trackerSettings.m_accelNoiseMag = 0.3f;                // Accel noise magnitude for Kalman filter
    trackerSettings.m_distThres = 0.8f;                    // Distance threshold between region and object on two frames
    trackerSettings.m_minAreaRadiusPix = frameHeight / 20.f;

    trackerSettings.m_useAbandonedDetection = false;
    if (trackerSettings.m_useAbandonedDetection)
    {
        trackerSettings.m_minStaticTime = minStaticTime;
        trackerSettings.m_maxStaticTime = 60;
        trackerSettings.m_maximumAllowedLostTime = trackerSettings.m_minStaticTime;      // Maximum allowed lost time
        trackerSettings.m_maxTraceLength = 2 * trackerSettings.m_maximumAllowedLostTime; // Maximum trace length
    }
    else
    {
        trackerSettings.m_maximumAllowedLostTime = 2.; // Maximum allowed lost time
        trackerSettings.m_maxTraceLength = 4.;         // Maximum trace length
    }

    // Capture the first frame
	size_t frameInd = startFrame;
    cv::Mat firstFrame;
    capture >> firstFrame;
	++frameInd;

    std::thread thDetection(DetectThread, detectorConfig, firstFrame, framesQue, stopFlag);
    std::thread thTracking(TrackingThread, trackerSettings, framesQue, fps->load(), stopFlag);

    // Capture frame
    for (; !stopFlag->load();)
    {
        frame_ptr frameInfo(new FrameInfo(frameInd));
        frameInfo->m_dt = cv::getTickCount();
        frameInfo->m_frameTimeStamp = startTimeStamp + std::chrono::milliseconds(cvRound(frameInd * (1000.f / fps->load())));
        capture >> frameInfo->m_frame;
        if (frameInfo->m_frame.empty())
        {
            std::cerr << "Frame is empty!" << std::endl;
            stopFlag->store(true);
            framesQue->SetBreak(true);
            break;
        }
		if (frameInfo->m_clFrame.empty())
			frameInfo->m_clFrame = frameInfo->m_frame.getUMat(cv::ACCESS_READ);

        framesQue->AddNewFrame(frameInfo, 15);

#if 1
        //std::this_thread::sleep_for(std::chrono::milliseconds(1000 / cvRound(fps->load()) - 1));
#else
        //std::this_thread::sleep_for(std::chrono::milliseconds(1));
#endif

		++frameInd;
    }

    framesQue->SetBreak(true);
    if (thTracking.joinable())
        thTracking.join();

    framesQue->SetBreak(true);
    if (thDetection.joinable())
        thDetection.join();

    framesQue->SetBreak(true);
}

///
/// \brief AsyncDetector::DetectThread
/// \param
///
void AsyncDetector::DetectThread(const config_t& config, cv::Mat firstFrame, FramesQueue* framesQue, std::atomic<bool>* stopFlag)
{
	cv::UMat ufirst = firstFrame.getUMat(cv::ACCESS_READ);
    std::unique_ptr<BaseDetector> detector = BaseDetector::CreateDetector(tracking::Detectors::ONNX_TensorRT, config, ufirst);
    if (!detector)
    {
        std::cerr << "AsyncDetector: detector initialization failed, stopping" << std::endl;
        stopFlag->store(true);
        framesQue->SetBreak(true);
        return;
    }

    for (; !stopFlag->load();)
    {
        frame_ptr frameInfo = framesQue->GetLastUndetectedFrame();
        if (frameInfo)
        {
            const int64 t1 = cv::getTickCount();
            detector->Detect(frameInfo->m_clFrame);
            frameInfo->m_detectDt = cv::getTickCount() - t1;

            const regions_t& regions = detector->GetDetects();
            frameInfo->m_regions.assign(regions.begin(), regions.end());

            frameInfo->m_inDetector.store(FrameInfo::StateCompleted);
            framesQue->Signal(frameInfo->m_dt);
        }
    }
}

///
/// \brief AsyncDetector::TrackingThread
/// \param
///
void AsyncDetector::TrackingThread(const TrackerSettings& settings, FramesQueue* framesQue, float fps, std::atomic<bool>* stopFlag)
{
    std::unique_ptr<BaseTracker> tracker = BaseTracker::CreateTracker(settings, fps);
    if (!tracker)
    {
        std::cerr << "AsyncDetector::TrackingThread: tracker creation failed, tracking thread stopped" << std::endl;
        return;
    }

    for (; !stopFlag->load();)
    {
        frame_ptr frameInfo = framesQue->GetFirstDetectedFrame();
        if (frameInfo)
        {
            const int64 t1 = cv::getTickCount();
            tracker->Update(frameInfo->m_regions, frameInfo->m_clFrame, frameInfo->m_frameTimeStamp);
            tracker->GetTracks(frameInfo->m_tracks);
            frameInfo->m_trackDt = cv::getTickCount() - t1;

            frameInfo->m_inTracker.store(FrameInfo::StateCompleted);
            framesQue->Signal(frameInfo->m_dt);
        }
    }
}
