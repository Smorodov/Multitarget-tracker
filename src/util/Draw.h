#pragma once

#include <algorithm>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "trajectory.h"

///
/// \brief Drawing helpers shared by the example and AsyncDetector apps.
/// They used to be copy-pasted between example/VideoExample.cpp and
/// async_detector/AsyncDetector.cpp (roadmap M45).
///
namespace mtutil
{

///
/// \brief Draw the object box of a track (magenta for a static/abandoned object).
///
inline void DrawTrackBox(cv::Mat& frame, const mtracking::TrackingObject& track, int thickness = 1)
{
    const cv::Scalar color = track.m_isStatic ? cv::Scalar(255, 0, 255) : cv::Scalar(0, 255, 0);
    cv::rectangle(frame, track.m_rrect.boundingRect(), color, thickness, cv::LINE_AA);
}

///
/// \brief Draw the track trajectory connecting the predicted positions.
/// \param markRawPoints true  - mark raw detections (AsyncDetector look);
///                        false - mark predicted points without a raw detection
///                        (VideoExample look).
///
inline void DrawTrackTrace(cv::Mat& frame,
                           const mtracking::TrackingObject& track,
                           const std::vector<cv::Scalar>& colors,
                           bool markRawPoints,
                           int markRadius = 4,
                           int markThickness = 1)
{
    if (track.m_trace.size() < 2 || colors.empty())
        return;

    const cv::Scalar color = colors[track.m_ID.ID2Module(colors.size())];
    for (size_t j = 0; j + 1 < track.m_trace.size(); ++j)
    {
        const mtracking::TrajectoryPoint& pt1 = track.m_trace.at(j);
        const mtracking::TrajectoryPoint& pt2 = track.m_trace.at(j + 1);
        cv::line(frame, pt1.m_prediction, pt2.m_prediction, color, 1, cv::LINE_AA);

        const bool mark = markRawPoints ? pt2.m_hasRaw : !pt2.m_hasRaw;
        if (mark)
            cv::circle(frame, pt2.m_prediction, markRadius, color, markThickness, cv::LINE_AA);
    }
}

///
/// \brief Draw the label above the track box, clamped to the frame.
/// \return the box clamped to the frame (the callers use it for logging)
///
inline cv::Rect DrawTrackLabel(cv::Mat& frame,
                               const mtracking::TrackingObject& track,
                               const std::string& label,
                               double fontScale,
                               int fontFace = cv::FONT_HERSHEY_TRIPLEX)
{
    cv::Rect brect = track.m_rrect.boundingRect();
    int baseLine = 0;
    const cv::Size labelSize = cv::getTextSize(label, fontFace, fontScale, 1, &baseLine);

    if (brect.x < 0)
    {
        brect.width = std::min(brect.width, frame.cols - 1);
        brect.x = 0;
    }
    else if (brect.x + brect.width >= frame.cols)
    {
        brect.x = std::max(0, frame.cols - brect.width - 1);
        brect.width = std::min(brect.width, frame.cols - 1);
    }
    if (brect.y - labelSize.height < 0)
    {
        brect.height = std::min(brect.height, frame.rows - 1);
        brect.y = labelSize.height;
    }
    else if (brect.y + brect.height >= frame.rows)
    {
        brect.y = std::max(0, frame.rows - brect.height - 1);
        brect.height = std::min(brect.height, frame.rows - 1);
    }

    mtracking::DrawFilledRect(frame,
                              cv::Rect(cv::Point(brect.x, brect.y - labelSize.height),
                                       cv::Size(labelSize.width, labelSize.height + baseLine)),
                              cv::Scalar(200, 200, 200), 150);
    cv::putText(frame, label, brect.tl(), fontFace, fontScale, cv::Scalar(0, 0, 0));

    return brect;
}

} // namespace mtutil
