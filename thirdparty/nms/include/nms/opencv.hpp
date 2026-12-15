#pragma once

#include "nms/rect.hpp"

#include <opencv2/core/types.hpp>

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace nms::opencv {

/// Conversion helpers between cv::Rect and nms::Rect.
inline Rect fromCv(const cv::Rect& rect) noexcept
{
    return Rect{ rect.x, rect.y, rect.width, rect.height };
}

inline cv::Rect toCv(const Rect& rect) noexcept
{
    return cv::Rect(rect.x, rect.y, rect.width, rect.height);
}

inline Detection fromCv(const cv::Rect& rect, float score) noexcept
{
    return Detection{ fromCv(rect), score };
}

/// Builds detections from two parallel vectors. Throws std::invalid_argument
/// if their sizes differ.
inline std::vector<Detection> toDetections(const std::vector<cv::Rect>& rects,
                                           const std::vector<float>& scores)
{
    if (rects.size() != scores.size())
        throw std::invalid_argument("rects and scores must have the same size");

    std::vector<Detection> detections;
    detections.reserve(rects.size());
    for (std::size_t i = 0; i < rects.size(); ++i)
        detections.push_back({ fromCv(rects[i]), scores[i] });
    return detections;
}

inline std::vector<cv::Rect> toCvRects(const std::vector<Detection>& detections)
{
    std::vector<cv::Rect> rects;
    rects.reserve(detections.size());
    for (const Detection& detection : detections)
        rects.push_back(toCv(detection.rect));
    return rects;
}

} // namespace nms::opencv
