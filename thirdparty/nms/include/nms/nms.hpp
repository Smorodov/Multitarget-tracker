#pragma once

#include "nms/rect.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nms {

/// Soft-NMS decay function.
enum class Method
{
    Classic,  ///< Remove boxes with IoU above the threshold.
    Linear,   ///< weight = 1 - IoU
    Gaussian  ///< weight = exp(-IoU^2 / sigma)
};

/// Options for greedy NMS (both rectangle-only and score-aware variants).
struct NmsOptions
{
    /// Boxes with IoU strictly greater than this value are suppressed.
    /// Must be finite and in [0, 1].
    double iouThreshold = 0.3;

    /// A box is returned only if it suppressed at least this many other boxes.
    /// 0 means standard greedy NMS (every non-suppressed box is returned).
    int minNeighbors = 0;

    /// Candidates with score strictly below this value are dropped before NMS.
    /// Used by the score-aware overload only.
    double scoreThreshold = 0.0;

    /// A box is returned only if its score plus the scores of the boxes it
    /// suppressed is at least this value. Used by the score-aware overload only.
    double minScoreSum = 0.0;
};

/// Options for soft NMS.
struct SoftNmsOptions
{
    /// Boxes with IoU strictly greater than this value are decayed/removed.
    /// Must be finite and in [0, 1].
    double iouThreshold = 0.5;

    /// Boxes with score strictly below this value are dropped. Must be finite.
    double scoreThreshold = 0.0;

    Method method = Method::Linear;

    /// Gaussian decay parameter. Must be finite and positive for Gaussian;
    /// ignored by the other methods.
    double sigma = 0.5;
};

namespace detail {

inline void validateIouThreshold(double value)
{
    if (!std::isfinite(value) || value < 0.0 || value > 1.0)
        throw std::invalid_argument("iouThreshold must be finite and in [0, 1]");
}

inline void validateRect(const Rect& rect)
{
    if (!rect.valid())
        throw std::invalid_argument("rectangle width and height must be positive");
}

inline void validateScore(float score)
{
    if (!std::isfinite(score))
        throw std::invalid_argument("detection score must be finite");
}

inline void validateNmsOptions(const NmsOptions& options)
{
    validateIouThreshold(options.iouThreshold);
    if (options.minNeighbors < 0)
        throw std::invalid_argument("minNeighbors must be non-negative");
    if (!std::isfinite(options.scoreThreshold))
        throw std::invalid_argument("scoreThreshold must be finite");
    if (!std::isfinite(options.minScoreSum))
        throw std::invalid_argument("minScoreSum must be finite");
}

inline void validateSoftNmsOptions(const SoftNmsOptions& options)
{
    validateIouThreshold(options.iouThreshold);
    if (!std::isfinite(options.scoreThreshold))
        throw std::invalid_argument("scoreThreshold must be finite");
    if (!std::isfinite(options.sigma))
        throw std::invalid_argument("sigma must be finite");

    switch (options.method)
    {
    case Method::Classic:
    case Method::Linear:
        break;
    case Method::Gaussian:
        if (options.sigma <= 0.0)
            throw std::invalid_argument("sigma must be positive for Gaussian soft NMS");
        break;
    default:
        throw std::invalid_argument("unknown soft NMS method");
    }
}

inline std::vector<Detection> filterAndValidateDetections(
    const std::vector<Detection>& detections,
    double scoreThreshold)
{
    std::vector<Detection> candidates;
    candidates.reserve(detections.size());
    for (const Detection& detection : detections)
    {
        validateRect(detection.rect);
        validateScore(detection.score);
        if (static_cast<double>(detection.score) >= scoreThreshold)
            candidates.push_back(detection);
    }
    return candidates;
}

} // namespace detail

/// Greedy NMS for rectangles without scores. Boxes are ordered by the bottom
/// edge (descending), with ties broken by the original input index (ascending).
/// Since there are no scores, scoreThreshold and minScoreSum are ignored.
inline std::vector<Rect> nms(const std::vector<Rect>& rects, const NmsOptions& options = {})
{
    detail::validateNmsOptions(options);

    std::vector<Rect> result;
    if (rects.empty())
        return result;

    for (const Rect& rect : rects)
        detail::validateRect(rect);

    struct Entry
    {
        Rect rect;
        std::size_t index = 0;
    };

    std::vector<Entry> candidates;
    candidates.reserve(rects.size());
    for (std::size_t i = 0; i < rects.size(); ++i)
        candidates.push_back({ rects[i], i });

    std::sort(candidates.begin(), candidates.end(), [](const Entry& a, const Entry& b) {
        const std::int64_t bottomA = detail::bottom(a.rect);
        const std::int64_t bottomB = detail::bottom(b.rect);
        if (bottomA != bottomB)
            return bottomA > bottomB;
        return a.index < b.index;
    });

    std::vector<std::size_t> active(candidates.size());
    for (std::size_t i = 0; i < active.size(); ++i)
        active[i] = i;

    result.reserve(candidates.size());
    std::size_t head = 0;
    while (head < active.size())
    {
        const std::size_t i = active[head++];

        int neighbors = 0;
        std::size_t write = head;
        for (std::size_t read = head; read < active.size(); ++read)
        {
            const std::size_t j = active[read];
            if (iou(candidates[i].rect, candidates[j].rect) > options.iouThreshold)
            {
                ++neighbors;
            }
            else
            {
                active[write++] = j;
            }
        }
        active.resize(write);

        if (neighbors >= options.minNeighbors)
            result.push_back(candidates[i].rect);
    }

    return result;
}

/// Output-parameter overload. Safe when @p result aliases @p rects.
inline void nms(const std::vector<Rect>& rects,
                std::vector<Rect>& result,
                const NmsOptions& options = {})
{
    std::vector<Rect> computed = nms(rects, options);
    result = std::move(computed);
}

/// Score-aware greedy NMS. Boxes are ordered by score (descending), with ties
/// broken by the original input index (ascending). Output scores are
/// non-increasing. scoreThreshold is applied to the input before NMS.
inline std::vector<Detection> nms(const std::vector<Detection>& detections,
                                  const NmsOptions& options = {})
{
    detail::validateNmsOptions(options);
    const std::vector<Detection> candidates =
        detail::filterAndValidateDetections(detections, options.scoreThreshold);

    std::vector<Detection> result;
    if (candidates.empty())
        return result;

    struct Entry
    {
        Detection detection;
        std::size_t index = 0;
    };

    std::vector<Entry> ordered;
    ordered.reserve(candidates.size());
    for (std::size_t i = 0; i < candidates.size(); ++i)
        ordered.push_back({ candidates[i], i });

    std::sort(ordered.begin(), ordered.end(), [](const Entry& a, const Entry& b) {
        if (a.detection.score != b.detection.score)
            return a.detection.score > b.detection.score;
        return a.index < b.index;
    });

    std::vector<std::size_t> active(ordered.size());
    for (std::size_t i = 0; i < active.size(); ++i)
        active[i] = i;

    result.reserve(ordered.size());
    std::size_t head = 0;
    while (head < active.size())
    {
        const std::size_t i = active[head++];

        int neighbors = 0;
        double scoreSum = static_cast<double>(ordered[i].detection.score);
        std::size_t write = head;
        for (std::size_t read = head; read < active.size(); ++read)
        {
            const std::size_t j = active[read];
            if (iou(ordered[i].detection.rect, ordered[j].detection.rect) >
                options.iouThreshold)
            {
                ++neighbors;
                scoreSum += static_cast<double>(ordered[j].detection.score);
            }
            else
            {
                active[write++] = j;
            }
        }
        active.resize(write);

        if (neighbors >= options.minNeighbors && scoreSum >= options.minScoreSum)
            result.push_back(ordered[i].detection);
    }

    return result;
}

/// Output-parameter overload. Safe when @p result aliases @p detections.
inline void nms(const std::vector<Detection>& detections,
                std::vector<Detection>& result,
                const NmsOptions& options = {})
{
    std::vector<Detection> computed = nms(detections, options);
    result = std::move(computed);
}

/// Soft-NMS with score decay. Boxes are selected in descending order of their
/// current score (ties: lower original index first). Each selected box decays
/// or removes the remaining boxes that overlap it by more than iouThreshold.
/// With Method::Classic it is equivalent to score-aware greedy NMS with
/// minNeighbors = 0 and minScoreSum = 0.
inline std::vector<Detection> softNms(const std::vector<Detection>& detections,
                                      const SoftNmsOptions& options = {})
{
    detail::validateSoftNmsOptions(options);
    const std::vector<Detection> candidates =
        detail::filterAndValidateDetections(detections, options.scoreThreshold);

    std::vector<Detection> result;
    if (candidates.empty())
        return result;

    struct Entry
    {
        Detection detection;
        std::size_t index = 0;
        bool active = true;
    };

    std::vector<Entry> entries;
    entries.reserve(candidates.size());
    for (std::size_t i = 0; i < candidates.size(); ++i)
        entries.push_back({ candidates[i], i, true });

    result.reserve(entries.size());

    while (true)
    {
        std::size_t best = entries.size();
        for (std::size_t i = 0; i < entries.size(); ++i)
        {
            if (!entries[i].active)
                continue;
            if (best == entries.size() ||
                entries[i].detection.score > entries[best].detection.score ||
                (entries[i].detection.score == entries[best].detection.score &&
                 entries[i].index < entries[best].index))
            {
                best = i;
            }
        }
        if (best == entries.size())
            break;

        entries[best].active = false;
        const Rect selectedRect = entries[best].detection.rect;
        result.push_back(entries[best].detection);

        for (Entry& entry : entries)
        {
            if (!entry.active)
                continue;

            const double overlap = iou(selectedRect, entry.detection.rect);
            if (!(overlap > options.iouThreshold))
                continue;

            if (options.method == Method::Classic)
            {
                entry.active = false;
                continue;
            }

            double weight = 0.0;
            if (options.method == Method::Linear)
                weight = 1.0 - overlap;
            else
                weight = std::exp(-(overlap * overlap) / options.sigma);

            const double newScore =
                static_cast<double>(entry.detection.score) * weight;
            if (newScore < options.scoreThreshold)
            {
                entry.active = false;
            }
            else
            {
                entry.detection.score = static_cast<float>(newScore);
            }
        }
    }

    return result;
}

/// Output-parameter overload. Safe when @p result aliases @p detections.
inline void softNms(const std::vector<Detection>& detections,
                    std::vector<Detection>& result,
                    const SoftNmsOptions& options = {})
{
    std::vector<Detection> computed = softNms(detections, options);
    result = std::move(computed);
}

} // namespace nms
