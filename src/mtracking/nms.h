#pragma once

#include <nms/nms.hpp>
#include <nms/opencv.hpp>

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

/**
 * @brief Class-aware non-maximum suppression for detector candidates.
 *
 * This is a compatibility adapter for the detectors that suppress boxes only
 * against other boxes of the same class. The suppression itself is delegated
 * to the tested greedy NMS from thirdparty/nms.
 *
 * @param srcRects Input candidates.
 * @param resRects Kept candidates, ordered by score descending and then by
 *        source index ascending.
 * @param thresh IoU threshold; boxes with IoU greater than it are suppressed.
 * @param GetRect Extracts cv::Rect from a candidate.
 * @param GetScore Extracts the detection score from a candidate.
 * @param GetType Extracts the class/type from a candidate.
 * @param neighbors Minimum number of suppressed same-class boxes required to
 *        keep a candidate (0 keeps every non-suppressed box).
 * @param minScoresSum Minimum sum of the candidate score and the scores of the
 *        boxes it suppressed.
 * @param srcIndices Optional: receives the indices of the kept objects in
 *        srcRects, in the same order as resRects.
 */
template<typename OBJ, typename GET_RECT_FUNC, typename GET_SCORE_FUNC, typename GET_TYPE_FUNC, typename T>
inline void nms3(const std::vector<OBJ>& srcRects,
                 std::vector<OBJ>& resRects,
                 T thresh,
                 GET_RECT_FUNC GetRect,
                 GET_SCORE_FUNC GetScore,
                 GET_TYPE_FUNC GetType,
                 int neighbors = 0,
                 T minScoresSum = 0,
                 std::vector<size_t>* srcIndices = nullptr)
{
    if (srcIndices != nullptr)
        srcIndices->clear();

    // The output-parameter overloads of the new library are alias-safe; keep
    // the same guarantee for this adapter.
    std::vector<OBJ> srcCopy;
    const std::vector<OBJ>* src = &srcRects;
    if (&srcRects == &resRects)
    {
        srcCopy = srcRects;
        src = &srcCopy;
    }

    if (src->empty())
    {
        resRects.clear();
        return;
    }

    using Type = std::decay_t<decltype(GetType((*src).front()))>;

    struct Group
    {
        Type type;
        std::vector<size_t> indices;
    };
    std::vector<Group> groups;
    groups.reserve(src->size());

    for (size_t i = 0; i < src->size(); ++i)
    {
        const Type type = GetType((*src)[i]);
        auto group = groups.begin();
        for (; group != groups.end(); ++group)
        {
            if (group->type == type)
                break;
        }
        if (group == groups.end())
        {
            groups.push_back(Group{ type, {} });
            group = std::prev(groups.end());
        }
        group->indices.push_back(i);
    }

    nms::NmsOptions options;
    options.iouThreshold = static_cast<double>(thresh);
    options.minNeighbors = neighbors;
    options.minScoreSum = static_cast<double>(minScoresSum);
    // nms3 has no score filter of its own; the detectors filter confidence
    // before calling NMS. Keep every finite score, including negative ones.
    options.scoreThreshold = -std::numeric_limits<double>::max();

    struct Kept
    {
        size_t sourceIndex;
        float score;
    };
    std::vector<Kept> kept;
    kept.reserve(src->size());

    for (const Group& group : groups)
    {
        std::vector<nms::Detection> detections;
        detections.reserve(group.indices.size());
        for (size_t index : group.indices)
        {
            detections.push_back(nms::opencv::fromCv(
                GetRect((*src)[index]), static_cast<float>(GetScore((*src)[index]))));
        }

        const std::vector<nms::Detection> keptGroup = nms::nms(detections, options);
        std::vector<bool> matched(detections.size(), false);
        for (const nms::Detection& detection : keptGroup)
        {
            bool found = false;
            for (size_t i = 0; i < detections.size(); ++i)
            {
                if (!matched[i] && detections[i] == detection)
                {
                    matched[i] = true;
                    kept.push_back(Kept{ group.indices[i], detection.score });
                    found = true;
                    break;
                }
            }
            if (!found)
                throw std::logic_error("NMS returned a detection that was not in its input");
        }
    }

    // Each class is already ordered by score. Merge the classes the same way
    // as the old global NMS did, with deterministic tie-breaking matching the
    // new library (lower source index wins).
    std::stable_sort(kept.begin(), kept.end(), [](const Kept& a, const Kept& b) {
        if (a.score != b.score)
            return a.score > b.score;
        return a.sourceIndex < b.sourceIndex;
    });

    std::vector<OBJ> result;
    result.reserve(kept.size());
    for (const Kept& item : kept)
    {
        result.push_back((*src)[item.sourceIndex]);
        if (srcIndices != nullptr)
            srcIndices->push_back(item.sourceIndex);
    }
    resRects = std::move(result);
}
