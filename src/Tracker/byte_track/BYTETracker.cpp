#include "BYTETracker.h"

#include <algorithm>
#include <limits>

#include "defines.h"
#include "trajectory.h"
#include "TrackerSettings.h"

namespace
{
///
/// \brief ToRotatedRect
/// ByteTrack keeps axis-aligned boxes. The 3-point cv::RotatedRect constructor
/// divides by a zero side for a degenerate box and produces NaN (roadmap M44);
/// the center/size form is well-defined and clamps the sides to >= 1, like
/// CRegion does.
///
cv::RotatedRect ToRotatedRect(const cv::Rect2f& rect)
{
    const cv::Size2f size(std::max(1.f, rect.width), std::max(1.f, rect.height));
    return cv::RotatedRect(cv::Point2f(rect.x + rect.width * 0.5f, rect.y + rect.height * 0.5f), size, 0.f);
}

///
/// \brief SanitizeDetectRect
/// ByteTrack stores the raw bounding box, while a degenerate detection
/// (width/height <= 0) makes the xyah aspect ratio 0/0 in the Kalman filter and
/// poisons the track with NaN (roadmap M44). Clamp the sides to >= 1 like
/// CRegion does for its rotated rect.
///
cv::Rect2f SanitizeDetectRect(const cv::Rect& rect)
{
    return cv::Rect2f(static_cast<float>(rect.x), static_cast<float>(rect.y),
                      std::max(1.f, static_cast<float>(rect.width)),
                      std::max(1.f, static_cast<float>(rect.height)));
}
}

///
byte_track::BYTETracker::BYTETracker(const int& frame_rate,
                                     const int& track_buffer,
                                     const float& track_thresh,
                                     const float& high_thresh,
                                     const float& match_thresh) :
    track_thresh_(track_thresh),
    high_thresh_(high_thresh),
    match_thresh_(match_thresh),
    max_time_lost_(static_cast<size_t>(frame_rate / 30.0 * track_buffer)),
    frame_id_(0),
    track_id_count_(0)
{
}

///
void byte_track::BYTETracker::GetTracks(std::vector<TrackingObject>& tracks) const
{
    tracks.clear();

    if (output_stracks_.size() > tracks.capacity())
        tracks.reserve(output_stracks_.size());
    for (const auto& track : output_stracks_)
    {
        // ByteTrack does not detect abandoned objects (isStatic is always
        // false), but staticTime must still be meaningful: report the time
        // since the last detection/update of the track, like CTrack does.
        // STrack pushes a trace point on every activate/update/reActivate.
        const Trace& trace = track->getTrace();
        const std::chrono::duration<double> period = trace.size() > 0
            ? m_lastFrameTime - trace.at(trace.size() - 1).m_frameTime
            : std::chrono::duration<double>(0);

        const cv::Rect2f rect = track->getRect();
        const cv::RotatedRect rr = ToRotatedRect(rect);
        TrackingObject to(rr, track->getTrackId(), track->getTrace(), false, cvRound(period.count()), false,
            track->getType(), track->getScore(), track->getVelocity());

        tracks.emplace_back(to);
    }
}

///
void byte_track::BYTETracker::GetRemovedTracks(std::vector<track_id_t>& trackIDs) const
{
    // Same contract as CTracker::GetRemovedTracks: replace the content with
    // the IDs removed on the current frame instead of appending to it.
    trackIDs.clear();

    if (removed_stracks_.size() > trackIDs.capacity())
        trackIDs.reserve(removed_stracks_.size());
    for (const auto& remTrack : removed_stracks_)
    {
        trackIDs.emplace_back(remTrack->getTrackId());
    }
}

///
void byte_track::BYTETracker::SetCameraMotion(const cv::Matx23d& warp)
{
    m_pendingWarp = warp;
}

///
void byte_track::BYTETracker::Update(const regions_t& regions, cv::UMat /*currFrame*/, time_point_t frameTime)
{
    m_lastFrameTime = frameTime;

    const cv::Matx23d warp = m_pendingWarp;
    m_pendingWarp = IdentityCameraMotion();
    const bool hasCameraMotion = !IsIdentityCameraMotion(warp);

    ////////////////// Step 1: Get detections //////////////////
    frame_id_++;

    // Create new STracks using the result of object detection
    std::vector<STrackPtr> det_stracks;
    std::vector<STrackPtr> det_low_stracks;

    for (const auto &region : regions)
    {
        const auto strack = std::make_shared<STrack>(SanitizeDetectRect(region.m_brect), region.m_confidence, region.m_type, frameTime);
        if (region.m_confidence >= track_thresh_)
            det_stracks.push_back(strack);
        else
            det_low_stracks.push_back(strack);
    }

    // Create lists of existing STrack
    std::vector<STrackPtr> active_stracks;
    std::vector<STrackPtr> non_active_stracks;
    std::vector<STrackPtr> strack_pool;

    for (const auto& tracked_strack : tracked_stracks_)
    {
        if (!tracked_strack->isActivated())
            non_active_stracks.push_back(tracked_strack);
        else
            active_stracks.push_back(tracked_strack);
    }

    strack_pool = jointStracks(active_stracks, lost_stracks_);

    // Predict current pose by KF and move it with the global camera motion
    // before association.
    for (auto &strack : strack_pool)
    {
        strack->predict();
        if (hasCameraMotion)
            strack->ApplyCameraMotion(warp);
    }

    // Unconfirmed tracks are not Kalman-predicted in ByteTrack, but their
    // association rectangles still need to follow the camera (step 4).
    if (hasCameraMotion)
    {
        for (auto &strack : non_active_stracks)
            strack->ApplyCameraMotion(warp);
    }

    ////////////////// Step 2: First association, with IoU //////////////////
    std::vector<STrackPtr> current_tracked_stracks;
    std::vector<STrackPtr> remain_tracked_stracks;
    std::vector<STrackPtr> remain_det_stracks;
    std::vector<STrackPtr> refind_stracks;

    {
        std::vector<std::vector<int>> matches_idx;
        std::vector<size_t> unmatch_detection_idx, unmatch_track_idx;

        const auto dists = calcIouDistance(strack_pool, det_stracks);
        linearAssignment(dists, strack_pool.size(), det_stracks.size(), match_thresh_,
                         matches_idx, unmatch_track_idx, unmatch_detection_idx);

        for (const auto &match_idx : matches_idx)
        {
            const auto track = strack_pool[match_idx[0]];
            const auto det = det_stracks[match_idx[1]];
            if (track->getSTrackState() == STrackState::Tracked)
            {
                track->update(*det, frame_id_, frameTime);
                current_tracked_stracks.push_back(track);
            }
            else
            {
                track->reActivate(*det, frame_id_, -1, frameTime);
                refind_stracks.push_back(track);
            }
        }

        for (const auto &unmatch_idx : unmatch_detection_idx)
        {
            remain_det_stracks.push_back(det_stracks[unmatch_idx]);
        }

        for (const auto &unmatch_idx : unmatch_track_idx)
        {
            if (strack_pool[unmatch_idx]->getSTrackState() == STrackState::Tracked)
                remain_tracked_stracks.push_back(strack_pool[unmatch_idx]);
        }
    }

    ////////////////// Step 3: Second association, using low score dets //////////////////
    std::vector<STrackPtr> current_lost_stracks;

    {
        std::vector<std::vector<int>> matches_idx;
        std::vector<size_t> unmatch_track_idx, unmatch_detection_idx;

        const auto dists = calcIouDistance(remain_tracked_stracks, det_low_stracks);
        linearAssignment(dists, remain_tracked_stracks.size(), det_low_stracks.size(), 0.5,
                         matches_idx, unmatch_track_idx, unmatch_detection_idx);

        for (const auto &match_idx : matches_idx)
        {
            const auto track = remain_tracked_stracks[match_idx[0]];
            const auto det = det_low_stracks[match_idx[1]];
            if (track->getSTrackState() == STrackState::Tracked)
            {
                track->update(*det, frame_id_, frameTime);
                current_tracked_stracks.push_back(track);
            }
            else
            {
                track->reActivate(*det, frame_id_, -1, frameTime);
                refind_stracks.push_back(track);
            }
        }

        for (const auto &unmatch_track : unmatch_track_idx)
        {
            const auto track = remain_tracked_stracks[unmatch_track];
            if (track->getSTrackState() != STrackState::Lost)
            {
                track->markAsLost();
                current_lost_stracks.push_back(track);
            }
        }
    }

    ////////////////// Step 4: Init new stracks //////////////////
    std::vector<STrackPtr> current_removed_stracks;

    {
        std::vector<size_t> unmatch_detection_idx;
        std::vector<size_t> unmatch_unconfirmed_idx;
        std::vector<std::vector<int>> matches_idx;

        // Deal with unconfirmed tracks, usually tracks with only one beginning frame
        const auto dists = calcIouDistance(non_active_stracks, remain_det_stracks);
        linearAssignment(dists, non_active_stracks.size(), remain_det_stracks.size(), 0.7,
                         matches_idx, unmatch_unconfirmed_idx, unmatch_detection_idx);

        for (const auto &match_idx : matches_idx)
        {
            non_active_stracks[match_idx[0]]->update(*remain_det_stracks[match_idx[1]], frame_id_, frameTime);
            current_tracked_stracks.push_back(non_active_stracks[match_idx[0]]);
        }

        for (const auto &unmatch_idx : unmatch_unconfirmed_idx)
        {
            const auto track = non_active_stracks[unmatch_idx];
            track->markAsRemoved();
            current_removed_stracks.push_back(track);
        }

        // Add new stracks
        for (const auto &unmatch_idx : unmatch_detection_idx)
        {
            const auto track = remain_det_stracks[unmatch_idx];
            if (track->getScore() < high_thresh_)
                continue;

            track_id_count_++;
            track->activate(frame_id_, track_id_count_, frameTime);
            current_tracked_stracks.push_back(track);
        }
    }

    ////////////////// Step 5: Update state //////////////////
    for (const auto &lost_strack : lost_stracks_)
    {
        if (frame_id_ - lost_strack->getFrameId() > max_time_lost_)
        {
            lost_strack->markAsRemoved();
            current_removed_stracks.push_back(lost_strack);
        }
    }

    // Keep only the tracks removed on this frame. Accumulating them forever
    // leaked memory on long videos, and GetRemovedTracks only reports the
    // current frame removals anyway (same contract as CTracker).
    removed_stracks_ = current_removed_stracks;

    tracked_stracks_ = jointStracks(current_tracked_stracks, refind_stracks);
    lost_stracks_ = subStracks(jointStracks(subStracks(lost_stracks_, tracked_stracks_), current_lost_stracks), removed_stracks_);

    std::vector<STrackPtr> tracked_stracks_out, lost_stracks_out;
    removeDuplicateStracks(tracked_stracks_, lost_stracks_, tracked_stracks_out, lost_stracks_out);
    tracked_stracks_ = tracked_stracks_out;
    lost_stracks_ = lost_stracks_out;


    output_stracks_.clear();
    for (const auto &track : tracked_stracks_)
    {
        if (track->isActivated())
            output_stracks_.push_back(track);
    }
}

///
std::vector<byte_track::BYTETracker::STrackPtr> byte_track::BYTETracker::jointStracks(const std::vector<STrackPtr> &a_tlist,
                                                                                      const std::vector<STrackPtr> &b_tlist) const
{
    std::map<size_t, size_t> exists;
    std::vector<STrackPtr> res;
    for (size_t i = 0; i < a_tlist.size(); i++)
    {
        exists.emplace(a_tlist[i]->getTrackId(), 1);
        res.push_back(a_tlist[i]);
    }
    for (size_t i = 0; i < b_tlist.size(); i++)
    {
        const size_t &tid = b_tlist[i]->getTrackId();
        if (!exists[tid] || exists.count(tid) == 0)
        {
            exists[tid] = 1;
            res.push_back(b_tlist[i]);
        }
    }
    return res;
}

///
std::vector<byte_track::BYTETracker::STrackPtr> byte_track::BYTETracker::subStracks(const std::vector<STrackPtr> &a_tlist,
                                                                                    const std::vector<STrackPtr> &b_tlist) const
{
    std::map<size_t, STrackPtr> stracks;
    for (size_t i = 0; i < a_tlist.size(); i++)
    {
        stracks.emplace(a_tlist[i]->getTrackId(), a_tlist[i]);
    }

    for (size_t i = 0; i < b_tlist.size(); i++)
    {
        const size_t&tid = b_tlist[i]->getTrackId();
        if (stracks.count(tid) != 0)
            stracks.erase(tid);
    }

    std::vector<STrackPtr> res;
    std::map<size_t, STrackPtr>::iterator it;
    for (it = stracks.begin(); it != stracks.end(); ++it)
    {
        res.push_back(it->second);
    }

    return res;
}

///
void byte_track::BYTETracker::removeDuplicateStracks(const std::vector<STrackPtr> &a_stracks,
                                                     const std::vector<STrackPtr> &b_stracks,
                                                     std::vector<STrackPtr> &a_res,
                                                     std::vector<STrackPtr> &b_res) const
{
    const auto ious = calcIouDistance(a_stracks, b_stracks);

    std::vector<std::pair<size_t, size_t>> overlapping_combinations;
    for (size_t i = 0; i < ious.size(); i++)
    {
        for (size_t j = 0; j < ious[i].size(); j++)
        {
            if (ious[i][j] < 0.15)
                overlapping_combinations.emplace_back(i, j);
        }
    }

    std::vector<bool> a_overlapping(a_stracks.size(), false), b_overlapping(b_stracks.size(), false);
    for (const auto &[a_idx, b_idx] : overlapping_combinations)
    {
        const size_t timep = a_stracks[a_idx]->getFrameId() - a_stracks[a_idx]->getStartFrameId();
        const size_t timeq = b_stracks[b_idx]->getFrameId() - b_stracks[b_idx]->getStartFrameId();
        if (timep > timeq)
            b_overlapping[b_idx] = true;
        else
            a_overlapping[a_idx] = true;
    }

    for (size_t ai = 0; ai < a_stracks.size(); ai++)
    {
        if (!a_overlapping[ai])
            a_res.push_back(a_stracks[ai]);
    }

    for (size_t bi = 0; bi < b_stracks.size(); bi++)
    {
        if (!b_overlapping[bi])
            b_res.push_back(b_stracks[bi]);
    }
}

///
void byte_track::BYTETracker::linearAssignment(const std::vector<std::vector<float>> &cost_matrix,
                                               const size_t &cost_matrix_size,
                                               const size_t &cost_matrix_size_size,
                                               const float &thresh,
                                               std::vector<std::vector<int>> &matches,
                                               std::vector<size_t> &a_unmatched,
                                               std::vector<size_t> &b_unmatched) const
{
    if (cost_matrix.size() == 0)
    {
        for (size_t i = 0; i < cost_matrix_size; i++)
        {
            a_unmatched.push_back(i);
        }
        for (size_t i = 0; i < cost_matrix_size_size; i++)
        {
            b_unmatched.push_back(i);
        }
        return;
    }

    std::vector<int> rowsol;
    std::vector<int> colsol;
    execLapjv(cost_matrix, rowsol, colsol, true, thresh);
    for (size_t i = 0; i < rowsol.size(); i++)
    {
        if (rowsol[i] >= 0)
            matches.push_back({ (int)i, rowsol[i] });
        else
            a_unmatched.push_back(i);
    }

    for (size_t i = 0; i < colsol.size(); i++)
    {
        if (colsol[i] < 0)
            b_unmatched.push_back(i);
    }
}

///
std::vector<std::vector<float>> byte_track::BYTETracker::calcIous(const std::vector<cv::Rect2f> &a_rect,
                                                                  const std::vector<cv::Rect2f> &b_rect) const
{
    std::vector<std::vector<float>> ious;
    if (a_rect.size() * b_rect.size() == 0)
        return ious;

    ious.resize(a_rect.size());
    for (size_t i = 0; i < ious.size(); i++)
    {
        ious[i].resize(b_rect.size());
    }

    auto calcIoU = [](const cv::Rect2f& r1, const cv::Rect2f& r2)
    {
        const float box_area = (r2.width + 1) * (r2.height + 1);
        const float iw = std::min(r1.x + r1.width, r2.x + r2.width) - std::max(r1.x, r2.x) + 1;
        float iou = 0;
        if (iw > 0)
        {
            const float ih = std::min(r1.y + r1.height, r2.y + r2.height) - std::max(r1.y, r2.y) + 1;
            if (ih > 0)
            {
                const float ua = (r1.width + 1) * (r1.height + 1) + box_area - iw * ih;
                iou = iw * ih / ua;
            }
        }
        return iou;
    };

    for (size_t bi = 0; bi < b_rect.size(); bi++)
    {
        for (size_t ai = 0; ai < a_rect.size(); ai++)
        {
            ious[ai][bi] = calcIoU(b_rect[bi], a_rect[ai]);
        }
    }
    return ious;
}

///
std::vector<std::vector<float> > byte_track::BYTETracker::calcIouDistance(const std::vector<STrackPtr> &a_tracks,
                                                                          const std::vector<STrackPtr> &b_tracks) const
{
    std::vector<cv::Rect2f> a_rects, b_rects;
    for (size_t i = 0; i < a_tracks.size(); i++)
    {
        a_rects.push_back(a_tracks[i]->getAssocRect());
    }

    for (size_t i = 0; i < b_tracks.size(); i++)
    {
        b_rects.push_back(b_tracks[i]->getAssocRect());
    }

    const auto ious = calcIous(a_rects, b_rects);

    std::vector<std::vector<float>> cost_matrix;
    for (size_t i = 0; i < ious.size(); i++)
    {
        std::vector<float> iou;
        for (size_t j = 0; j < ious[i].size(); j++)
        {
            iou.push_back(1 - ious[i][j]);
        }
        cost_matrix.push_back(iou);
    }

    return cost_matrix;
}

///
double byte_track::BYTETracker::execLapjv(const std::vector<std::vector<float>> &cost,
                                          std::vector<int> &rowsol,
                                          std::vector<int> &colsol,
                                          bool extend_cost,
                                          float cost_limit,
                                          bool return_cost) const
{
    std::vector<std::vector<float> > cost_c;
    cost_c.assign(cost.begin(), cost.end());

    std::vector<std::vector<float> > cost_c_extended;

    size_t n_rows = cost.size();
    size_t n_cols = cost[0].size();
    rowsol.resize(n_rows);
    colsol.resize(n_cols);

    size_t n = 0;
    if (n_rows == n_cols)
    {
        n = n_rows;
    }
    else
    {
        if (!extend_cost)
            throw std::runtime_error("The `extend_cost` variable should set True");
    }

    if (extend_cost || cost_limit < std::numeric_limits<float>::max())
    {
        n = n_rows + n_cols;
        cost_c_extended.resize(n);
        for (size_t i = 0; i < cost_c_extended.size(); i++)
            cost_c_extended[i].resize(n);

        if (cost_limit < std::numeric_limits<float>::max())
        {
            for (size_t i = 0; i < cost_c_extended.size(); i++)
            {
                for (size_t j = 0; j < cost_c_extended[i].size(); j++)
                {
                    cost_c_extended[i][j] = cost_limit / 2.0f;
                }
            }
        }
        else
        {
            float cost_max = -1;
            for (size_t i = 0; i < cost_c.size(); i++)
            {
                for (size_t j = 0; j < cost_c[i].size(); j++)
                {
                    if (cost_c[i][j] > cost_max)
                        cost_max = cost_c[i][j];
                }
            }
            for (size_t i = 0; i < cost_c_extended.size(); i++)
            {
                for (size_t j = 0; j < cost_c_extended[i].size(); j++)
                {
                    cost_c_extended[i][j] = cost_max + 1;
                }
            }
        }

        for (size_t i = n_rows; i < cost_c_extended.size(); i++)
        {
            for (size_t j = n_cols; j < cost_c_extended[i].size(); j++)
            {
                cost_c_extended[i][j] = 0;
            }
        }
        for (size_t i = 0; i < n_rows; i++)
        {
            for (size_t j = 0; j < n_cols; j++)
            {
                cost_c_extended[i][j] = cost_c[i][j];
            }
        }

        cost_c.clear();
        cost_c.assign(cost_c_extended.begin(), cost_c_extended.end());
    }

    std::vector<int> x_c(n, -1);
    std::vector<int> y_c(n, 0);

    int ret = lapjv_internal(n, cost_c, x_c, y_c);
    if (ret != 0)
        throw std::runtime_error("The result of lapjv_internal() is invalid.");

    double opt = 0.0;

    if (n != n_rows)
    {
        for (size_t i = 0; i < n; i++)
        {
            if (x_c[i] >= n_cols)
                x_c[i] = -1;
            if (y_c[i] >= n_rows)
                y_c[i] = -1;
        }
        for (size_t i = 0; i < n_rows; i++)
        {
            rowsol[i] = x_c[i];
        }
        for (size_t i = 0; i < n_cols; i++)
        {
            colsol[i] = y_c[i];
        }

        if (return_cost)
        {
            for (size_t i = 0; i < rowsol.size(); i++)
            {
                if (rowsol[i] != -1)
                    opt += cost_c[i][rowsol[i]];
            }
        }
    }
    else if (return_cost)
    {
        for (size_t i = 0; i < rowsol.size(); i++)
        {
            opt += cost_c[i][rowsol[i]];
        }
    }

    return opt;
}
