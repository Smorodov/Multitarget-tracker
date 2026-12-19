#pragma once

#include <cstddef>
#include <opencv2/opencv.hpp>

#include "KalmanFilter.h"
#include "trajectory.h"

namespace byte_track
{
enum class STrackState {
    New = 0,
    Tracked = 1,
    Lost = 2,
    Removed = 3,
};

class STrack
{
public:
    STrack(const cv::Rect2f& rect, const float& score, objtype_t type, time_point_t currTime);
    ~STrack() = default;

    const cv::Rect2f& getRect() const;
    /// Rect of the last detection transformed into the current frame by the
    /// accumulated camera motion; used only for IoU association.
    cv::Rect2f getAssocRect() const;
    const STrackState& getSTrackState() const;

    const bool& isActivated() const;
    const float& getScore() const;
    const size_t& getTrackId() const;
    const size_t& getFrameId() const;
    const size_t& getStartFrameId() const;
    const size_t& getTrackletLength() const;
    objtype_t getType() const;
    const Trace& getTrace() const;
    cv::Vec<track_t, 2> getVelocity() const;

    void activate(const size_t& frame_id, const size_t& track_id, time_point_t currTime);
    void reActivate(const STrack &new_track, const size_t &frame_id, const int &new_track_id, time_point_t currTime); // new_track_id = -1

    void predict();
    void ApplyCameraMotion(const cv::Matx23d& warp);
    void update(const STrack &new_track, const size_t &frame_id, time_point_t currTime);

    void markAsLost();
    void markAsRemoved();

private:
    KalmanFilter kalman_filter_;
    KalmanFilter::StateMean mean_;
    KalmanFilter::StateCov covariance_;

    objtype_t type_ = bad_type;
    cv::Rect2f rect_;
    STrackState state_{ STrackState::New };

    bool is_activated_ = false;
    float score_ = 0.f;
    size_t track_id_ = 0;
    size_t frame_id_ = 0;
    size_t start_frame_id_ = 0;
    size_t tracklet_len_ = 0;

    Trace trace_;
    cv::Matx23d camera_warp_{ 1, 0, 0, 0, 1, 0 };

    void updateRect();
};
}