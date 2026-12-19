#pragma once

#include <vector>
#include <memory>

#include "defines.h"
#include "trajectory.h"
#include "TrackerSettings.h"

namespace mtracking
{

///
/// \brief The CTracker class
///
class MT_API BaseTracker
{
public:
    BaseTracker() = default;
    BaseTracker(const BaseTracker&) = delete;
    BaseTracker(BaseTracker&&) = delete;
    BaseTracker& operator=(const BaseTracker&) = delete;
    BaseTracker& operator=(BaseTracker&&) = delete;

    virtual ~BaseTracker(void) = default;

    virtual void Update(const regions_t& regions, cv::UMat currFrame, time_point_t frameTime) = 0;
    // distType is not a metric selector: the matching weights always come from TrackerSettings::m_distType.
    // It only switches the mode: DistLocalCartesian matches in the local ENU plane (meters, m_distThresLocalCartesian),
    // overriding the settings even when the DistLocalCartesian weight is 0 (weight fallback 1.0); any other
    // value keeps the pixel mode (m_distThres), also overriding the settings (roadmap H20 - by design).
    virtual void Update(const regions_t& regions, cv::UMat currFrame, time_point_t frameTime, tracking::DistType distType)
    {
        (void)distType;
        Update(regions, currFrame, frameTime);
    }
    virtual void UpdateMat(const regions_t& regions, cv::Mat currFrame, time_point_t frameTime)
    {
        cv::UMat frame = currFrame.getUMat(cv::ACCESS_READ);
        Update(regions, frame, frameTime);
    }

    virtual void GetTracks(std::vector<TrackingObject>& tracks) const = 0;
    virtual std::vector<TrackingObject> GetTracksCopy() const
    {
        std::vector<TrackingObject> tracks;
        GetTracks(tracks);
        return tracks;
    }
    virtual void GetRemovedTracks(std::vector<track_id_t>& trackIDs) const = 0;

    ///
    /// \brief Camera motion compensation hook (global motion compensation).
    /// Concentric trackers (UniversalTracker, ByteTrack) override both methods.
    /// SetCameraMotion receives a previous->current frame affine transform that
    /// is applied after Kalman prediction and before data association.
    ///
    virtual bool SupportsCameraMotion() const { return false; }
    virtual void SetCameraMotion(const cv::Matx23d& /*warp*/) {}

    ///
    /// \brief Factory signature and registry (roadmap M2: registry instead of
    /// a hard-coded switch). Built-in trackers are registered on first use.
    ///
    using CreateFn = std::unique_ptr<BaseTracker> (*)(const TrackerSettings&, float);
    static void RegisterTracker(tracking::TrackerTemplate trackerType, CreateFn fn);

    ///
    /// \brief CreateTracker
    /// Creates a tracker for the given settings. Returns nullptr when the
    /// settings contain an unsupported Kalman/FilterGoal combination
    /// (see TrackerSettings::CheckFilterModel).
    ///
    static std::unique_ptr<BaseTracker> CreateTracker(const TrackerSettings& settings, float fps);
};

} // namespace mtracking

// Backward-compatible global name (roadmap M2, 2.0).
using mtracking::BaseTracker;
