#pragma once

#include <memory>

#include "BaseTracker.h"
#include "GlobalMotionCompensation.h"

namespace mtracking
{

///
/// \brief Decorator that estimates global camera motion from the frame and
///        forwards it to the wrapped tracker before each Update().
///
class GmcTracker final : public BaseTracker
{
public:
    GmcTracker(std::unique_ptr<BaseTracker> inner, const TrackerSettings::GmcSettings& settings);

    void Update(const regions_t& regions, cv::UMat currFrame, time_point_t frameTime) override;
    void Update(const regions_t& regions, cv::UMat currFrame, time_point_t frameTime,
                tracking::DistType distType) override;

    void GetTracks(std::vector<TrackingObject>& tracks) const override;
    void GetRemovedTracks(std::vector<track_id_t>& trackIDs) const override;

private:
    void ApplyAndUpdate(const regions_t& regions, cv::UMat currFrame, time_point_t frameTime,
                        bool useDistType, tracking::DistType distType);

    std::unique_ptr<BaseTracker> m_inner;
    GlobalMotionCompensation m_gmc;
    bool m_supported = false;
};

} // namespace mtracking
