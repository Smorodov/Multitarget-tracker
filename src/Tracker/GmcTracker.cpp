#include "GmcTracker.h"

#include <iostream>
#include <utility>

namespace mtracking
{

GmcTracker::GmcTracker(std::unique_ptr<BaseTracker> inner, const TrackerSettings::GmcSettings& settings)
    : m_inner(std::move(inner)),
      m_gmc(settings)
{
    m_supported = m_inner != nullptr && m_inner->SupportsCameraMotion();
    if (m_inner != nullptr && !m_supported)
    {
        std::cerr << "GMC: the selected tracker does not support camera motion compensation; "
                  << "running without GMC" << std::endl;
    }
}

void GmcTracker::Update(const regions_t& regions, cv::UMat currFrame, time_point_t frameTime)
{
    ApplyAndUpdate(regions, currFrame, frameTime, false, tracking::DistJaccard);
}

void GmcTracker::Update(const regions_t& regions, cv::UMat currFrame, time_point_t frameTime,
                        tracking::DistType distType)
{
    ApplyAndUpdate(regions, currFrame, frameTime, true, distType);
}

void GmcTracker::ApplyAndUpdate(const regions_t& regions, cv::UMat currFrame, time_point_t frameTime,
                                bool useDistType, tracking::DistType distType)
{
    if (m_inner == nullptr)
        return;

    if (!m_supported)
    {
        if (useDistType)
            m_inner->Update(regions, currFrame, frameTime, distType);
        else
            m_inner->Update(regions, currFrame, frameTime);
        return;
    }

    const cv::Matx23d warp = m_gmc.Estimate(currFrame, &regions);
    m_inner->SetCameraMotion(warp);
    if (useDistType)
        m_inner->Update(regions, currFrame, frameTime, distType);
    else
        m_inner->Update(regions, currFrame, frameTime);
}

void GmcTracker::GetTracks(std::vector<TrackingObject>& tracks) const
{
    if (m_inner != nullptr)
        m_inner->GetTracks(tracks);
    else
        tracks.clear();
}

void GmcTracker::GetRemovedTracks(std::vector<track_id_t>& trackIDs) const
{
    if (m_inner != nullptr)
        m_inner->GetRemovedTracks(trackIDs);
    else
        trackIDs.clear();
}

} // namespace mtracking
