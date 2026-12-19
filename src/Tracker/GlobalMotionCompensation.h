#pragma once

#include <cstddef>
#include <vector>

#include <opencv2/core.hpp>

#include "defines.h"
#include "TrackerSettings.h"

namespace mtracking
{

///
/// \brief Identity affine transform for camera motion (prev -> curr).
///
inline cv::Matx23d IdentityCameraMotion()
{
    return cv::Matx23d(1, 0, 0,
                       0, 1, 0);
}

///
/// \brief Returns true when the warp is (numerically) the identity.
///
bool IsIdentityCameraMotion(const cv::Matx23d& warp, double eps = 1e-9);

///
/// \brief Compose camera motion: result = after(before(point)).
/// Both transforms map a frame coordinate system to the next one.
///
cv::Matx23d ComposeCameraMotion(const cv::Matx23d& after, const cv::Matx23d& before);

///
/// \brief Decompose a partial affine transform into uniform scale and
///        clockwise (image-space) rotation angle in degrees.
///
void DecomposeCameraMotion(const cv::Matx23d& warp, double& scale, double& angleDeg);

///
/// \brief Wrap an undirected orientation angle (period 180 degrees) into (-90, 90].
///
double NormalizeHalfTurnDeg(double angle);

Point_t WarpPoint(const cv::Matx23d& warp, const Point_t& pt);
cv::Rect WarpRect(const cv::Matx23d& warp, const cv::Rect& rect);
cv::Rect_<track_t> WarpRectF(const cv::Matx23d& warp, const cv::Rect_<track_t>& rect);
cv::Rect2f WarpRect2f(const cv::Matx23d& warp, const cv::Rect2f& rect);
cv::RotatedRect WarpRotatedRect(const cv::Matx23d& warp, const cv::RotatedRect& rect);
CRegion WarpRegion(const CRegion& region, const cv::Matx23d& warp);

///
/// \brief Estimates global camera motion between consecutive frames.
///
/// The returned 2x3 affine matrix maps coordinates of the previous frame to
/// coordinates of the current frame (full frame resolution). On the first
/// frame, for an empty/too small frame, on a resolution change and on any
/// estimation failure the identity matrix is returned.
///
class GlobalMotionCompensation
{
public:
    explicit GlobalMotionCompensation(const TrackerSettings::GmcSettings& settings);

    cv::Matx23d Estimate(const cv::UMat& frame, const regions_t* regions = nullptr);
    void Reset();

private:
    cv::Mat BuildMask(const regions_t* regions,
                      const cv::Size& fullSize,
                      const cv::Size& smallSize) const;
    void WarnRejected(const char* reason);

    TrackerSettings::GmcSettings m_settings;
    cv::Mat m_prevGray;
    cv::Mat m_prevMask;
    cv::Size m_prevSize;
    // Feature points in m_prevGray. They are tracked frame-to-frame with
    // pyrLK (as point trails) and periodically re-detected with GFTT, which
    // keeps the per-frame cost at the LK + RANSAC level instead of paying a
    // full-image corner detection on every frame.
    std::vector<cv::Point2f> m_prevPoints;
    int m_framesSinceDetect = 0;
    size_t m_rejectCount = 0;
};

} // namespace mtracking

using mtracking::GlobalMotionCompensation;
using mtracking::IdentityCameraMotion;
using mtracking::IsIdentityCameraMotion;
using mtracking::ComposeCameraMotion;
using mtracking::DecomposeCameraMotion;
using mtracking::NormalizeHalfTurnDeg;
using mtracking::WarpPoint;
using mtracking::WarpRect;
using mtracking::WarpRectF;
using mtracking::WarpRect2f;
using mtracking::WarpRotatedRect;
using mtracking::WarpRegion;
