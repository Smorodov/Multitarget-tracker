#include "GlobalMotionCompensation.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

namespace mtracking
{

bool IsIdentityCameraMotion(const cv::Matx23d& warp, double eps)
{
    return std::fabs(warp(0, 0) - 1.0) <= eps &&
           std::fabs(warp(1, 1) - 1.0) <= eps &&
           std::fabs(warp(0, 1)) <= eps &&
           std::fabs(warp(1, 0)) <= eps &&
           std::fabs(warp(0, 2)) <= eps &&
           std::fabs(warp(1, 2)) <= eps;
}

cv::Matx23d ComposeCameraMotion(const cv::Matx23d& after, const cv::Matx23d& before)
{
    const double r00 = after(0, 0) * before(0, 0) + after(0, 1) * before(1, 0);
    const double r01 = after(0, 0) * before(0, 1) + after(0, 1) * before(1, 1);
    const double tx = after(0, 0) * before(0, 2) + after(0, 1) * before(1, 2) + after(0, 2);
    const double r10 = after(1, 0) * before(0, 0) + after(1, 1) * before(1, 0);
    const double r11 = after(1, 0) * before(0, 1) + after(1, 1) * before(1, 1);
    const double ty = after(1, 0) * before(0, 2) + after(1, 1) * before(1, 2) + after(1, 2);
    return cv::Matx23d(r00, r01, tx,
                       r10, r11, ty);
}

void DecomposeCameraMotion(const cv::Matx23d& warp, double& scale, double& angleDeg)
{
    const double r00 = warp(0, 0);
    const double r01 = warp(0, 1);
    const double r10 = warp(1, 0);
    const double r11 = warp(1, 1);
    const double det = r00 * r11 - r01 * r10;
    scale = std::sqrt(std::fabs(det));
    angleDeg = std::atan2(r10, r00) * 180.0 / CV_PI;
}

Point_t WarpPoint(const cv::Matx23d& warp, const Point_t& pt)
{
    if (IsIdentityCameraMotion(warp))
        return pt;
    const double x = warp(0, 0) * pt.x + warp(0, 1) * pt.y + warp(0, 2);
    const double y = warp(1, 0) * pt.x + warp(1, 1) * pt.y + warp(1, 2);
    return Point_t(static_cast<track_t>(x), static_cast<track_t>(y));
}

namespace
{

void WarpRectCorners(const cv::Matx23d& warp, double x, double y, double w, double h,
                     double& minX, double& minY, double& maxX, double& maxY)
{
    const double xs[4] = { x, x + w, x + w, x };
    const double ys[4] = { y, y, y + h, y + h };
    minX = minY = std::numeric_limits<double>::max();
    maxX = maxY = -std::numeric_limits<double>::max();
    for (int i = 0; i < 4; ++i)
    {
        const double tx = warp(0, 0) * xs[i] + warp(0, 1) * ys[i] + warp(0, 2);
        const double ty = warp(1, 0) * xs[i] + warp(1, 1) * ys[i] + warp(1, 2);
        minX = std::min(minX, tx);
        maxX = std::max(maxX, tx);
        minY = std::min(minY, ty);
        maxY = std::max(maxY, ty);
    }
}

} // namespace

double NormalizeHalfTurnDeg(double angle)
{
    angle = std::fmod(angle, 180.0);
    if (angle <= -90.0)
        angle += 180.0;
    else if (angle > 90.0)
        angle -= 180.0;
    return angle;
}

cv::Rect WarpRect(const cv::Matx23d& warp, const cv::Rect& rect)
{
    if (IsIdentityCameraMotion(warp))
        return rect;
    double minX, minY, maxX, maxY;
    WarpRectCorners(warp, rect.x, rect.y, rect.width, rect.height, minX, minY, maxX, maxY);
    const int x0 = cvRound(minX);
    const int y0 = cvRound(minY);
    int x1 = cvRound(maxX);
    int y1 = cvRound(maxY);
    if (x1 <= x0)
        x1 = x0 + 1;
    if (y1 <= y0)
        y1 = y0 + 1;
    return cv::Rect(x0, y0, x1 - x0, y1 - y0);
}

cv::Rect_<track_t> WarpRectF(const cv::Matx23d& warp, const cv::Rect_<track_t>& rect)
{
    if (IsIdentityCameraMotion(warp))
        return rect;
    double minX, minY, maxX, maxY;
    WarpRectCorners(warp, rect.x, rect.y, rect.width, rect.height, minX, minY, maxX, maxY);
    return cv::Rect_<track_t>(static_cast<track_t>(minX),
                              static_cast<track_t>(minY),
                              std::max<track_t>(1e-3f, static_cast<track_t>(maxX - minX)),
                              std::max<track_t>(1e-3f, static_cast<track_t>(maxY - minY)));
}

cv::Rect2f WarpRect2f(const cv::Matx23d& warp, const cv::Rect2f& rect)
{
    if (IsIdentityCameraMotion(warp))
        return rect;
    double minX, minY, maxX, maxY;
    WarpRectCorners(warp, rect.x, rect.y, rect.width, rect.height, minX, minY, maxX, maxY);
    return cv::Rect2f(static_cast<float>(minX),
                      static_cast<float>(minY),
                      std::max(1e-3f, static_cast<float>(maxX - minX)),
                      std::max(1e-3f, static_cast<float>(maxY - minY)));
}

cv::RotatedRect WarpRotatedRect(const cv::Matx23d& warp, const cv::RotatedRect& rect)
{
    if (IsIdentityCameraMotion(warp))
        return rect;
    double scale = 1.0;
    double angleDeg = 0.0;
    DecomposeCameraMotion(warp, scale, angleDeg);
    const Point_t center = WarpPoint(warp, Point_t(rect.center.x, rect.center.y));
    return cv::RotatedRect(cv::Point2f(static_cast<float>(center.x), static_cast<float>(center.y)),
                           cv::Size2f(std::max(1e-3f, static_cast<float>(rect.size.width * scale)),
                                      std::max(1e-3f, static_cast<float>(rect.size.height * scale))),
                           static_cast<float>(NormalizeHalfTurnDeg(static_cast<double>(rect.angle) + angleDeg)));
}

CRegion WarpRegion(const CRegion& region, const cv::Matx23d& warp)
{
    if (IsIdentityCameraMotion(warp))
        return region;
    CRegion result = region;
    result.m_rrect = WarpRotatedRect(warp, region.m_rrect);
    result.m_brect = result.m_rrect.boundingRect();
    return result;
}

GlobalMotionCompensation::GlobalMotionCompensation(const TrackerSettings::GmcSettings& settings)
    : m_settings(settings)
{
    m_settings.m_downscale = std::max(1, m_settings.m_downscale);
    m_settings.m_maxCorners = std::max(10, m_settings.m_maxCorners);
    m_settings.m_qualityLevel = std::min(0.5, std::max(1e-4, m_settings.m_qualityLevel));
    m_settings.m_minDistance = std::max(0.0, m_settings.m_minDistance);
    m_settings.m_blockSize = std::max(1, m_settings.m_blockSize);
    m_settings.m_ransacReprojThreshold = std::max(0.1, m_settings.m_ransacReprojThreshold);
    m_settings.m_minInlierRatio = std::min(1.0, std::max(0.0, m_settings.m_minInlierRatio));
}

namespace
{
// Periodically re-seed the tracked feature points with fresh GFTT corners.
// Between re-detections the existing points are simply tracked from frame to
// frame with pyrLK, which avoids paying a full-image corner detection on every
// frame while keeping frame-to-frame motion sub-pixel accurate.
constexpr int kMaxPointAgeFrames = 30;
} // namespace

void GlobalMotionCompensation::Reset()
{
    m_prevGray.release();
    m_prevMask.release();
    m_prevSize = cv::Size();
    m_prevPoints.clear();
    m_framesSinceDetect = 0;
    m_rejectCount = 0;
}

void GlobalMotionCompensation::WarnRejected(const char* reason)
{
    ++m_rejectCount;
    if (m_rejectCount == 1 || (m_rejectCount % 100) == 0)
    {
        std::cerr << "GMC: camera motion rejected (" << reason
                  << "), using identity" << std::endl;
    }
}

cv::Mat GlobalMotionCompensation::BuildMask(const regions_t* regions,
                                            const cv::Size& fullSize,
                                            const cv::Size& smallSize) const
{
    if (!m_settings.m_maskDetections || !regions || regions->empty())
        return cv::Mat();

    cv::Mat mask(smallSize, CV_8UC1, cv::Scalar(255));
    const double sx = static_cast<double>(smallSize.width) / static_cast<double>(fullSize.width);
    const double sy = static_cast<double>(smallSize.height) / static_cast<double>(fullSize.height);
    const cv::Rect smallRect(0, 0, smallSize.width, smallSize.height);

    for (const CRegion& region : *regions)
    {
        const cv::Rect& box = region.m_brect;
        if (box.width <= 0 || box.height <= 0)
            continue;

        const int left = static_cast<int>(std::floor(box.x * sx));
        const int top = static_cast<int>(std::floor(box.y * sy));
        const int right = static_cast<int>(std::ceil((box.x + box.width) * sx));
        const int bottom = static_cast<int>(std::ceil((box.y + box.height) * sy));
        cv::Rect roi = cv::Rect(left, top, right - left, bottom - top) & smallRect;
        if (roi.width > 0 && roi.height > 0)
            mask(roi).setTo(0);
    }
    return mask;
}

cv::Matx23d GlobalMotionCompensation::Estimate(const cv::UMat& frame, const regions_t* regions)
{
    const cv::Matx23d identity = IdentityCameraMotion();

    if (frame.empty() || frame.cols < 16 || frame.rows < 16 || frame.depth() != CV_8U)
    {
        Reset();
        return identity;
    }

    const cv::Size fullSize = frame.size();
    const int channels = frame.channels();

    if (channels != 1 && channels != 3 && channels != 4)
    {
        Reset();
        return identity;
    }

    // Resolution change: previous frame and mask are no longer comparable.
    if (!m_prevSize.empty() && m_prevSize != fullSize)
        Reset();

    cv::UMat grayUMat;
    try
    {
        if (m_settings.m_downscale > 1)
        {
            // Downscale first, then convert to gray: resizing the single
            // channel result is cheaper, but doing the color conversion on
            // the already downscaled image is cheaper still for BGR/BGRA.
            // Prep stays in UMat so an OpenCL-backed input never needs a
            // full-frame host download.
            const double fx = 1.0 / static_cast<double>(m_settings.m_downscale);
            const double fy = 1.0 / static_cast<double>(m_settings.m_downscale);
            if (channels == 1)
            {
                cv::resize(frame, grayUMat, cv::Size(), fx, fy, cv::INTER_LINEAR);
            }
            else
            {
                cv::UMat smallColor;
                cv::resize(frame, smallColor, cv::Size(), fx, fy, cv::INTER_LINEAR);
                cv::cvtColor(smallColor, grayUMat,
                             channels == 3 ? cv::COLOR_BGR2GRAY : cv::COLOR_BGRA2GRAY);
            }
        }
        else
        {
            if (channels == 1)
                grayUMat = frame;
            else
                cv::cvtColor(frame, grayUMat,
                             channels == 3 ? cv::COLOR_BGR2GRAY : cv::COLOR_BGRA2GRAY);
        }
    }
    catch (const cv::Exception&)
    {
        Reset();
        return identity;
    }

    if (grayUMat.empty() || grayUMat.cols < 4 || grayUMat.rows < 4)
    {
        Reset();
        return identity;
    }

    // Download only the downscaled single-channel image (a quarter of the
    // original frame or less); the corner detection and sparse flow run on
    // CPU. Clone releases the temporary UMat host mapping immediately.
    cv::Mat graySmall;
    try
    {
        grayUMat.copyTo(graySmall);
    }
    catch (const cv::Exception&)
    {
        Reset();
        return identity;
    }

    cv::Mat curMask = BuildMask(regions, fullSize, graySmall.size());

    const size_t minKeepPoints =
        std::max<size_t>(50, static_cast<size_t>(m_settings.m_maxCorners) / 4);

    auto detectPoints = [this](const cv::Mat& gray,
                               const cv::Mat& featureMask,
                               std::vector<cv::Point2f>& points)
    {
        points.clear();
        cv::Mat detected;
        cv::goodFeaturesToTrack(gray, detected,
                                m_settings.m_maxCorners,
                                m_settings.m_qualityLevel,
                                m_settings.m_minDistance,
                                featureMask,
                                m_settings.m_blockSize,
                                false,
                                0.04);
        if (detected.empty())
            return;
        if (detected.channels() != 2 || !detected.isContinuous())
            detected = detected.reshape(2, 1).clone();
        else
            detected = detected.reshape(2, 1);
        const cv::Point2f* p = detected.ptr<cv::Point2f>();
        const size_t count = detected.total();
        points.reserve(count);
        for (size_t i = 0; i < count; ++i)
            points.push_back(p[i]);
    };

    // First frame: remember it, seed the tracked points and report identity.
    if (m_prevGray.empty())
    {
        try
        {
            const cv::Mat prevFeatureMask = m_settings.m_maskDetections ? curMask : cv::Mat();
            detectPoints(graySmall, prevFeatureMask, m_prevPoints);
        }
        catch (const cv::Exception&)
        {
            m_prevPoints.clear();
        }
        m_prevGray = graySmall;
        m_prevMask = curMask;
        m_prevSize = fullSize;
        m_framesSinceDetect = 0;
        return identity;
    }

    cv::Matx23d result = identity;
    bool accepted = false;

    try
    {
        // Re-detect when the point pool gets old or too small; otherwise keep
        // tracking the carried points from the previous frame.
        if (m_framesSinceDetect >= kMaxPointAgeFrames ||
            m_prevPoints.size() < minKeepPoints)
        {
            const cv::Mat prevFeatureMask = m_settings.m_maskDetections ? m_prevMask : cv::Mat();
            detectPoints(m_prevGray, prevFeatureMask, m_prevPoints);
            m_framesSinceDetect = 0;
        }

        if (m_prevPoints.size() > 4)
        {
            const cv::Mat prevPtsMat(static_cast<int>(m_prevPoints.size()), 1, CV_32FC2,
                                     m_prevPoints.data());
            cv::Mat currPtsUMat, statusUMat, errUMat;
            cv::calcOpticalFlowPyrLK(m_prevGray, graySmall, prevPtsMat,
                                     currPtsUMat, statusUMat, errUMat,
                                     cv::Size(15, 15), 2,
                                     cv::TermCriteria(cv::TermCriteria::COUNT |
                                                      cv::TermCriteria::EPS,
                                                      15, 0.03));

            const cv::Mat& currPtsMat = currPtsUMat;
            const cv::Mat& statusMat = statusUMat;

            std::vector<cv::Point2f> prevGood;
            std::vector<cv::Point2f> currGood;
            prevGood.reserve(m_prevPoints.size());
            currGood.reserve(m_prevPoints.size());
            const cv::Point2f* currPts = currPtsMat.empty() ? nullptr : currPtsMat.ptr<cv::Point2f>();
            const uchar* status = statusMat.empty() ? nullptr : statusMat.ptr<uchar>();
            if (currPts && status)
            {
                for (size_t i = 0; i < m_prevPoints.size(); ++i)
                {
                    if (!status[i])
                        continue;
                    const cv::Point2f& p = currPts[i];
                    if (!std::isfinite(p.x) || !std::isfinite(p.y))
                        continue;
                    if (p.x < 0.f || p.y < 0.f || p.x >= graySmall.cols || p.y >= graySmall.rows)
                        continue;
                    prevGood.push_back(m_prevPoints[i]);
                    currGood.push_back(p);
                }
            }

            if (prevGood.size() <= 4)
            {
                WarnRejected("too few tracked points");
                m_prevPoints = currGood;
            }
            else
            {
                cv::Mat inliers;
                cv::Mat affSmall = cv::estimateAffinePartial2D(
                    prevGood, currGood, inliers, cv::RANSAC,
                    m_settings.m_ransacReprojThreshold, 2000, 0.99);

                if (affSmall.empty() || affSmall.rows != 2 || affSmall.cols != 3 || inliers.empty())
                {
                    WarnRejected("affine estimation failed");
                    m_prevPoints = currGood;
                }
                else
                {
                    cv::Mat aff;
                    affSmall.convertTo(aff, CV_64F);

                    const double inlierCount = cv::countNonZero(inliers);
                    const double inlierRatio = inlierCount / static_cast<double>(prevGood.size());

                    const double sx = static_cast<double>(fullSize.width) / static_cast<double>(graySmall.cols);
                    const double sy = static_cast<double>(fullSize.height) / static_cast<double>(graySmall.rows);

                    const double a00 = aff.at<double>(0, 0);
                    const double a01 = aff.at<double>(0, 1);
                    const double a02 = aff.at<double>(0, 2);
                    const double a10 = aff.at<double>(1, 0);
                    const double a11 = aff.at<double>(1, 1);
                    const double a12 = aff.at<double>(1, 2);

                    // Full-resolution transform: S * A_small * S^-1, where
                    // S = diag(sx, sy) maps downscaled coordinates to the frame.
                    const double r00 = a00;
                    const double r01 = a01 * sx / sy;
                    const double r10 = a10 * sy / sx;
                    const double r11 = a11;
                    const double tx = a02 * sx;
                    const double ty = a12 * sy;

                    const double det = r00 * r11 - r01 * r10;
                    const bool finite = std::isfinite(r00) && std::isfinite(r01) &&
                                        std::isfinite(r10) && std::isfinite(r11) &&
                                        std::isfinite(tx) && std::isfinite(ty) && std::isfinite(det);
                    const double scale = det > 0.0 ? std::sqrt(det) : 0.0;
                    const double maxShiftX = 2.0 * static_cast<double>(fullSize.width);
                    const double maxShiftY = 2.0 * static_cast<double>(fullSize.height);

                    if (!finite)
                        WarnRejected("non-finite transform");
                    else if (inlierRatio < m_settings.m_minInlierRatio)
                        WarnRejected("inlier ratio below threshold");
                    else if (det <= 0.0 || scale < 0.5 || scale > 2.0)
                        WarnRejected("scale out of range");
                    else if (std::fabs(tx) > maxShiftX || std::fabs(ty) > maxShiftY)
                        WarnRejected("translation out of range");
                    else
                    {
                        // Snap tiny estimation noise on a static camera to identity.
                        const bool tinyMotion =
                            std::fabs(tx) < 0.05 && std::fabs(ty) < 0.05 &&
                            std::fabs(r00 - 1.0) < 1e-4 && std::fabs(r11 - 1.0) < 1e-4 &&
                            std::fabs(r01) < 1e-4 && std::fabs(r10) < 1e-4;
                        if (tinyMotion)
                        {
                            result = identity;
                        }
                        else
                        {
                            result = cv::Matx23d(r00, r01, tx,
                                                 r10, r11, ty);
                        }
                        accepted = true;
                        m_rejectCount = 0;
                    }
                    // Carry the successfully tracked points forward. If the
                    // estimate was rejected, force a fresh detection next
                    // frame instead of drifting on a bad point set.
                    m_prevPoints = accepted ? std::move(currGood) : std::vector<cv::Point2f>();
                }
            }
        }
    }
    catch (const cv::Exception&)
    {
        WarnRejected("OpenCV exception");
        result = identity;
        m_prevPoints.clear();
    }

    if (!accepted)
        m_framesSinceDetect = kMaxPointAgeFrames;
    else
        ++m_framesSinceDetect;

    // Always advance the previous frame, even after a rejected estimate, so a
    // bad frame does not poison the next one.
    m_prevGray = graySmall;
    m_prevMask = curMask;
    m_prevSize = fullSize;

    if (!accepted)
        return identity;
    return result;
}

} // namespace mtracking
