#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include "BaseTracker.h"
#include "GlobalMotionCompensation.h"
#include "GmcTracker.h"
#include "Kalman.h"
#include "TrackerSettings.h"
#include "byte_track/STrack.h"
#include "track.h"

namespace
{

int g_failures = 0;

void Check(bool condition, const std::string& name, const std::string& message)
{
    if (!condition)
    {
        ++g_failures;
        std::cerr << "FAIL [" << name << "]: " << message << std::endl;
    }
}

bool Near(double a, double b, double eps)
{
    return std::fabs(a - b) <= eps;
}

double PointError(const cv::Point2f& a, const cv::Point2f& b)
{
    return std::hypot(static_cast<double>(a.x) - b.x, static_cast<double>(a.y) - b.y);
}

cv::Matx23d MakeSimilarity(double scale, double angleDeg, double tx, double ty)
{
    const double rad = angleDeg * CV_PI / 180.0;
    const double c = std::cos(rad);
    const double s = std::sin(rad);
    return cv::Matx23d(scale * c, -scale * s, tx,
                       scale * s, scale * c, ty);
}

cv::Point2d ApplyAffine(const cv::Matx23d& m, const cv::Point2d& p)
{
    return cv::Point2d(m(0, 0) * p.x + m(0, 1) * p.y + m(0, 2),
                       m(1, 0) * p.x + m(1, 1) * p.y + m(1, 2));
}

cv::RotatedRect MakeRotatedRect(const cv::Point2f& c, const cv::Size2f& size, float angle)
{
    return cv::RotatedRect(c, size, angle);
}

cv::Mat MakeTexture(int width, int height, unsigned seed = 12345)
{
    cv::Mat noise(height, width, CV_8UC3);
    cv::RNG rng(seed);
    rng.fill(noise, cv::RNG::UNIFORM, 0, 256);
    cv::Mat blurred;
    cv::GaussianBlur(noise, blurred, cv::Size(5, 5), 1.2);
    return blurred;
}

cv::UMat ToUMat(const cv::Mat& frame)
{
    return frame.getUMat(cv::ACCESS_READ);
}

cv::Mat WarpImage(const cv::Mat& frame, const cv::Matx23d& m)
{
    cv::Mat out;
    cv::Mat m64;
    cv::Mat(m).convertTo(m64, CV_64F);
    cv::warpAffine(frame, out, m64, frame.size(), cv::INTER_LINEAR, cv::BORDER_REFLECT);
    return out;
}

void TestAffineHelpers()
{
    const std::string name = "affine helpers";
    const cv::Matx23d I = IdentityCameraMotion();
    Check(IsIdentityCameraMotion(I), name, "identity is identity");
    Check(!IsIdentityCameraMotion(MakeSimilarity(1.0, 0.0, 0.1, 0.0)), name, "translation is not identity");
    Check(!IsIdentityCameraMotion(MakeSimilarity(1.0, 0.01, 0.0, 0.0)), name, "rotation is not identity");

    const cv::Matx23d a = MakeSimilarity(1.1, 20.0, 7.0, -3.0);
    const cv::Matx23d b = MakeSimilarity(0.9, -35.0, -4.0, 11.0);
    const cv::Matx23d composed = ComposeCameraMotion(a, b);
    const cv::Point2d p(123.0, 77.0);
    const cv::Point2d expected = ApplyAffine(a, ApplyAffine(b, p));
    const cv::Point2d actual = ApplyAffine(composed, p);
    Check(PointError(cv::Point2f(static_cast<float>(expected.x), static_cast<float>(expected.y)),
                     cv::Point2f(static_cast<float>(actual.x), static_cast<float>(actual.y))) < 1e-3,
          name, "compose matches composition");

    double scale = 0.0;
    double angle = 0.0;
    DecomposeCameraMotion(MakeSimilarity(1.25, 30.0, 5.0, -7.0), scale, angle);
    Check(Near(scale, 1.25, 1e-9), name, "decompose scale");
    Check(Near(angle, 30.0, 1e-6), name, "decompose angle");

    Check(Near(NormalizeHalfTurnDeg(90.0), 90.0, 1e-9), name, "normalize 90");
    Check(Near(NormalizeHalfTurnDeg(-90.0), 90.0, 1e-9), name, "normalize -90");
    Check(Near(NormalizeHalfTurnDeg(91.0), -89.0, 1e-9), name, "normalize 91");
    Check(Near(NormalizeHalfTurnDeg(-91.0), 89.0, 1e-9), name, "normalize -91");
    Check(Near(NormalizeHalfTurnDeg(270.0), 90.0, 1e-9), name, "normalize 270");

    const Point_t pt(12.25f, -7.75f);
    const Point_t identityPt = WarpPoint(I, pt);
    Check(identityPt.x == pt.x && identityPt.y == pt.y, name, "warp point identity exact");

    const cv::Rect intRect(10, 20, 30, 40);
    const cv::Rect identityIntRect = WarpRect(I, intRect);
    Check(identityIntRect == intRect, name, "warp rect identity exact");
    const cv::Rect2f floatRect(10.5f, 20.25f, 30.5f, 40.75f);
    const cv::Rect2f identityFloatRect = WarpRect2f(I, floatRect);
    Check(identityFloatRect == floatRect, name, "warp rect2f identity exact");
    const cv::Rect_<track_t> trackRect(11.5f, 21.25f, 31.5f, 41.75f);
    const cv::Rect_<track_t> identityTrackRect = WarpRectF(I, trackRect);
    Check(identityTrackRect == trackRect, name, "warp rectf identity exact");

    const cv::RotatedRect rr(cv::Point2f(50.f, 60.f), cv::Size2f(20.f, 10.f), 25.f);
    const cv::RotatedRect identityRRect = WarpRotatedRect(I, rr);
    Check(identityRRect.center == rr.center && identityRRect.size == rr.size &&
          identityRRect.angle == rr.angle, name, "warp rotated rect identity exact");
    const CRegion region(rr, bad_type, 0.75f);
    const CRegion identityRegion = WarpRegion(region, I);
    Check(identityRegion.m_rrect.center == region.m_rrect.center &&
          identityRegion.m_rrect.size == region.m_rrect.size &&
          identityRegion.m_rrect.angle == region.m_rrect.angle &&
          identityRegion.m_brect == region.m_brect, name, "warp region identity exact");

    const cv::RotatedRect rotated = WarpRotatedRect(MakeSimilarity(2.0, 30.0, 10.0, -5.0), rr);
    const cv::Point2d expectedCenter = ApplyAffine(MakeSimilarity(2.0, 30.0, 10.0, -5.0),
                                                   cv::Point2d(rr.center.x, rr.center.y));
    Check(PointError(rotated.center, cv::Point2f(static_cast<float>(expectedCenter.x),
                                                 static_cast<float>(expectedCenter.y))) < 1e-3,
          name, "warp rotated rect center");
    Check(Near(rotated.size.width, 40.0, 1e-4) && Near(rotated.size.height, 20.0, 1e-4),
          name, "warp rotated rect scale");
    Check(Near(rotated.angle, 55.0, 1e-4), name, "warp rotated rect angle");

    const CRegion warpedRegion = WarpRegion(region, MakeSimilarity(2.0, 30.0, 10.0, -5.0));
    Check(warpedRegion.m_brect == warpedRegion.m_rrect.boundingRect(), name, "warp region brect");
}

void CheckEstimateTranslation()
{
    const std::string name = "estimator translation";
    const cv::Size size(640, 480);
    const cv::Mat base = MakeTexture(size.width, size.height, 101);
    const cv::Matx23d trueWarp = MakeSimilarity(1.0, 0.0, 14.0, -9.0);
    const cv::Mat moved = WarpImage(base, trueWarp);

    TrackerSettings::GmcSettings settings;
    GlobalMotionCompensation gmc(settings);
    const cv::Matx23d first = gmc.Estimate(ToUMat(base));
    Check(IsIdentityCameraMotion(first), name, "first frame is identity");
    const cv::Matx23d est = gmc.Estimate(ToUMat(moved));
    Check(!IsIdentityCameraMotion(est), name, "translation estimated");

    const std::vector<cv::Point2f> pts = { { 120.f, 110.f }, { 500.f, 120.f },
                                           { 520.f, 380.f }, { 110.f, 360.f } };
    double maxCornerErr = 0.0;
    for (const auto& p : pts)
    {
        const Point_t expectedPt = WarpPoint(trueWarp, Point_t(p.x, p.y));
        const Point_t actualPt = WarpPoint(est, Point_t(p.x, p.y));
        maxCornerErr = std::max(maxCornerErr, PointError(actualPt, expectedPt));
    }
    Check(maxCornerErr < 2.0, name, "corner error " + std::to_string(maxCornerErr));

    double scale = 0.0;
    double angle = 0.0;
    DecomposeCameraMotion(est, scale, angle);
    Check(Near(scale, 1.0, 0.01), name, "scale close to 1");
    Check(Near(angle, 0.0, 0.4), name, "angle close to 0");
    Check(Near(est(0, 2), 14.0, 1.5), name, "tx close");
    Check(Near(est(1, 2), -9.0, 1.5), name, "ty close");
}

void CheckEstimateSimilarity()
{
    const std::string name = "estimator similarity";
    const cv::Size size(640, 480);
    const cv::Mat base = MakeTexture(size.width, size.height, 202);
    const cv::Point2d pivot(size.width / 2.0, size.height / 2.0);
    const cv::Matx23d linear = MakeSimilarity(1.04, 5.0, 0.0, 0.0);
    const cv::Matx23d aroundPivot = cv::Matx23d(
        linear(0, 0), linear(0, 1), pivot.x - (linear(0, 0) * pivot.x + linear(0, 1) * pivot.y) + 3.0,
        linear(1, 0), linear(1, 1), pivot.y - (linear(1, 0) * pivot.x + linear(1, 1) * pivot.y) - 2.0);
    const cv::Mat moved = WarpImage(base, aroundPivot);

    TrackerSettings::GmcSettings settings;
    GlobalMotionCompensation gmc(settings);
    Check(IsIdentityCameraMotion(gmc.Estimate(ToUMat(base))), name, "first frame identity");
    const cv::Matx23d est = gmc.Estimate(ToUMat(moved));
    Check(!IsIdentityCameraMotion(est), name, "similarity estimated");

    double scale = 0.0;
    double angle = 0.0;
    DecomposeCameraMotion(est, scale, angle);
    Check(Near(scale, 1.04, 0.015), name, "scale close");
    Check(Near(angle, 5.0, 0.6), name, "angle close");

    const std::vector<cv::Point2d> pts = { { 120.0, 110.0 }, { 500.0, 120.0 },
                                           { 520.0, 380.0 }, { 110.0, 360.0 } };
    double maxCornerErr = 0.0;
    for (const auto& p : pts)
    {
        const cv::Point2d expected = ApplyAffine(aroundPivot, p);
        const cv::Point2d actual = ApplyAffine(est, p);
        maxCornerErr = std::max(maxCornerErr,
            std::hypot(expected.x - actual.x, expected.y - actual.y));
    }
    Check(maxCornerErr < 2.5, name, "corner error " + std::to_string(maxCornerErr));
}

void CheckEstimateEdgeCases()
{
    const std::string name = "estimator edge cases";
    TrackerSettings::GmcSettings settings;
    {
        GlobalMotionCompensation gmc(settings);
        Check(IsIdentityCameraMotion(gmc.Estimate(cv::UMat())), name, "empty frame identity");
        cv::Mat tiny(8, 8, CV_8UC3, cv::Scalar::all(100));
        Check(IsIdentityCameraMotion(gmc.Estimate(ToUMat(tiny))), name, "tiny frame identity");
    }
    {
        GlobalMotionCompensation gmc(settings);
        cv::Mat constant(240, 320, CV_8UC3, cv::Scalar(120, 110, 100));
        Check(IsIdentityCameraMotion(gmc.Estimate(ToUMat(constant))), name, "featureless first frame");
        Check(IsIdentityCameraMotion(gmc.Estimate(ToUMat(constant))), name, "featureless second frame identity");
    }
    {
        GlobalMotionCompensation gmc(settings);
        const cv::Mat base = MakeTexture(320, 240, 303);
        Check(IsIdentityCameraMotion(gmc.Estimate(ToUMat(base))), name, "resolution first frame");
        const cv::Mat moved = WarpImage(base, MakeSimilarity(1.0, 0.0, 10.0, 0.0));
        const cv::Matx23d est = gmc.Estimate(ToUMat(moved));
        Check(!IsIdentityCameraMotion(est), name, "resolution moved estimated");
        cv::Mat resized;
        cv::resize(moved, resized, cv::Size(160, 120));
        Check(IsIdentityCameraMotion(gmc.Estimate(ToUMat(resized))), name,
              "resolution change fallback identity");
    }
    {
        // Grayscale input and BGRA input should both work.
        GlobalMotionCompensation gmc(settings);
        const cv::Mat base = MakeTexture(320, 240, 404);
        cv::Mat gray;
        cv::cvtColor(base, gray, cv::COLOR_BGR2GRAY);
        Check(IsIdentityCameraMotion(gmc.Estimate(ToUMat(gray))), name, "gray first frame");
        const cv::Mat grayMoved = WarpImage(gray, MakeSimilarity(1.0, 0.0, 9.0, -4.0));
        const cv::Matx23d est = gmc.Estimate(ToUMat(grayMoved));
        Check(!IsIdentityCameraMotion(est), name, "gray translation estimated");
    }
}

bool SameRectExact(const cv::Rect& a, const cv::Rect& b)
{
    return a.x == b.x && a.y == b.y && a.width == b.width && a.height == b.height;
}

bool SameRotatedRectExact(const cv::RotatedRect& a, const cv::RotatedRect& b)
{
    return a.center.x == b.center.x && a.center.y == b.center.y &&
           a.size.width == b.size.width && a.size.height == b.size.height &&
           a.angle == b.angle;
}

bool SameRegionExact(const CRegion& a, const CRegion& b)
{
    return SameRotatedRectExact(a.m_rrect, b.m_rrect) && SameRectExact(a.m_brect, b.m_brect);
}

bool SameTraceExact(const Trace& a, const Trace& b)
{
    if (a.size() != b.size())
        return false;
    for (size_t i = 0; i < a.size(); ++i)
    {
        const TrajectoryPoint& pa = a.at(i);
        const TrajectoryPoint& pb = b.at(i);
        if (pa.m_prediction.x != pb.m_prediction.x || pa.m_prediction.y != pb.m_prediction.y)
            return false;
        if (pa.m_hasRaw != pb.m_hasRaw)
            return false;
        if (pa.m_hasRaw && (pa.m_raw.x != pb.m_raw.x || pa.m_raw.y != pb.m_raw.y))
            return false;
    }
    return true;
}

bool SameTrackingObjectExact(const TrackingObject& a, const TrackingObject& b)
{
    return SameRotatedRectExact(a.m_rrect, b.m_rrect) &&
           a.m_ID.m_val == b.m_ID.m_val &&
           a.m_velocity[0] == b.m_velocity[0] && a.m_velocity[1] == b.m_velocity[1] &&
           a.m_type == b.m_type && a.m_confidence == b.m_confidence &&
           SameTraceExact(a.m_trace, b.m_trace);
}

void TestKalmanWarp()
{
    const std::string name = "kalman warp";
    const cv::Matx23d I = IdentityCameraMotion();
    const cv::Matx23d rot90(0.0, -1.0, 5.0,
                            1.0, 0.0, 7.0);
    const double scale = 1.2;
    const double angle = 30.0;
    const cv::Matx23d sim = MakeSimilarity(scale, angle, 10.0, -5.0);

    for (int model = 0; model < 3; ++model)
    {
        for (int accel = 0; accel < 2; ++accel)
        {
            const std::string tag = name + " model=" + std::to_string(model) +
                " accel=" + std::to_string(accel);
            // Identity invariance: two identical filters, identity warp on one.
            auto makeFilter = [&]()
            {
                return TKalmanFilter(tracking::KalmanLinear, accel != 0, 0.0f, 0.5f);
            };
            auto makeIdentical = [&](TKalmanFilter& f)
            {
                if (model == 0)
                {
                    f.Update(Point_t(90.f, 80.f), true);
                    f.Update(Point_t(100.f, 80.f), true);
                }
                else if (model == 1)
                {
                    const cv::Rect r(100, 100, 40, 20);
                    f.Update(r, true);
                    f.Update(r, true);
                }
                else
                {
                    const cv::RotatedRect r(cv::Point2f(100.f, 80.f), cv::Size2f(40.f, 20.f), 25.f);
                    f.Update(r, true);
                    f.Update(r, true);
                }
            };

            TKalmanFilter f1 = makeFilter();
            TKalmanFilter f2 = makeFilter();
            makeIdentical(f1);
            makeIdentical(f2);
            Check(f1.ApplyCameraMotion(I), tag, "identity warp returns true");

            if (model == 0)
            {
                const Point_t p1 = f1.GetPointPrediction();
                const Point_t p2 = f2.GetPointPrediction();
                Check(p1.x == p2.x && p1.y == p2.y, tag, "identity point invariance");
            }
            else if (model == 1)
            {
                const cv::Rect r1 = f1.GetRectPrediction();
                const cv::Rect r2 = f2.GetRectPrediction();
                Check(SameRectExact(r1, r2), tag, "identity rect invariance");
            }
            else
            {
                const cv::RotatedRect r1 = f1.GetRRectPrediction();
                const cv::RotatedRect r2 = f2.GetRRectPrediction();
                Check(SameRotatedRectExact(r1, r2), tag, "identity rrect invariance");
            }

            // Known transform state warp.
            TKalmanFilter f = makeFilter();
            makeIdentical(f);
            const cv::Matx23d warp = (model == 0) ? rot90 : sim;
            Check(f.ApplyCameraMotion(warp), tag, "warp returns true");

            cv::Mat innovCov, predictedMeas;
            f.GetPredictionAndInnovCov(innovCov, predictedMeas);
            if (model == 0)
            {
                const Point_t pred = f.GetPointPrediction();
                const cv::Point2d expected = ApplyAffine(rot90, cv::Point2d(100.0, 80.0));
                Check(PointError(pred, cv::Point2f(static_cast<float>(expected.x),
                                                   static_cast<float>(expected.y))) < 1e-3,
                      tag, "point prediction transformed");
                const cv::Vec<track_t, 2> vel = f.GetVelocity();
                Check(Near(vel[0], 0.0, 1e-3) && Near(vel[1], 10.0, 1e-3),
                      tag, "point velocity rotated");
            }
            else if (model == 1)
            {
                const cv::Rect pred = f.GetRectPrediction();
                const cv::Point2d c0(100.0 + 20.0, 100.0 + 10.0);
                const cv::Point2d c1 = ApplyAffine(sim, c0);
                const double expW = 40.0 * scale;
                const double expH = 20.0 * scale;
                const double predCx = pred.x + pred.width * 0.5;
                const double predCy = pred.y + pred.height * 0.5;
                Check(Near(predCx, c1.x, 1.5) && Near(predCy, c1.y, 1.5), tag,
                      "rect center transformed");
                Check(Near(pred.width, expW, 1.5) && Near(pred.height, expH, 1.5), tag,
                      "rect size scaled");
            }
            else
            {
                const cv::RotatedRect pred = f.GetRRectPrediction();
                const cv::Point2d expected = ApplyAffine(sim, cv::Point2d(100.0, 80.0));
                Check(PointError(pred.center, cv::Point2f(static_cast<float>(expected.x),
                                                          static_cast<float>(expected.y))) < 0.05,
                      tag, "rrect center transformed");
                Check(Near(pred.size.width, 40.0 * scale, 0.05) &&
                      Near(pred.size.height, 20.0 * scale, 0.05), tag, "rrect size scaled");
                Check(Near(pred.angle, 55.0, 0.1), tag, "rrect angle rotated");
                Check(!innovCov.empty() && innovCov.rows == 5 && innovCov.cols == 5, tag,
                      "rrect innovation covariance available");
            }

            // Covariance remains finite after the warp.
            for (int r = 0; r < innovCov.rows; ++r)
                for (int c = 0; c < innovCov.cols; ++c)
                    Check(std::isfinite(innovCov.at<track_t>(r, c)), tag,
                          "innovation covariance finite");
            Check(predictedMeas.rows == 5 || predictedMeas.rows == 2 || predictedMeas.rows == 4,
                  tag, "predicted measurement dimensions");
        }
    }

    // Angle wrap: continuous internal state, canonical public output.
    {
        const std::string tag = name + " rrect angle wrap";
        TKalmanFilter f(tracking::KalmanLinear, false, 0.0f, 0.5f);
        const cv::RotatedRect r(cv::Point2f(100.f, 80.f), cv::Size2f(40.f, 20.f), 25.f);
        f.Update(r, true);
        f.Update(r, true);
        Check(f.ApplyCameraMotion(MakeSimilarity(1.0, 80.0, 0.0, 0.0)), tag, "first warp");
        const cv::RotatedRect p1 = f.GetRRectPrediction();
        Check(Near(p1.angle, -75.0, 0.1), tag, "public angle normalized after 25+80");
        Check(f.ApplyCameraMotion(MakeSimilarity(1.0, 20.0, 0.0, 0.0)), tag, "second warp");
        const cv::RotatedRect p2 = f.GetRRectPrediction();
        Check(Near(p2.angle, -55.0, 0.1), tag, "continuous angle accumulates 25+80+20");
    }
}

void TestCTrackWarp()
{
    const std::string name = "ctrack warp";
    const time_point_t t0 = std::chrono::system_clock::now();
    cv::UMat frame(cv::Size(640, 480), CV_8UC3, cv::Scalar::all(0));
    const cv::Matx23d warp = MakeSimilarity(1.1, 20.0, 10.0, -5.0);
    const cv::Matx23d warp2 = MakeSimilarity(0.95, -15.0, -6.0, 9.0);
    const cv::Matx23d I = IdentityCameraMotion();

    const tracking::FilterGoal goals[3] = {
        tracking::FilterGoal::FilterCenter,
        tracking::FilterGoal::FilterRect,
        tracking::FilterGoal::FilterRRect
    };
    for (tracking::FilterGoal goal : goals)
    {
        const std::string tag = name + " goal=" + std::to_string(static_cast<int>(goal));
        CRegion region;
        CRegion updated;
        if (goal == tracking::FilterGoal::FilterCenter)
        {
            const cv::RotatedRect rr(cv::Point2f(100.f, 100.f), cv::Size2f(40.f, 20.f), 15.f);
            region = CRegion(rr, bad_type, 0.9f);
            updated = CRegion(cv::RotatedRect(cv::Point2f(110.f, 95.f), cv::Size2f(40.f, 20.f), 15.f),
                              bad_type, 0.9f);
        }
        else if (goal == tracking::FilterGoal::FilterRect)
        {
            region = CRegion(cv::Rect(100, 100, 40, 20), bad_type, 0.9f);
            updated = CRegion(cv::Rect(110, 95, 40, 20), bad_type, 0.9f);
        }
        else
        {
            const cv::RotatedRect rr(cv::Point2f(100.f, 100.f), cv::Size2f(40.f, 20.f), 15.f);
            region = CRegion(rr, bad_type, 0.9f);
            updated = CRegion(cv::RotatedRect(cv::Point2f(110.f, 95.f), cv::Size2f(40.f, 20.f), 15.f),
                              bad_type, 0.9f);
        }

        auto makeTrack = [&]()
        {
            return CTrack(region, tracking::KalmanLinear, 0.2f, 0.5f, false,
                          track_id_t(1), goal, tracking::TrackNone, t0);
        };

        // Identity invariance.
        CTrack a = makeTrack();
        CTrack b = makeTrack();
        Check(a.ApplyCameraMotion(I), tag, "identity warp returns true");
        Check(SameRotatedRectExact(a.GetLastRect(), b.GetLastRect()), tag,
              "identity last rect invariance");
        Check(SameRegionExact(a.AssocRegion(), b.AssocRegion()), tag,
              "identity association region invariance");
        Check(SameRegionExact(a.LastRegion(), b.LastRegion()), tag,
              "identity last region invariance");
        Check(SameTrackingObjectExact(a.ConstructObject(t0), b.ConstructObject(t0)), tag,
              "identity tracking object invariance");

        // State warp.
        CTrack track = makeTrack();
        Check(track.ApplyCameraMotion(warp), tag, "warp returns true");
        const cv::Point2d origCenter(region.m_rrect.center.x, region.m_rrect.center.y);
        const cv::Point2d expectedCenter = ApplyAffine(warp, origCenter);
        const cv::RotatedRect last = track.GetLastRect();
        Check(PointError(last.center, cv::Point2f(static_cast<float>(expectedCenter.x),
                                                  static_cast<float>(expectedCenter.y))) < 1e-3,
              tag, "last rect center warped");
        if (goal == tracking::FilterGoal::FilterRect)
        {
            Check(Near(last.size.width, region.m_rrect.size.width * 1.1, 1e-2) &&
                  Near(last.size.height, region.m_rrect.size.height * 1.1, 1e-2), tag,
                  "rect filter size scaled");
            Check(Near(last.angle, region.m_rrect.angle, 1e-4), tag,
                  "rect filter keeps box axis-aligned");
        }
        else
        {
            Check(Near(last.size.width, region.m_rrect.size.width * 1.1, 1e-2) &&
                  Near(last.size.height, region.m_rrect.size.height * 1.1, 1e-2), tag,
                  "last rect size scaled");
            const double expectedAngle = NormalizeHalfTurnDeg(region.m_rrect.angle + 20.0);
            Check(Near(last.angle, expectedAngle, 0.2), tag, "last rect angle rotated");
        }

        const CRegion expectedAssoc = WarpRegion(region, warp);
        Check(PointError(track.AssocRegion().m_rrect.center,
                         cv::Point2f(expectedAssoc.m_rrect.center.x,
                                     expectedAssoc.m_rrect.center.y)) < 1e-3,
              tag, "association region center warped");
        Check(Near(track.AssocRegion().m_rrect.size.width,
                   expectedAssoc.m_rrect.size.width, 1e-2) &&
              Near(track.AssocRegion().m_rrect.size.height,
                   expectedAssoc.m_rrect.size.height, 1e-2), tag,
              "association region size scaled");
        Check(PointError(track.LastRegion().m_rrect.center, region.m_rrect.center) < 1e-6, tag,
              "last detected region stays in previous frame");
        const TrackingObject obj = track.ConstructObject(t0);
        Check(obj.m_trace.size() >= 1 &&
              PointError(obj.m_trace.at(0).m_prediction,
                         cv::Point2f(static_cast<float>(expectedCenter.x),
                                     static_cast<float>(expectedCenter.y))) < 1e-3,
              tag, "trace point warped");

        // Matched update resets accumulated association warp.
        track.Update(updated, true, 2, frame, 0.0, 0, t0 + std::chrono::seconds(1));
        Check(SameRegionExact(track.AssocRegion(), updated), tag,
              "matched update resets association region");
        Check(SameRegionExact(track.LastRegion(), updated), tag,
              "matched update stores last region");

        // Lost frame accumulates the camera warp.
        Check(track.ApplyCameraMotion(warp), tag, "lost warp A");
        track.Update(CRegion(), false, 2, frame, 0.0, 0,
                     t0 + std::chrono::seconds(2));
        Check(track.ApplyCameraMotion(warp2), tag, "lost warp B");
        const CRegion accumExpected = WarpRegion(updated, ComposeCameraMotion(warp2, warp));
        Check(PointError(track.AssocRegion().m_rrect.center,
                         cv::Point2f(accumExpected.m_rrect.center.x,
                                     accumExpected.m_rrect.center.y)) < 1e-2,
              tag, "lost association region accumulates warp");
        Check(Near(track.AssocRegion().m_rrect.angle, accumExpected.m_rrect.angle, 0.2),
              tag, "lost association region angle accumulates");
    }
}

void TestSTrackWarp()
{
    const std::string name = "strack warp";
    const time_point_t t0 = std::chrono::system_clock::now();
    const cv::Rect2f rect(100.f, 100.f, 40.f, 20.f);
    const cv::Matx23d warp = MakeSimilarity(1.05, 10.0, 8.0, -4.0);
    const cv::Matx23d warp2 = MakeSimilarity(0.98, -5.0, -6.0, 3.0);
    const cv::Matx23d I = IdentityCameraMotion();

    byte_track::STrack a(rect, 0.9f, bad_type, t0);
    a.activate(1, 1, t0);
    byte_track::STrack b(rect, 0.9f, bad_type, t0);
    b.activate(1, 1, t0);
    a.ApplyCameraMotion(I);
    Check(a.getAssocRect() == b.getAssocRect(), name, "identity assoc rect invariance");
    Check(a.getVelocity() == b.getVelocity(), name, "identity velocity invariance");
    Check(SameTraceExact(a.getTrace(), b.getTrace()), name, "identity trace invariance");

    byte_track::STrack track(rect, 0.9f, bad_type, t0);
    track.activate(1, 1, t0);
    track.predict();
    track.ApplyCameraMotion(warp);
    const cv::Rect2f expectedAssoc = WarpRect2f(warp, rect);
    Check(PointError(cv::Point2f(track.getAssocRect().x, track.getAssocRect().y),
                     cv::Point2f(expectedAssoc.x, expectedAssoc.y)) < 1e-3 &&
          Near(track.getAssocRect().width, expectedAssoc.width, 1e-3) &&
          Near(track.getAssocRect().height, expectedAssoc.height, 1e-3), name,
          "assoc rect warped");

    // Lost frame: apply another warp and predict.
    track.predict();
    track.ApplyCameraMotion(warp2);
    const cv::Rect2f accumExpected = WarpRect2f(ComposeCameraMotion(warp2, warp), rect);
    Check(Near(track.getAssocRect().x, accumExpected.x, 1e-2) &&
          Near(track.getAssocRect().y, accumExpected.y, 1e-2) &&
          Near(track.getAssocRect().width, accumExpected.width, 1e-2) &&
          Near(track.getAssocRect().height, accumExpected.height, 1e-2), name,
          "assoc rect accumulates warp");

    // Trace points are transformed along with the state.
    const cv::Rect2f originalRect(100.f, 100.f, 40.f, 20.f);
    const Point_t origBottom(originalRect.x + originalRect.width / 2.f,
                             originalRect.y + originalRect.height);
    const Point_t expectedBottom = WarpPoint(ComposeCameraMotion(warp2, warp), origBottom);
    Check(PointError(track.getTrace().at(0).m_prediction,
                     cv::Point2f(expectedBottom.x, expectedBottom.y)) < 1e-2, name,
          "trace warped");

    // Update from a detection resets the accumulated association warp.
    const time_point_t t1 = t0 + std::chrono::seconds(1);
    byte_track::STrack det(cv::Rect2f(125.f, 95.f, 40.f, 20.f), 0.9f, bad_type, t1);
    track.update(det, 2, t1);
    Check(track.getAssocRect() == track.getRect(), name, "update resets association rect");
    track.ApplyCameraMotion(warp);
    const cv::Rect2f updatedAssoc = WarpRect2f(warp, track.getRect());
    Check(Near(track.getAssocRect().x, updatedAssoc.x, 1e-3) &&
          Near(track.getAssocRect().y, updatedAssoc.y, 1e-3) &&
          Near(track.getAssocRect().width, updatedAssoc.width, 1e-3) &&
          Near(track.getAssocRect().height, updatedAssoc.height, 1e-3), name,
          "association rect after update and warp");
}

class RecordingTracker final : public BaseTracker
{
public:
    explicit RecordingTracker(bool supports) : m_supports(supports) {}

    bool SupportsCameraMotion() const override { return m_supports; }
    void SetCameraMotion(const cv::Matx23d& warp) override
    {
        setCameraCalls++;
        lastWarp = warp;
    }

    void Update(const regions_t&, cv::UMat, time_point_t) override
    {
        updateCalls++;
    }

    void Update(const regions_t&, cv::UMat, time_point_t, tracking::DistType distType) override
    {
        updateCalls++;
        distTypeSet = true;
        lastDistType = distType;
    }

    void GetTracks(std::vector<TrackingObject>& tracks) const override { tracks.clear(); }
    void GetRemovedTracks(std::vector<track_id_t>& trackIDs) const override { trackIDs.clear(); }

    bool m_supports = false;
    int updateCalls = 0;
    int setCameraCalls = 0;
    cv::Matx23d lastWarp = IdentityCameraMotion();
    bool distTypeSet = false;
    tracking::DistType lastDistType = tracking::DistJaccard;
};

void TestGmcTrackerDecorator()
{
    const std::string name = "gmc decorator";
    const time_point_t t0 = std::chrono::system_clock::now();
    const cv::Mat base = MakeTexture(640, 480, 505);
    const cv::Mat moved = WarpImage(base, MakeSimilarity(1.0, 0.0, 12.0, 0.0));
    const cv::Mat moved2 = WarpImage(moved, MakeSimilarity(1.0, 0.0, 10.0, -3.0));

    {
        TrackerSettings::GmcSettings gmcSettings;
        auto inner = std::make_unique<RecordingTracker>(true);
        RecordingTracker* raw = inner.get();
        mtracking::GmcTracker gmc(std::move(inner), gmcSettings);
        regions_t regions;
        gmc.Update(regions, ToUMat(base), t0);
        Check(raw->updateCalls == 1, name, "update forwarded");
        Check(raw->setCameraCalls == 1, name, "camera motion set");
        Check(IsIdentityCameraMotion(raw->lastWarp), name, "first frame warp identity");

        gmc.Update(regions, ToUMat(moved), t0 + std::chrono::seconds(1));
        Check(raw->setCameraCalls == 2, name, "second frame camera motion set");
        Check(Near(raw->lastWarp(0, 2), 12.0, 1.5), name, "estimated translation forwarded");

        gmc.Update(regions, ToUMat(moved2), t0 + std::chrono::seconds(2), tracking::DistLocalCartesian);
        Check(raw->updateCalls == 3, name, "dist overload forwarded");
        Check(raw->distTypeSet && raw->lastDistType == tracking::DistLocalCartesian, name,
              "dist type forwarded");
        Check(raw->setCameraCalls == 3, name, "dist overload camera motion set");
    }
    {
        TrackerSettings::GmcSettings gmcSettings;
        auto inner = std::make_unique<RecordingTracker>(false);
        RecordingTracker* raw = inner.get();
        mtracking::GmcTracker gmc(std::move(inner), gmcSettings);
        regions_t regions;
        gmc.Update(regions, ToUMat(base), t0);
        gmc.Update(regions, ToUMat(moved), t0 + std::chrono::seconds(1));
        gmc.Update(regions, ToUMat(moved2), t0 + std::chrono::seconds(2), tracking::DistJaccard);
        Check(raw->updateCalls == 3, name, "unsupported update forwarded");
        Check(raw->setCameraCalls == 0, name, "unsupported tracker receives no camera motion");
        Check(raw->distTypeSet && raw->lastDistType == tracking::DistJaccard, name,
              "unsupported dist overload forwarded");
    }
}

struct FrameSequence
{
    std::vector<cv::UMat> frames;
    std::vector<regions_t> detections;
};

FrameSequence MakeMovingSequence(int frameCount, int dxPerFrame)
{
    FrameSequence seq;
    const cv::Size size(640, 480);
    const cv::Mat base = MakeTexture(size.width, size.height, 606);
    for (int i = 0; i < frameCount; ++i)
    {
        const cv::Mat frame = WarpImage(base, MakeSimilarity(1.0, 0.0, dxPerFrame * i, 0.0));
        seq.frames.push_back(ToUMat(frame));
        regions_t regions;
        const int x = 150 + dxPerFrame * i;
        const int y = 180;
        regions.emplace_back(cv::Rect(x, y, 60, 60), 0, 0.95f);
        seq.detections.push_back(regions);
    }
    return seq;
}

std::vector<std::vector<TrackingObject>> RunTracker(BaseTracker& tracker,
                                                   const FrameSequence& seq)
{
    std::vector<std::vector<TrackingObject>> snapshots;
    const time_point_t t0 = std::chrono::system_clock::now();
    for (size_t i = 0; i < seq.frames.size(); ++i)
    {
        tracker.Update(seq.detections[i], seq.frames[i],
                       t0 + std::chrono::milliseconds(40 * static_cast<int>(i)));
        std::vector<TrackingObject> tracks;
        tracker.GetTracks(tracks);
        snapshots.push_back(tracks);
    }
    return snapshots;
}

std::vector<std::vector<TrackingObject>> RunTrackerSettings(const TrackerSettings& settings,
                                                            const FrameSequence& seq)
{
    auto tracker = BaseTracker::CreateTracker(settings, 30.f);
    if (!tracker)
        return {};
    return RunTracker(*tracker, seq);
}

std::set<size_t> CollectTrackIds(const std::vector<std::vector<TrackingObject>>& snapshots)
{
    std::set<size_t> ids;
    for (const auto& tracks : snapshots)
        for (const auto& track : tracks)
            ids.insert(track.m_ID.m_val);
    return ids;
}

bool SameSnapshotsExact(const std::vector<std::vector<TrackingObject>>& a,
                        const std::vector<std::vector<TrackingObject>>& b)
{
    if (a.size() != b.size())
        return false;
    for (size_t i = 0; i < a.size(); ++i)
    {
        if (a[i].size() != b[i].size())
            return false;
        for (size_t j = 0; j < a[i].size(); ++j)
        {
            if (!SameTrackingObjectExact(a[i][j], b[i][j]))
                return false;
        }
    }
    return true;
}

void TestFactoryAndFallbacks()
{
    const std::string name = "factory";

    {
        TrackerSettings settings;
        auto tracker = BaseTracker::CreateTracker(settings, 30.f);
        Check(tracker != nullptr, name, "default tracker created");
        Check(dynamic_cast<mtracking::GmcTracker*>(tracker.get()) == nullptr, name,
              "disabled GMC does not decorate");
        Check(tracker->SupportsCameraMotion(), name, "linear UniversalTracker supports camera motion");
    }
    {
        TrackerSettings settings;
        settings.m_gmcSettings.m_enable = true;
        auto tracker = BaseTracker::CreateTracker(settings, 30.f);
        Check(tracker != nullptr, name, "GMC tracker created");
        Check(dynamic_cast<mtracking::GmcTracker*>(tracker.get()) != nullptr, name,
              "enabled GMC decorates");
    }
    {
        TrackerSettings settings;
        settings.m_gmcSettings.m_enable = true;
        settings.m_gmcSettings.m_method = "none";
        auto tracker = BaseTracker::CreateTracker(settings, 30.f);
        Check(tracker != nullptr, name, "method none tracker created");
        Check(dynamic_cast<mtracking::GmcTracker*>(tracker.get()) == nullptr, name,
              "method none disables decoration");
    }
    {
        TrackerSettings settings;
        settings.m_tracker = tracking::ByteTrack;
        auto tracker = BaseTracker::CreateTracker(settings, 30.f);
        Check(tracker != nullptr, name, "ByteTrack created");
        Check(dynamic_cast<mtracking::GmcTracker*>(tracker.get()) == nullptr, name,
              "ByteTrack no decoration when disabled");
        Check(tracker->SupportsCameraMotion(), name, "ByteTrack supports camera motion");
        settings.m_gmcSettings.m_enable = true;
        auto decorated = BaseTracker::CreateTracker(settings, 30.f);
        Check(dynamic_cast<mtracking::GmcTracker*>(decorated.get()) != nullptr, name,
              "ByteTrack decorated when enabled");
    }
    {
        TrackerSettings settings;
        settings.m_kalmanType = tracking::KalmanUnscented;
        auto tracker = BaseTracker::CreateTracker(settings, 30.f);
        Check(tracker != nullptr, name, "UKF tracker created");
#ifdef USE_OCV_UKF
        Check(!tracker->SupportsCameraMotion(), name, "UKF does not support camera motion");
#else
        Check(tracker->SupportsCameraMotion(), name, "fallback linear supports camera motion");
#endif
        if (tracker)
        {
            FrameSequence seq = MakeMovingSequence(4, 12);
            const auto baseline = RunTracker(*tracker, seq);

            TrackerSettings gmcSettings = settings;
            gmcSettings.m_gmcSettings.m_enable = true;
            const auto withGmc = RunTrackerSettings(gmcSettings, seq);
            Check(!withGmc.empty(), name, "UKF GMC tracker ran");
            Check(SameSnapshotsExact(baseline, withGmc), name,
                  "UKF forwards without GMC and matches baseline");
        }
    }
}

void TestStaticCameraAndUniversalIntegration()
{
    const std::string name = "tracker integration";

    // Static camera: GMC on (identity estimate) must produce exactly the same
    // output as GMC off.
    {
        const cv::Size size(640, 480);
        const cv::Mat base = MakeTexture(size.width, size.height, 707);
        FrameSequence seq;
        const time_point_t t0 = std::chrono::system_clock::now();
        for (int i = 0; i < 4; ++i)
        {
            // Identical frames: a static textured background.
            seq.frames.push_back(ToUMat(base));
            regions_t regions;
            regions.emplace_back(cv::Rect(200 + i * 5, 180, 60, 50), 0, 0.95f);
            seq.detections.push_back(regions);
        }

        TrackerSettings off;
        off.m_distThres = 0.4f;
        const auto baseline = RunTrackerSettings(off, seq);

        TrackerSettings on = off;
        on.m_gmcSettings.m_enable = true;
        const auto gmcOn = RunTrackerSettings(on, seq);

        Check(!baseline.empty() && !gmcOn.empty(), name, "static camera runs");
        Check(SameSnapshotsExact(baseline, gmcOn), name,
              "static camera GMC on equals GMC off exactly");

        // Re-running with the same settings is deterministic too.
        const auto baseline2 = RunTrackerSettings(off, seq);
        Check(SameSnapshotsExact(baseline, baseline2), name, "baseline deterministic");
    }

    // Moving camera: UniversalTracker keeps the object matched when GMC is on.
    {
        const FrameSequence seq = MakeMovingSequence(5, 20);
        TrackerSettings off;
        off.m_distThres = 0.4f;
        off.m_gmcSettings.m_enable = false;
        const auto baseline = RunTrackerSettings(off, seq);

        TrackerSettings on = off;
        on.m_gmcSettings.m_enable = true;
        const auto gmcOn = RunTrackerSettings(on, seq);

        const auto idsOff = CollectTrackIds(baseline);
        const auto idsOn = CollectTrackIds(gmcOn);
        Check(!baseline.empty() && !gmcOn.empty(), name, "Universal moving runs");
        Check(idsOn.size() == 1, name,
              "Universal GMC on keeps one track id, got " + std::to_string(idsOn.size()));
        Check(idsOff.size() > idsOn.size(), name,
              "Universal GMC off produces more id switches, got " + std::to_string(idsOff.size()));
        if (!gmcOn.empty() && !gmcOn.back().empty())
        {
            const cv::RotatedRect last = gmcOn.back().front().m_rrect;
            const double expectedCx = 150 + 20 * 4 + 30.0;
            const double expectedCy = 180 + 30.0;
            Check(Near(last.center.x, expectedCx, 15.0) &&
                  Near(last.center.y, expectedCy, 15.0), name,
                  "Universal GMC follows moving detection");
        }
    }

    // Moving camera: ByteTrack also keeps the object matched when GMC is on.
    {
        const FrameSequence seq = MakeMovingSequence(4, 20);
        TrackerSettings off;
        off.m_tracker = tracking::ByteTrack;
        off.m_byteTrackSettings.m_matchThresh = 0.2f;
        off.m_byteTrackSettings.m_highThresh = 0.5f;
        off.m_byteTrackSettings.m_trackThresh = 0.5f;
        const auto baseline = RunTrackerSettings(off, seq);

        TrackerSettings on = off;
        on.m_gmcSettings.m_enable = true;
        const auto gmcOn = RunTrackerSettings(on, seq);

        const auto idsOff = CollectTrackIds(baseline);
        const auto idsOn = CollectTrackIds(gmcOn);
        Check(!baseline.empty() && !gmcOn.empty(), name, "ByteTrack moving runs");
        Check(idsOn.size() == 1, name,
              "ByteTrack GMC on keeps one track id, got " + std::to_string(idsOn.size()));
        Check(idsOff.size() > idsOn.size(), name,
              "ByteTrack GMC off produces more id switches, got " + std::to_string(idsOff.size()));
    }
}

void TestSettingsParsing()
{
    const std::string name = "settings parsing";
    TrackerSettings defaults;
    Check(!defaults.m_gmcSettings.m_enable, name, "disabled by default");
    Check(defaults.m_gmcSettings.m_method == "sparseOptFlow", name, "default method");
    Check(defaults.m_gmcSettings.m_downscale == 2, name, "default downscale");

    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / "mtracking_gmc_test.ini";
    {
        std::ofstream out(path);
        out << "[gmc]\n"
            << "enable = 1\n"
            << "method = sparseOptFlow\n"
            << "downscale = 3\n"
            << "max_corners = 500\n"
            << "quality_level = 0.02\n"
            << "min_distance = 2.5\n"
            << "block_size = 5\n"
            << "ransac_reproj_threshold = 4.0\n"
            << "min_inlier_ratio = 0.45\n"
            << "mask_detections = 1\n";
    }
    TrackerSettings parsed;
    Check(ParseTrackerSettings(path.string(), parsed), name, "ini parsed");
    Check(parsed.m_gmcSettings.m_enable, name, "enable parsed");
    Check(parsed.m_gmcSettings.m_method == "sparseOptFlow", name, "method parsed");
    Check(parsed.m_gmcSettings.m_downscale == 3, name, "downscale parsed");
    Check(parsed.m_gmcSettings.m_maxCorners == 500, name, "max corners parsed");
    Check(Near(parsed.m_gmcSettings.m_qualityLevel, 0.02, 1e-6), name, "quality parsed");
    Check(Near(parsed.m_gmcSettings.m_minDistance, 2.5, 1e-6), name, "min distance parsed");
    Check(parsed.m_gmcSettings.m_blockSize == 5, name, "block size parsed");
    Check(Near(parsed.m_gmcSettings.m_ransacReprojThreshold, 4.0, 1e-6), name, "ransac parsed");
    Check(Near(parsed.m_gmcSettings.m_minInlierRatio, 0.45, 1e-6), name, "inlier ratio parsed");
    Check(parsed.m_gmcSettings.m_maskDetections, name, "mask parsed");

    {
        std::ofstream out(path);
        out << "[gmc]\n"
            << "enable = 1\n"
            << "method = none\n";
    }
    TrackerSettings none;
    Check(ParseTrackerSettings(path.string(), none), name, "method none parsed");
    Check(none.m_gmcSettings.m_enable && none.m_gmcSettings.m_method == "none", name,
          "method none value");

    {
        std::ofstream out(path);
        out << "[gmc]\n"
            << "enable = 1\n"
            << "method = unknownMethod\n";
    }
    TrackerSettings unknown;
    Check(ParseTrackerSettings(path.string(), unknown), name, "unknown method parsed");
    Check(unknown.m_gmcSettings.m_method == "sparseOptFlow", name,
          "unknown method falls back to sparseOptFlow");

    std::error_code ec;
    std::filesystem::remove(path, ec);
}

void MeasureTiming()
{
    const std::string name = "timing";
    const cv::Size size(1920, 1080);
    const cv::Mat base = MakeTexture(size.width, size.height, 808);
    std::vector<cv::UMat> frames;
    // 31 timed estimates cover one periodic point re-detection (age 30).
    const int frameCount = 32;
    for (int i = 0; i < frameCount; ++i)
    {
        const cv::Mat frame = WarpImage(base, MakeSimilarity(1.0, 0.2 * i, 2.0 * i, -1.5 * i));
        frames.push_back(ToUMat(frame));
    }

    TrackerSettings::GmcSettings settings;
    GlobalMotionCompensation gmc(settings);
    // Warm-up.
    gmc.Estimate(frames[0]);
    gmc.Estimate(frames[1]);

    gmc.Reset();
    gmc.Estimate(frames[0]);
    const auto start = std::chrono::steady_clock::now();
    int estimated = 0;
    for (int i = 1; i < frameCount; ++i)
    {
        const cv::Matx23d warp = gmc.Estimate(frames[i]);
        Check(std::isfinite(warp(0, 0)) && std::isfinite(warp(1, 2)), name,
              "timing warp finite");
        ++estimated;
    }
    const auto end = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(end - start).count() /
                      std::max(1, estimated);
    std::cout << "GMC timing: " << std::fixed << std::setprecision(2) << ms
              << " ms/frame (1920x1080, sparseOptFlow downscale=2, "
              << estimated << " frames, includes periodic re-detection)" << std::endl;
    Check(ms < 8.0, name, "average 1080p estimate below 8 ms, got " + std::to_string(ms));
}

} // namespace

int main()
{
    try
    {
        TestAffineHelpers();
        CheckEstimateTranslation();
        CheckEstimateSimilarity();
        CheckEstimateEdgeCases();
        TestKalmanWarp();
        TestCTrackWarp();
        TestSTrackWarp();
        TestGmcTrackerDecorator();
        TestFactoryAndFallbacks();
        TestStaticCameraAndUniversalIntegration();
        TestSettingsParsing();
        MeasureTiming();
    }
    catch (const std::exception& e)
    {
        std::cerr << "FATAL: " << e.what() << std::endl;
        return 2;
    }

    if (g_failures != 0)
    {
        std::cerr << "GMC tests failed: " << g_failures << " failure(s)" << std::endl;
        return 1;
    }
    std::cout << "All GMC tests passed" << std::endl;
    return 0;
}
