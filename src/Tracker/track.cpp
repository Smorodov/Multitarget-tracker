#include "track.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>

#include "Circular_Code/CircVal.h"
#include "Circular_Code/CircStat.h"
#include "GlobalMotionCompensation.h"

///
/// \brief CTrack
/// \param pt
/// \param region
/// \param deltaTime
/// \param accelNoiseMag
/// \param trackID
/// \param filterObjectSize
/// \param externalTrackerForLost
///
CTrack::CTrack(const CRegion& region,
               tracking::KalmanType kalmanType,
               track_t deltaTime,
               track_t accelNoiseMag,
               bool useAcceleration,
               track_id_t trackID,
               tracking::FilterGoal filterGoal,
               tracking::LostTrackType externalTrackerForLost,
               time_point_t currTime,
               double metricAccelSigma,
               double metricJerkSigma,
               double metricPositionSigma,
               bool metricUseTurnRate,
               double metricYawAccelSigma)
    :
      m_kalman(kalmanType, useAcceleration, deltaTime, accelNoiseMag),
      m_metricFilter(useAcceleration, metricAccelSigma, metricJerkSigma, metricPositionSigma,
                     metricUseTurnRate, metricYawAccelSigma),
      m_lastRegion(region),
      m_assocRegion(region),
      m_predictionRect(region.m_rrect),
      m_predictedRRect(region.m_rrect),
      m_predictionPoint(region.m_rrect.center),
      m_trackID(trackID),
      m_lastDetectionTime(currTime),
      m_staticStartTime(currTime),
      m_currType(region.m_type),
      m_lastType(region.m_type),
      m_externalTrackerForLost(externalTrackerForLost),
      m_filterGoal(filterGoal)
{
	//std::cout << "CTrack::CTrack1: m_predictionRect: " << m_predictionRect.center << ", " << m_predictionRect.angle << ", " << m_predictionRect.size << std::endl;

	switch (filterGoal)
	{
	case tracking::FilterGoal::FilterCenter:
		m_kalman.Update(m_predictionPoint, true);
		break;
	case tracking::FilterGoal::FilterRect:
		m_kalman.Update(region.m_brect, true);
		break;
	case tracking::FilterGoal::FilterRRect:
		m_kalman.Update(region.m_rrect, true);
        break;
	};

    if (region.m_hasLocalCartesian)
        m_metricFilter.Init(region.m_localCartesian, currTime);

    // The trajectory stores object centers (as every later Update() does); the
    // old `+ height/2` shifted the very first point of a non-ReID track to the
    // bottom edge and introduced a kink in the drawn trajectory (roadmap M27).
    m_trace.push_back(m_predictionPoint, m_predictionPoint, currTime);
    ResetLostTime(currTime);
}

///
/// \brief CTrack::CTrack
/// \param region
/// \param regionEmbedding
/// \param kalmanType
/// \param deltaTime
/// \param accelNoiseMag
/// \param useAcceleration
/// \param trackID
/// \param filterObjectSize
/// \param externalTrackerForLost
///
CTrack::CTrack(const CRegion& region,
               const RegionEmbedding& regionEmbedding,
               tracking::KalmanType kalmanType,
               track_t deltaTime,
               track_t accelNoiseMag,
               bool useAcceleration,
               track_id_t trackID,
               tracking::FilterGoal filterGoal,
               tracking::LostTrackType externalTrackerForLost,
               time_point_t currTime,
               double metricAccelSigma,
               double metricJerkSigma,
               double metricPositionSigma,
               bool metricUseTurnRate,
               double metricYawAccelSigma)
    :
      m_kalman(kalmanType, useAcceleration, deltaTime, accelNoiseMag),
      m_metricFilter(useAcceleration, metricAccelSigma, metricJerkSigma, metricPositionSigma,
                     metricUseTurnRate, metricYawAccelSigma),
      m_lastRegion(region),
      m_assocRegion(region),
      m_predictionRect(region.m_rrect),
      m_predictedRRect(region.m_rrect),
      m_predictionPoint(region.m_rrect.center),
      m_trackID(trackID),
      m_lastDetectionTime(currTime),
      m_staticStartTime(currTime),
      m_currType(region.m_type),
      m_lastType(region.m_type),
      m_externalTrackerForLost(externalTrackerForLost),
      m_regionEmbedding(regionEmbedding),
      m_filterGoal(filterGoal)
{
	//std::cout << "CTrack::CTrack2: m_predictionRect: " << m_predictionRect.center << ", " << m_predictionRect.angle << ", " << m_predictionRect.size << std::endl;

    if (!regionEmbedding.m_embedding.empty())
        AddEmbedding(regionEmbedding.m_embedding, regionEmbedding.m_modelId, regionEmbedding.m_quality);

	switch (filterGoal)
	{
	case tracking::FilterGoal::FilterCenter:
		m_kalman.Update(m_predictionPoint, true);
		break;
	case tracking::FilterGoal::FilterRect:
		m_kalman.Update(region.m_brect, true);
		break;
	case tracking::FilterGoal::FilterRRect:
		m_kalman.Update(region.m_rrect, true);
		break;
	};

    if (region.m_hasLocalCartesian)
        m_metricFilter.Init(region.m_localCartesian, currTime);

    m_trace.push_back(m_predictionPoint, m_predictionPoint, currTime);
}

///
/// \brief CTrack::CalcDistCenter
/// \param reg
/// \return
///
track_t CTrack::CalcDistCenter(const CRegion& reg) const
{
    Point_t diff = m_predictionPoint - reg.m_rrect.center;
    if constexpr (sizeof(track_t) == sizeof(float))
        return sqrtf(sqr(diff.x) + sqr(diff.y));
    else
        return sqrt(sqr(diff.x) + sqr(diff.y));
}

///
/// \brief CTrack::CalcDistRect
/// \param reg
/// \return
///
track_t CTrack::CalcDistRect(const CRegion& reg) const
{
    std::array<track_t, 5> diff;
    diff[0] = reg.m_rrect.center.x - m_assocRegion.m_rrect.center.x;
    diff[1] = reg.m_rrect.center.y - m_assocRegion.m_rrect.center.y;
    diff[2] = static_cast<track_t>(m_assocRegion.m_rrect.size.width - reg.m_rrect.size.width);
    diff[3] = static_cast<track_t>(m_assocRegion.m_rrect.size.height - reg.m_rrect.size.height);
    diff[4] = static_cast<track_t>(m_assocRegion.m_rrect.angle - reg.m_rrect.angle);

    track_t dist = 0;
    for (size_t i = 0; i < diff.size(); ++i)
    {
        dist += sqr(diff[i]);
    }
    if constexpr (sizeof(track_t) == sizeof(float))
        return sqrtf(dist);
    else
        return sqrt(dist);
}

///
/// \brief CTrack::CalcDistJaccard
/// \param reg
/// \return
///
track_t CTrack::CalcDistJaccard(const CRegion& reg) const
{
    track_t intArea = static_cast<track_t>((reg.m_brect & m_assocRegion.m_brect).area());
    track_t unionArea = static_cast<track_t>(reg.m_brect.area() + m_assocRegion.m_brect.area() - intArea + 1e-6);

    return std::fabs(1 - intArea / unionArea);
}

///
/// \brief CTrack::CalcDistLocalCartesian
/// Uses the current metric Kalman prediction when it is fresh, otherwise the
/// last detected ground point. Both tracks and detections must have valid
/// local coordinates.
/// \param reg
/// \return distance in meters or -1 if local coordinates are not available
///
track_t CTrack::CalcDistLocalCartesian(const CRegion& reg) const
{
    if (!reg.m_hasLocalCartesian)
        return static_cast<track_t>(-1);

    if (m_metricFilter.HasPosition())
        return static_cast<track_t>(cv::norm(reg.m_localCartesian - m_metricFilter.Position()));

    if (!m_lastRegion.m_hasLocalCartesian)
        return static_cast<track_t>(-1);

    return static_cast<track_t>(cv::norm(reg.m_localCartesian - m_lastRegion.m_localCartesian));
}

///
/// \brief CTrack::CalcMahalanobisDist
/// \param rrect
/// \return
///
track_t CTrack::CalcMahalanobisDist(const cv::RotatedRect& rrect) const
{
    // Innovation covariance S = H * P * H^T + R and predicted measurement
    // H * state (2/4/5 components for point/rect/rrect models).
    cv::Mat innovCov, predictedMeas;
    m_kalman.GetPredictionAndInnovCov(innovCov, predictedMeas);

    // The metric is not implemented for the UKF, return no extra cost.
    if (innovCov.empty() || predictedMeas.empty())
        return 0;

    const int measCount = predictedMeas.rows;
    if (measCount < 2 || predictedMeas.cols != 1)
        return 0;

    cv::Mat measure(measCount, 1, CV_32FC1);
    measure.at<track_t>(0) = rrect.center.x;
    measure.at<track_t>(1) = rrect.center.y;
    if (measCount > 3)
    {
        measure.at<track_t>(2) = rrect.size.width;
        measure.at<track_t>(3) = rrect.size.height;
    }
    if (measCount > 4)
        measure.at<track_t>(4) = rrect.angle;

    cv::Mat icovar;
    cv::invert(innovCov, icovar, cv::DECOMP_SVD);

    // No log(det(S)) term: it would shift the cost scale with respect to the
    // other metrics, while the determinant of the innovation covariance is
    // not guaranteed to be non-zero for a degenerate filter state.
    return static_cast<track_t>(cv::Mahalanobis(measure, predictedMeas, icovar));
}

///
/// \brief CTrack::CalcDistHist
/// \param embedding
/// \return
///
track_t CTrack::CalcDistHist(const RegionEmbedding& embedding) const
{
	track_t res = 1;

    if (!embedding.m_hist.empty() && !m_regionEmbedding.m_hist.empty())
	{
        // Histograms may have different sizes/types if the frame format
        // (e.g. number of channels) changes between frames.
        if (embedding.m_hist.dims == m_regionEmbedding.m_hist.dims &&
            embedding.m_hist.total() == m_regionEmbedding.m_hist.total() &&
            embedding.m_hist.type() == m_regionEmbedding.m_hist.type())
        {
#if (((CV_VERSION_MAJOR == 4) && (CV_VERSION_MINOR < 1)) || (CV_VERSION_MAJOR == 3))
            res = static_cast<track_t>(cv::compareHist(embedding.m_hist, m_regionEmbedding.m_hist, CV_COMP_BHATTACHARYYA));
            //res = 1.f - static_cast<track_t>(cv::compareHist(hist, m_regionEmbedding.m_hist, CV_COMP_CORREL));
#else
            res = static_cast<track_t>(cv::compareHist(embedding.m_hist, m_regionEmbedding.m_hist, cv::HISTCMP_BHATTACHARYYA));
#endif
        }
	}
    // If either histogram is unavailable (out-of-frame/degenerate detection,
    // empty frame, changed frame layout), report the maximum distance instead
    // of asserting.
	return res;
}

///
/// \brief CTrack::CalcCosine
/// \param embedding
/// \return
///
std::pair<track_t, bool> CTrack::CalcCosine(const RegionEmbedding& embedding) const
{
    if (embedding.m_embedding.empty() || embedding.m_modelId < 0)
        return { 0.f, false };

    if (embedding.m_modelId != m_embeddingModelId)
        return { 0.f, false };

    const cv::Mat observation = embedding.m_embedding;
    if (observation.type() != CV_32F || observation.total() == 0)
        return { 0.f, false };

    auto Distance = [&observation](const cv::Mat& reference, track_t& distance) -> bool
    {
        if (reference.empty() || reference.type() != CV_32F ||
            reference.total() != observation.total() ||
            observation.rows != 1 || reference.rows != 1 ||
            !observation.isContinuous() || !reference.isContinuous())
        {
            return false;
        }

        const int dim = static_cast<int>(observation.total());
        const float* lhs = observation.ptr<float>(0);
        const float* rhs = reference.ptr<float>(0);
        float dot = 0.f;
        for (int i = 0; i < dim; ++i)
            dot += lhs[i] * rhs[i];

        distance = 1.f - dot;
        if (distance < 0.f)
            distance = 0.f;
        if (distance > 2.f)
            distance = 2.f;
        return true;
    };

    track_t best = 2.f;
    bool found = false;
    for (const cv::Mat& reference : m_embeddingGallery)
    {
        track_t distance = 0.f;
        if (Distance(reference, distance))
        {
            best = std::min(best, distance);
            found = true;
        }
    }

    // The gallery may be empty when the first crops were rejected by the
    // quality gate; fall back to the last accepted embedding.
    if (!found && m_regionEmbedding.m_modelId == embedding.m_modelId)
    {
        track_t distance = 0.f;
        if (Distance(m_regionEmbedding.m_embedding, distance))
        {
            best = distance;
            found = true;
        }
    }

    if (!found)
        return { 0.f, false };
    return { best, true };
}

///
/// \brief CTrack::AddEmbedding
/// Add an embedding to the bounded appearance gallery. A model change resets
/// the gallery: embeddings from different networks are not comparable.
///
void CTrack::AddEmbedding(const cv::Mat& embedding, int modelId, float quality)
{
    if (embedding.empty() || embedding.type() != CV_32F || embedding.total() == 0)
        return;

    if (modelId != m_embeddingModelId ||
        (m_embeddingDim > 0 && embedding.total() != static_cast<size_t>(m_embeddingDim)))
    {
        m_embeddingGallery.clear();
        m_embeddingModelId = modelId;
        m_embeddingDim = static_cast<int>(embedding.total());
    }

    if (m_qualityGate && quality < m_minQuality)
        return;

    m_embeddingGallery.push_back(embedding.clone());
    while (m_embeddingGallery.size() > std::max<size_t>(1, m_gallerySize))
        m_embeddingGallery.pop_front();
}

///
/// \brief CTrack::SetAppearanceParams
///
void CTrack::SetAppearanceParams(size_t gallerySize, bool qualityGate, float minQuality)
{
    m_gallerySize = std::max<size_t>(1, gallerySize);
    m_qualityGate = qualityGate;
    m_minQuality = std::max(0.f, std::min(1.f, minQuality));

    while (m_embeddingGallery.size() > m_gallerySize)
        m_embeddingGallery.pop_front();
}

///
/// \brief CTrack::Update
/// \param region
/// \param dataCorrect
/// \param maxTraceLength
/// \param currFrame
/// \param trajLen
///
void CTrack::Update(const CRegion& region,
                    bool dataCorrect,
                    double maxTraceLength,
                    cv::UMat currFrame,
                    double minStaticTime, int maxSpeedForStatic,
                    time_point_t currTime)
{
    // The association may already have propagated the metric filter to this
    // frame (KalmanPredictLocal); repeated calls for the same timestamp are
    // no-ops. This call keeps direct CTrack users and lost detections correct.
    m_metricFilter.Predict(currTime);

	//std::cout << "CTrack::Update: dataCorrect = " << dataCorrect << ", m_predictionRect: " << m_predictionRect.center << ", " << m_predictionRect.angle << ", " << m_predictionRect.size << std::endl;

    if (dataCorrect)
    {
        if (region.m_type == m_currType)
        {
            m_anotherTypeCounter = 0;
            m_lastType = region.m_type;
        }
        else
        {
            if (region.m_type == m_lastType)
            {
                ++m_anotherTypeCounter;
                if (m_anotherTypeCounter > m_changeTypeThreshold)
                {
                    m_currType = region.m_type;
                    m_anotherTypeCounter = 0;
                }
            }
            else
            {
                m_lastType = region.m_type;
                m_anotherTypeCounter = 0;
            }
        }
    }

	switch (m_filterGoal)
	{
	case tracking::FilterGoal::FilterCenter:
		PointUpdate(region.m_rrect.center, region.m_rrect.size, region.m_rrect.angle, dataCorrect, currFrame.size());
		break;
	case tracking::FilterGoal::FilterRect:
		RectUpdate(region, dataCorrect, currFrame);
		break;
	case tracking::FilterGoal::FilterRRect:
		RectUpdate(region, dataCorrect, currFrame);
		break;
	};    

    if (dataCorrect)
    {
        //std::cout << m_lastRegion.m_brect << " - " << region.m_brect << std::endl;

        m_lastRegion = region;
        m_assocRegion = region;
        m_cameraWarp = IdentityCameraMotion();
        UpdateMetricFilter(region, currTime);
        m_trace.push_back(m_predictionPoint, region.m_rrect.center, currTime);

        CheckStatic(minStaticTime, currFrame, region, maxSpeedForStatic, currTime);
    }
    else
    {
        m_trace.push_back(m_predictionPoint, currTime);
    }

    // Keep enough history for the static-detection window even when the
    // configured trace is shorter (defaults: 2 s trace vs 5 s static time).
    TrimTrace(std::max(maxTraceLength, minStaticTime), currTime);
}

///
/// \brief CTrack::Update
/// \param region
/// \param regionEmbedding
/// \param dataCorrect
/// \param maxTraceLength
/// \param currFrame
/// \param trajLen
///
void CTrack::Update(const CRegion& region,
                    const RegionEmbedding& regionEmbedding,
                    bool dataCorrect,
                    double maxTraceLength,
                    cv::UMat currFrame,
                    double minStaticTime, int maxSpeedForStatic,
                    time_point_t currTime)
{
    // Update the histogram and the current embedding independently: a missing
    // or rejected ReID embedding must not erase the track's appearance history.
    m_metricFilter.Predict(currTime);

    if (!regionEmbedding.m_hist.empty())
        m_regionEmbedding.m_hist = regionEmbedding.m_hist;

    if (!regionEmbedding.m_embedding.empty())
    {
        if (regionEmbedding.m_modelId != m_embeddingModelId)
        {
            m_embeddingGallery.clear();
            m_embeddingModelId = regionEmbedding.m_modelId;
            m_embeddingDim = static_cast<int>(regionEmbedding.m_embedding.total());
            m_regionEmbedding.m_embedding.release();
        }

        m_regionEmbedding.m_embedding = regionEmbedding.m_embedding;
        m_regionEmbedding.m_modelId = regionEmbedding.m_modelId;
        m_regionEmbedding.m_quality = regionEmbedding.m_quality;

        if (dataCorrect)
            AddEmbedding(regionEmbedding.m_embedding, regionEmbedding.m_modelId, regionEmbedding.m_quality);
    }

	switch (m_filterGoal)
	{
	case tracking::FilterGoal::FilterCenter:
		PointUpdate(region.m_rrect.center, region.m_rrect.size, region.m_rrect.angle, dataCorrect, currFrame.size());
		break;
	case tracking::FilterGoal::FilterRect:
		RectUpdate(region, dataCorrect, currFrame);
		break;
	case tracking::FilterGoal::FilterRRect:
		RectUpdate(region, dataCorrect, currFrame);
		break;
	};

    if (dataCorrect)
    {
        //std::cout << m_lastRegion.m_brect << " - " << region.m_brect << std::endl;

        m_lastRegion = region;
        m_assocRegion = region;
        m_cameraWarp = IdentityCameraMotion();
        UpdateMetricFilter(region, currTime);
        m_trace.push_back(m_predictionPoint, m_lastRegion.m_rrect.center, currTime);

        CheckStatic(minStaticTime, currFrame, region, maxSpeedForStatic, currTime);
    }
    else
    {
        m_trace.push_back(m_predictionPoint, currTime);
    }

    // Keep enough history for the static-detection window even when the
    // configured trace is shorter (defaults: 2 s trace vs 5 s static time).
    TrimTrace(std::max(maxTraceLength, minStaticTime), currTime);
}

///
/// \brief CTrack::TrimTrace
/// \param maxTraceLength
/// \param currTime
///
void CTrack::TrimTrace(double maxTraceLength, time_point_t currTime)
{
    if (m_trace.size() == 0)
    {
        // Never leave consumers with an empty trajectory.
        m_trace.push_back(m_predictionPoint, currTime);
        return;
    }

    if (maxTraceLength <= 0.0)
    {
        // No history requested: keep only the latest point. An empty trace is
        // not allowed because drawing/history consumers assume at least one
        // point (and use size() - 1 in loops).
        while (m_trace.size() > 1)
            m_trace.pop_front(1);
        return;
    }

    while (m_trace.size() > 0)
    {
        const std::chrono::duration<double> period = currTime - m_trace.at(0).m_frameTime;
        if (period.count() > maxTraceLength)
            m_trace.pop_front(1);
        else
            break;
    }

    // Defensive: keep the latest point if the history was trimmed completely.
    if (m_trace.size() == 0)
        m_trace.push_back(m_predictionPoint, currTime);
}

///
/// \brief CTrack::IsStatic
/// \return
///
bool CTrack::IsStatic() const
{
    return m_isStatic;
}

///
/// \brief CTrack::IsStaticTimeout
/// \param framesTime
/// \return
///
bool CTrack::IsStaticTimeout(time_point_t currTime, double staticPeriod) const
{
    if (m_isStatic)
    {
        std::chrono::duration<double> period = currTime - m_staticStartTime;
        return period.count() > staticPeriod;
    }
    else
    {
        return false;
    }
}

///
/// \brief CTrack::IsOutOfTheFrame
/// \return
///
bool CTrack::IsOutOfTheFrame() const
{
	return m_outOfTheFrame;
}

///
cv::RotatedRect CTrack::CalcPredictionEllipse(cv::Size_<track_t> minRadius) const
{
	// Move ellipse to velocity
	auto velocity = m_kalman.GetVelocity();
	Point_t d(3.f * velocity[0], 3.f * velocity[1]);
	
	cv::RotatedRect rrect(m_predictionPoint, cv::Size2f(std::max(minRadius.width, fabs(d.x)), std::max(minRadius.height, fabs(d.y))), 0);

	if (fabs(d.x) + fabs(d.y) > 4) // pix
	{
		if (fabs(d.x) > 0.0001f)
		{
			track_t l = std::min(rrect.size.width, rrect.size.height) / 3;

			track_t p2_l = sqrtf(sqr(d.x) + sqr(d.y));
			rrect.center.x = l * d.x / p2_l + m_predictionPoint.x;
			rrect.center.y = l * d.y / p2_l + m_predictionPoint.y;

			// cv::RotatedRect::angle is in degrees (OpenCV convention), so
			// convert from radians. atan2f (not atanf of a ratio) keeps the
			// correct quadrant when the target moves to the left.
			rrect.angle = atan2f(d.y, d.x) * 180.f / static_cast<float>(CV_PI);
		}
		else
		{
			rrect.center.y += d.y / 3;
			rrect.angle = 90.f;
		}
	}
	return rrect;
}

///
/// \brief CTrack::IsInsideArea
///        If result <= 1 then center of the object is inside ellipse with prediction and velocity
/// \param pt
/// \return
///
track_t CTrack::IsInsideArea(const Point_t& pt, const cv::RotatedRect& rrect) const
{
	Point_t pt_(pt.x - rrect.center.x, pt.y - rrect.center.y);
	track_t r = sqrtf(sqr(pt_.x) + sqr(pt_.y));
	// rrect.angle is stored in degrees, while the polar angle is in radians.
	// atan2f (not acosf of x/r) keeps the quadrant, so points below the
	// ellipse axis are not mirrored above it.
	const track_t angleRad = rrect.angle * static_cast<track_t>(CV_PI) / 180.f;
	track_t t = atan2f(pt_.y, pt_.x);
	track_t t_ = t - angleRad;
	Point_t pt_rotated(r * cosf(t_), r * sinf(t_));

	return sqr(pt_rotated.x) / sqr(rrect.size.width) + sqr(pt_rotated.y) / sqr(rrect.size.height);
}

///
/// \brief CTrack::WidthDist
/// \param reg
/// \return
///
track_t CTrack::WidthDist(const CRegion& reg) const
{
    const track_t w1 = m_assocRegion.m_rrect.size.width;
    const track_t w2 = reg.m_rrect.size.width;
    const track_t hi = std::max(w1, w2);
    // Both (or one) sizes may be degenerate; avoid the 0/0 division and
    // report "no size agreement" (roadmap M8).
    if (hi <= 0.f)
        return 0.f;
    return std::min(w1, w2) / hi;
}

///
/// \brief CTrack::HeightDist
/// \param reg
/// \return
///
track_t CTrack::HeightDist(const CRegion& reg) const
{
    const track_t h1 = m_assocRegion.m_rrect.size.height;
    const track_t h2 = reg.m_rrect.size.height;
    const track_t hi = std::max(h1, h2);
    // See WidthDist: guard the degenerate 0/0 case (roadmap M8).
    if (hi <= 0.f)
        return 0.f;
    return std::min(h1, h2) / hi;
}

///
/// \brief CTrack::CheckStatic
/// \param minStaticTime: window length in seconds
/// \param currFrame
/// \param region
/// \param maxSpeedForStatic
/// \param currTime
/// \return
///
bool CTrack::CheckStatic(double minStaticTime, cv::UMat currFrame, const CRegion& region, int maxSpeedForStatic, time_point_t currTime)
{
    (void)currFrame; // the static check is purely trajectory/speed based

    if (minStaticTime <= 0.0 || m_trace.size() == 0 ||
        std::chrono::duration<double>(currTime - m_trace.at(0).m_frameTime).count() < minStaticTime)
    {
        // Abandoned detection is disabled, or the trajectory history is
        // shorter than the requested static window (cold start, or the track
        // was lost for a while) - the static state cannot be confirmed.
        m_isStatic = false;
        m_staticStartTime = currTime;
        return m_isStatic;
    }

    // The oldest point inside the window [currTime - minStaticTime; currTime].
    size_t startIdx = 0;
    while (startIdx + 1 < m_trace.size() &&
           std::chrono::duration<double>(currTime - m_trace.at(startIdx).m_frameTime).count() > minStaticTime)
    {
        ++startIdx;
    }

    // Metric speed gate: an object known to move faster than
    // maxSpeedForStatic (m/s in the local ENU plane) is not static. Unknown
    // speed (-1, no metric data) does not block the static detection,
    // otherwise abandoned detection would be impossible without calibration.
    const double speedMps = CalcSpeedMps(currTime);
    const bool speedOk = (speedMps < 0.0) || (speedMps <= maxSpeedForStatic);

    bool inCenter = true;
    cv::Rect centerROI(cvRound(m_trace.at(startIdx).m_prediction.x) - region.m_brect.width / 2,
                       cvRound(m_trace.at(startIdx).m_prediction.y) - region.m_brect.height / 2, region.m_brect.width, region.m_brect.height);
    for (size_t i = startIdx; i < m_trace.size() - 1; ++i)
    {
        if (!centerROI.contains(m_trace[i]))
        {
            inCenter = false;
            break;
        }
    }

    if (inCenter && speedOk)
    {
        if (!m_isStatic)
            m_staticStartTime = currTime;

        m_isStatic = true;
    }
    else
    {
        m_isStatic = false;
        m_staticStartTime = currTime;
    }
    return m_isStatic;
}

///
/// \brief GetLastRect
/// \return
///
cv::RotatedRect CTrack::GetLastRect() const
{
    if (m_filterGoal != tracking::FilterGoal::FilterCenter)
        return m_predictionRect;
    else
        return cv::RotatedRect(cv::Point2f(m_predictionPoint.x, m_predictionPoint.y), m_predictionRect.size, m_predictionRect.angle);
}

///
/// \brief CTrack::LastRegion
/// \return
///
const CRegion& CTrack::LastRegion() const
{
    return m_lastRegion;
}

///
/// \brief CTrack::AssocRegion
/// \return
///
const CRegion& CTrack::AssocRegion() const
{
    return m_assocRegion;
}

///
/// \brief CTrack::GetCurrType
/// \return
///
objtype_t CTrack::GetCurrType() const
{
    return m_currType;
}

///
/// \brief CTrack::ConstructObject
/// \return
///
TrackingObject CTrack::ConstructObject(time_point_t frameTime) const
{
    // The static period is only meaningful for a confirmed static track: a
    // fresh (not yet updated) or a moving track must report 0, not the time
    // since the track creation or a leftover of the last non-static period -
    // the field is public and exposed to Python/logs (roadmap H15).
    const std::chrono::duration<double> period = frameTime - m_staticStartTime;
    TrackingObject object(GetLastRect(), m_trackID, m_trace, IsStatic(),
                          IsStatic() ? cvRound(period.count()) : 0, IsOutOfTheFrame(),
                          m_currType, m_lastRegion.m_confidence, m_kalman.GetVelocity());
    object.m_speedMps = CalcSpeedMps(frameTime);

    if (m_metricFilter.HasPosition())
    {
        object.m_hasLocalPosition = true;
        object.m_positionLocal = m_metricFilter.Position();
        object.m_positionLocalCov = m_metricFilter.PositionCovariance();
    }
    if (m_metricFilter.HasVelocity())
    {
        object.m_hasLocalVelocity = true;
        const cv::Vec2d velocity = m_metricFilter.Velocity();
        object.m_velocityLocal = cv::Vec2d(velocity[0], velocity[1]);
        object.m_velocityLocalCov = m_metricFilter.VelocityCovariance();
    }
    const bool courseAvailable = object.m_speedMps >= 0.0 && m_metricFilter.HasCourse();
    if (courseAvailable)
    {
        object.m_hasCourse = true;
        object.m_courseRad = m_metricFilter.CourseRad();
        object.m_courseVarRad2 = m_metricFilter.CourseVarRad2();
    }
    if (courseAvailable && m_metricFilter.HasYawRate())
    {
        object.m_hasYawRate = true;
        object.m_yawRateRadps = m_metricFilter.YawRateRadps();
        object.m_yawRateVarRadps2 = m_metricFilter.YawRateVarRadps2();
    }
    return object;
}

///
/// \brief CTrack::GetID
/// \return
///
track_id_t CTrack::GetID() const
{
    return m_trackID;
}

///
/// \brief CTrack::GetLostPeriod
/// \return
///
double CTrack::GetLostPeriod(time_point_t currTime) const
{
    std::chrono::duration<double> period = currTime - m_lastDetectionTime;
    return period.count();
}

///
/// \brief CTrack::ResetLostTime
/// \return
///
void CTrack::ResetLostTime(time_point_t currTime)
{
    m_lastDetectionTime = currTime;
}

///
/// \brief CTrack::CalcSpeedMps
/// Magnitude of the metric Kalman filter velocity. The same age, sample-count
/// and observation-period gates as before keep a stale or barely initialised
/// filter from producing a confident speed.
/// \param currTime
/// \return speed in m/s or -1 if there is not enough recent data
///
double CTrack::CalcSpeedMps(time_point_t currTime) const
{
    if (!m_metricFilter.HasVelocity() ||
        m_metricFilter.MeasurementCount() < m_minSpeedPoints)
        return -1.0;

    const std::chrono::duration<double> age = currTime - m_metricFilter.LastMeasurementTime();
    if (age.count() < 0.0 || age.count() > m_speedTimeoutSeconds)
        return -1.0;

    const double period = std::chrono::duration<double>(
        m_metricFilter.LastMeasurementTime() - m_metricFilter.FirstMeasurementTime()).count();
    if (period < m_minSpeedPeriodSeconds)
        return -1.0;

    const cv::Vec2d velocity = m_metricFilter.Velocity();
    return std::hypot(velocity[0], velocity[1]);
}

///
/// \brief CTrack::GetFilterGoal
/// \return
///
tracking::FilterGoal CTrack::GetFilterGoal() const
{
    return m_filterGoal;
}

///
/// \brief CTrack::KalmanPredictRect
/// \return
///
void CTrack::KalmanPredictRect()
{
    // FilterRRect keeps its size/angle outside the first four state entries,
    // and the UKF state layout differs from the linear one, so use the
    // rotated-rect prediction. Store it for the lost-frame external-tracker
    // path in RectUpdate.
    if (m_filterGoal == tracking::FilterGoal::FilterRRect)
        m_predictedRRect = m_kalman.GetRRectPrediction();
    else
        m_kalman.GetRectPrediction();
}

///
/// \brief CTrack::KalmanPredictPoint
/// \return
///
void CTrack::KalmanPredictPoint()
{
    m_kalman.GetPointPrediction();
}

///
/// \brief CTrack::ApplyCameraMotion
/// \param warp previous -> current frame affine transform
/// \return false when the Kalman model cannot be warped (UKF)
///
bool CTrack::ApplyCameraMotion(const cv::Matx23d& warp)
{
    if (IsIdentityCameraMotion(warp))
        return true;

    if (!m_kalman.ApplyCameraMotion(warp))
        return false;

    double scale = 1.0;
    double angleDeg = 0.0;
    DecomposeCameraMotion(warp, scale, angleDeg);
    if (!std::isfinite(scale) || !std::isfinite(angleDeg) || scale <= 0.0)
        return false;

    // The point-filter prediction cache is not touched by GetPointPrediction
    // (it is filled by Update), so move it explicitly.
    m_predictionPoint = WarpPoint(warp, m_predictionPoint);

    switch (m_filterGoal)
    {
    case tracking::FilterGoal::FilterCenter:
        // Only size and angle are kept in m_predictionRect for FilterCenter
        // (the center comes from m_predictionPoint).
        m_predictionRect.size.width = static_cast<float>(m_predictionRect.size.width * scale);
        m_predictionRect.size.height = static_cast<float>(m_predictionRect.size.height * scale);
        m_predictionRect.angle = static_cast<float>(NormalizeHalfTurnDeg(
            static_cast<double>(m_predictionRect.angle) + angleDeg));
        break;

    case tracking::FilterGoal::FilterRect:
        // The axis-aligned rect model stores [x, y, w, h]: move the center,
        // scale the size and keep the box axis-aligned (same convention as
        // TKalmanFilter::ApplyCameraMotion for modelKind 1).
        {
            const Point_t center = WarpPoint(warp, Point_t(m_predictionRect.center.x, m_predictionRect.center.y));
            m_predictionRect.center = cv::Point2f(static_cast<float>(center.x), static_cast<float>(center.y));
            m_predictionRect.size.width = static_cast<float>(m_predictionRect.size.width * scale);
            m_predictionRect.size.height = static_cast<float>(m_predictionRect.size.height * scale);
        }
        break;

    case tracking::FilterGoal::FilterRRect:
        m_predictionRect = WarpRotatedRect(warp, m_predictionRect);
        m_predictedRRect = WarpRotatedRect(warp, m_predictedRRect);
        break;
    }

    // Keep the stored trajectory aligned with the moving image: each old point
    // is expressed in the current frame coordinates.
    for (size_t i = 0; i < m_trace.size(); ++i)
    {
        TrajectoryPoint& tp = m_trace.at(i);
        tp.m_prediction = WarpPoint(warp, tp.m_prediction);
        if (tp.m_hasRaw)
            tp.m_raw = WarpPoint(warp, tp.m_raw);
    }

    // Association geometry uses the last detection transformed by the
    // accumulated camera motion since that detection.
    m_cameraWarp = ComposeCameraMotion(warp, m_cameraWarp);
    m_assocRegion = WarpRegion(m_lastRegion, m_cameraWarp);

    return true;
}

///
/// \brief CTrack::KalmanPredictLocal
/// \param frameTime
///
void CTrack::KalmanPredictLocal(time_point_t frameTime)
{
    m_metricFilter.Predict(frameTime);
}

///
/// \brief CTrack::UpdateMetricFilter
/// Correct the metric filter with a detection ground point. A gap longer than
/// the speed timeout resets the filter velocity instead of trying to correct
/// an old prediction across the whole gap.
/// \param region
/// \param currTime
///
void CTrack::UpdateMetricFilter(const CRegion& region, time_point_t currTime)
{
    if (!region.m_hasLocalCartesian)
        return;

    if (m_metricFilter.IsInitialized())
    {
        const std::chrono::duration<double> age = currTime - m_metricFilter.LastMeasurementTime();
        if (age.count() > m_speedTimeoutSeconds)
        {
            m_metricFilter.Init(region.m_localCartesian, currTime);
            return;
        }
    }

    m_metricFilter.Correct(region.m_localCartesian, currTime);
}

///
/// \brief RectUpdate
/// \param region
/// \param dataCorrect
/// \param currFrame
///
void CTrack::RectUpdate(const CRegion& region,
                        bool dataCorrect,
                        cv::UMat currFrame)
{
    bool wasTracked = false;
    cv::RotatedRect trackedRRect;

    auto Clamp = [](int& v, int& size, int hi) -> int
    {
        int res = 0;

        if (size < 1)
            size = 0;

        if (v < 0)
        {
            res = v;
            v = 0;
            return res;
        }
        else if (v + size > hi - 1)
        {
			res = v;
            v = hi - 1 - size;
            if (v < 0)
            {
                size += v;
                v = 0;
            }
            res -= v;
            return res;
        }
        return res;
    };

    auto UpdateRRect = [&](cv::Rect prevRect, cv::Rect newRect)
    {
        m_predictionRect.center.x += newRect.x - prevRect.x;
        m_predictionRect.center.y += newRect.y - prevRect.y;
        m_predictionRect.size.width *= newRect.width / static_cast<float>(prevRect.width);
        m_predictionRect.size.height *= newRect.height / static_cast<float>(prevRect.height);
    };

    auto InitTracker = [&](cv::Rect& roiRect, bool reinit)
    {
        bool inited = false;
        cv::Rect brect = dataCorrect ? region.m_brect : m_predictionRect.boundingRect();
        roiRect.x = 0;
        roiRect.y = 0;
        roiRect.width = currFrame.cols;
        roiRect.height = currFrame.rows;

        switch (m_externalTrackerForLost)
        {
        case tracking::TrackNone:
            break;

        case tracking::TrackKCF:
        case tracking::TrackCSRT:
        case tracking::TrackDaSiamRPN:
        case tracking::TrackNano:
        case tracking::TrackVit:
#ifdef USE_OCV_KCF
            {
                roiRect.width = std::max(3 * brect.width, currFrame.cols / 4);
                roiRect.height = std::max(3 * brect.height, currFrame.rows / 4);
                if (roiRect.width > currFrame.cols)
                    roiRect.width = currFrame.cols;

                if (roiRect.height > currFrame.rows)
                    roiRect.height = currFrame.rows;

                roiRect.x = brect.x + brect.width / 2 - roiRect.width / 2;
                roiRect.y = brect.y + brect.height / 2 - roiRect.height / 2;
                Clamp(roiRect.x, roiRect.width, currFrame.cols);
                Clamp(roiRect.y, roiRect.height, currFrame.rows);

                if (!m_tracker || m_tracker.empty() || reinit)
                {
                    CreateExternalTracker(currFrame.channels());

                    int dx = 0;//m_predictionRect.width / 8;
                    int dy = 0;//m_predictionRect.height / 8;
                    cv::Rect2d lastRect(brect.x - roiRect.x - dx, brect.y - roiRect.y - dy, brect.width + 2 * dx, brect.height + 2 * dy);

                    if (lastRect.x >= 0 &&
                            lastRect.y >= 0 &&
                            lastRect.x + lastRect.width < roiRect.width &&
                            lastRect.y + lastRect.height < roiRect.height &&
                            lastRect.area() > 0)
                    {
                        m_tracker->init(cv::UMat(currFrame, roiRect), lastRect);
#if 0
#ifndef SILENT_WORK
                        cv::Mat tmp = cv::UMat(currFrame, roiRect).getMat(cv::ACCESS_READ).clone();
                        cv::rectangle(tmp, lastRect, cv::Scalar(255, 255, 255), 2);
                        cv::imshow("init " + std::to_string(m_trackID), tmp);
#endif
#endif
                        inited = true;
                        m_outOfTheFrame = false;
                    }
                    else
                    {
                        m_tracker.release();
                        m_outOfTheFrame = true;
                    }
                }
            }
#else
            std::cerr << "KCF tracker was disabled in CMAKE! Set lostTrackType = TrackNone in constructor." << std::endl;
#endif
            break;
        }
        return inited;
    };

	if (m_externalTrackerForLost != tracking::TrackNone)
	{
		// OpenCV visual trackers are not documented as thread-safe, and this
		// method runs inside the OpenMP per-track loop. Serialize only the
		// external-tracker init/update; the Kalman/trace update stays
		// parallel (roadmap M5, variant A).
		static std::mutex externalTrackerMutex;
		std::lock_guard<std::mutex> lock(externalTrackerMutex);

#ifdef USE_OCV_KCF
		cv::Rect roiRect;
		bool inited = InitTracker(roiRect, false);
#if (((CV_VERSION_MAJOR == 4) && (CV_VERSION_MINOR < 5)) || ((CV_VERSION_MAJOR == 4) && (CV_VERSION_MINOR == 5) && (CV_VERSION_REVISION < 1)) || (CV_VERSION_MAJOR == 3))
		cv::Rect2d newRect;
#else
		cv::Rect newRect;
#endif
		if (!inited && !m_tracker.empty() && m_tracker->update(cv::UMat(currFrame, roiRect), newRect))
		{
#if 0
#ifndef SILENT_WORK
			cv::Mat tmp2 = cv::UMat(currFrame, roiRect).getMat(cv::ACCESS_READ).clone();
			cv::rectangle(tmp2, newRect, cv::Scalar(255, 255, 255), 2);
			cv::imshow("track " + std::to_string(m_trackID), tmp2);
#endif
#endif

#if (((CV_VERSION_MAJOR == 4) && (CV_VERSION_MINOR < 5)) || ((CV_VERSION_MAJOR == 4) && (CV_VERSION_MINOR == 5) && (CV_VERSION_REVISION < 1)) || (CV_VERSION_MAJOR == 3))
			cv::Rect prect(cvRound(newRect.x) + roiRect.x, cvRound(newRect.y) + roiRect.y, cvRound(newRect.width), cvRound(newRect.height));
#else
			cv::Rect prect(newRect.x + roiRect.x, newRect.y + roiRect.y, newRect.width, newRect.height);
#endif
			trackedRRect = cv::RotatedRect(cv::Point2f(prect.x + prect.width / 2.f, prect.y + prect.height / 2.f), cv::Size2f(static_cast<float>(prect.width), static_cast<float>(prect.height)), 0);
			if (m_filterGoal == tracking::FilterGoal::FilterRRect)
			{
				// The external tracker only provides an axis-aligned box: it
				// has no orientation and its size overestimates a rotated
				// object. Keep the filter's predicted size and angle and use
				// the tracked center only.
				trackedRRect.size = m_predictedRRect.size;
				trackedRRect.angle = m_predictedRRect.angle;
			}
			wasTracked = true;
		}
#else
		std::cerr << "KCF tracker was disabled in CMAKE! Set lostTrackType = TrackNone in constructor." << std::endl;
#endif
	}

    cv::Rect brect = m_predictionRect.boundingRect();

    if (dataCorrect)
    {
        if (wasTracked)
        {
#if 0
            if (trackedRRect.angle > 0.5f)
            {
                m_predictionRect = trackedRRect;
                m_kalman.Update(trackedRRect.boundingRect(), true);
            }
            else
            {
                UpdateRRect(brect, m_kalman.Update(trackedRRect.boundingRect(), true));
            }
#else
            auto IoU = [](cv::Rect r1, cv::Rect r2)
            {
                return (r1 & r2).area() / static_cast<float>((r1 | r2).area());
            };
            auto iou = IoU(trackedRRect.boundingRect(), region.m_brect);
            if (iou < 0.5f)
            {
                cv::Rect roiRect;
                InitTracker(roiRect, true);
                //std::cout << "Reinit tracker with iou = " << iou << std::endl;
            }

#if 0
#ifndef SILENT_WORK
            {
                auto rrr = trackedRRect.boundingRect() | region.m_brect;
                cv::Mat tmpFrame = cv::UMat(currFrame, rrr).getMat(cv::ACCESS_READ).clone();
                cv::Rect r1(trackedRRect.boundingRect());
                cv::Rect r2(region.m_brect);
                r1.x -= rrr.x;
                r1.y -= rrr.y;
                r2.x -= rrr.x;
                r2.y -= rrr.y;
                cv::rectangle(tmpFrame, r1, cv::Scalar(0, 255, 0), 1);
                cv::rectangle(tmpFrame, r2, cv::Scalar(255, 0, 255), 1);
                cv::imshow("reinit " + std::to_string(m_trackID), tmpFrame);
            }
#endif
#endif
			if (m_filterGoal == tracking::FilterGoal::FilterRect)
				UpdateRRect(brect, m_kalman.Update(region.m_brect, dataCorrect));
			else
				m_predictionRect = m_kalman.Update(region.m_rrect, dataCorrect);
#endif
        }
        else
        {
			if (m_filterGoal == tracking::FilterGoal::FilterRect)
				UpdateRRect(brect, m_kalman.Update(region.m_brect, dataCorrect));
			else
				m_predictionRect = m_kalman.Update(region.m_rrect, dataCorrect);
        }
    }
    else
    {
        if (wasTracked)
        {
			if (m_filterGoal == tracking::FilterGoal::FilterRect)
				UpdateRRect(brect, m_kalman.Update(trackedRRect.boundingRect(), true));
			else
				m_predictionRect = m_kalman.Update(trackedRRect, true);
        }
        else
        {
			if (m_filterGoal == tracking::FilterGoal::FilterRect)
				UpdateRRect(brect, m_kalman.Update(region.m_brect, dataCorrect));
			else
				m_predictionRect = m_kalman.Update(region.m_rrect, dataCorrect);
        }
    }

    brect = m_predictionRect.boundingRect();
    int dx = Clamp(brect.x, brect.width, currFrame.cols);
    int dy = Clamp(brect.y, brect.height, currFrame.rows);
#if 0
    m_predictionRect.center.x += dx;
    m_predictionRect.center.y += dy;
#endif
    m_outOfTheFrame = (dx != 0) || (dy != 0) || (brect.width < 1) || (brect.height < 1);

    m_predictionPoint = m_predictionRect.center;

    //std::cout << GetID().ID2Str() << ": brect = " << brect << ", dx = " << dx << ", dy = " << dy << ", outOfTheFrame = " << m_outOfTheFrame << ", predictionPoint = " << m_predictionPoint << std::endl;
}

///
/// \brief CreateExternalTracker
///
void CTrack::CreateExternalTracker(int channels)
{
    switch (m_externalTrackerForLost)
    {
    case tracking::TrackNone:
#ifdef USE_OCV_KCF
        if (m_tracker && !m_tracker.empty())
            m_tracker.release();
#endif
        break;

    case tracking::TrackKCF:
#ifdef USE_OCV_KCF
        if (!m_tracker || m_tracker.empty())
        {
            cv::TrackerKCF::Params params;
			if (channels == 1)
			{
				params.compressed_size = 1;
				params.desc_pca = cv::TrackerKCF::GRAY;
				params.desc_npca = cv::TrackerKCF::GRAY;
			}
			else
			{
				params.compressed_size = 3;
				params.desc_pca = cv::TrackerKCF::CN;
				params.desc_npca = cv::TrackerKCF::CN;
			}
            params.resize = true;
            params.detect_thresh = 0.7f;
#if (((CV_VERSION_MAJOR == 3) && (CV_VERSION_MINOR >= 3)) || (CV_VERSION_MAJOR > 3))
            m_tracker = cv::TrackerKCF::create(params);
#else
            m_tracker = cv::TrackerKCF::createTracker(params);
#endif
        }
#endif
        break;

	case tracking::TrackCSRT:
#ifdef USE_OCV_KCF
		if (!m_tracker || m_tracker.empty())
		{
#if (CV_VERSION_MAJOR >= 4)
			cv::TrackerCSRT::Params params;
			params.psr_threshold = 0.04f; // 0.035f;
			if (channels == 1)
			{
				params.use_gray = true;
				params.use_rgb = false;
			}
			else
			{
				params.use_gray = false;
				params.use_rgb = true;
			}
			m_tracker = cv::TrackerCSRT::create(params);
#endif
		}
#endif
		break;
        
    case tracking::TrackDaSiamRPN:
#ifdef USE_OCV_KCF
		if (!m_tracker || m_tracker.empty())
		{
#if (((CV_VERSION_MAJOR == 4) && (CV_VERSION_MINOR > 5)) || ((CV_VERSION_MAJOR == 4) && (CV_VERSION_MINOR == 5) && (CV_VERSION_REVISION > 2))  || (CV_VERSION_MAJOR > 4))
			cv::TrackerDaSiamRPN::Params params;
            params.model = "dasiamrpn_model.onnx";
            params.kernel_cls1 = "dasiamrpn_kernel_cls1.onnx";
            params.kernel_r1 = "dasiamrpn_kernel_r1.onnx";
            // backend
            // 0: automatically (by default)
            // 1: Halide language
            // 2: Intel's Deep Learning Inference Engine
            // 3: OpenCV implementation
            // 4: VKCOM
            // 5: CUDA
            params.backend = 0;
            // target
            // 0: CPU target (by default)
            // 1: OpenCL
            // 2: OpenCL fp16 (half-float precision)
            // 3: VPU
            // 4: Vulkan
            // 6: CUDA
            // 7: CUDA fp16 (half-float preprocess)
            params.target = 0;
			m_tracker = cv::TrackerDaSiamRPN::create(params);
#endif
		}
#endif
		break;

    case tracking::TrackNano:
#ifdef USE_OCV_KCF
        if (!m_tracker || m_tracker.empty())
        {
#if (((CV_VERSION_MAJOR == 4) && (CV_VERSION_MINOR > 6)) || (CV_VERSION_MAJOR > 4))
            cv::TrackerNano::Params params;
            params.backbone = "nanotrack_backbone_sim.onnx";
            params.neckhead = "nanotrack_head_sim.onnx";
            // backend
            // 0: automatically (by default)
            // 1: Halide language
            // 2: Intel's Deep Learning Inference Engine
            // 3: OpenCV implementation
            // 4: VKCOM
            // 5: CUDA
            params.backend = 0;
            // target
            // 0: CPU target (by default)
            // 1: OpenCL
            // 2: OpenCL fp16 (half-float precision)
            // 3: VPU
            // 4: Vulkan
            // 6: CUDA
            // 7: CUDA fp16 (half-float preprocess)
            params.target = 0;
            m_tracker = cv::TrackerNano::create(params);
#endif
        }
#endif
        break;

    case tracking::TrackVit:
#ifdef USE_OCV_KCF
        if (!m_tracker || m_tracker.empty())
        {
#if (((CV_VERSION_MAJOR == 4) && (CV_VERSION_MINOR > 8)) || (CV_VERSION_MAJOR > 4))
            cv::TrackerVit::Params params;
            params.net = "vitTracker.onnx";
            // backend
            // 0: automatically (by default)
            // 1: Halide language
            // 2: Intel's Deep Learning Inference Engine
            // 3: OpenCV implementation
            // 4: VKCOM
            // 5: CUDA
            params.backend = 0;
            // target
            // 0: CPU target (by default)
            // 1: OpenCL
            // 2: OpenCL fp16 (half-float precision)
            // 3: VPU
            // 4: Vulkan
            // 6: CUDA
            // 7: CUDA fp16 (half-float preprocess)
            params.target = 0;
            m_tracker = cv::TrackerVit::create(params);
#endif
        }
#endif
        break;
    }
}

///
/// \brief PointUpdate
/// \param pt
/// \param dataCorrect
///
void CTrack::PointUpdate(const Point_t& pt,
                         const cv::Size& newObjSize,
                         float newAngle,
                         bool dataCorrect,
                         const cv::Size& frameSize)
{
    m_predictionPoint = m_kalman.Update(pt, dataCorrect);

    if (dataCorrect)
    {
        const int a1 = 1;
        const int a2 = 9;
        m_predictionRect.size.width = (a1 * newObjSize.width + a2 * m_predictionRect.size.width) / (a1 + a2);
        m_predictionRect.size.height = (a1 * newObjSize.height + a2 * m_predictionRect.size.height) / (a1 + a2);

        std::vector<std::pair<CircVal<UnsignedDegRange>, double>> angles;

        angles.push_back(std::make_pair(static_cast<double>(m_predictionRect.angle), 0.1));
        angles.push_back(std::make_pair(static_cast<double>(newAngle), 0.9));
        auto vals = WeightedCircAverage(angles);
        //std::cout << "[" << m_predictionRect.angle << ", " << newAngle << "] -> ";
        //for (auto v : vals)
        //{
        //    std::cout << v.operator double() << " ";
        //}
        //std::cout << std::endl;
        m_predictionRect.angle = static_cast<float>(vals.begin()->operator double());
    }

    auto Clamp = [](track_t& v, int hi) -> bool
    {
        if (v < 0)
        {
            v = 0;
            return true;
        }
        else if (hi && v > hi - 1)
        {
			v = static_cast<track_t>(hi - 1);
            return true;
        }
        return false;
    };
	auto p = m_predictionPoint;
    m_outOfTheFrame = Clamp(p.x, frameSize.width) || Clamp(p.y, frameSize.height) || (m_predictionRect.size.width < 1) || (m_predictionRect.size.height < 1);

	//std::cout << "CTrack::PointUpdate: m_predictionRect: " << m_predictionRect.center << ", " << m_predictionRect.angle << ", " << m_predictionRect.size << std::endl;
    //std::cout << GetID().ID2Str() << ": predictionRect = " << m_predictionRect.boundingRect() << ", outOfTheFrame = " << m_outOfTheFrame << ", predictionPoint = " << m_predictionPoint << ", newAngle = " << newAngle << std::endl;
}
