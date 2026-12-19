#pragma once
#include <iostream>
#include <vector>
#include <deque>
#include <memory>
#include <array>

#ifdef USE_OCV_KCF
#include <opencv2/tracking.hpp>
#endif

#include "defines.h"
#include "trajectory.h"
#include "object_types.h"
#include "Kalman.h"
#include "MetricKalmanFilter.h"

///
/// \brief The RegionEmbedding struct
///
struct RegionEmbedding
{
    cv::Mat m_hist;
    cv::Mat m_embedding;

    /// Id of the ReID model that produced m_embedding (-1 = no embedding).
    int m_modelId = -1;

    /// Cheap crop-quality score in [0, 1] used by the appearance gallery.
    float m_quality = 0.0f;
};

///
/// \brief The CTrack class
///
class CTrack
{
public:
    CTrack(const CRegion& region,
           tracking::KalmanType kalmanType,
           track_t deltaTime,
           track_t accelNoiseMag,
           bool useAcceleration,
           track_id_t trackID,
           tracking::FilterGoal filterGoal,
           tracking::LostTrackType externalTrackerForLost,
           time_point_t currTime,
           double metricAccelSigma = 2.0,
           double metricJerkSigma = 1.0,
           double metricPositionSigma = 0.5,
           bool metricUseTurnRate = false,
           double metricYawAccelSigma = 0.3);

    CTrack(const CRegion& region,
           const RegionEmbedding& regionEmbedding,
           tracking::KalmanType kalmanType,
           track_t deltaTime,
           track_t accelNoiseMag,
           bool useAcceleration,
           track_id_t trackID,
           tracking::FilterGoal filterGoal,
           tracking::LostTrackType externalTrackerForLost,
           time_point_t currTime,
           double metricAccelSigma = 2.0,
           double metricJerkSigma = 1.0,
           double metricPositionSigma = 0.5,
           bool metricUseTurnRate = false,
           double metricYawAccelSigma = 0.3);

    ///
    /// \brief CalcDistCenter
    /// Euclidean distance from 0 to 1  between objects centres on two N and N+1 frames
    /// \param reg
    /// \return
    ///
    track_t CalcDistCenter(const CRegion& reg) const;
    ///
    /// \brief CalcDistRect
    /// Euclidean distance from 0 to 1 between object contours on two N and N+1 frames
    /// \param reg
    /// \return
    ///
    track_t CalcDistRect(const CRegion& reg) const;
    ///
    /// \brief CalcDistJaccard
    /// Jaccard distance from 0 to 1 between object bounding rectangles on two N and N+1 frames
    /// \param reg
    /// \return
    ///
    track_t CalcDistJaccard(const CRegion& reg) const;
    ///
    /// \brief CalcDistLocalCartesian
    /// Euclidean distance in the local ENU plane in meters between the last
    /// track region and the detection region. Returns -1 if coordinates are invalid.
    /// \param reg
    /// \return
    ///
    track_t CalcDistLocalCartesian(const CRegion& reg) const;
    ///
    /// \brief CTrack::CalcMahalanobisDist
    /// \param reg
    /// \return
    ///
    track_t CalcMahalanobisDist(const cv::RotatedRect& rrect) const;
    ///
    /// \brief CalcDistHist
    /// Distance from 0 to 1 between objects histogramms on two N and N+1 frames
    /// \param embedding
    /// \return
    ///
    track_t CalcDistHist(const RegionEmbedding& embedding) const;
	///
	/// \brief CalcCosine
	/// Distance from 0 to 1 between objects embeddings on two N and N+1 frames
	/// \param embedding
	/// \return
	///
	std::pair<track_t, bool> CalcCosine(const RegionEmbedding& embedding) const;

    cv::RotatedRect CalcPredictionEllipse(cv::Size_<track_t> minRadius) const;
    ///
    /// \brief IsInsideArea
    /// Test point inside in prediction area: prediction area + object velocity
    /// \param pt
    /// \param minVal
    /// \return
    ///
    track_t IsInsideArea(const Point_t& pt, const cv::RotatedRect& rrect) const;

    track_t WidthDist(const CRegion& reg) const;
    track_t HeightDist(const CRegion& reg) const;

    void Update(const CRegion& region, bool dataCorrect, double maxTraceLength, cv::UMat currFrame, double minStaticTime, int maxSpeedForStatic, time_point_t currTime);
    void Update(const CRegion& region, const RegionEmbedding& regionEmbedding, bool dataCorrect, double maxTraceLength, cv::UMat currFrame, double minStaticTime, int maxSpeedForStatic, time_point_t currTime);

    ///
    /// \brief SetAppearanceParams
    /// Configure the appearance gallery: maximum number of embeddings kept per
    /// track, whether low-quality crops may update it, and the quality threshold.
    ///
    void SetAppearanceParams(size_t gallerySize, bool qualityGate, float minQuality);

    bool IsStatic() const;
    bool IsStaticTimeout(time_point_t currTime, double staticPeriod) const;
    bool IsOutOfTheFrame() const;

    cv::RotatedRect GetLastRect() const;

    const CRegion& LastRegion() const;
    ///
    /// \brief AssocRegion
    /// Last detection geometry transformed into the current frame coordinates by
    /// the accumulated camera motion. Used only by pixel-space association;
    /// equals LastRegion() when camera motion compensation is inactive/identity.
    ///
    const CRegion& AssocRegion() const;
    objtype_t GetCurrType() const;
    double GetLostPeriod(time_point_t currTime) const;
    void ResetLostTime(time_point_t currTime);

    ///
    /// \brief CalcSpeedMps
    /// Speed in the local ENU plane in meters per second. The value is
    /// estimated by a least-squares fit of the recent metric positions.
    /// \param currTime
    /// \return speed in m/s or -1 if there is not enough recent data
    ///
    double CalcSpeedMps(time_point_t currTime) const;

    TrackingObject ConstructObject(time_point_t frameTime) const;
    track_id_t GetID() const;

	tracking::FilterGoal GetFilterGoal() const;
    void KalmanPredictRect();
    void KalmanPredictPoint();

    ///
    /// \brief ApplyCameraMotion
    /// Transform Kalman state, prediction caches, association geometry and
    /// trajectory from the previous frame into the current frame coordinates.
    /// Returns false if the Kalman filter model cannot be warped (UKF).
    ///
    bool ApplyCameraMotion(const cv::Matx23d& warp);

    ///
    /// \brief KalmanPredictLocal
    /// Propagate the metric ground-point filter to the current frame. Called
    /// before data association, so the metric prediction can be used for the
    /// DistLocalCartesian cost instead of the last detected position.
    ///
    void KalmanPredictLocal(time_point_t frameTime);

private:
    TKalmanFilter m_kalman;
    MetricKalmanFilter m_metricFilter;
    CRegion m_lastRegion;
    CRegion m_assocRegion;
    cv::Matx23d m_cameraWarp = cv::Matx23d(1, 0, 0, 0, 1, 0);
    Trace m_trace;
    cv::RotatedRect m_predictionRect;
    // Prediction published by KalmanPredictRect for the rotated-rect filter
    // (used by the lost-frame external-tracker path).
    cv::RotatedRect m_predictedRRect;
    Point_t m_predictionPoint;

    static constexpr double m_minSpeedPeriodSeconds = 0.3;
    static constexpr double m_speedTimeoutSeconds = 0.5;
    static constexpr size_t m_minSpeedPoints = 3;

    track_id_t m_trackID;
    time_point_t m_lastDetectionTime;

    objtype_t m_currType = bad_type;
    objtype_t m_lastType = bad_type;
    size_t m_anotherTypeCounter = 0;
    static constexpr size_t m_changeTypeThreshold = 25;

    tracking::LostTrackType m_externalTrackerForLost = tracking::TrackNone;
#ifdef USE_OCV_KCF
    cv::Ptr<cv::Tracker> m_tracker;
#endif

    ///
    void RectUpdate(const CRegion& region, bool dataCorrect, cv::UMat currFrame);
    void UpdateMetricFilter(const CRegion& region, time_point_t currTime);

    ///
    void CreateExternalTracker(int channels);

    ///
    void PointUpdate(const Point_t& pt, const cv::Size& newObjSize, float newAngle, bool dataCorrect, const cv::Size& frameSize);

    RegionEmbedding m_regionEmbedding;

    // Bounded gallery of recent high-quality embeddings of this track. It is
    // compared against the current observation by CalcCosine; a single last
    // embedding is not representative enough for person/vehicle ReID.
    std::deque<cv::Mat> m_embeddingGallery;
    int m_embeddingModelId = -1;
    int m_embeddingDim = 0;
    size_t m_gallerySize = 15;
    bool m_qualityGate = false;
    float m_minQuality = 0.0f;

    void AddEmbedding(const cv::Mat& embedding, int modelId, float quality);

    ///
    /// \brief CheckStatic
    /// \param minStaticTime: window in seconds; the object is static if it
    /// stayed inside the window-start ROI for the whole window and its metric
    /// speed (if known) does not exceed maxSpeedForStatic
    /// \param currFrame
    /// \param region
    /// \param maxSpeedForStatic
    /// \param currTime
    /// \return
    ///
    bool CheckStatic(double minStaticTime, cv::UMat currFrame, const CRegion& region, int maxSpeedForStatic, time_point_t currTime);

    ///
    /// \brief TrimTrace
    /// Keep at most maxTraceLength seconds of history. A non-positive limit
    /// means "keep only the latest point"; the trace is never left empty.
    void TrimTrace(double maxTraceLength, time_point_t currTime);

    time_point_t m_staticStartTime;
    bool m_isStatic = false;

	tracking::FilterGoal m_filterGoal = tracking::FilterGoal::FilterCenter;
    bool m_outOfTheFrame = false;
};

typedef std::vector<std::unique_ptr<CTrack>> tracks_t;
