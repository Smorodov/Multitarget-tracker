#pragma once

#include <cstddef>

#include "defines.h"
#include <opencv2/video/tracking.hpp>

///
/// \brief Metric-space Kalman filter for the ground contact point of a track.
///
/// The image-space TKalmanFilter keeps predicting the bounding box. This filter
/// is independent of it and works in the local ENU plane (metres), using the
/// calibrated CRegion::m_localCartesian positions. It is used for:
///  - the metric prediction of the data association;
///  - the metric velocity vector and its covariance;
///  - the scalar TrackingObject::m_speedMps.
///
/// State layout:
///   constant velocity:     [x, y, vx, vy]
///   constant acceleration: [x, y, vx, vy, ax, ay]
///   turn rate (CTRV):      [x, y, vx, vy, yaw_rate]
///
/// The CV/CA variants are linear. The optional turn-rate variant is an
/// extended Kalman filter in Cartesian velocity components: the velocity
/// vector rotates at the estimated yaw rate while its magnitude is constant
/// (constant turn rate and velocity, CTRV). This avoids an explicit wrapped
/// heading state; the course is derived from the velocity vector.
///
/// The KalmanType setting still selects the filter for the image-space
/// rectangle; the metric ground-point model has a linear measurement (x, y).
///
class MetricKalmanFilter
{
public:
    ///
    /// \param useAcceleration Constant acceleration model instead of CV.
    /// \param accelSigma Standard deviation of the white acceleration noise,
    ///        m/s^2. Used by the CV model.
    /// \param jerkSigma Standard deviation of the white jerk noise, m/s^3.
    ///        Used by the CA model.
    /// \param positionSigma Standard deviation of the measured ground point, m.
    /// \param useTurnRate Use the CTRV turn-rate model instead of CV/CA.
    /// \param yawAccelSigma Standard deviation of the white yaw-acceleration
    ///        noise, rad/s^2. Used by the turn-rate model.
    ///
    MetricKalmanFilter(bool useAcceleration,
                       double accelSigma,
                       double jerkSigma,
                       double positionSigma,
                       bool useTurnRate = false,
                       double yawAccelSigma = 0.3);

    ///
    /// \brief Init
    /// Initialise the filter from the first measured ground point. The initial
    /// velocity and acceleration are zero with a deliberately wide covariance.
    ///
    void Init(const cv::Point2d& position, time_point_t time);

    ///
    /// \brief Predict
    /// Propagate the state to the given time. Repeated calls for the same time
    /// are no-ops, so callers may predict before association and update later
    /// on the same frame.
    /// \return true if the state was propagated.
    ///
    bool Predict(time_point_t time);

    ///
    /// \brief Correct
    /// Correct the state with a measured ground point. If the filter has not
    /// been initialised yet, this call initialises it instead.
    /// \return true if the point was accepted.
    ///
    bool Correct(const cv::Point2d& position, time_point_t time);

    bool IsInitialized() const { return m_initialized; }
    bool HasPosition() const { return m_initialized && m_measurementCount > 0; }
    bool HasVelocity() const { return m_initialized && m_measurementCount > 1; }

    cv::Point2d Position() const;
    cv::Vec2d Velocity() const;

    cv::Matx22d PositionCovariance() const;
    cv::Matx22d VelocityCovariance() const;

    ///
    /// \brief Course and yaw-rate estimates.
    /// The course is the direction of the filtered velocity vector. It is
    /// undefined at low speed, so callers must check HasCourse(). The yaw rate
    /// is available only when the turn-rate model is enabled.
    ///
    bool HasCourse() const;
    double CourseRad() const;
    double CourseVarRad2() const;
    bool HasYawRate() const;
    double YawRateRadps() const;
    double YawRateVarRadps2() const;

    time_point_t LastMeasurementTime() const { return m_lastMeasurementTime; }
    time_point_t FirstMeasurementTime() const { return m_firstMeasurementTime; }
    size_t MeasurementCount() const { return m_measurementCount; }

private:
    void InitState(const cv::Point2d& position, time_point_t time);
    void SetTransitionAndNoise(double dt);
    void SyncCurrentState();
    bool PredictTurnRate(double dt);
    void CorrectTurnRate(const cv::Point2d& position);
    cv::Mat PredictTurnState(const cv::Mat& state, double dt) const;
    cv::Mat TurnStateJacobian(const cv::Mat& state, double dt, const cv::Mat& predicted) const;
    cv::Mat TurnProcessNoise(double dt) const;

    cv::KalmanFilter m_kf;
    cv::Mat m_x; // CTRV state, 5x1 CV_64F
    cv::Mat m_P; // CTRV covariance, 5x5 CV_64F
    bool m_initialized = false;
    bool m_useAcceleration = false;
    bool m_useTurnRate = false;
    double m_accelSigma = 2.0;
    double m_jerkSigma = 1.0;
    double m_positionSigma = 0.5;
    double m_yawAccelSigma = 0.3;

    time_point_t m_lastPredictionTime{};
    time_point_t m_lastMeasurementTime{};
    time_point_t m_firstMeasurementTime{};
    size_t m_measurementCount = 0;
};
