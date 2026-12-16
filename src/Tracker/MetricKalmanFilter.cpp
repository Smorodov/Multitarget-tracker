#include "MetricKalmanFilter.h"

#include <algorithm>
#include <cmath>

namespace
{
constexpr double kMinSigma = 1e-3;
constexpr double kInitialVelocityStd = 50.0;     // m/s
constexpr double kInitialAccelerationStd = 5.0;  // m/s^2
constexpr double kInitialYawRateStd = 0.5;       // rad/s
constexpr double kCourseSpeedThreshold = 1.0;     // m/s
}

MetricKalmanFilter::MetricKalmanFilter(bool useAcceleration,
                                       double accelSigma,
                                       double jerkSigma,
                                       double positionSigma,
                                       bool useTurnRate,
                                       double yawAccelSigma)
    : m_useAcceleration(useAcceleration),
      m_useTurnRate(useTurnRate),
      m_accelSigma(std::max(kMinSigma, accelSigma)),
      m_jerkSigma(std::max(kMinSigma, jerkSigma)),
      m_positionSigma(std::max(kMinSigma, positionSigma)),
      m_yawAccelSigma(std::max(kMinSigma, yawAccelSigma))
{
}

void MetricKalmanFilter::Init(const cv::Point2d& position, time_point_t time)
{
    if (!std::isfinite(position.x) || !std::isfinite(position.y))
        return;

    m_initialized = false;
    m_measurementCount = 0;
    InitState(position, time);
}

void MetricKalmanFilter::InitState(const cv::Point2d& position, time_point_t time)
{
    const double posVar = m_positionSigma * m_positionSigma;

    if (m_useTurnRate)
    {
        m_x = cv::Mat::zeros(5, 1, CV_64F);
        m_P = cv::Mat::zeros(5, 5, CV_64F);
        m_x.at<double>(0, 0) = position.x;
        m_x.at<double>(1, 0) = position.y;
        m_P.at<double>(0, 0) = posVar;
        m_P.at<double>(1, 1) = posVar;
        m_P.at<double>(2, 2) = kInitialVelocityStd * kInitialVelocityStd;
        m_P.at<double>(3, 3) = kInitialVelocityStd * kInitialVelocityStd;
        m_P.at<double>(4, 4) = kInitialYawRateStd * kInitialYawRateStd;
    }
    else
    {
        const int stateDim = m_useAcceleration ? 6 : 4;
        constexpr int measurementDim = 2;

        m_kf.init(stateDim, measurementDim, 0, CV_64F);
        m_kf.transitionMatrix = cv::Mat::eye(stateDim, stateDim, CV_64F);
        m_kf.measurementMatrix = cv::Mat::eye(measurementDim, stateDim, CV_64F);
        m_kf.processNoiseCov = cv::Mat::zeros(stateDim, stateDim, CV_64F);
        m_kf.measurementNoiseCov = cv::Mat::eye(measurementDim, measurementDim, CV_64F) * posVar;

        m_kf.statePost.at<double>(0) = position.x;
        m_kf.statePost.at<double>(1) = position.y;
        m_kf.statePost.at<double>(2) = 0.0;
        m_kf.statePost.at<double>(3) = 0.0;
        if (m_useAcceleration)
        {
            m_kf.statePost.at<double>(4) = 0.0;
            m_kf.statePost.at<double>(5) = 0.0;
        }
        m_kf.statePre = m_kf.statePost.clone();

        m_kf.errorCovPost = cv::Mat::zeros(stateDim, stateDim, CV_64F);
        m_kf.errorCovPost.at<double>(0, 0) = posVar;
        m_kf.errorCovPost.at<double>(1, 1) = posVar;
        m_kf.errorCovPost.at<double>(2, 2) = kInitialVelocityStd * kInitialVelocityStd;
        m_kf.errorCovPost.at<double>(3, 3) = kInitialVelocityStd * kInitialVelocityStd;
        if (m_useAcceleration)
        {
            m_kf.errorCovPost.at<double>(4, 4) = kInitialAccelerationStd * kInitialAccelerationStd;
            m_kf.errorCovPost.at<double>(5, 5) = kInitialAccelerationStd * kInitialAccelerationStd;
        }
        m_kf.errorCovPre = m_kf.errorCovPost.clone();
    }

    m_lastPredictionTime = time;
    m_lastMeasurementTime = time;
    m_firstMeasurementTime = time;
    m_measurementCount = 1;
    m_initialized = true;
}

void MetricKalmanFilter::SetTransitionAndNoise(double dt)
{
    const int stateDim = m_useAcceleration ? 6 : 4;
    const double dt2 = dt * dt;
    const double dt3 = dt2 * dt;

    m_kf.transitionMatrix = cv::Mat::eye(stateDim, stateDim, CV_64F);
    m_kf.processNoiseCov = cv::Mat::zeros(stateDim, stateDim, CV_64F);

    if (m_useAcceleration)
    {
        // p' = p + v*dt + a*dt^2/2, v' = v + a*dt, a' = a.
        m_kf.transitionMatrix.at<double>(0, 2) = dt;
        m_kf.transitionMatrix.at<double>(1, 3) = dt;
        m_kf.transitionMatrix.at<double>(0, 4) = 0.5 * dt2;
        m_kf.transitionMatrix.at<double>(1, 5) = 0.5 * dt2;
        m_kf.transitionMatrix.at<double>(2, 4) = dt;
        m_kf.transitionMatrix.at<double>(3, 5) = dt;

        // White jerk noise: G = [dt^3/6, dt^2/2, dt] for [p, v, a].
        const double g[3] = { dt3 / 6.0, 0.5 * dt2, dt };
        const double q = m_jerkSigma * m_jerkSigma;
        const int idx[2][3] = { { 0, 2, 4 }, { 1, 3, 5 } };
        for (int axis = 0; axis < 2; ++axis)
        {
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    m_kf.processNoiseCov.at<double>(idx[axis][r], idx[axis][c]) = q * g[r] * g[c];
        }
    }
    else
    {
        // p' = p + v*dt, v' = v. White acceleration noise G = [dt^2/2, dt].
        m_kf.transitionMatrix.at<double>(0, 2) = dt;
        m_kf.transitionMatrix.at<double>(1, 3) = dt;

        const double g[2] = { 0.5 * dt2, dt };
        const double q = m_accelSigma * m_accelSigma;
        const int idx[2][2] = { { 0, 2 }, { 1, 3 } };
        for (int axis = 0; axis < 2; ++axis)
        {
            for (int r = 0; r < 2; ++r)
                for (int c = 0; c < 2; ++c)
                    m_kf.processNoiseCov.at<double>(idx[axis][r], idx[axis][c]) = q * g[r] * g[c];
        }
    }
}

cv::Mat MetricKalmanFilter::PredictTurnState(const cv::Mat& state, double dt) const
{
    const double vx = state.at<double>(2, 0);
    const double vy = state.at<double>(3, 0);
    const double yawRate = state.at<double>(4, 0);
    const double theta = yawRate * dt;
    const double c = std::cos(theta);
    const double s = std::sin(theta);

    // displacement = integral_0^dt R(omega*s) * v ds.  For small theta use
    // the Taylor expansions of sin(theta)/theta and (1-cos(theta))/theta to
    // avoid cancellation in the 0/0 limit.
    double sinc;
    double oneMinusCosOverTheta;
    if (std::abs(theta) < 1e-4)
    {
        const double theta2 = theta * theta;
        sinc = 1.0 - theta2 / 6.0 + theta2 * theta2 / 120.0;
        oneMinusCosOverTheta = theta * 0.5 - theta * theta2 / 24.0 +
                               theta * theta2 * theta2 / 720.0;
    }
    else
    {
        sinc = s / theta;
        oneMinusCosOverTheta = (1.0 - c) / theta;
    }

    cv::Mat predicted = cv::Mat::zeros(5, 1, CV_64F);
    predicted.at<double>(0, 0) = state.at<double>(0, 0) + dt * (vx * sinc - vy * oneMinusCosOverTheta);
    predicted.at<double>(1, 0) = state.at<double>(1, 0) + dt * (vx * oneMinusCosOverTheta + vy * sinc);
    predicted.at<double>(2, 0) = vx * c - vy * s;
    predicted.at<double>(3, 0) = vx * s + vy * c;
    predicted.at<double>(4, 0) = yawRate;
    return predicted;
}

cv::Mat MetricKalmanFilter::TurnStateJacobian(const cv::Mat& state, double dt, const cv::Mat& predicted) const
{
    cv::Mat jacobian = cv::Mat::zeros(5, 5, CV_64F);
    for (int column = 0; column < 5; ++column)
    {
        const double value = state.at<double>(column, 0);
        const double step = 1e-6 * std::max(1.0, std::abs(value));
        cv::Mat perturbed = state.clone();
        perturbed.at<double>(column, 0) += step;
        const cv::Mat next = PredictTurnState(perturbed, dt);
        jacobian.col(column) = (next - predicted) / step;
    }
    return jacobian;
}

cv::Mat MetricKalmanFilter::TurnProcessNoise(double dt) const
{
    const double dt2 = dt * dt;
    const double dt3 = dt2 * dt;
    const double dt4 = dt3 * dt;
    const double accelerationVariance = m_accelSigma * m_accelSigma;
    const double qpp = accelerationVariance * dt4 * 0.25;
    const double qpv = accelerationVariance * dt3 * 0.5;
    const double qvv = accelerationVariance * dt2;

    cv::Mat q = cv::Mat::zeros(5, 5, CV_64F);
    if (dt > 0.0)
    {
        q.at<double>(0, 0) = qpp;
        q.at<double>(0, 2) = qpv;
        q.at<double>(2, 0) = qpv;
        q.at<double>(2, 2) = qvv;
        q.at<double>(1, 1) = qpp;
        q.at<double>(1, 3) = qpv;
        q.at<double>(3, 1) = qpv;
        q.at<double>(3, 3) = qvv;
        const double yawStep = m_yawAccelSigma * dt;
        q.at<double>(4, 4) = yawStep * yawStep;
    }
    return q;
}

bool MetricKalmanFilter::PredictTurnRate(double dt)
{
    const cv::Mat predicted = PredictTurnState(m_x, dt);
    const cv::Mat jacobian = TurnStateJacobian(m_x, dt, predicted);
    m_P = jacobian * m_P * jacobian.t() + TurnProcessNoise(dt);
    m_P = (m_P + m_P.t()) * 0.5;
    m_x = predicted;
    return true;
}

void MetricKalmanFilter::CorrectTurnRate(const cv::Point2d& position)
{
    cv::Mat h = cv::Mat::zeros(2, 5, CV_64F);
    h.at<double>(0, 0) = 1.0;
    h.at<double>(1, 1) = 1.0;

    const cv::Mat measurement = (cv::Mat_<double>(2, 1) << position.x, position.y);
    const cv::Mat innovation = measurement - h * m_x;
    const cv::Mat r = cv::Mat::eye(2, 2, CV_64F) * (m_positionSigma * m_positionSigma);
    const cv::Mat s = h * m_P * h.t() + r;
    const cv::Mat k = m_P * h.t() * s.inv(cv::DECOMP_SVD);

    m_x = m_x + k * innovation;
    const cv::Mat identity = cv::Mat::eye(5, 5, CV_64F);
    const cv::Mat residual = identity - k * h;
    m_P = residual * m_P * residual.t() + k * r * k.t();
    m_P = (m_P + m_P.t()) * 0.5;
}

void MetricKalmanFilter::SyncCurrentState()
{
    // predict() fills statePre/errorCovPre. When there is no measurement on
    // this frame, the prediction is the current estimate as well.
    m_kf.statePost = m_kf.statePre.clone();
    m_kf.errorCovPost = m_kf.errorCovPre.clone();
}

bool MetricKalmanFilter::Predict(time_point_t time)
{
    if (!m_initialized)
        return false;

    const double dt = std::chrono::duration<double>(time - m_lastPredictionTime).count();
    if (!(dt > 1e-9))
        return false;

    if (m_useTurnRate)
    {
        PredictTurnRate(dt);
    }
    else
    {
        SetTransitionAndNoise(dt);
        m_kf.predict();
        SyncCurrentState();
    }
    m_lastPredictionTime = time;
    return true;
}

bool MetricKalmanFilter::Correct(const cv::Point2d& position, time_point_t time)
{
    if (!std::isfinite(position.x) || !std::isfinite(position.y))
        return false;

    if (!m_initialized)
    {
        InitState(position, time);
        return true;
    }

    // In the normal pipeline the caller has already predicted to this time.
    // Calling Predict here keeps direct users of the class correct as well.
    Predict(time);

    if (m_useTurnRate)
    {
        CorrectTurnRate(position);
    }
    else
    {
        const cv::Mat measurement = (cv::Mat_<double>(2, 1) << position.x, position.y);
        m_kf.correct(measurement);
    }
    m_lastMeasurementTime = time;
    ++m_measurementCount;
    return true;
}

cv::Point2d MetricKalmanFilter::Position() const
{
    if (!m_initialized)
        return cv::Point2d(0.0, 0.0);
    if (m_useTurnRate)
        return cv::Point2d(m_x.at<double>(0, 0), m_x.at<double>(1, 0));
    return cv::Point2d(m_kf.statePost.at<double>(0), m_kf.statePost.at<double>(1));
}

cv::Vec2d MetricKalmanFilter::Velocity() const
{
    if (!m_initialized)
        return cv::Vec2d(0.0, 0.0);
    if (m_useTurnRate)
        return cv::Vec2d(m_x.at<double>(2, 0), m_x.at<double>(3, 0));
    return cv::Vec2d(m_kf.statePost.at<double>(2), m_kf.statePost.at<double>(3));
}

cv::Matx22d MetricKalmanFilter::PositionCovariance() const
{
    if (!m_initialized)
        return cv::Matx22d::zeros();
    const cv::Mat& p = m_useTurnRate ? m_P : m_kf.errorCovPost;
    return cv::Matx22d(p.at<double>(0, 0), p.at<double>(0, 1),
                       p.at<double>(1, 0), p.at<double>(1, 1));
}

cv::Matx22d MetricKalmanFilter::VelocityCovariance() const
{
    if (!m_initialized)
        return cv::Matx22d::zeros();
    const cv::Mat& p = m_useTurnRate ? m_P : m_kf.errorCovPost;
    return cv::Matx22d(p.at<double>(2, 2), p.at<double>(2, 3),
                       p.at<double>(3, 2), p.at<double>(3, 3));
}

bool MetricKalmanFilter::HasCourse() const
{
    if (!HasVelocity())
        return false;
    const cv::Vec2d velocity = Velocity();
    if (!std::isfinite(velocity[0]) || !std::isfinite(velocity[1]))
        return false;
    return velocity[0] * velocity[0] + velocity[1] * velocity[1] >
           kCourseSpeedThreshold * kCourseSpeedThreshold;
}

double MetricKalmanFilter::CourseRad() const
{
    if (!HasCourse())
        return 0.0;
    const cv::Vec2d velocity = Velocity();
    return std::atan2(velocity[1], velocity[0]);
}

double MetricKalmanFilter::CourseVarRad2() const
{
    if (!HasCourse())
        return 0.0;

    const cv::Vec2d velocity = Velocity();
    const double speed2 = velocity[0] * velocity[0] + velocity[1] * velocity[1];
    if (speed2 <= 1e-12)
        return 0.0;

    const double gx = -velocity[1] / speed2;
    const double gy = velocity[0] / speed2;
    const cv::Matx22d velocityCov = VelocityCovariance();
    const double variance = gx * gx * velocityCov(0, 0) +
                            2.0 * gx * gy * velocityCov(0, 1) +
                            gy * gy * velocityCov(1, 1);
    return std::max(0.0, variance);
}

bool MetricKalmanFilter::HasYawRate() const
{
    return m_useTurnRate && HasCourse();
}

double MetricKalmanFilter::YawRateRadps() const
{
    if (!m_initialized || !m_useTurnRate)
        return 0.0;
    return m_x.at<double>(4, 0);
}

double MetricKalmanFilter::YawRateVarRadps2() const
{
    if (!m_initialized || !m_useTurnRate)
        return 0.0;
    return std::max(0.0, m_P.at<double>(4, 4));
}
