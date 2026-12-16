#pragma once
#include <memory>
#include <vector>
#include "defines.h"

namespace mtracking
{

///
/// \brief The TrajectoryPoint struct
///
struct TrajectoryPoint
{
    ///
    /// \brief TrajectoryPoint
    ///
    TrajectoryPoint() = default;

    ///
    /// \brief TrajectoryPoint
    /// \param prediction
    ///
    TrajectoryPoint(const Point_t& prediction, time_point_t frameTime)
        : m_prediction(prediction), m_frameTime(frameTime)
    {
    }

    ///
    /// \brief TrajectoryPoint
    /// \param prediction
    /// \param raw
    ///
    TrajectoryPoint(const Point_t& prediction, const Point_t& raw, time_point_t frameTime)
        :
          m_prediction(prediction),
          m_raw(raw),
          m_frameTime(frameTime),
          m_hasRaw(true)
    {
    }

	///
	TrajectoryPoint(const TrajectoryPoint& tp) noexcept
		: m_prediction(tp.m_prediction), m_raw(tp.m_raw), m_frameTime(tp.m_frameTime), m_hasRaw(tp.m_hasRaw)
	{
	}

	///
	TrajectoryPoint& operator=(const TrajectoryPoint& tp) noexcept
	{
		m_prediction = tp.m_prediction;
		m_raw = tp.m_raw;
        m_frameTime = tp.m_frameTime;
		m_hasRaw = tp.m_hasRaw;
		return *this;
	}

	///
	TrajectoryPoint(TrajectoryPoint&&) = default;

    Point_t m_prediction;
    Point_t m_raw;
    time_point_t m_frameTime;
    bool m_hasRaw = false;
};

///
/// \brief The Trace class
///
/// The points are stored behind a copy-on-write pointer: copying a Trace (for
/// example into a TrackingObject returned by GetTracks) only shares the
/// storage, and the first modification clones it. A TrackingObject is
/// therefore a cheap, effectively immutable snapshot - GetTracks no longer
/// copies the full history of every track on each call (roadmap M3).
///
class Trace
{
public:
    ///
    Trace() = default;
    ///
    Trace(const Trace&) = default;
    ///
    Trace(Trace&&) = default;
	///
	Trace& operator=(const Trace&) = default;

    ///
    /// \brief operator []
    /// \param i
    /// \return
    ///
    const Point_t& operator[](size_t i) const
    {
        return PointsRef()[i].m_prediction;
    }

    ///
    /// \brief operator []
    /// \param i
    /// \return
    ///
    Point_t& operator[](size_t i)
    {
        return Mutable()[i].m_prediction;
    }

    ///
    /// \brief at
    /// \param i
    /// \return
    ///
    const TrajectoryPoint& at(size_t i) const
    {
        return PointsRef()[i];
    }
    ///
    /// \brief at
    /// \param i
    /// \return
    ///
    TrajectoryPoint& at(size_t i)
    {
        return Mutable()[i];
    }

    ///
    /// \brief size
    /// \return
    ///
    size_t size() const
    {
        return m_points ? m_points->size() : 0;
    }

    ///
    /// \brief push_back
    /// \param prediction
    ///
    void push_back(const Point_t& prediction, time_point_t currTime)
    {
        Mutable().emplace_back(prediction, currTime);
    }
    void push_back(const Point_t& prediction, const Point_t& raw, time_point_t currTime)
    {
        Mutable().emplace_back(prediction, raw, currTime);
    }

    ///
    /// \brief pop_front
    /// \param count
    ///
    void pop_front(size_t count)
    {
        Points& points = Mutable();
        if (count < points.size())
            points.erase(points.begin(), points.begin() + count);
        else
            points.clear();
    }

    ///
    /// \brief pop_back
    ///
    void pop_back()
    {
        Mutable().pop_back();
    }

    ///
    /// \brief GetRawCount
    /// \param lastPeriod
    /// \return
    ///
    size_t GetRawCount(size_t lastPeriod) const
    {
        const size_t count = size();
        size_t res = 0;

        size_t i = 0;
        if (lastPeriod < count)
            i = count - lastPeriod;

        const Points& points = PointsRef();
        for (; i < count; ++i)
        {
            if (points[i].m_hasRaw)
                ++res;
        }

        return res;
    }

    ///
    /// \brief Reserve
    /// \param capacity
    /// \return
    ///
    void Reserve(size_t capacity)
    {
        Mutable().reserve(capacity);
    }

private:
    using Points = std::vector<TrajectoryPoint>;

    ///
    /// \brief Mutable
    /// Storage access that preserves the immutability of already handed out
    /// snapshots: when the points are shared, they are cloned first.
    ///
    Points& Mutable()
    {
        if (!m_points || m_points.use_count() != 1)
        {
            if (m_points)
                m_points = std::make_shared<Points>(*m_points);
            else
                m_points = std::make_shared<Points>();
        }
        return *m_points;
    }

    ///
    /// \brief PointsRef
    /// Read-only storage access; an empty trace is represented by a null pointer.
    ///
    const Points& PointsRef() const
    {
        static const Points emptyPoints;
        return m_points ? *m_points : emptyPoints;
    }

    std::shared_ptr<Points> m_points;
};

///
/// \brief The TrackingObject class
///
struct TrackingObject
{
	Trace m_trace;                     // Trajectory (copy-on-write snapshot, cheap to copy)
	track_id_t m_ID;                   // Objects ID
	cv::RotatedRect m_rrect;           // Coordinates
	cv::Vec<track_t, 2> m_velocity;    // displacement per filter step (dt units), not pixels/sec
	double m_speedMps = -1.0;          // speed in the local ENU plane, m/s; -1 if unknown

	// Metric ground-point Kalman state (local ENU, metres). The position and
	// velocity covariances are 2x2 matrices in (East, North) axes. They reflect
	// the filter covariance for the supplied homography; calibration and
	// homography bias are not included.
	bool m_hasLocalPosition = false;
	cv::Point2d m_positionLocal{ 0.0, 0.0 };
	cv::Matx22d m_positionLocalCov = cv::Matx22d::zeros();
	bool m_hasLocalVelocity = false;
	cv::Vec2d m_velocityLocal{ 0.0, 0.0 };
	cv::Matx22d m_velocityLocalCov = cv::Matx22d::zeros();

	// Motion direction and, for the CTRV model, the yaw rate. The course is
	// undefined at low speed and is exposed only when m_hasCourse is true.
	bool m_hasCourse = false;
	double m_courseRad = 0.0;
	double m_courseVarRad2 = 0.0;
	bool m_hasYawRate = false;
	double m_yawRateRadps = 0.0;
	double m_yawRateVarRadps2 = 0.0;

	objtype_t m_type = bad_type;       // Objects type name or empty value
	float m_confidence = -1;           // From Detector with score (YOLO or SSD)
	bool m_isStatic = false;           // Object is abandoned
	int m_staticTime = 0;              // Object is abandoned, seconds
	bool m_outOfTheFrame = false;      // Is object out of the frame

	///
    TrackingObject(const cv::RotatedRect& rrect, track_id_t ID, const Trace& trace,
		bool isStatic, int staticTime, bool outOfTheFrame, objtype_t type, float confidence, cv::Vec<track_t, 2> velocity)
		:
        m_trace(trace), m_ID(ID), m_rrect(rrect), m_velocity(velocity), m_type(type), m_confidence(confidence),
        m_isStatic(isStatic), m_staticTime(staticTime),
        m_outOfTheFrame(outOfTheFrame)
	{
		//std::cout << "TrackingObject.m_rrect: " << m_rrect.center << ", " << m_rrect.angle << ", " << m_rrect.size << std::endl;
	}

    ///
	TrackingObject() = default;
    ///
	TrackingObject(const TrackingObject&) = default;
	///
	TrackingObject(TrackingObject&&) = default;
	///
	TrackingObject & operator=(const TrackingObject& track)
	{
		m_trace = track.m_trace;
		m_ID = track.m_ID;
		m_rrect = track.m_rrect;
		m_velocity = track.m_velocity;
		m_speedMps = track.m_speedMps;
		m_hasLocalPosition = track.m_hasLocalPosition;
		m_positionLocal = track.m_positionLocal;
		m_positionLocalCov = track.m_positionLocalCov;
		m_hasLocalVelocity = track.m_hasLocalVelocity;
		m_velocityLocal = track.m_velocityLocal;
		m_velocityLocalCov = track.m_velocityLocalCov;
		m_hasCourse = track.m_hasCourse;
		m_courseRad = track.m_courseRad;
		m_courseVarRad2 = track.m_courseVarRad2;
		m_hasYawRate = track.m_hasYawRate;
		m_yawRateRadps = track.m_yawRateRadps;
		m_yawRateVarRadps2 = track.m_yawRateVarRadps2;
		m_type = track.m_type;
		m_confidence = track.m_confidence;
		m_isStatic = track.m_isStatic;
		m_staticTime = track.m_staticTime;
		m_outOfTheFrame = track.m_outOfTheFrame;

		return *this;
	}
    ///
	~TrackingObject() = default;

    ///
    /// \brief IsRobust
    /// Pure query: it only reads the snapshot. The old version cached the
    /// result in a `mutable` member, so a const method mutated shared state and
    /// concurrent calls on the same TrackingObject were a data race (roadmap M42).
    /// \param minTraceSize
    /// \param minRawRatio
    /// \param sizeRatio
    /// \return
    ///
	bool IsRobust(int minTraceSize, float minRawRatio, cv::Size2f sizeRatio, size_t lastDetectsCount = 0) const
	{
		const size_t traceSize = m_trace.size();
		const int minSize = std::max(0, minTraceSize);
		bool robust = traceSize > static_cast<size_t>(minSize);
		if (lastDetectsCount)
		{
			const size_t raws = m_trace.GetRawCount(lastDetectsCount);
			robust = (raws > 0);
		}
		// An empty trajectory has no raw points: guard the size()-1 underflow
		// and the 0/0 division that used to produce NaN (roadmap M9).
		robust = robust && (traceSize > 0) &&
			(m_trace.GetRawCount(traceSize - 1) / static_cast<float>(traceSize) > minRawRatio);
		if (sizeRatio.width + sizeRatio.height > 0)
		{
			// The default-constructed TrackingObject has no rect; avoid 0/0.
			if (m_rrect.size.height > 0.f)
			{
				const float sr = m_rrect.size.width / m_rrect.size.height;
				if (sizeRatio.width > 0)
					robust = robust && (sr > sizeRatio.width);

				if (sizeRatio.height > 0)
					robust = robust && (sr < sizeRatio.height);
			}
			else
			{
				robust = false;
			}
		}
		if (m_outOfTheFrame)
			robust = false;

		return robust;
	}

    ///
    /// \brief GetTrajectoryf
    /// Trajectory points with full subpixel precision (roadmap M43).
    /// \return
    ///
    std::vector<Point_t> GetTrajectoryf() const
    {
        std::vector<Point_t> trajectory(m_trace.size());
        for (size_t i = 0; i < m_trace.size(); ++i)
        {
            trajectory[i] = m_trace.at(i).m_prediction;
        }
        return trajectory;
    }

    ///
    /// \brief GetTrajectory
    /// Backward-compatible rounded trajectory; use GetTrajectoryf() when the
    /// subpixel coordinates matter (roadmap M43).
    /// \return
    ///
    std::vector<cv::Point> GetTrajectory() const
    {
        std::vector<cv::Point> trajectory(m_trace.size());
        for (size_t i = 0; i < m_trace.size(); ++i)
        {
            const Point_t& pt = m_trace.at(i).m_prediction;
            trajectory[i] = cv::Point(cvRound(pt.x), cvRound(pt.y));
        }
        return trajectory;
    }

    ///
    /// \brief LeastSquarespoly2
    /// \return
    ///
	void LeastSquarespoly2(size_t posFrom, size_t count, track_t& ax, track_t& v0x, track_t& x0, track_t& ay, track_t& v0y, track_t& y0) const
	{
		// `count` is the exclusive end index of [posFrom, count); clamp it to
		// the trace length so a stale/greater value cannot index out of bounds
		// (roadmap M10).
		const size_t end = std::min(count, m_trace.size());
		if (posFrom >= end)
		{
			ax = v0x = x0 = ay = v0y = y0 = 0;
			return;
		}

		double b1_x(0), b2_x(0), b3_x(0);
		double b1_y(0), b2_y(0), b3_y(0);
		double t_0(0.), t_1(0.), t_2(0.), t_3(0.), t_4(0.);
        double j = static_cast<double>(posFrom);
		for (size_t i = posFrom; i < end; ++i, j += 1.)
		{
			double sqr_j = sqr(j);

			t_0 += 1.;
			t_1 += j;
			t_2 += sqr_j;
			t_3 += j * sqr_j;
			t_4 += sqr(sqr_j);

            const auto& pt = m_trace.at(i).m_prediction;

			b1_x += pt.x;
			b2_x += j * pt.x;
			b3_x += sqr_j * pt.x;

			b1_y += pt.y;
			b2_y += j * pt.y;
			b3_y += sqr_j * pt.y;
		}

		// Cramers rule for system of linear equations 3x3
        double a11(t_0), a12(t_1), a13(t_2), a21(t_1), a22(t_2), a23(t_3), a31(t_2), a32(t_3), a33(t_4);

        double det_1 = 1. / (a11 * a22 * a33 + a21 * a32 * a13 + a12 * a23 * a31 - a31 * a22 * a13 - a11 * a23 * a32 - a12 * a21 * a33);
		x0 =  static_cast<track_t>(det_1 * (b1_x * a22 * a33 + b2_x * a32 * a13 + a12 * a23 * b3_x - b3_x * a22 * a13 - b1_x * a23 * a32 - a12 * b2_x * a33));
		v0x = static_cast<track_t>(det_1 * (a11 * b2_x * a33 + a21 * b3_x * a13 + b1_x * a23 * a31 - a31 * b2_x * a13 - a11 * a23 * b3_x - b1_x * a21 * a33));
		ax =  static_cast<track_t>(det_1 * (a11 * a22 * b3_x + a21 * a32 * b1_x + a12 * b2_x * a31 - a31 * a22 * b1_x - a11 * b2_x * a32 - a12 * a21 * b3_x));
		y0 =  static_cast<track_t>(det_1 * (b1_y * a22 * a33 + b2_y * a32 * a13 + a12 * a23 * b3_y - b3_y * a22 * a13 - b1_y * a23 * a32 - a12 * b2_y * a33));
		v0y = static_cast<track_t>(det_1 * (a11 * b2_y * a33 + a21 * b3_y * a13 + b1_y * a23 * a31 - a31 * b2_y * a13 - a11 * a23 * b3_y - b1_y * a21 * a33));
		ay =  static_cast<track_t>(det_1 * (a11 * a22 * b3_y + a21 * a32 * b1_y + a12 * b2_y * a31 - a31 * a22 * b1_y - a11 * b2_y * a32 - a12 * a21 * b3_y));
	}

	///
	struct LSParams
	{
		track_t m_ax = 0;
		track_t m_v0x = 0;
		track_t m_x0 = 0;
		track_t m_ay = 0;
		track_t m_v0y = 0;
		track_t m_y0 = 0;

		friend std::ostream& operator<<(std::ostream& os, const LSParams& lsParaml)
		{
			os << "(" << lsParaml.m_ax << ", " << lsParaml.m_v0x << ", " << lsParaml.m_x0 << "), (" << lsParaml.m_ay << ", " << lsParaml.m_v0y << ", " << lsParaml.m_y0 << ")";
			return os;
		}
	};

    ///
    /// \brief LeastSquares2
    /// \return
    ///
    bool LeastSquares2(size_t framesCount, track_t& mean, track_t& stddev, LSParams& lsParams) const
    {
        bool res = m_trace.size() > 3;

        if (res)
        {
            size_t startPos = 0;
#if 0
            if (framesCount < m_trace.size())
                startPos = m_trace.size() - framesCount;
            else
                framesCount = m_trace.size();
#else
			framesCount = m_trace.size();
#endif

            LeastSquarespoly2(startPos, framesCount, lsParams.m_ax, lsParams.m_v0x, lsParams.m_x0, lsParams.m_ay, lsParams.m_v0y, lsParams.m_y0);

            track_t sum = 0;
            track_t sum2 = 0;
            for (size_t i = startPos; i < framesCount; ++i)
            {
                track_t t = static_cast<track_t>(i);
                track_t dist = distance<track_t>(m_trace[i], Point_t(lsParams.m_ax * sqr(t) + lsParams.m_v0x * t + lsParams.m_x0,
                                                                     lsParams.m_ay * sqr(t) + lsParams.m_v0y * t + lsParams.m_y0));
                sum += dist;
                sum2 += sqr(dist);
            }
            mean = sum / static_cast<track_t>(framesCount);
            // Floating point rounding can make the variance slightly negative
            // for a (near) perfect fit; sqrt() of it would be NaN (roadmap M10).
            const track_t variance = sum2 / static_cast<track_t>(framesCount) - sqr(mean);
            stddev = sqrt(std::max<track_t>(0, variance));
        }
        return res;
    }

    ///
    /// \brief GetTrajectory
    /// \return
    ///
    cv::Rect GetBoundingRect() const
    {
        return m_rrect.boundingRect();
    }
};

} // namespace mtracking

// Backward-compatible global names (roadmap M2, 2.0).
using mtracking::TrajectoryPoint;
using mtracking::Trace;
using mtracking::TrackingObject;
