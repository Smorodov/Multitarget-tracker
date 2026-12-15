#pragma once

#include <algorithm>
#include <cstdint>

namespace nms {

/// Axis-aligned rectangle. Coordinates may be negative; width and height must
/// be positive for a rectangle to be valid for NMS.
struct Rect
{
    int x = 0;
    int y = 0;
    int width = 0;
    int height = 0;

    [[nodiscard]] constexpr bool valid() const noexcept
    {
        return width > 0 && height > 0;
    }
};

constexpr bool operator==(const Rect& a, const Rect& b) noexcept
{
    return a.x == b.x && a.y == b.y && a.width == b.width && a.height == b.height;
}

constexpr bool operator!=(const Rect& a, const Rect& b) noexcept
{
    return !(a == b);
}

/// A rectangle together with its detection score.
struct Detection
{
    Rect rect;
    float score = 0.0f;
};

constexpr bool operator==(const Detection& a, const Detection& b) noexcept
{
    return a.rect == b.rect && a.score == b.score;
}

constexpr bool operator!=(const Detection& a, const Detection& b) noexcept
{
    return !(a == b);
}

namespace detail {

inline std::int64_t right(const Rect& r) noexcept
{
    return static_cast<std::int64_t>(r.x) + r.width;
}

inline std::int64_t bottom(const Rect& r) noexcept
{
    return static_cast<std::int64_t>(r.y) + r.height;
}

} // namespace detail

/// Area of a valid rectangle, computed in double to avoid int overflow.
/// Returns 0 for invalid rectangles.
inline double area(const Rect& r) noexcept
{
    if (!r.valid())
        return 0.0;
    return static_cast<double>(r.width) * static_cast<double>(r.height);
}

/// Area of the intersection. Invalid or non-overlapping rectangles give 0.
inline double intersectionArea(const Rect& a, const Rect& b) noexcept
{
    if (!a.valid() || !b.valid())
        return 0.0;

    const std::int64_t x1 = std::max<std::int64_t>(a.x, b.x);
    const std::int64_t y1 = std::max<std::int64_t>(a.y, b.y);
    const std::int64_t x2 = std::min(detail::right(a), detail::right(b));
    const std::int64_t y2 = std::min(detail::bottom(a), detail::bottom(b));
    const std::int64_t w = x2 - x1;
    const std::int64_t h = y2 - y1;
    if (w <= 0 || h <= 0)
        return 0.0;

    return static_cast<double>(w) * static_cast<double>(h);
}

/// Union area. Invalid rectangles give 0; the result is never negative.
inline double unionArea(const Rect& a, const Rect& b) noexcept
{
    const double inter = intersectionArea(a, b);
    const double uni = area(a) + area(b) - inter;
    return uni > 0.0 ? uni : 0.0;
}

/// Intersection over union in [0, 1]. Never returns NaN: an empty union gives 0.
inline double iou(const Rect& a, const Rect& b) noexcept
{
    const double inter = intersectionArea(a, b);
    const double uni = area(a) + area(b) - inter;
    if (!(uni > 0.0))
        return 0.0;
    return inter / uni;
}

} // namespace nms
