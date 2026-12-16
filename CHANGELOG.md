# Changelog

## Unreleased

### Added

- OpenCV DNN segmentation masks (roadmap M3): `OCVDNNDetector` decodes the
  prototype masks of the `YOLOV5Mask`, `YOLOV7Mask`, `YOLOV8Mask`,
  `YOLOV11Mask`, `YOLOV26Mask` and `YOLOEMask` models
  (`sigmoid(coeffs * protos) > 0.5`) after NMS and fills
  `CRegion::m_boxMask` with a 0/255 mask of the region size. The objectness
  layout (`5 + classes + 32`) and the crop mode are supported; the prototype
  output is selected by shape, not by index/name.
- `nms3` gained an optional `srcIndices` out-parameter with the kept source
  indices, used by the segmentation mask pass.
- `TrackingObject::GetTrajectoryf()` returns the trajectory as
  `std::vector<Point_t>` without the integer rounding of `GetTrajectory()`
  (roadmap M43); it is also exposed to Python as `GetTrajectoryf()` with
  `pymtracking.pyi` stubs.
- `src/util/Draw.h` (track box / trajectory / label drawing) and
  `src/util/CommandLine.h` (capture/playback CLI keys) shared by the `example`
  and `async_detector` apps (roadmap M45).
- Metric ground-point Kalman filter (`MetricKalmanFilter`). When detections
  carry calibrated local ENU coordinates, `CTrack` keeps a second, metric
  filter (CV: `[x, y, vx, vy]`; CA: adds `[ax, ay]`) and exposes
  `TrackingObject::m_positionLocal`, `m_velocityLocal` and their 2×2
  covariances through `m_hasLocalPosition` / `m_hasLocalVelocity`. The
  `DistLocalCartesian` cost now uses the predicted ground point, and the
  `python_bind` bindings expose the new fields.
- `TrackerSettings` fields `metricPositionSigma`, `metricAccelSigma` and
  `metricJerkSigma` (INI: `metric_pos_sigma`, `metric_accel_sigma`,
  `metric_jerk_sigma`) configure the metric filter.
- Optional metric CTRV model (`metric_turn_rate_model`, `metric_yaw_accel_sigma`):
  a 5-state EKF `[x, y, vx, vy, yaw_rate]` in local ENU. It estimates the
  yaw rate and provides `TrackingObject::m_yawRateRadps` /
  `m_yawRateVarRadps2`; the course `m_courseRad` is now also available for
  CV/CA (when the metric speed exceeds 1 m/s). Python bindings and
  `pymtracking.pyi` expose the new fields.

### Changed

- Segmentation `net_type`s (`YOLO*Mask`, `YOLOEMask`) now require the mask
  prototype output (`ExpectedOutCount` == 2); a model without it is reported
  as a `net_type` mismatch instead of silently returning boxes only.
- `Trace` stores its points behind a copy-on-write `std::shared_ptr`; copying a
  `Trace` into a `TrackingObject` is now O(1) and the snapshot stays immutable
  when the track is updated (roadmap M3). The public type of
  `TrackingObject::m_trace` is unchanged, so existing code keeps compiling.
- `defines.h` no longer includes the OpenCV umbrella header `<opencv2/opencv.hpp>`
  (only `core`, `imgproc`, `imgcodecs`) and no longer defines the `El_t`/`Mat_t`
  macros; internal code uses `CV_32F`/`CV_32FC1` (roadmap M41). Headers that
  relied on the transitive includes now include what they use.
- `TrackingObject::IsRobust` is a pure `const` query; the mutable
  `m_lastRobust` cache was removed, so unrelated code no longer observes (or
  races on) the last call's result (roadmap M42). Code that used to read
  `m_lastRobust` must use the return value of `IsRobust`.
- `GetTrajectory()` now rounds explicitly (`cvRound`) instead of relying on
  truncating float-to-int conversion (roadmap M43).
- `TrackingObject::m_speedMps` is now the magnitude of the metric Kalman
  filter velocity instead of the previous least-squares fit over a 1.5 s
  metric window. The scalar keeps its units (m/s) and availability gates
  (at least three measurements, 0.3 s observation period, 0.5 s timeout).
  The image-space `m_velocity` and its filter are unchanged.
- NMS now uses the fixed and tested C++17 implementation from
  `thirdparty/nms` (`nms::nms`) with safe double-precision IoU geometry,
  explicit input validation and deterministic score/tie ordering.
  `src/mtracking/nms.h` is now a class-aware adapter (`nms3`) that preserves
  per-class suppression and the kept source indices for segmentation masks;
  the unused legacy `nms`/`nms2` helpers were removed. Invalid rectangles and
  non-finite scores are rejected with `std::invalid_argument`, as specified by
  the new library.

### Fixed

- M3, M27, M31, M34, M35, M37, M38, M41 — see `docs/roadmap-archive.md`:
  `GetTracks` no longer copies trajectory history; the first trace point of a
  non-ReID track is the object center; `TrackID::Str2ID`/`ID2Module` no longer
  throw/divide by zero; CVAT export uses UTC with a matching offset, escapes
  XML and clamps an empty frame range; the CSV log accepts short file names and
  writes the track id; README and `data/settings.ini` match the code.
- M42–M45 — see `docs/roadmap-archive.md`: `IsRobust` no longer mutates the
  object, ByteTrack clamps degenerate detection boxes before the Kalman filter
  (no NaN in `GetTracks`), and the duplicated drawing/CLI code of the two apps
  is now shared.

## 2.0.0 (2026-11-28)

### Breaking

- The public types are now defined in `namespace mtracking`:
  `mtracking::BaseTracker`, `mtracking::BaseDetector`, `mtracking::TrackerSettings`,
  `mtracking::DetectorSettings`, `mtracking::TrackingObject`, `mtracking::Trace`,
  `mtracking::TrajectoryPoint`, `mtracking::CRegion`, `mtracking::TrackID`,
  `mtracking::track_id_t`, `mtracking::objtype_t`, `mtracking::bad_type`,
  `mtracking::TypeConverter`, `mtracking::ParseTrackerSettings`.
- Global aliases with the old names are kept for source compatibility and are
  deprecated; they will be removed in 3.0. New code should include
  `mtracking/Mtracking.h` (and `mdetection/BaseDetector.h`) and use the
  `mtracking::` names.
- Explicit `MT_API` exports (`dllexport`/`dllimport`); `MT_SHARED_EXPORTS` is
  defined by the library targets and `MT_SHARED` is propagated to consumers.
  `CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS` is no longer used.

### Added

- `DetectorSettings`: detector configuration split from `TrackerSettings`
  (`TrackerSettings` inherits it, so `settings.m_nnWeights`-style access keeps
  working).
- `[meta] schema_version` (default 1) for the settings INI and the
  `kTrackerSettingsSchemaVersion` constant.
- Detector/tracker factories: `BaseDetector::RegisterDetector` /
  `BaseTracker::RegisterTracker` (registry instead of a hard-coded switch).
- `mtracking::tracking` namespace alias for the enums.
- Shared helpers `src/util` (`mtutil::CreateLogger`, `mtutil::DefaultPalette`,
  `Frame`), used by the `example` and `async_detector` apps.
- ReID (roadmap M3): per-type model registry (`[reid]` / `[reid_<name>]`),
  person OSNet + vehicle ResNet50, per-model preprocessing and `modelId`,
  batched OpenCV DNN inference on CUDA with CPU fallback budget, and a bounded
  per-track appearance gallery with quality gating.

### Changed

- Only the public headers are installed; internal headers (`track.h`,
  `Kalman.h`, `byte_track/*`, `MotionDetector.h`, `BackgroundSubtract.h`,
  TensorRT parser headers, ...) are no longer installed.
- `BackgroundSubtract::Init` returns `false` when the requested algorithm is
  not available in the build (the fallback still sets up VIBE, but the error is
  now visible to the caller).
- `TrackerSettings` no longer defaults `m_detectorBackend` to TensorRT; the
  default is `DNN_OCV` (H21).

### Fixed

- M6–M15 (except M3), M16–M19, M46, M47 — see `docs/roadmap-archive.md`.
