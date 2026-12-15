# NMS

Header-only Non-Maximum Suppression library vendored from
[Nuzhny007/Non-Maximum-Suppression](https://github.com/Nuzhny007/Non-Maximum-Suppression).

The files under `include/nms/` are the fixed and tested C++17 implementation
with safe IoU geometry, explicit validation, deterministic tie-breaking,
Soft-NMS and OpenCV adapters. Only the library headers and its license are
vendored here; the upstream demo, benchmarks and tests are not part of this
tree.

The project uses `src/mtracking/nms.h` as a small adapter: it keeps the
class-aware behavior and source-index output required by the detectors and
delegates the suppression itself to `nms::nms`.

Upstream license: MIT (see `LICENSE`).
