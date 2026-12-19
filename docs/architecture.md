# Архитектура проекта Multitarget Tracker

> Документ описывает текущее состояние репозитория (ветка `master`, версия CMake-проекта `1.1.0`).
> Анализ выполнен статически, по исходному коду; сборка и запуск примеров не производились.

## 1. Назначение

`Multitarget-tracker` — C++17-библиотека и набор приложений для мультиобъектного
трекинга (MOT) на видео. Конвейер обработки классический:

```text
кадр -> детектор (движение / OpenCV DNN / TensorRT) -> регионы (CRegion)
      -> трекер (сопоставление + фильтр Калмана + траектория) -> TrackingObject
      -> [постпроцессор: классификация кропов + VSR, OOD-фильтр] (опционально)
      -> визуализация / логи / подсчёт / геопривязка
```

Поддерживаются:

* детекторы на вычитании фона (VIBE, MOG, GMG, CNT, MOG2) и нейросетевые
  (OpenCV DNN, TensorRT) с обычными, повёрнутыми (OBB) и сегментационными
  моделями (YOLO разных версий, RF-DETR, D-FINE, YOLOE, RT-DETRv4);
* два трекера: «универсальный» (`CTracker`) и ByteTrack (`byte_track::BYTETracker`);
* глобальная компенсация движения камеры (GMC, секция `[gmc]`): оценка
  similarity-преобразования между кадрами и его применение к предсказаниям
  и ассоциации обоих трекеров (выключена по умолчанию);
* глобальное сопоставление венгерским алгоритмом или LAPJV;
* фильтры Калмана: линейный и (опционально) unscented/augmented UKF;
* повторное обнаружение потерянных целей визуальными трекерами OpenCV
  (KCF/CSRT/DaSiamRPN/Nano/Vit), детекция «брошенных» объектов, подсчёт
  пересечений линий, ReID-эмбеддинги и гистограммы, геопривязка (ENU).
* Python-обёртку `pymtracking` (pybind11), примеры и два асинхронных
  конвейера.

## 2. Структура репозитория

```text
.
├── CMakeLists.txt                 корневая сборка, опции, установка
├── MTTrackingConfig.cmake.in      шаблон CMake-пакета для потребителей
├── setup.py                       сборка Python-пакета pymtracking
├── demo.py                        демонстрация Python-API
├── README.md                      пользовательская документация
├── data/                          видео, *.ini, *.names, скрипты запуска
├── .github/workflows/             CI: ubuntu build, macOS build, CodeQL
├── src/
│   ├── mtracking/                 «публичное» ядро типов
│   │   ├── defines.h              CRegion, TrackID, enums, математика, helpers
│   │   ├── object_types.*         TypeConverter: строки <-> objtype_t
│   │   └── nms.h                  адаптер class-aware NMS над thirdparty/nms
│   ├── Tracker/                   библиотека mtracking
│   │   ├── BaseTracker.*          абстрактный API + фабрика; CTracker
│   │   ├── track.*                CTrack — состояние одной цели
│   │   ├── trajectory.h           Trace, TrajectoryPoint, TrackingObject
│   │   ├── Kalman.*               TKalmanFilter (linear/UKF, point/rect/rrect)
│   │   ├── GlobalMotionCompensation.*  оценка/применение глобального движения камеры
│   │   ├── GmcTracker.*           декоратор GMC над BaseTracker
│   │   ├── TrackerSettings.*      настройки трекера И детектора + INI-парсер
│   │   ├── ShortPathCalculator.*  стратегии назначения (Hungarian, LAPJV)
│   │   ├── HungarianAlg/          реализация Манкерса
│   │   ├── LAPJV_algorithm/       реализация Джонкера-Фольгенанта
│   │   ├── byte_track/            ByteTrack + собственные KalmanFilter/lapjv
│   │   └── EmbeddingsCalculator.hpp  ReID через OpenCV DNN
│   ├── Detector/                  библиотека mdetection
│   │   ├── BaseDetector.*         интерфейс, фабрика, motion map, ignore mask
│   │   ├── MotionDetector.*       вычитание фона + контуры
│   │   ├── BackgroundSubtract.*   VIBE / OpenCV bgfg
│   │   ├── vibe_src/              встроенная реализация VIBE
│   │   ├── OCVDNNDetector.*       OpenCV DNN: YOLO/RF-DETR/D-FINE/YOLOE
│   │   ├── ONNXTensorRTDetector.* обёртка над TensorRT-движком
│   │   └── tensorrt_onnx/         вендоренный TensorRT/ONNX-движок и семплы
│   └── python_bind/mtracker.cpp   pybind11-модуль pymtracking
├── async_detector/                отдельное приложение: 4-поточный конвейер
├── example/                       основное приложение и примеры
└── thirdparty/                    inih, spdlog, pybind11, Circular_Code, nms
```

### 2.1 Артефакты сборки

| Цель | Тип | Где создаётся |
|---|---|---|
| `mtracking` | SHARED (GCC), STATIC (MSVC и остальные компиляторы) | `src/Tracker` |
| `mdetection` | SHARED (GCC), STATIC (MSVC и остальные компиляторы) | `src/Detector` |
| `inih`, `spdlog` | STATIC | `thirdparty` |
| `yolo_rt_lib` | SHARED | `src/Detector/tensorrt_onnx` (только `BUILD_ONNX_TENSORRT=ON`) |
| `MultitargetTracker` | executable | `example` (по умолчанию) |
| `AsyncDetector` | executable | `async_detector` (опция) |
| `pymtracking` | Python extension | `src/python_bind` (опция) |

Все артефакты принудительно складываются в `./build`
(`CMAKE_BINARY_DIR` переопределяется в корневом `CMakeLists.txt`).

## 3. Слои и зависимости

```mermaid
graph TD
    APP1[example/MultitargetTracker] --> TRK
    APP2[async_detector/AsyncDetector] --> TRK
    APP2 --> DET
    APP1 --> DET
    PY[pymtracking] --> TRK
    PY --> DET
    TRK[lib mtracking] --> CORE[src/mtracking: defines, object_types, nms]
    DET[lib mdetection] --> CORE
    DET --> OCV[OpenCV core/imgproc/video/dnn/highgui]
    TRK --> OCV
    TRK --> INIH[inih]
    TRK --> EMB[OpenCV DNN / embeddings]
    DET --> VIBE[vibe_src]
    DET --> TRT[tensorrt_onnx + CUDA/cuDNN/TensorRT]
    TRK --> CIRC[Circular_Code]
    APP1 --> SPD[spdlog]
    APP2 --> SPD
    APP1 --> GEO[GeographicLib optional]
    APP1 --> PP[TrackPostProcessor + YoloCls, USE_VSR]
    PP --> VSR[vsr_inference + TensorRT/CUDA]
    PY --> PB[pybind11]
```

Особенности слоя:

* **`src/mtracking`** не является отдельной библиотекой, это набор заголовков
  (плюс `object_types.cpp`), которые компилируются в `mtracking`/`mdetection`.
  Имена include-путей плоские: `#include "BaseTracker.h"`, `#include "defines.h"`.
* **`TrackerSettings`** — общий конфиг всего конвейера: и трекинг, и детектор
  (`m_nnWeights`, `m_dnnTarget`, `m_inputSize`, `m_embeddings`, `m_clipSettings` и т.д.).
  Фактически это «god object» конфигурации.
* **Детекторы** не зависят от трекера, но зависят от `src/mtracking`.
* **`example`** и **`async_detector`** знают детали обеих библиотек (включая
  `FrameInfo`, `Frame`, логгеры), т.е. приложения тесно связаны с реализацией.
* **Постпроцессор треков** (`example/TrackPostProcessor.*` + `example/YoloCls.*`)
  — отдельный слой только в `example/` (опция `USE_VSR`): после трекера он
  классифицирует кропы объектов закрытым классификатором (raw или
  VSR-восстановленным) и фильтрует ложные сработки по MSP. В `async_detector`
  и `pymtracking` он не включён.
* **`tensorrt_onnx`** — по сути отдельный вендоренный SDK (включая
  `common/sample*.cpp` из TensorRT samples), живущий внутри `src/Detector`.

## 4. Сборка и опции

Корневой `CMakeLists.txt`:

* `cmake_minimum_required(3.16)`, `CMAKE_CXX_STANDARD 17`;
* `find_package(OpenCV REQUIRED)`, `find_package(Threads REQUIRED)`,
  `find_package(OpenMP)`;
* GNU: `-Wall -Wextra -pedantic-errors`; Release — `-O3 -g` (переносимый);
  `MT_NATIVE=ON` добавляет `-march=native -mtune=native -funroll-loops`;
* MSVC: `/W4 /utf-8`, Release — `/fp:fast`; `MT_NATIVE=ON` добавляет
  `/arch:AVX2`;
* `Threads::Threads` и `OpenMP::OpenMP_CXX` линкуются таргетам, а не
  дописываются в глобальные флаги;
* выходные каталоги — `CMAKE_RUNTIME/LIBRARY/ARCHIVE_OUTPUT_DIRECTORY`
  (только для `<source>/build`).

Пакет `MTTrackingConfig.cmake` (install) выполняет
`find_dependency(OpenCV/Threads/OpenMP)`, экспортирует
`MTTracking::mtracking_core`, `MTTracking::mtracking`,
`MTTracking::mdetection`, `MTTracking::inih` и работает с
мультиконфигурационными генераторами.

Опции:

| Опция | По умолчанию | Что включает |
|---|---|---|
| `MT_NATIVE` | OFF | `-march=native`/`/arch:AVX2` (Release переносимый) |
| `MT_SHARED` | ON (GCC) / OFF (MSVC) | тип библиотек `SHARED`/`STATIC` |
| `BUILD_EXAMPLES` | ON | `example/` (`MultitargetTracker`) |
| `BUILD_CARS_COUNTING` | OFF | пример подсчёта машин + геопривязка |
| `BUILD_ASYNC_DETECTOR` | OFF | `async_detector/AsyncDetector` |
| `BUILD_ONNX_TENSORRT` | OFF | TensorRT/ONNX-бэкенд (`yolo_rt_lib`) |
| `MTRACKER_PYTHON` | OFF | Python-модуль `pymtracking` |
| `USE_OCV_DNN` | ON | `OCVDNNDetector` (OpenCV DNN) |
| `USE_OCV_BGFG` | ON при наличии contrib | MOG/GMG/CNT из `bgsegm` |
| `USE_OCV_KCF` | ON при наличии contrib | визуальные трекеры OpenCV для потерянных целей |
| `USE_OCV_UKF` | OFF | Unscented Kalman из contrib |
| `USE_OCV_EMBEDDINGS` | ON | ReID-эмбеддинги через `cv::dnn` |
| `USE_CLIP` | OFF | классификация в примере motion через внешний пакет `ruCLIP` (`find_package(ruCLIP CONFIG)`, цель `ruclip::ruclip`) |
| `USE_VSR` | OFF | постпроцессор треков в `example/`: классификатор (`YoloCls`) по raw/VSR-восстановленным кропам + OOD-фильтр; требует внешний пакет `vsr::vsr_inference` и TensorRT/CUDA (`-DVSR_INFERENCE_DIR=…`) |
| `USE_GEOGRAPHICLIB` | OFF | `GeographicLib::LocalCartesian` для ENU |
| `SILENT_WORK` | OFF | вырезает `imshow`/`waitKey` |

Python-пакет собирается `setup.py` (setuptools + CMake), кладёт `pymtracking`
в `build/` и копирует рядом с расширением. Версия в `setup.py` — `1.0.1`,
в CMake — `1.1.0`.

## 5. Модель данных

### 5.1 Основные типы

```mermaid
classDiagram
    class CRegion {
        +objtype_t m_type
        +RotatedRect m_rrect
        +Rect m_brect
        +track_t m_confidence
        +Mat m_boxMask
        +Point2d m_localCartesian
        +bool m_hasLocalCartesian
        +SetLocalCartesian()
    }
    class CTrack {
        -TKalmanFilter m_kalman
        -MetricKalmanFilter m_metricFilter
        -CRegion m_lastRegion
        -Trace m_trace
        -RotatedRect m_predictionRect
        -Point_t m_predictionPoint
        -track_id_t m_trackID
        -bool m_isStatic
        -bool m_outOfTheFrame
        +Update()
        +CalcDist*()
        +ConstructObject()
    }
    class TrackingObject {
        +Trace m_trace
        +track_id_t m_ID
        +RotatedRect m_rrect
        +Vec2 m_velocity
        +double m_speedMps
        +bool m_hasLocalPosition
        +Point2d m_positionLocal
        +Matx22d m_positionLocalCov
        +bool m_hasLocalVelocity
        +Vec2d m_velocityLocal
        +Matx22d m_velocityLocalCov
        +bool m_hasCourse
        +double m_courseRad
        +double m_courseVarRad2
        +bool m_hasYawRate
        +double m_yawRateRadps
        +double m_yawRateVarRadps2
        +objtype_t m_type
        +float m_confidence
        +bool m_isStatic
        +int m_staticTime
        +bool m_outOfTheFrame
        +IsRobust()
        +GetTrajectory()
        +GetTrajectoryf()
    }
    class Trace {
        -shared_ptr~vector~TrajectoryPoint~~ m_points
        +push_back()
        +pop_front()
        +GetRawCount()
    }
    CRegion --> CTrack : detection
    CTrack --> TrackingObject : snapshot
    Trace <-- CTrack
    Trace <-- TrackingObject
```

* **`CRegion`** (`src/mtracking/defines.h`) — результат детектора. Хранит
  одновременно `RotatedRect` и `Rect`; конструкторы из `Rect`/`RotatedRect`
  согласуют их (`B2RRect`/`R2BRect`), размеры принудительно ≥ 1 только для
  `m_rrect` в части конструкторов. `m_boxMask` — маска сегментации (заполняется
  DNN-детекторами: OpenCV DNN и TensorRT), `m_localCartesian` — координаты
  точки контакта с дорогой (в метрах ENU) для геопривязки, заполняются
  приложением.
* **`CTrack`** (`src/Tracker/track.h`) — внутренняя цель: фильтр, последний
  регион, траектория, тип с «сглаживанием» (`m_currType`/`m_lastType`),
  ReID-эмбеддинг/гистограмма, метрический фильтр точки на земле, флаг
  статичности, внешний визуальный трекер.
* **`Trace`/`TrajectoryPoint`** (`src/Tracker/trajectory.h`) — история
  предсказанных (и, для части точек, «сырых») позиций с временем кадра.
  Точки хранятся за `std::shared_ptr` с семантикой copy-on-write: копирование
  `Trace` (например, в `TrackingObject` из `GetTracks`) — это O(1), а первая
  модификация клонирует данные, поэтому уже выданный снимок остаётся
  неизменяемым (roadmap M3).
* **`TrackingObject`** — публичный снимок трека: прямоугольник, пиксельная
  скорость `m_velocity`, метрическая скорость `m_speedMps`, метрическая
  позиция/скорость с 2×2 ковариациями, курс и (в CTRV) угловая скорость с
  дисперсиями, траектория, тип, уверенность, статичность, «вышел за кадр».
  Метод `IsRobust()` — чистая эвристика «показывать ли трек» (длина
  траектории, доля реальных детекций, соотношение сторон); он ничего не
  кэширует, поэтому его можно безопасно вызывать из разных потоков для
  одного снимка (roadmap M42). `GetTrajectoryf()` возвращает траекторию с
  субпиксельной точностью, `GetTrajectory()` — совместимое округлённое
  представление (roadmap M43).
* **`track_id_t`** — `TrackID<size_t>`: обёртка над числом с `ID2Str`,
  `Str2ID`, `NextID`, `ID2Module`; специализация `std::hash`. `Str2ID` не
  бросает исключений (некорректная строка даёт id 0), `ID2Module(0)` возвращает
  0 вместо деления на ноль (roadmap M31).

### 5.2 Перечисления

`tracking::Detectors` (`Motion_VIBE..DNN_OCV`), `TrackerTemplate`
(`UniversalTracker`, `ByteTrack`), `DistType` (7 метрик), `FilterGoal`
(center/rect/rrect), `KalmanType` (linear/UKF/augmented UKF), `MatchType`
(Hungarian/LAPJV), `LostTrackType` (none/KCF/CSRT/DaSiamRPN/Nano/Vit).

Числовые значения `Detectors`/`DistType`/`FilterGoal`/... являются частью
внешнего контракта: они используются в INI-файлах и в Python-биндингах.

## 6. Трекер

### 6.1 Публичный API

```cpp
class BaseTracker {
    virtual void Update(const regions_t&, cv::UMat frame, time_point_t) = 0;
    virtual void Update(const regions_t&, cv::UMat, time_point_t, tracking::DistType);
    virtual void UpdateMat(const regions_t&, cv::Mat, time_point_t);
    virtual void GetTracks(std::vector<TrackingObject>&) const = 0;
    virtual std::vector<TrackingObject> GetTracksCopy() const;
    virtual void GetRemovedTracks(std::vector<track_id_t>&) const = 0;
    static std::unique_ptr<BaseTracker> CreateTracker(const TrackerSettings&, float fps);
};
```

`CreateTracker` выбирает `CTracker` или `byte_track::BYTETracker` по
`settings.m_tracker`. Кадр передаётся как `cv::UMat` (по значению — копируется
только заголовок).

### 6.2 CTracker: шаг обновления

`CTracker::Update` (`src/Tracker/BaseTracker.cpp`) на каждом кадре:

1. запоминает время кадра, очищает список удалённых ID;
2. `UpdateTrackingState` — основной алгоритм. Копии кадра в `m_prevFrame`
   больше нет (roadmap M1).

`UpdateTrackingState`:

```text
1. (опционально) CalcEmbeddins: гистограммы и ReID-эмбеддинги для всех
   регионов; в IoU-only режиме (ни Hist, ни FeatureCos) пропускается,
   буфер переиспользуется между кадрами (roadmap M3). Кропы группируются по
   модели и считаются одним батчем на модель; на CPU действует бюджет
   (`cpu_max_objects`/`cpu_interval`), а в трек добавляется только качественный
   эмбеддинг.
2. для каждого трека: KalmanPredictLocal() (метрический фильтр),
   затем KalmanPredictPoint()/KalmanPredictRect() (пиксельная рамка)
3. CreateDistaceMatrix: cost[track][region] = сумма взвешенных метрик
4. ShortPathCalculator::Solve -> assignmentT2R
5. отбросить пары с cost > distThres
6. удалить треки: потеряны дольше max_lost_time | вышли за кадр | статический таймаут
7. для непривязанных регионов создать новые CTrack
8. для назначенных треков: Kalman correct пиксельного фильтра и, если у
   детекции есть локальные координаты, коррекция метрического фильтра;
   обновление lastRegion/траектории/статики (OpenMP parallel for), для
   остальных — только предсказание
```

Выход — `GetTracks` конструирует `TrackingObject` из каждого `CTrack`
(траектория копируется целиком).

Обрезка истории (`max_trace_len`) выполняется в `CTrack::TrimTrace` и никогда
не оставляет траекторию пустой: при неположительном значении хранится только
последняя точка, иначе удаляются точки старше заданного окна.

### 6.3 Метрики расстояния

Веса задаются массивом `m_distType[DistType]`, сумма должна быть равна 1
(`CheckDistance`/`SetDistances`). В INI можно задать один тип метрики
(`distance_type`) или явные веса всех семи метрик
(`tracking.distance_weights = 0;0;0.5;0;0.5;0;0`). В `CreateDistaceMatrix`:

| Метрика | Источник | Примечание |
|---|---|---|
| `DistCenters` | эллипс предсказания (`CalcPredictionEllipse` + `IsInsideArea`) | учитывает скорость |
| `DistRects` | эллипс + отношение ширины/высоты | |
| `DistJaccard` | IoU bounding rect | |
| `DistHist` | `cv::compareHist(BHATTACHARYYA)` | ROI пересекается с кадром; при отсутствии/несовпадении гистограмм расстояние = 1 |
| `DistFeatureCos` | косинус ReID-эмбеддингов | ROI клэмпится к кадру; сравниваются только эмбеддинги одной модели |
| `DistMahalanobis` | `cv::Mahalanobis` | S = H·P·Hᵀ + R; для UKF/AUKF — через матрицу селекции H |
| `DistLocalCartesian` | евклид в ENU, метры | порог `m_distThresLocalCartesian`; для инициализированного трека — расстояние до метрического предсказания |

Дополнительно проверяется совместимость типов (`CheckType` + `m_nearTypes`):
несовместимая пара получает `maxPossibleCost`.

### 6.3.1 ReID-слой

ReID реализован в `src/Tracker/EmbeddingsCalculator.hpp` и
`CTracker::CalcEmbeddins` (`src/Tracker/BaseTracker.cpp`). Модели
описываются `TrackerSettings::EmbeddingParams`, глобальная политика —
`TrackerSettings::ReIdSettings`; INI-секции: `[reid]` и `[reid_<name>]`.

* **Несколько моделей/типов.** Одна модель может обслуживать несколько
  типов (например, `car/bus/truck/vehicle`), один тип — только одну модель.
  Модели дедуплицируются по пути, input size, mean/std, channel order и
  backend. Каждый эмбеддинг получает `modelId`; сравнение эмбеддингов разных
  моделей запрещено.
* **Препроцессинг.** `EmbeddingModelDesc` задаёт input size, per-channel
  mean/std, `swapRB` и backend. `blobFromImages` строит батч, после чего
  применяется `(x/255 - mean) / std`. Без этого OSNet/ResNet-эмбеддинги
  заметно деградируют.
* **Батч.** `CTracker` группирует кропы по `modelId` и вызывает
  `EmbeddingsCalculator::Extract`; `max_batch` режет большие группы на чанки.
  `EmbeddingsCalculator` сам откатывается на по-кроповый инференс, если
  модель экспортирована с фиксированным batch (старый OSNet с
  `Reshape [1, -1]`). Для OSNet используйте
  `data/reid/osnet_x0_25_msmt17_batch.onnx` или
  `tools/patch_reid_dynamic_batch.py`.
* **GPU/CPU.** `backend = cuda_fp16` использует `DNN_BACKEND_CUDA` +
  `DNN_TARGET_CUDA_FP16`, если OpenCV собран с CUDA; иначе — CPU с
  предупреждением. На CPU действуют `cpu_max_objects` (при превышении ReID
  для модели пропускается) и `cpu_interval` (ReID считается раз в N кадров).
  GPU не throttle-ится.
* **Галерея трека.** `CTrack` хранит ограниченную галерею последних
  эмбеддингов (`gallery_size`), а не один последний вектор. `CalcCosine`
  возвращает минимальное косинусное расстояние до галереи; пустой/некачественный
  кроп не стирает историю. Обновление галереи проходит через quality gate
  (`quality_gate`, `min_quality`); quality score учитывает размер кропа,
  обрезание границей кадра, резкость и confidence детектора.
* **Экспорт.** `res50_256x256.onnx` имеет dynamic batch и выход
  `[N,1,2048]`; `EmbeddingsCalculator` приводит выход к `[N,D]` и
  L2-нормализует каждую строку.

### 6.4 Решатели задачи назначения

* `SPHungrian` — `AssignmentProblemSolver` (Манкерс, O(N³)), матрица
  `cost[track + region * tracks]`.
* `SPLAPJV` — прямоугольная задача приводится к виду `rows <= cols` и
  передаётся в `lap()`; `lap()` дополняет матрицу нулевыми фиктивными
  строками/столбцами до квадратной и решает её классическим LAPJV
  (`lapSquare()`), после чего отбрасывает фиктивные назначения.

Оба получают `maxCost` (для LAPJV игнорируется).

### 6.5 Фильтр Калмана

`TKalmanFilter` (`src/Tracker/Kalman.cpp`) поддерживает комбинации:

| Модель | Состояние | Измерение |
|---|---|---|
| point, const velocity | x, y, vx, vy | x, y |
| point, const acceleration | x, y, vx, vy, ax, ay | x, y |
| rect, const velocity | x, y, w, h, vx, vy, vw, vh | x, y, w, h |
| rect, const acceleration | x, y, w, h, vx, vy, vw, vh, ax, ay, aw, ah | x, y, w, h |
| rrect, const velocity | x, y, w, h, angle, vx, vy, vw, vh, vangle | x, y, w, h, angle |
| rrect, const acceleration | x, y, w, h, angle, vx, vy, vw, vh, vangle, ax, ay, aw, ah, aangle | x, y, w, h, angle |
| UKF/AUKF point | x, y, vx, vy, ax, ay | x, y |
| UKF/AUKF rect | x, y, vx, vy, ax, ay, w, h | x, y, w, h |
| UKF/AUKF rrect | x, y, vx, vy, ax, ay, w, h, angle, vangle | x, y, w, h, angle |

`CheckFilterModel` (`TrackerSettings`) принимает все комбинации
`FilterGoal` × `KalmanType` × `useAcceleration`: несовместимых больше нет
(rrect-UKF реализован). Флаг `use_acceleration` влияет только на линейный
фильтр; UKF/AUKF всегда оценивают ускорение.

**Инициализация.** По первым двум корректным детекциям: позиция = вторая
детекция, скорость = конечная разность `p1 − p0` (в единицах шага фильтра).
Для rrect угол инициализируется круговым средним (период 180°).

**Единицы.** `delta_time` (`dt`) — это **шаг фильтра**, а не реальные секунды:
`Update` вызывается раз в кадр, а fps в модель не входит. Поэтому
`TrackingObject::m_velocity` — приращение за шаг фильтра (пиксели/шаг), а не
пиксели/сек; метрическая скорость — отдельное поле `m_speedMps` (ENU, м/с),
которое берётся из метрического фильтра (`CTrack::CalcSpeedMps`). Для
линейной CV-модели есть «inertia correction»: `m_deltaTime` адаптивно
меняется в диапазоне `[dt, 2*dt]` в зависимости от невязки.

**Угол.** `cv::RotatedRect::angle` неориентированный (период 180°). Состояние
фильтра хранит угол непрерывно; измерение разворачивается на кратные 180° к
предсказанию перед коррекцией, а наружу угол отдаётся в `(-90, 90]`. Это
устраняет скачок при переходе через ±90°.

**Процессный шум.** CV-модели используют `G = [dt²/2, dt]`, CA-модели —
`G = [dt²/2, dt, 1]` (белый шум ускорения). UKF/AUKF используют диагональную
ковариацию процесса `1e-3` по всем состояниям.

**Потерянные кадры.** `CTrack::KalmanPredictRect` для `FilterRRect` вызывает
`GetRRectPrediction()` и сохраняет предсказание; на кадре без детекции это
даёт чистое предсказание (без коррекции к устаревшему posterior). Внешний
bbox-трекер даёт только центр: размер и угол берутся из предсказания.

**Mahalanobis.** `DistMahalanobis` использует инновационную ковариацию
`S = H·P·Hᵀ + R`; для линейного фильтра — напрямую, для UKF/AUKF — через
матрицу селекции `H` и `getState()/getErrorCov()/getMeasurementNoiseCov()`.

#### 6.5.1 Метрический фильтр точки на земле

`MetricKalmanFilter` (`src/Tracker/MetricKalmanFilter.*`) — отдельный
фильтр в локальной плоскости ENU (CV/CA линейны, CTRV — EKF). Он не заменяет
пиксельный `TKalmanFilter`:
пиксельный фильтр по-прежнему нужен для предсказания и отрисовки рамки, а
метрический отвечает за движение точки контакта с дорогой. Он подключён к
`CTrack` (`UniversalTracker`); `BYTETracker` локальные координаты не
использует.

* Вход — `CRegion::m_localCartesian` (East, North, метры), который заполняет
  приложение после гомографии (например, `CarsCounting`).
* Состояние: `[x, y, vx, vy]` для CV или `[x, y, vx, vy, ax, ay]` для CA.
  Модель выбирается тем же `use_aceleration`, что и для пиксельного фильтра.
  При `metric_turn_rate_model = 1` вместо этого используется CTRV:
  `[x, y, vx, vy, yaw_rate]`, скорость постоянна по модулю, а вектор скорости
  вращается с угловой скоростью. Это EKF по положениям `(x, y)`; ускорение в
  CTRV не оценивается.
* Переход выполняется по фактическому времени кадра, а не по `delta_time`.
  Шум процесса задаётся стандартными отклонениями из `[tracking]`:
  `metric_accel_sigma` (м/с², CV), `metric_jerk_sigma` (м/с³, CA), шум
  измерения — `metric_pos_sigma` (м). Для CTRV дополнительно используется
  `metric_yaw_accel_sigma` (рад/с²). Начальные скорость и ускорение равны
  нулю с широкой ковариацией; в CTRV начальная угловая скорость также
  нулевая с широкой ковариацией.
* `KalmanPredictLocal` вызывается до построения матрицы стоимостей, и
  `CalcDistLocalCartesian` считает расстояние до предсказанной метрической
  позиции (если фильтр ещё не инициализирован — до последней детекции с
  локальными координатами). Сама метрическая скорость выдаётся только после
  трёх измерений за период не менее 0,3 с и при возрасте последнего измерения
  не более 0,5 с.
  Если локальные координаты пропали более чем на 0,5 с, первое новое
  измерение переинициализирует фильтр (скорость снова требует прогрева), а не
  корректирует старый прогноз через длинный разрыв.
* Наружу выдаются `m_positionLocal`, `m_velocityLocal` и ковариации
  `m_positionLocalCov`/`m_velocityLocalCov` (2×2, оси East/North). Флаги
  `m_hasLocalPosition`/`m_hasLocalVelocity` показывают, что оценка есть.
  Ковариация — это ковариация фильтра при заданном шуме; ошибка калибровки и
  гомографии в неё не входит.
* Курс `m_courseRad` — направление фильтрованного вектора скорости,
  `atan2(vy, vx)`, в радианах; он доступен и для CV/CA. При скорости ниже
  1 м/с курс не определён и `m_hasCourse == false`. Угловая скорость
  `m_yawRateRadps` выдаётся только в режиме CTRV (`m_hasYawRate`), знак —
  против часовой стрелки в ENU. Курс и угловая скорость публикуются только
  вместе с доступной метрической скоростью (те же 3 измерения и 0,3 с). Для
  обоих полей выдаются дисперсии.
* `m_speedMps` — длина `m_velocityLocal`; отдельного МНК по окну больше нет.
  Пиксельный `m_velocity` и пиксельный фильтр не изменились.
* `kalman_type` (включая UKF/AUKF) относится к пиксельной рамке. CV/CA
  метрического фильтра линейны, CTRV — EKF; UKF из `kalman_type` для
  метрической точки не используется.

### 6.6 Визуальные трекеры потерянных целей

При `FilterGoal = FilterRect`/`FilterRRect` и `LostTrackType != TrackNone`
`CTrack` держит `cv::Tracker` (KCF/CSRT/DaSiamRPN/Nano/Vit). На кадре без
детекции трекер обновляется по ROI вокруг предсказания; если IoU с детекцией
< 0.5 — трекер переинициализируется. Для `FilterRRect` bbox-трекер даёт только
центр: размер и угол берутся из предсказания фильтра (bbox не знает поворота).
Требует `USE_OCV_KCF` и `opencv_contrib`.

### 6.7 ByteTrack

`byte_track::BYTETracker` — независимая реализация ByteTrack: собственный
`KalmanFilter` (8-мерное состояние `x, y, a, h, ...`), собственный `lapjv`,
ассоциация в два этапа (высокие/низкие confidence), буфер потерянных треков,
дедупликация. Вход — `regions_t`, кадр игнорируется; выход — `TrackingObject`
(без статики и без масок).

### 6.8 Глобальная компенсация движения камеры (GMC)

`GlobalMotionCompensation` (`src/Tracker/GlobalMotionCompensation.*`) оценивает
similarity-преобразование `cv::Matx23d` между соседними кадрами методом
`sparseOptFlow`: углы GFTT (`goodFeaturesToTrack`) + пирамидальный
Лукас-Канаде + `estimateAffinePartial2D` (RANSAC), на кадре, уменьшенном в
`downscale` раз, с пересчётом матрицы в полный масштаб. Точки кэшируются
между кадрами как треки; при исчерпании/старении/отказе RANSAC выполняется
повторная детекция. Маска может исключать боксы детекций
(`mask_detections`). При пустом/маленьком/изменившем разрешение кадре или
недостатке инлаеров возвращается тождественное преобразование (identity).

`GmcTracker` (`src/Tracker/GmcTracker.*`) — декоратор `BaseTracker`,
включаемый фабрикой `BaseTracker::CreateTracker` только при
`settings.m_gmcSettings.m_enable && method != "none"`. Он оценивает warp по
кадру до `Update` внутреннего трекера и передаёт его через хуки
`BaseTracker::SupportsCameraMotion()`/`SetCameraMotion()`. При выключенном
GMC декоратор не создаётся — поведение и производительность не меняются.

Поддерживаются `CTracker`/`CTrack` (линейный Калман) и
`byte_track::BYTETracker` (собственный `STrack`/`KalmanFilter`):
* warp применяется после предсказания Калмана и до ассоциации; геометрия
  ассоциации (регион `m_assocRegion` в `CTrack`, `getAssocRect()` в
  `STrack`) и состояние/ковариации фильтра деформируются накопленным
  смещением; накопление сбрасывается при обновлении/создании трека;
* повороты прямоугольников нормализуются в `(-90, 90]` на публичных
  кэшах (`WarpRotatedRect`), внутренние углы остаются непрерывными;
* метрический ENU-фильтр `MetricKalmanFilter` не деформируется;
* identity-warp — точный no-op;
* UKF/AUKF (`USE_OCV_UKF`, `kalman_type = 1/2`): `SupportsCameraMotion()`
  возвращает `false`, `GmcTracker` пишет предупреждение и работает без GMC.

Настройки — опциональная секция `[gmc]` (`TrackerSettings::GmcSettings`):
`enable` (0 по умолчанию), `method` (`sparseOptFlow`|`none`), `downscale`,
`max_corners`, `quality_level`, `min_distance`, `block_size`,
`ransac_reproj_threshold`, `min_inlier_ratio`, `mask_detections`.

## 7. Детекторы

### 7.1 Иерархия и фабрика

```mermaid
classDiagram
    class BaseDetector {
        <<abstract>>
        +Init(config_t)
        +Detect(UMat)
        +DetectMat(Mat)
        +Detect(vector~UMat~, vector~regions_t~)
        +GetDetects()
        +SetMinObjectSize()
        +ResetModel()
        +UpdateIgnoreMask()
        +CalcMotionMap()
        +CanGrayProcessing()*
        +CreateDetector(type, config, frame)$
    }
    BaseDetector <|-- MotionDetector
    BaseDetector <|-- OCVDNNDetector
    BaseDetector <|-- ONNXTensorRTDetector
    MotionDetector --> BackgroundSubtract
    BackgroundSubtract --> VIBE
    ONNXTensorRTDetector --> tensor_rt_Detector
```

`CreateDetector` возвращает `unique_ptr`; `nullptr` означает ошибку
инициализации. `CreateDetectorKV` — вариант с `KeyVal`
(используется Python-биндингом).

### 7.2 MotionDetector

`BackgroundSubtract` создаёт модель (`VIBE`, `MOG`, `GMG`, `CNT`, `MOG2`),
`Subtract` даёт бинарную маску, `DetectContour` находит контуры и строит
`CRegion` (обычный или повёрнутый прямоугольник). `CalcMotionMap` рисует
накопленную карту движения.

VIBE обновляется в OpenMP-цикле и использует thread-local ГПСЧ; параметры
`samples`, `updateFactor`, `pixelNeighbor` валидируются в конструкторе
(нулевые/отрицательные значения безопасно ограничиваются).

### 7.3 OCVDNNDetector

`Init` читает модель (`readNet`), настраивает backend/target, список классов,
порог, кропы; по форме выходов пытается определить входной размер.
`Detect` либо обрабатывает кадр целиком, либо режет на перекрывающиеся кропы
(`GetCrops`) и объединяет результаты через `nms3` (адаптер над `nms::nms` из
`thirdparty/nms`). `DetectInCrop` вызывает
`net.forward` и специализированный парсер по `m_netType`:

* `ParseOldYOLO` — `DetectionOutput`/`Region` (YOLOv3/v4, SSD);
* `ParseYOLOv5/8/9/10/11` — `[N, C]`/`[C, N]` выходы;
* `ParseYOLOv5_8_11_obb` — повёрнутые боксы;
* `ParseYOLOv5_8_11_seg`, `ParseYOLOv26_seg`, `ParseYOLOEMask` — боксы **и**
  сегментационные маски (roadmap M3). Prototype-выход (`1xCxHxW`, квадратная
  сетка) выбирается по форме, а не по индексу/имени; из строки детекции
  берутся 32 коэффициента маски, поддерживаются раскладки `4+nc+32`
  (YOLOv8/v11/YOLOE), `5+nc+32` с objectness (YOLOv5/v7) и `6+32`
  (YOLOv26). Маски декодируются **после** `nms3` (`AttachMasks`), чтобы
  платить за `sigmoid(coeffs * protos)` только для выживших регионов:
  результат сравнивается с порогом 0.5 и кладётся в `CRegion::m_boxMask`
  размером `m_brect`, с учётом кропа (часть региона вне кропа остаётся 0).
* `ParseRFDETR`, `ParseRFDETR_IS` — два выхода (boxes, labels);
* `ParseDFINE`, `ParseDFINE_IS`, `ParseYOLOv26*` — выходы DETR-подобных моделей;
* `ParseYOLOE` — YOLOE (боксы).

Для сегментационных `net_type` (`YOLOV5/V7/V8/V11/V26Mask`, `YOLOEMask`)
модель обязана иметь второй выход с прототипами: `ExpectedOutCount` требует
два выхода, иначе детектор сообщает о несовпадении `net_type` и модели.
`YOLOV7Mask` маршрутизируется в общий seg-парсер, но вендоренный экспорт
`yolov7-seg*.onnx` не импортируется OpenCV DNN (`Expand`), поэтому реально
он остаётся TensorRT-моделью; `yolo26m-seg.onnx` в OpenCV 4.14 исполняется
некорректно (NMS-free голова: одинаковые score/class во всех строках, тогда
как ONNX Runtime даёт детекции) — парсинг v26 покрыт синтетическими тестами.

### 7.4 ONNXTensorRTDetector + tensorrt_onnx

`ONNXTensorRTDetector` переводит `config_t` в `tensor_rt::Config`, создаёт
`tensor_rt::Detector` (pimpl в `class_detector.cpp`), который по `net_type`
выбирает конкретный класс-парсер (`YOLOv5_bb_onnx`, `DFINE_bb_onnx`,
`RFDETR_bb_onnx`, ...). `YoloONNX` — общий движок:

* загружает/строит TensorRT engine (файл `*.engine` кэшируется рядом с моделью);
* держит `BufferManager` (host/device буферы), `IExecutionContext`;
* `ProcessInputAspectRatio` делает letterbox-ресайз входа;
* `VerifyOutputAspectRatio` копирует выходы на хост и вызывает `GetResult`
  конкретной модели;
* `Detect` поддерживает батч кадров.

Инициализация считается успешной только если engine загружен или построен,
найдены все объявленные входные/выходные тензоры, а также созданы
`BufferManager` и `IExecutionContext`; иначе `Detector::Init` возвращает
`false`, и `BaseDetector::CreateDetector` отдаёт `nullptr`. Legacy-модели
YOLOv3/YOLOv4 (`ModelType::YOLOV3`, `YOLOV3_TINY`, `YOLOV4`, `YOLOV4_TINY`)
ONNX/TensorRT-бэкендом не поддерживаются: `YoloONNXImpl::Init` отклоняет их
с понятным сообщением (для них остаётся OpenCV DNN). Тип по умолчанию —
`YOLOV8`.

Сегментационные модели заполняют `m_boxMask` в обоих DNN-бэкендах: TensorRT
парсеры декодируют маску внутри `GetResult`, OpenCV DNN — в `AttachMasks`
после `nms3`; маска попадает в `CRegion::m_boxMask` и используется при
отрисовке/карте движения.

### 7.5 Постпроцессор треков (классификатор + VSR)

Опциональный слой **только в `example/`** (опция `USE_VSR`), работающий после
трекера. Состоит из `TrackPostProcessor` (управление состоянием треков,
кропы, OOD-фильтр) и `YoloCls` (минимальный TensorRT-раннер закрытого
классификатора, например `yolo11s-cls`). На каждый кадр:

1. для каждого `TrackingObject` берётся квадратное окно вокруг bbox
   (`MakeWindow`: сторона `max(lr_size, 1.25·max(w,h))`, ограничено кадром);
2. **variant 0** — классификация «сырого» окна; **variant 1** — окно
   уменьшается до `lr_size`, кладётся в скользящий буфер из последних K кропов
   трека, буфер подаётся в VSR-движок, и классифицируется средний (или
   `vsr_target_frame`) восстановленный кадр;
3. результат (`clsIndex`, метка, MSP = max softmax) кэшируется в состоянии
   трека и пересчитывается раз в `recheck_interval` кадров;
4. треки, у которых кэшированный MSP ниже `msp_threshold`, удаляются из
   выходного вектора (ложные сработки), но внутреннее состояние трекера не
   трогается.

`YoloCls::Classify` воспроизводит препроцессинг ultralytics classify: ресайз
до `cls_size` (bilinear), RGB, /255 (без ImageNet mean/std), вывод — softmax
над логитами. Для variant 1 VSR-выход уже RGB, поэтому классификатор
вызывается без swapRB; для variant 0 окно BGR — со swapRB.

Раскладка VSR-графа — `[1,K,3,H,W] -> [1,K,3,4H,4W]` (планарный CHW на кадр),
хотя заголовок `vsr_inference.h` декларирует HWC; `TrackPostProcessor`
упаковывает/читает данные планарно (CHW) и это подтверждено проверкой формы
в `backend_tensorrt.cpp` внешней библиотеки. Прочие параметры: `vsr_k`
(число кадров, фиксировано в экспортированном графе), `vsr_lr_size`,
`vsr_target_frame` (по умолчанию K/2), `min_object_side` (меньшие объекты не
классифицируются), `dump` (опциональный CSV-дамп решений).

## 8. Конфигурация

### 8.1 INI

`ParseTrackerSettings` (`src/Tracker/TrackerSettings.cpp`) читает разделы:

```ini
[detection]
detector_backend = 6          # 5 = TensorRT, 6 = OpenCV DNN
nn_config / nn_weights / class_names
confidence_threshold, max_crop_ratio, max_batch, gpu_id
net_type, inference_precision, ocv_dnn_target, ocv_dnn_backend
input_width, input_height, video_memory, white_list

[tracking]
tracker_type, distance_type, kalman_type, filter_goal, lost_track_type,
match_type, use_aceleration, delta_time, accel_noise, dist_thresh,
local_cartesian_dist_thresh, min_area_radius_pix, min_area_radius_k,
max_lost_time, max_trace_len, detect_abandoned, min_static_time,
max_static_time, max_speed_for_static (m/s), bytetrack_*

[postprocess]
enable, variant, cls_engine, cls_names, cls_size, vsr_engine, vsr_k,
vsr_lr_size, vsr_target_frame, msp_threshold, recheck_interval,
min_object_side, dump

[gmc]
enable (0 по умолчанию), method (sparseOptFlow|none), downscale,
max_corners, quality_level, min_distance, block_size,
ransac_reproj_threshold, min_inlier_ratio, mask_detections
```

Пустой/отсутствующий файл => `false`, используются значения по умолчанию.
INI-файлы лежат в `data/` (`settings*.ini`), часть из них содержит
абсолютные пути разработчика.

### 8.2 CLI

`example/main.cpp` (OpenCV `CommandLineParser`):
`<video> --example= --start_frame= --end_frame= --end_delay= --out=
--show_logs= --gpu= --async= --log_res= --cvat_res= --mot_res= --settings=
--batch_size= --write_n_frame= --heat_map= --geo_bind=
--contrast_adjustment= --no_show=`.

`async_detector/main.cpp` — сокращённый набор (`--out`, `--start_frame`,
`--end_frame`, `--end_delay`, `--show_logs`, `--gpu`,
`--contrast_adjustment`).

### 8.3 Python

`KeyVal` (список пар ключ-значение) преобразуется в `config_t` и передаётся в
`BaseDetector::CreateDetectorKV`; трекер настраивается через
`TrackerSettings` и `MTracker(settings, fps)`.

## 9. Потоки выполнения

### 9.1 Синхронный (`VideoExample::SyncProcess`)

```text
capture -> detector.Detect(batch) -> tracker.Update(каждый кадр батча)
        -> GetTracks -> [postProcess: классификация + OOD-фильтр] (USE_VSR)
        -> draw/log -> VideoWriter -> imshow/waitKey
```

Один поток, поддерживается батч (`--batch_size`) на уровне детектора.

### 9.2 Двухпоточный (`VideoExample::AsyncProcess`)

```text
[CaptureAndDetect] capture + detect -> FrameInfo[2] (double buffer)
[main]             wait(m_captured) -> tracker.Update
                   -> [postProcess] (USE_VSR) -> draw/write -> release
```

Синхронизация — `std::mutex` + `std::condition_variable` + `std::atomic<bool>
m_captured` на каждом из двух `FrameInfo`; таймауты 60 с.

### 9.3 Четырёхпоточный (`async_detector`)

```text
[CaptureThread]  capture -> FramesQueue::AddNewFrame -> (join остальных)
      |
      +-> [DetectThread]  GetLastUndetectedFrame -> detector.Detect -> m_regions
      |
      +-> [TrackingThread] GetFirstDetectedFrame -> tracker.Update/GetTracks
      |
      +-> [main]  GetFirstProcessedFrame -> draw/write/imshow
```

`FramesQueue` — список `shared_ptr<FrameInfo>` под мьютексом; у каждого кадра
атомарные состояния `m_inDetector`/`m_inTracker`. Детектор берёт **последний**
необработанный кадр, промежуточные помечает `StateSkipped` (они всё равно
проходят через трекер без детекций); трекер берёт самый ранний готовый кадр.
Очередь ограничена 15 кадрами, лишние молча отбрасываются.

Состояние остановки (`stopFlag`) — `std::atomic<bool>`, `m_fps` и
`m_framesCount` также атомарные. Уведомления `FramesQueue::Signal` и
`SetBreak` синхронизируются с мьютексом, чтобы исключить потерянные
пробуждения между проверкой предиката и `wait()`. Логгер сам создаёт
каталог `logs/`; если файловый sink открыть не удалось, остаётся только
консольный вывод (без завершения процесса).

### 9.4 Параллелизм внутри трекера

`CTrack::Update` для всех треков выполняется под `#pragma omp parallel for`;
независимые треки обновляются параллельно. VIBE и отрисовка motion map также
используют OpenMP.

Визуальные трекеры OpenCV (`cv::Tracker`) не документированы как
потокобезопасные, поэтому их `init`/`update` (включая `CreateExternalTracker`)
сериализуются одним `std::mutex` внутри `CTrack::RectUpdate`; остальная
часть обновления трека (Калман, траектория, статика) остаётся параллельной
(roadmap M5, вариант A).

## 10. Расширение

* **Новый детектор** — унаследовать `BaseDetector`, реализовать `Init`,
  `Detect`, `CanGrayProcessing`; добавить значение в `tracking::Detectors`,
  ветку в `BaseDetector::CreateDetector` (и, при необходимости, в
  `TrackerSettings::m_detectorBackend`/INI).
* **Новый трекер** — унаследовать `BaseTracker`, добавить значение в
  `tracking::TrackerTemplate` и ветку в `BaseTracker::CreateTracker`.
* **Новая метрика** — добавить `DistType`, поле в `TrackerSettings::m_distType`
  (и обновить `CheckDistance`), реализовать расчёт в
  `CTracker::CreateDistaceMatrix`/`CTrack`.
* **Новая модель TensorRT** — добавить `ModelType`, класс-наследник
  `YoloONNX` с `GetResult` и ветку в `YoloONNXImpl::Init`.
* **Новая модель OpenCV DNN** — добавить `ModelType` и парсер, включить его
  в `DetectInCrop`.

## 11. Тестирование и CI

В репозитории нет unit/integration-тестов. CI (`.github/workflows`):

* `ubuntu.yml` — `cmake .. && make` с дефолтными опциями (без TensorRT,
  Python, contrib-опций), без тестов;
* `macos.yml` — аналогичная сборка;
* `codeql-analysis.yml` — статический анализ C++.

Python-обёртка, `async_detector`, `BUILD_CARS_COUNTING`, `BUILD_ONNX_TENSORRT`
и `USE_OCV_UKF` в CI не собираются.

## 12. Границы и известные ограничения архитектуры

Кратко (подробный разбор — в [roadmap.md](roadmap.md)):

1. `TrackerSettings` смешивает конфигурацию трекера и детектора; его
   копируют/пересоздают в примерах.
2. Дублирование: два Калмана, два LAPJV, две реализации `GetTracks`,
   два способа задать «потерянный трекер».
3. Публичные заголовки и API не отделены от внутренних (`track.h`,
   `Kalman.h`, `FrameInfo` в примерах).
4. Ошибки конфигурации/инициализации часто обрабатываются через
   `assert`/`exit`/`nullptr`-разыменование, а не через исключения/коды возврата.
5. Детекторы сильно завязаны на конкретный формат выходов моделей; имена
   выходов и типы тензоров не проверяются.
6. Нет тестов и воспроизводимого CI для большинства опций; сборка
   Release с `-march=native` не переносима.
7. Python-обёртка (`src/python_bind`) приведена к актуальному C++ API, но
   CI-сборки модуля по-прежнему нет.

> Реестр типов (`TypeConverter`) больше не входит в этот список: после
> исправления H22 (2026-11-15) `Type2Str`/`Str2Type` — чистые lookup'ы
> без OOB и без мутации, `AddNewType` — явная потокобезопасная
> регистрация на этапе инициализации.

## 13. Карта файлов (кратко)

| Файл | Роль |
|---|---|
| `src/mtracking/defines.h` | `CRegion`, `TrackID`, enums, `Clamp`, `DrawFilledRect`, `SaveMat` |
| `src/mtracking/object_types.*` | глобальный реестр типов объектов |
| `src/mtracking/nms.h` | адаптер class-aware NMS (`nms3`) над `thirdparty/nms` |
| `src/Tracker/BaseTracker.*` | `BaseTracker`, `CTracker`, фабрика |
| `src/Tracker/track.*` | `CTrack`: фильтр, дистанции, статика, внешний трекер |
| `src/Tracker/trajectory.h` | `Trace`, `TrackingObject` |
| `src/Tracker/Kalman.*` | `TKalmanFilter` |
| `src/Tracker/MetricKalmanFilter.*` | метрический фильтр точки на земле (ENU) |
| `src/Tracker/TrackerSettings.*` | конфиг + INI |
| `src/Tracker/ShortPathCalculator.*` | фабрика решателей назначения |
| `src/Tracker/HungarianAlg/HungarianAlg.cpp` | Манкерс |
| `src/Tracker/LAPJV_algorithm/lap.cpp` | LAPJV |
| `src/Tracker/byte_track/*` | ByteTrack |
| `src/Tracker/EmbeddingsCalculator.hpp` | ReID |
| `src/Detector/BaseDetector.*` | интерфейс/фабрика детекторов |
| `src/Detector/MotionDetector.*`, `BackgroundSubtract.*`, `vibe_src/*` | motion-детекторы |
| `src/Detector/OCVDNNDetector.*` | OpenCV DNN-детектор |
| `src/Detector/ONNXTensorRTDetector.*`, `tensorrt_onnx/*` | TensorRT-детектор |
| `src/python_bind/mtracker.cpp` | pybind11-модуль |
| `async_detector/*` | 4-поточный пример |
| `example/TrackPostProcessor.*` | постпроцессор треков: классификация кропов + VSR, OOD-фильтр (опция `USE_VSR`) |
| `example/YoloCls.*` | минимальный TensorRT-раннер закрытого классификатора (`USE_VSR`) |
| `example/*` | основное приложение, примеры, CSV/CVAT-логи |
