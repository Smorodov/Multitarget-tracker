# Roadmap: найденные проблемы и план работ

> **Дата анализа:** 2026-11-10.
> **Метод:** статический разбор исходного кода (без сборки и запуска).
> **Область:** весь репозиторий `Multitarget-tracker` (`src/`, `example/`,
> `async_detector/`, `setup.py`, CMake, CI).
>
> Нумерация `файл:строка` соответствует состоянию на дату анализа.
> Часть дефектов проявляется только при определённых опциях сборки/конфигурации;
> это указано в карточках. Оценки «сработает/не сработает» — результат
> статического анализа, а не воспроизведения.

> **Статус на 2026-11-16.** Исправленные пункты (C1–C14,
> H1–H19, H21–H23, M1, M2, M4, M5, M20–M23, M48; H20 закрыт как by-design без правок поведения)
> перенесены в `docs/roadmap-archive.md`. Полная история правок — в
> git-истории (батч стабильности a8fdcb5 от 2026-11-11, точечные фиксы
> 2026-11-15). Ниже — только открытая работа.
>
> **Дополнение (2026-11-19).** Python-пункт этапа M2 (pybind11,
> numpy-владение, `pyproject.toml`, типизация/докстринги) закрыт; карточка —
> в `docs/roadmap-archive.md`.
>
> **Дополнение (2026-11-19).** `FilterRRect` полностью поддержан
> (linear CV/CA + UKF/AUKF, корректный угол, потерянные кадры, Mahalanobis);
> M25 и M28–M30 закрыты — карточки в `docs/roadmap-archive.md`.
>
> **Дополнение (2026-11-27).** Добавлен демо-постпроцессор треков
> (опция `USE_VSR`): закрытый классификатор `yolo11s-cls` по кропам объектов —
> «сырым» (variant 0) или восстановленным K-кадровым VSR (variant 1) — с
> OOD-фильтром по MSP для отсеивания ложных сработок. Реализация —
> `example/TrackPostProcessor.*` и `example/YoloCls.*`, настройки — секция
> `[postprocess]` INI; описание — `docs/architecture.md` §7.5.
>
> **Дополнение (2026-11-27).** Закрыт блок P2 «надёжность/численные методы»:
> M7, M9–M11, M13–M15, M46, M47 — карточки перенесены в
> `docs/roadmap-archive.md`.
>
> **Дополнение (2026-11-27).** Закрыт блок P2 «результат/надёжность»:
> M6, M8, M12, M16–M19 — карточки перенесены в `docs/roadmap-archive.md`.
> M3 (копирование траекторий в `GetTracks`) остаётся открытым: корректный
> фикс требует смены публичного типа на `shared_ptr<const Trace>`.
>
> **Дополнение (2026-11-28).** M2 завершён: фазы 1–4 и 6 (2.0: перенос
> определений в `namespace mtracking` + explicit `MT_API` exports + semver
> `2.0.0`); фаза 5 (TensorRT-слой) — опциональна. План и статус —
> `docs/m2-refactoring-plan.md`.

> **Дополнение (2026-11-28).** Пункт ReID этапа M3 закрыт: реестр
> моделей/типов с per-model препроцессингом и INI-конфигом, GPU-батч
> (OpenCV DNN CUDA) с CPU-fallback и бюджетом, галерея внешности трека с
> quality gate. Модели: person OSNet + vehicle ResNet50
> (`res50_256x256.onnx`). Детали — `docs/architecture.md` §6.3.1,
> `docs/reid.md`. A/B на MOT20 train и VisDrone-MOT val — в `README.md`:
> VisDrone ReID поднимает IDF1 0.196 → 0.300, но на MOT20 агрессивный
> вес 0.5/0.5 ухудшает метрики; рабочая точка 0.2 ReID даёт 0.266 → 0.274.

## 1. Легенда приоритетов

| Приоритет | Значение | Что делать |
|---|---|---|
| **P0** | Падение процесса, неопределённое поведение (UB), порча памяти, нерабочая заявленная функция, неразыменовываемый `nullptr` | Исправить в первую очередь, до любых релизов |
| **P1** | Неверный результат трекинга/детекции, зависание, исключение при валидной конфигурации, утечка/рост памяти | Исправить в ближайшем релизе |
| **P2** | Надёжность, производительность, переносимость сборки, неудобный/небезопасный API | Плановые работы |
| **P3** | Документация, мёртвый код, косметика, стиль | По возможности |

## 2. Сводка

### 2.1 P0 — критично

Открытых пунктов P0 нет — все критичные проблемы исправлены (см.
`docs/roadmap-archive.md`).

### 2.2 P1 — высокая важность

Открытых пунктов P1 нет — H18, H22 и H23 исправлены (см. `docs/roadmap-archive.md`).

### 2.3 P2/P3 — плановые

Ниже — сводные таблицы; подробные карточки для них не расписывались, но
направление исправления указано. Нумерация M сохранена из исходного
обзора (пропуски — пункты, закрытые правками из архива).

| ID | Приоритет | Кратко | Где |
|---|---|---|---|
| **M3** | P2 | `GetTracks` копирует все траектории (часть про `CalcEmbeddins` уже исправлена) | `BaseTracker.cpp:97-107`, `track.cpp:689-701` |
| **M27** | P3 | `CTrack` ctor №1 смещает первую точку траектории на `height/2`, ctor №2 — нет | `track.cpp:55` vs `110` |
| **M31** | P3 | `TrackID::ID2Module(0)` → деление на 0; `Str2ID` бросает `std::invalid_argument` | `defines.h:53-64` |
| **M32** | P3 | `TrackerSettings::EmbeddingParams` использует `assert` в конструкторе (в Release не проверяет) | `TrackerSettings.h:216-224` |
| **M34** | P3 | CVAT: жёстко `+00:00` при `localtime`; нет экранирования XML; `stop_frame = -1` при `framesCount = 0` | `example/cvatAnnotationsGenerator.h:183,199-208` |
| **M35** | P3 | `ResultsLog`: файл не открывается при имени ≤ 5 символов; CSV без ID трека | `example/FileLogger.h:29-38,109-125` |
| **M37** | P3 | README: `#include <mtracking/Ctracker.h>` (файла нет), устаревшие разделы/опции | `README.md:112` |
| **M38** | P3 | `data/settings.ini`: опечатка `inference_precison`; устаревшие `TrackMIL...`, `MatchBipart`, «speed in pixels» | `data/settings.ini:50,76-95,138` |
| **M39** | P3 | `data/settings_yolov8.ini` содержит абсолютные пути разработчика (`C:/work/...`) | `data/settings_yolov8.ini:29-31` |
| **M40** | P3 | CI: дефолтная сборка и Python 3.12; нет санитайзеров, интеграционных тестов, конфигураций TensorRT/UKF/CarsCounting | `.github/workflows/*.yml` |
| **M41** | P3 | `defines.h` тянет `opencv2/opencv.hpp` целиком, использует макросы `El_t`/`Mat_t`, не включает `<chrono>` напрямую | `src/mtracking/defines.h:1-29` |
| **M42** | P3 | `TrackingObject::IsRobust` меняет `mutable m_lastRobust` в константном методе — не потокобезопасно | `trajectory.h:214,260` |
| **M43** | P3 | `GetTrajectory` возвращает `vector<cv::Point>` (округление), теряя субпиксельную точность | `trajectory.h:290-298` |
| **M44** | P3 | `GetTracks` в `BYTETracker` строит `RotatedRect` из 3 точек — NaN при вырожденном прямоугольнике | `BYTETracker.cpp:34`, `defines.h:185-193` |
| **M45** | P3 | `AsyncDetector`/`VideoExample` дублируют код логгеров, отрисовки, CLI | `async_detector/*`, `example/*` |

---

## 3. P1 — подробно

Открытых пунктов P1 нет — H18 и H22 исправлены 2026-11-15 (карточки и
подробности в `docs/roadmap-archive.md`).

---

## 4. P2/P3 — что делать по группам

### 4.1 Производительность

M1, M2, M4, M5 и часть M3 (`CalcEmbeddins`) исправлены 2026-11-15 —
карточки в `docs/roadmap-archive.md`.

* `GetTracks` копирует траектории (остаток M3). Для UI/логов достаточно
  `TrackingObject` без полной истории или с `shared_ptr` на неизменяемую
  траекторию.

### 4.2 Надёжность и численные методы

* Валидировать все входные `CRegion` (клэмпить `m_brect` к кадру,
  отбрасывать `width <= 0`/`height <= 0`) на входе `CTracker::Update` —
  закрывает оставшиеся NaN-ы и мусорные ROI из внешних источников.
* Валидировать `max_trace_len`, `max_lost_time`, `dt`, `min_static_time`,
  `minAreaRadius*` при парсинге настроек.

### 4.3 API и архитектура

* Разделить `TrackerSettings` на `TrackerSettings` и `DetectorSettings`
  (или вложенные структуры), оставив совместимый парсер.
* Отделить публичные заголовки (`BaseTracker.h`, `TrackerSettings.h`,
  `trajectory.h`, типы) от внутренних (`track.h`, `Kalman.h`,
  `ShortPathCalculator.h`); обновить `PUBLIC_HEADER`/install.
* Ввести `DetectorFactory`-регистрацию вместо `switch` (упрощает
  добавление моделей и тестирование).
* Для парсеров DNN: выбирать выходы по именам, а не по индексам,
  проверять глубину/размеры тензоров.

### 4.4 Сборка и упаковка

M20–M23 и CMake-пакет исправлены 2026-11-15 — карточки в
`docs/roadmap-archive.md`. Итог:

* флаги не перетирают пользовательские; `-march=native`/`/arch:AVX2` —
  под опцией `MT_NATIVE` (OFF по умолчанию, Release переносимый);
* единый тип библиотек через `MT_SHARED`; на MSVC при SHARED включены
  `CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS` и `MT_CORE_API` для реестра типов;
* реестр типов вынесен в `mtracking_core` (единый для трекера и
  детекторов), OpenCV линкуется `PUBLIC`;
* `Threads::Threads` и `OpenMP::OpenMP_CXX` — через target'ы, а не флаги;
* мёртвые include-пути удалены;
* CMake-пакет: `find_dependency(OpenCV/Threads/OpenMP)`, `LIB_DIR` из
  `LIB_INSTALL_DIR`, проверен consumer-проектом (static и shared).

### 4.5 Документация

* README: актуальный include (`BaseTracker.h`), актуальные опции сборки,
  пример Python, список поддерживаемых моделей и ограничений (M37).
* `data/settings*.ini`: убрать опечатки/устаревшие значения, не хранить
  абсолютные пути (M38, M39).
* Добавить `docs/` (этот файл, `architecture.md`, `gpu-pipeline.md`) в README.
* Единицы величин (dt, velocity, static time, minAreaRadius*,
  maxTraceLength) задокументированы (2026-11-19) — `docs/architecture.md` §6.5.

---

## 5. План работ (roadmap по этапам)

### M0. Остаток P0 (1–2 недели)

Цель: убрать оставшиеся падения/UB/зависания; выпустить патч-релиз `1.1.1`.

- [x] H22 — реестр типов: границы, неизменяемость после старта,
      `bad_type` для неизвестных имён; заодно мёртвый `assert(0)`
      (`OCVDNNDetector.cpp:275`). Сделано 2026-11-15 (см.
      `docs/roadmap-archive.md`).
- [x] Добавить ASan/UBSan-сборку в CI (хотя бы один workflow):
      `.github/workflows/sanitizers.yml` (Debug, `-DMT_SANITIZERS=ON`). Собирает
      проект и прогоняет motion-пример (`-e=1`) на `data/atrium.avi` в sync и
      async+batch режимах. Сделано 2026-11-27.

**Критерий готовности:** примеры `-e=1`, `-e=2`, `-e=4` и
`async_detector` запускаются под ASan на `data/atrium.avi` без ошибок;
недоступные/неизвестные бэкенды и типы не роняют процесс.

Покрытие CI пока ограничено `-e=1`: `-e=2`/`-e=4` требуют моделей/геопривязки,
`async_detector` — TensorRT; их ASan-прогон остаётся локальным.

### M1. Тесты, CI, воспроизводимость

- [ ] Перенести локальные регрессионные наборы (`build/h*_test`,
      `build/c6_test`, сейчас вне git) в репозиторий под CTest:
      property-тест LAPJV, INI/`ParseTrackerSettings`, наборы h2–h22
      и c6.
- [ ] Юнит-тесты: LAPJV/Hungarian (прямоугольные и вырожденные матрицы),
      Kalman (модели/размерности), GEO (ENU ↔ WGS84, гомография),
      `nms`, `CRegion`, `TypeConverter`.
- [ ] Интеграционные: синтетическое видео с известными траекториями
      (2–3 сценария), проверка ID-switch, статики, подсчёта линий.
- [ ] CI-матрица: Linux GCC/Clang, Windows MSVC, macOS; Debug+Release;
      ASan/UBSan; `MTRACKER_PYTHON=ON`; `BUILD_ASYNC_DETECTOR=ON`;
      `BUILD_CARS_COUNTING=ON`; `USE_OCV_UKF=ON`; опционально TensorRT
      (self-hosted runner).
- [ ] Бенчмарк: 1080p, 30 fps, 50 объектов — бюджет кадра.

**Критерий готовности:** `ctest` запускается на CI на каждый PR;
регрессионные наборы живут в репозитории, а не в локальном `build/`.

### M2. Архитектурный рефакторинг (1–2 месяца)

> План по фазам и критерии остановки: `docs/m2-refactoring-plan.md`.

- [x] Разделить конфиги трекера/детектора; версионировать схему INI:
      `DetectorSettings` + `TrackerSettings : DetectorSettings`,
      `[meta] schema_version` (2026-11-27, фаза 1).
- [x] Публичный API и install: публичные заголовки (tracker: `BaseTracker.h`,
      `TrackerSettings.h`, `DetectorSettings.h`, `trajectory.h`, `defines.h`,
      `object_types.h`, `Export.h`; detector: `BaseDetector.h`), внутренние не
      устанавливаются; `MT_API` введён; consumer-тест (static) проходит
      (2026-11-27, фаза 3).
- [x] `namespace mtracking` (2.0): определения публичных типов перенесены в
      `mtracking`, глобальные имена сохранены как deprecated-алиасы; explicit
      `MT_API` (`dllexport`/`dllimport`), `WINDOWS_EXPORT_ALL_SYMBOLS` больше
      не используется; semver `2.0.0`/`CHANGELOG.md`; static и shared сборки,
      consumer с `mtracking::` проходят (2026-11-28, фаза 6).
- [x] Вынести общие утилиты в `src/util` (`mtutil::CreateLogger`,
      `mtutil::DefaultPalette`, `Frame`); `example`/`async_detector`
      используют их, дублирование удалено; тайминги остаются в приложениях
      (у sync/async разная семантика). 2026-11-27, фаза 4.
- [x] Реестр детекторов/трекеров вместо `switch`: `RegisterDetector`/
      `RegisterTracker` + таблицы фабрик (2026-11-27, фаза 2).
- [ ] **Опционально** — TensorRT-слой: `common/` — вендорный код NVIDIA
      (38 файлов, Apache-2.0), уже изолирован в `yolo_rt_lib`; 70 из 74
      `NV_TENSORRT_MAJOR` — в нём, в нашем коде 4 ветки `< 8`. Вынос в
      `thirdparty/`/submodule — лицензионная гигиена, не архитектура;
      версионная абстракция не нужна, пока поддерживается одна версия TRT.
      Решение: опционально (2026-11-28).
- [x] Python: pybind11 v2.11+, numpy-владение, `pyproject.toml`,
      типизация/докстринги *(2026-11-19: pybind11 2.13.6 vendored; кастер
      `cv::Mat` копирует данные в обе стороны границы; `pymtracking.pyi`
      (mypy-clean) + докстринги всех классов/методов, `.pyi` кладётся в
      wheel рядом с модулем — см. карточку в `docs/roadmap-archive.md`)*.

### M3. Функциональное развитие (после стабилизации)

- [x] Сегментационные маски для OpenCV DNN (сейчас только TensorRT)
      *(2026-11-29: prototype-маски YOLOv5/v7/v8/v11/v26-seg и YOLOE
      декодируются в `OCVDNNDetector` после NMS и попадают в
      `CRegion::m_boxMask`; кроп-режим учитывается. Проверено на реальных
      yolo11s/yolov8s-seg и YOLOE; экспорт yolo26m-seg и вендоренный
      yolov7-seg под OpenCV 4.14 неисполнимы (нужен OpenCV 5 / другой
      экспорт), их парсинг покрыт синтетическими тестами — см.
      `docs/architecture.md` §7.3)*.
- [x] Полноценная поддержка `FilterRRect` (включая acceleration/UKF)
      *(2026-11-19: linear CV/CA + UKF/AUKF, корректный угол, потерянные
      кадры, Mahalanobis; sensitivity-тесты — см. карточку в архиве)*.
- [x] ReID: несколько моделей/типов, батч-инференс, кэширование
      *(2026-11-28: `[reid]`/`[reid_<name>]`, person OSNet + vehicle ResNet50,
      CUDA FP16 batch, CPU budget, appearance gallery + quality gate; см.
      `docs/reid.md` и `docs/architecture.md` §6.3.1)*.
- [x] Метрики MOT (MOTA/IDF1/ID-switch) как отдельный инструмент
      *(2026-11-16: `tools/mot_eval` — CLEAR MOT + ID-меры, семантика
      py-motmetrics, кросс-чек и юнит-тесты — см. карточку в архиве и
      `docs/mot_bench.md`)*.
- [x] Экспорт треков в MOTChallenge/CVAT (сейчас CVAT есть, MOT — нет)
      *(2026-11-16: `--mot_res=<file>` в `MultitargetTracker`, формат
      `frame,id,x,y,w,h,conf,-1,-1,-1`, 1-based кадры как в GT)*.
- [ ] GPU-декодирование/препроцессинг (опционально) — анализ и пофазный план
      в `docs/gpu-pipeline.md` (2026-11-21).
- [x] Постпроцессор треков: классификация кропов (raw / VSR) + OOD-фильтр
      *(2026-11-27: демо-пайплайн `USE_VSR` — `example/TrackPostProcessor.*`,
      `example/YoloCls.*`, секция `[postprocess]`; см. `docs/architecture.md`
      §7.5)*.

---

## 6. План тестирования (минимальный)

| Уровень | Что проверять | Инструмент | Статус |
|---|---|---|---|
| Unit | `lap()` vs эталон, `AssignmentProblemSolver`, `TKalmanFilter` (все модели), `CRegion` (вырожденные), `nms`, `TypeConverter`, `ParseTrackerSettings` | GoogleTest/Catch2 + CTest | есть INI-тесты `ParseTrackerSettings`; `TypeConverter` — локальный `build/h22_test` (не в git); LAPJV/Kalman/`nms`/`CRegion` — нет |
| Property | LAPJV: сумма cost ≤ Hungarian; перестановочность; прямоугольные матрицы | генератор случайных матриц | есть локально (`build/lapjv_test`), не в git/CI |
| Sanitizers | ASan/UBSan на примерах и unit-тестах | CI | есть `-e=1` (sync и async+batch) в `.github/workflows/sanitizers.yml`; `-e=2/-e=4`/`async_detector` требуют моделей/TensorRT |
| Integration | Синтетическое видео: 5 объектов, пересечения, потеря, статика; проверка ID и counts | OpenCV + эталонные CSV | нет |
| Regression | `data/atrium.avi`, `data/TrackingBugs.mp4` — метрики и число треков | скрипт сравнения | частично: локальные наборы (h2–h22, c6) в gitignored `build/` |
| Fuzz | Парсеры выходов DNN (shape/тип), INI-парсер, `str2ID` | libFuzzer/AFL (опционально) | нет |
| Python | `import pymtracking`, `MTracker(settings, fps)`, `Update`, `GetTracks`, numpy-массивы | pytest | нет (wheel собирается, smoke — через `demo.py`) |

---

## 7. Приложение. Чек-лист перед релизом

- [ ] Ни одного `exit`/`assert(0)` в библиотечных путях
      (`grep -rn "exit(\|assert(0)" src`); в коде проекта таких вызовов
      нет — `OCVDNNDetector::Init` теперь возвращает `false` вместо
      `assert(0)` (H22); оставшиеся вхождения — в сторонних исходниках
      `src/Detector/tensorrt_onnx/common/` (вынос — задача M2).
- [ ] ASan/UBSan-прогон всех примеров без ошибок.
- [ ] Python-модуль собирается и проходит smoke-тест.
- [ ] CI собирает Debug/Release, MSVC/GCC/Clang, Python и async-пример.
- [ ] README и `data/settings*.ini` соответствуют коду.
