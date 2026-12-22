## 5.0.3

* Requires dartcv4 2.3.3 or newer, which fixes a rare random crash in OpenCV
  calls such as resize (memory freed too early, opencv_dart issue #464).
* Apps whose `pubspec.lock` holds an older dartcv4 get the fix with
  `flutter pub upgrade`. No API change.

## 5.0.2

* Uses the model loading core in flutter_litert 4.5.0; the package's own copy
  is removed. No breaking change: every public name works as before, and the
  additions below are new optional parameters and methods.
* What this brings: a download cut short resumes where it stopped, also after
  the app restarts, and large files stream to disk while they download instead
  of being held in memory.
* Additions from flutter_litert 4.5.0: `AnimalModels.download()` and
  `AnimalModels.bundledThenDownload()` also take `headerTimeout` (the longest
  wait for a host's response headers) and, on the web, `onCacheWriteFailed`;
  `AnimalModels` gains `loadFile` (the cached, verified file's path, without
  holding the file in memory) and `importFile` (checks a file the app
  downloaded itself and puts it in the cache).
* Depends on `flutter_litert` ^4.5.0.
* Example: camera_desktop 3.0.0. Windows camera overlays are no longer
  mirrored a second time, since 3.0.0 mirrors Windows frames like macOS and
  Linux. The live camera keeps asking for BGRA frames on desktop.

## 5.0.1

* No more `crypto`, `http` or `path_provider` dependency. The SHA-256 check
  is built in, downloads use `dart:io`'s `HttpClient` on native platforms and
  the browser's `fetch` on the web, and the cache folder is found without a
  plugin.
* Breaking for code that passed `httpClient:` to `AnimalModels.download()`
  or `AnimalModels.bundledThenDownload()`: it is replaced by `fetcher:`, a
  `ModelFetcher` (one GET returning the status code, the content length and
  the body as a byte stream). Wrap your own HTTP client in a `ModelFetcher`
  to keep using it; see "fetcher" in the README.
* The download cache moved on Windows and Linux (on Android, iOS and macOS
  it is the same folder as before): Windows
  `%LOCALAPPDATA%\<executable name>`, Linux `$XDG_DATA_HOME` or
  `~/.local/share` plus the executable name, each followed by
  `animal_detection/models-v1`. Files cached by 5.0.0 there are downloaded
  once more; the old folder is left on disk.
* Download progress now updates while each file arrives on the web too.
* `clearCache()` now removes only the package's own model files (before, it
  removed every file in the cache folder, including a folder passed as
  `cacheDirectory`).
* The README documents every model loading option: the `download_models`
  flags and how `--auto` decides, every `AnimalModels.download()` option, the cache
  folder on each platform, every error reason with what to do, and the
  platform notes.
* Depends on `flutter_litert` ^4.4.0.

## 5.0.0

The package no longer ships its model files (the pub archive drops 23 MB).
By default an app bundles the models its code uses at build time with one
command, and `initialize()` reads them with no network at runtime. Runtime
downloads, mixes and custom sources are opt-in. See "Getting the models" in
the README.

### Breaking

* The `.tflite` files are no longer package assets. Run
  `dart run animal_detection:download_models` in your app: it finds the
  models your code uses, downloads them into `assets/animal_detection/models/`
  (SHA-256 checked) and adds that folder to your `pubspec.yaml`. Without it,
  `initialize()` throws an `AnimalModelException` (`notBundled`) that gives
  the exact command.
* `AnimalDetector.initialize()`, `AnimalDetector.create()` and
  `AnimalDetectorCore.initialize()` take `AnimalModels? models` (default
  `AnimalModels.bundled()`) and no longer take `onDownloadProgress`. For
  progress, use `AnimalModels.download().download(files, onProgress: ...)`.
* HRNet is no longer downloaded on demand by default: bundle it like the other
  models, or opt in with `AnimalModels.download()` or
  `AnimalModels.bundledThenDownload()`. It now comes from the `models-v1`
  release (it came from `v0.0.1-models`); the old HRNet cache folder is no
  longer read and is left on disk.
* Removed: `ModelDownloader`, `SpeciesModelDownloader`,
  `AnimalDetector.isHrnetCached()` and `AnimalDetectorCore.isHrnetCached()`.
  Use `AnimalModels.download()` (`isAvailable`, `missing`, `download`,
  `remove`, `clearCache`).
* `AnimalBodyDetector`, `SpeciesClassifier` and `BodyPoseEstimator` (internal
  classes under `lib/src/`) lost their asset-path `initialize()`; use
  `initializeFromBuffer()`.

### Added

* `AnimalModels`, the one way the detector gets its model files:
  * `AnimalModels.bundled({directory, bundle})` (default): app assets only,
    never the network.
  * `AnimalModels.download({hosts, allowedModels, cacheDirectory,
    attemptsPerHost, timeout, httpClient})`: downloads, verifies and caches
    files, trying each host in order with retries (1 s, 2 s, 4 s backoff).
    Default hosts: the GitHub `models-v1` release, then a Hugging Face mirror
    for the files it carries (on the web: `raw.githubusercontent.com`, then
    Hugging Face, both with CORS).
  * `AnimalModels.bundledThenDownload({...})`: bundled files first, then the
    files in `allowedModels` downloaded; anything else fails with
    `notAllowed`, without network.
  * `AnimalModels.custom(load)`: bytes from your own source.
  * Instance methods `load`, `missing`, `download(files, onProgress:)`
    (overall progress, its last event always reaches a fraction of 1.0),
    `isAvailable`, `remove`, `clearCache`; statics `AnimalModels.files` (name,
    size, SHA-256, description) and `AnimalModels.defaultHosts`.
* `AnimalModelException` with `reason` (`ModelErrorReason`: `notBundled`,
  `notAllowed`, `offline`, `timeout`, `notFound`, `httpError`,
  `checksumMismatch`, `cacheWriteFailed`), `file`, `attempts` and a message
  whose first line sums up every attempt and then says what to fix.
* `ModelDownloadProgress` (file, file index and count, file and total bytes,
  `fraction`).
* `dart run animal_detection:download_models`: with no flags it scans your
  `lib/` for the animal_detection API you use and bundles only those models,
  printing why (a non-constant choice bundles every model it could need).
  Flags: `--models a,b`, `--all`, `--list`, `--out`, `--force`, `--host <url>`
  (repeatable), `--no-pubspec`.
* `AnimalDetector.modelFilesFor(poseModel:, enablePose:)`: the files a
  configuration loads.
* Model loading works on the web too (the detector itself still needs FFI).

### Licences

* NOTICE and README now state that `species_classifier_float16.tflite` is
  BSD-3-Clause via torchvision (licence text in
  `LICENSES/BSD-3-Clause-torchvision.txt`), and that torchvision notes that
  pretrained weights may carry terms from their training data (ImageNet), so
  check your use. They no longer call it free of restrictions.
* The SuperAnimal weights (`superanimal_*.tflite`) stay academic,
  non-commercial only; see NOTICE.

### Migration from 4.x

* Run `dart run animal_detection:download_models` once in your app (again
  whenever you change which models your code uses), then keep calling
  `initialize()` as before. That is all most apps need.
* You used `onDownloadProgress` or `isHrnetCached()` to fetch HRNet at
  runtime: bundle it instead (the command above does it when your code uses
  `AnimalPoseModel.hrnet`), or keep it a runtime download:

  ```dart
  final models = AnimalModels.bundledThenDownload(
    allowedModels: {'superanimal_hrnet_w32_float16.tflite'},
  );
  await models.download(
    AnimalDetector.modelFilesFor(poseModel: AnimalPoseModel.hrnet),
    onProgress: (p) => print(p.fraction),
  );
  await detector.initialize(models: models);
  ```

  Runtime downloads need the `INTERNET` permission in Android release builds
  and the `com.apple.security.network.client` entitlement on sandboxed macOS.

## 4.2.0

* Depend on `flutter_litert ^4.1.1` (was `^3.9.2`). This package's API is
  unchanged, but flutter_litert 4.x needs Android `minSdk` 24 and iOS 15.0,
  Flutter's defaults for new apps.
* Android: flutter_litert 4.0.0 removed the Interpreter GPU delegate, so
  `PerformanceConfig.gpu()` runs XNNPACK there. Use `useCompiledModel: true`
  for the GPU on Android.
* No API changes.

## 4.1.2

* `detectFromCameraImage` now reads a desktop frame's byte order from
  `CameraImage.format.raw` instead of assuming BGRA only on macOS, so camera
  streams decode correctly on camera_desktop 2.0.0 (BGRA on every desktop
  platform) as well as 1.x (RGBA on Linux and Windows). Linux and Windows
  frames from camera_desktop 2.0.0 were previously decoded with red and blue
  swapped. Other `format.raw` values keep the old default, and an explicit
  `isBgra` still wins, so drop any `isBgra: Platform.isMacOS` you pass.
* Depend on `flutter_litert ^3.9.2`, which provides the frame-based default.
* The example app depends on `camera_desktop ^2.0.0`.
* No API changes.

## 4.1.1

* Depend on `flutter_litert ^3.9.1`, which updates Android's CompiledModel
  runtime to LiteRT Next 2.2.0 and the web runtime to LiteRT.js 2.5.3.
* The example app depends on `camera_desktop ^1.2.2`.
* No API changes.

## 4.1.0

* Depend on `flutter_litert ^3.9.0`, `opencv_dart ^2.2.2`, and `dartcv4 ^2.3.1`.
  The direct `dartcv4` constraint exists only so resolution can never keep a
  `dartcv4` release whose iOS CMake hook hardcodes a 12.0 deployment target,
  which Xcode 27 rejects; no Dart source imports it.
* Raise the floors to Dart 3.10 and Flutter 3.47.5. Earlier Flutter releases
  pin `meta 1.18.0` through `flutter_test`, which cannot coexist with
  `dartcv4 2.3.1`.
* Building for iOS with Xcode 27 needs an iOS 15 deployment target. Set the
  Runner target (and `platform :ios` in the Podfile) to 15.0 and add this to
  the app's `pubspec.yaml`; hook user-defines are only honoured from the root
  package, so a dependency cannot supply it for you:

  ```yaml
  hooks:
    user_defines:
      dartcv4:
        ios:
          deployment_target: '15.0'
  ```

  Run `flutter clean` afterwards so the cached OpenCV build is regenerated.
* Remove the unused direct `meta` dependency.
* No API changes. Verified with the hosted `flutter_litert 3.9.0` on macOS 27,
  Xcode 27, and the iOS 27 simulator.

## 4.0.0

* **The bundled SuperAnimal models are now correctly documented as
  academic/non-commercial only.** The Dart source code remains Apache 2.0 and is
  unchanged. Nothing about the models themselves is different from 3.0.1, and
  this neither grants nor removes any right: it records the position accurately
  for the first time.
  `assets/models/superanimal_ssdlite_float16.tflite`,
  `assets/models/superanimal_rtmpose_s_float16.tflite` and the on-demand HRNet
  pose model are format conversions of the Mathis Laboratory's
  SuperAnimal-Quadruped checkpoints. Those weights are licensed for academic,
  non-commercial purposes only, the licence is explicitly non-transferable, and
  it forbids using the models to deliberately harm an animal. The README badge
  and LICENSE file previously implied Apache 2.0 covered everything shipped,
  which was wrong. See the new `NOTICE`.
* **Major version because this is material to anyone depending on the package.**
  Nothing in the API changed, but a caret constraint on 3.x should not silently
  carry a consumer into a non-commercial licence statement they did not choose
  to read. Bumping the major forces that to be a deliberate upgrade.
* **Commercial use has a route, and it is not through this package.** The rights
  holders offer commercial licensing: Prof. Mackenzie W. Mathis
  (mackenzie@post.harvard.edu) and the EPFL Technology Transfer Office
  (tto@epfl.ch).
* **The required SuperAnimal citation is now in the README**, which it should
  have been from the start. Please cite Ye et al., Nature Communications 15,
  5165 (2024).
* Clarified that `species_classifier_float16.tflite` (torchvision,
  BSD-3-Clause) and `species_mapping.json` (this package, Apache 2.0) carry no
  such restriction.

* **Fixed: a cropped `cv.Mat` passed to `detectFromMat` returned no detections.**
  `Mat.data` ignores row stride, so a non-continuous Mat, which is what
  `mat.region(...)` returns, was read as though its rows were tightly packed
  and arrived scrambled. Passing a cropped view produced zero detections or
  nonsense labels; the same crop with `.clone()` worked. Non-continuous input
  is now packed automatically, so no `.clone()` is needed at the call site.
  `face_detection_tflite`, `pose_detection` and `hand_detection` already
  guarded against this; this brings the remaining packages in line.

## 3.0.1

* Ship the `detectFromCameraFrame()` and `detectFromCameraImage()` APIs that
  were described in the 3.0.0 changelog but landed immediately after that
  release. Camera pixel conversion, rotation, downscaling, and inference stay
  in the detector worker isolate.
* Add live-camera, still-image, and smoothed video-file flows to the native
  example, including the required platform permissions and registrations.
  Normalize live-camera behavior and cover the new paths with camera-frame
  parity, widget, and metrics tests.

## 3.0.0

* Add the same public, opt-in CompiledModel configuration used by object, face,
  pose, and hand detection. `AnimalDetector.initialize()` and the new
  `AnimalDetector.create()` accept `useCompiledModel`, `accelerators`, and
  `precision`; Interpreter remains the default.
* Move the inference pipeline into a reusable `AnimalDetectorCore` and make
  `AnimalDetector` own one background worker isolate. Cat and dog detection can
  reuse the core inside their existing workers without nesting isolates.
* Verify every requested CompiledModel against a plain-CPU Interpreter before
  use. An unsafe GPU graph retries on CompiledModel CPU; if CPU also fails, only
  that stage falls back to Interpreter instead of returning corrupted output.
* Preserve `initializeFromBuffers`, `compiledForceCpu`, and the existing result
  APIs for source compatibility while routing them through the worker.

## 2.1.0

* **Default precision is now `Precision.fp32` instead of `fp16`.** This changes
  numeric output. `flutter_litert` 3.8.0 changed its own default for the same
  reason: across 29 published detection models measured on five GPUs, fp16
  matched a plain-CPU reference for only about a fifth of them, while fp32
  matched every model that compiled. These graphs emit pixel-space coordinates
  and landmark positions, and fp16 carries about three decimal digits of
  mantissa, so the error lands directly on output geometry. The cost is real and
  worth stating plainly: fp32 is a median 29.9% slower on GPU across those five
  GPUs, with Apple M4 the lone exception at 6.5% faster. Pass
  `precision: Precision.fp16` explicitly to restore the previous behaviour,
  ideally per model and validated on your target GPU.
* Pin `flutter_litert` to `^3.8.0`.
Adds an optional LiteRT Next `CompiledModel` backend, off by default, and pins
`flutter_litert` to ^3.8.0.

* **New `useCompiledModel` on `initializeFromBuffers`.** When true, every stage
  is initialized onto `CompiledModel` instead of `Interpreter`. Off by default,
  matching the same opt-in in face_detection_tflite, pose_detection and
  hand_detection. `compiledForceCpu` is accepted alongside it.
* **The CompiledModel backend is CPU-only, deliberately.** Each stage requests
  `{Accelerator.cpu}` rather than the permissive `{gpu, cpu}` set. This is a
  correctness requirement, not a performance preference: LiteRT miscomputes two
  of this package's own models once the GPU accelerator is in the set, by 42.3%
  of the output range for the species classifier and 53.8% for the pose model,
  while still reporting success. Do not widen the accelerator set without
  measuring against a bare-CPU reference first; flutter_litert 3.7.0 ships
  `verifyCompiledModel` for exactly that check.
* Whether CompiledModel is faster is per-platform and per-model. Its CPU
  accelerator beats the Interpreter's XNNPACK path on Apple Silicon macOS but is
  roughly 2x slower on iOS, so measure before enabling it.
* SSD output shapes are now derived rather than assumed, so the body detector
  works under both backends.
* Requires `flutter_litert` ^3.8.0, which fixes a 3x macOS CPU slowdown affecting
  every stage of this pipeline (ruy multithreading was inert in the previously
  bundled macOS dylib).

## 2.0.0

* Replace the boxed nested input and output tensors in every model class with
  reused flat `Float32List`s handed to TFLite as `ByteBuffer`s, matching the
  approach in face_detection_tflite, pose_detection and hand_detection. Measured
  end to end on the cat_detection pipeline over a 3264x2448 photo in profile
  mode with `PerformanceMode.auto`, the full pipeline drops from 438 ms/frame to
  109 ms/frame and poseOnly from about 44 ms to 15 ms. Model outputs are
  unchanged.

  The two new helpers `ImageUtils.matToFloat32Simd` and
  `matToFloat32ImageNetSimd` use OpenCV's vectorized path and accept an optional
  caller buffer. Both are asserted equal to the per-pixel loops they replace:
  worst deviation 5.96e-8 (one float32 ULP) for the plain path, 7.15e-7 for the
  ImageNet affine. `ImageUtils.matToFloat32` and `matToFloat32ImageNet` are
  retained.

* Fix `ImageUtils.cropAndResize` returning `CropMetadata` built from
  pre-truncation floats while cropping an integral region. Callers mapped
  normalized coordinates against an origin up to 1px from where the crop
  actually began, and against a slightly too-large extent. Measured over the
  311-image CatFLW holdout with real localizer boxes, this placed landmarks
  +0.61px right and +0.52px down of ground truth and cost 0.255 NME_IOD,
  rising to 1.14 at the 95th percentile, with 72% of images improved by the
  fix. The Python training pipelines normalize against the integer crop, so
  this also aligns inference with how the models were trained.

  This changes returned landmark coordinates. Downstream packages should bump
  their own pipeline version so cached detections re-evaluate.

* Fix `ModelDownloader.modelHrnet`, which requested
  `superanimal_hrnet_w32_256_float16.tflite` while the release publishes
  `superanimal_hrnet_w32_float16.tflite`. `AnimalPoseModel.hrnet` therefore
  failed with an HTTP 404 on first use and had never worked. The private
  filename constant now derives from the public one so the two cannot drift.

* Reject a configured input size that disagrees with the bundled model, via the
  new internal `assertSquareInputSize`. `Interpreter.resizeInputTensor` accepts
  a shape the model was not trained for without reporting an error, and
  inference then returns finite but meaningless values: feeding a 256px
  landmark model at 384px measured NME_IOD 67.3 against a correct 3.5 while
  every output stayed in range. All six model classes now validate against
  `getInputTensor(0).shape` at initialization.

* Stop tracking `.DS_Store` files, which were included in the published
  archive.

## 1.4.0

* SSD anchors are now generated at runtime instead of shipping as a literal
  table. `lib/src/models/ssd_anchors.dart` was 12,944 lines, of which 12,936
  were a single float literal each; the values are the deterministic output of
  TF OD API's `create_ssd_anchors`, which `flutter_litert` already exports as
  `generateAnchors`. The library drops from 15,222 to 2,355 lines and the
  compiled binary shrinks by about 32 KB.
* Detection output is unchanged. Verified against the real SSDLite320 model
  over 9 images at 100 runs each: identical detection counts, bit-identical
  scores, and a worst-case box coordinate delta of 9.3e-05 px, which comes from
  the previous table having been rounded to 6 decimals while the generator is
  full float64. End-to-end timing is unchanged.
* Anchors are now stored in centre form (`cx, cy, w, h`), which is what
  `generateAnchors` emits and what the box decoder consumes, removing a
  corner round-trip that ran on every anchor of every frame.
* The exported anchor table is retained under `test/fixtures/` as the
  equivalence reference. `test/ssd_anchors_test.dart` regenerates the anchors
  and diffs all 3,234 against it on every run, so a change to the generator or
  its configuration fails immediately.
* Update flutter_litert -> 3.6.0.

## 1.3.3

* Update flutter_litert -> 3.5.0

## 1.3.2

* Update flutter_litert -> 3.4.1

## 1.3.1

* Update flutter_litert -> 3.3.1

## 1.3.0

* Update flutter_litert -> 3.2.0
* Import native-only flutter_litert APIs via `package:flutter_litert/native.dart` so they resolve under static analysis (flutter_litert 3.2.0 moved `InterpreterPool` and `InterpreterFactory` behind the native conditional export). No runtime or API change.

## 1.2.3

* Update flutter_litert -> 3.1.1

## 1.2.2

* Update flutter_litert -> 3.1.0

## 1.2.1

* Update flutter_litert -> 2.8.3

## 1.2.0

* Update flutter_litert -> 2.8.0
* Complete Swift Package Manager migration: example apps build via SPM without CocoaPods

## 1.1.1

* Remove unused Darwin podspecs for Dart-only iOS/macOS plugin registration.

## 1.1.0

* Update flutter_litert -> 2.5.8

## 1.0.12

* Update flutter_litert -> 2.5.5

## 1.0.11

* Update flutter_litert -> 2.5.4

## 1.0.10

* Update flutter_litert -> 2.5.3

## 1.0.9

* Update flutter_litert -> 2.5.2

## 1.0.8

* Update flutter_litert -> 2.5.0

## 1.0.7

* Update flutter_litert -> 2.4.1

## 1.0.6

* Update flutter_litert -> 2.4.0

## 1.0.5

* Update flutter_litert -> 2.3.0

## 1.0.4

* Update flutter_litert -> 2.2.0

## 1.0.3

* Update flutter_litert -> 2.1.0

## 1.0.2

* Update flutter_litert to 2.0.13

## 1.0.1

* Update flutter_litert -> 2.0.12

## 1.0.0

* First stable release. On-device animal detection, species/breed classification, and 24-point body pose estimation using TensorFlow Lite. Supports Android, iOS, macOS, Windows, and Linux with automatic hardware acceleration.

## 0.0.8

* Update documentation

## 0.0.7

* Update flutter_litert 2.0.8 -> 2.0.10

## 0.0.6

* Enable auto hardware acceleration by default (XNNPACK on all native platforms, Metal GPU on iOS)
* Update flutter_litert 2.0.6 -> 2.0.8

## 0.0.5

* Propagate useIsolateInterpreter flag through model initialization

## 0.0.4

* Add macOS Swift Package Manager support.

## 0.0.3

* Add shared face detection infrastructure for species-specific packages

## 0.0.2

* Add iOS Swift Package Manager support.

## 0.0.1

* Initial release: SSD body detection, species classification, and SuperAnimal pose estimation.
