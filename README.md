<h1 align="center">animal_detection</h1>

<p align="center">
<a href="https://flutter.dev"><img src="https://img.shields.io/badge/Platform-Flutter-02569B?logo=flutter" alt="Platform"></a>
<a href="https://dart.dev"><img src="https://img.shields.io/badge/language-Dart-blue" alt="Language: Dart"></a>
<br>
<a href="https://pub.dev/packages/animal_detection"><img src="https://img.shields.io/pub/v/animal_detection?label=pub.dev&labelColor=333940&logo=dart" alt="Pub Version"></a>
<a href="https://pub.dev/packages/animal_detection/score"><img src="https://img.shields.io/pub/points/animal_detection?color=2E8B57&label=pub%20points" alt="pub points"></a>
<a href="https://github.com/hugocornellier/animal_detection/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-007A88.svg?logo=apache" alt="License"></a>
</p>

<p align="center">
  <img src="assets/screenshots/demo_cow.png" alt="Cow demo" width="49%">
  <img src="assets/screenshots/demo_sheep.png" alt="Sheep demo" width="49%">
</p>

On-device animal detection, species classification, and body pose estimation using TensorFlow Lite.
Detects animals, classifies species/breed, and extracts 24 SuperAnimal body keypoints using a multi-stage pipeline (SSD detection, MobileNetV3 classification, RTMPose/HRNet pose estimation).
Completely local: no remote API, just pure on-device detection. The model
files are bundled with your app or downloaded once and cached; see
[Getting the models](#getting-the-models).

## Features

- Animal body detection with bounding box
- Species and breed classification (dog, cat, fox, bear, etc.)
- 24-point SuperAnimal body pose estimation (spine, neck, tail, limbs)
- Two pose model variants: RTMPose-S (fast) and HRNet-w32 (accurate)
- You choose how the models get to the device: bundled at build time, downloaded at runtime, or both (see [Getting the models](#getting-the-models))
- Truly cross-platform: compatible with Android, iOS, macOS, Windows, and Linux
- Configurable performance with XNNPACK, GPU, and CoreML acceleration

## Quick Start

```dart
import 'package:animal_detection/animal_detection.dart';

final detector = AnimalDetector();
// Downloads the models on first use and caches them. To bundle them instead,
// see "Getting the models".
await detector.initialize();

// imageBytes is a Uint8List of encoded image data (PNG, JPG, BMP, WebP, etc.)
final animals = await detector.detect(imageBytes);
for (final animal in animals) {
  print('${animal.species} (${animal.breed}) at ${animal.boundingBox} score=${animal.score}');
  if (animal.pose != null) {
    print('Keypoints: ${animal.pose!.landmarks.length}');
  }
}

await detector.dispose();
```

## Getting the models

Since 5.0.0 the package ships no model files (it used to carry 23 MB of them
and download HRNet on demand). Each app decides how it gets the models,
through the `loadModelBytes` parameter of `initialize()` and `create()`:

| File | Size | Needed for | Weights licence |
|------|------|------------|-----------------|
| `superanimal_ssdlite_float16.tflite` | 4.5 MB | body detector, every call | non-commercial (SuperAnimal) |
| `species_classifier_float16.tflite` | 6.3 MB | species classifier, every call | BSD-3-Clause |
| `superanimal_rtmpose_s_float16.tflite` | 12.2 MB | `AnimalPoseModel.rtmpose` (the default) | non-commercial (SuperAnimal) |
| `superanimal_hrnet_w32_float16.tflite` | 57.3 MB | `AnimalPoseModel.hrnet` | non-commercial (SuperAnimal) |

Every call loads the body detector and the classifier, plus the pose model you
pick when `enablePose` is true. `AnimalDetector.modelFilesFor(poseModel: ...,
enablePose: ...)` returns that list, and
`dart run animal_detection:download_models --list` prints the table with
SHA-256 sums. The SuperAnimal weights are licensed for non-commercial use only;
see [License](#license). The species mapping (`species_mapping.json`) is
small data and stays inside the package.

With nothing passed, the models are downloaded at runtime on first use and
cached (mode C). To ship them inside the app instead, run the build-time
command from your app's root folder: it downloads the files into
`assets/animal_detection/models/`, checks their SHA-256 and prints the
`pubspec.yaml` lines to add.

**A. Everything bundled at build time**

```bash
dart run animal_detection:download_models --all
```

```yaml
flutter:
  assets:
    - assets/animal_detection/models/
```

```dart
await detector.initialize(loadModelBytes: AnimalModelAssetLoader().call);
```

**B. Only the models you use, bundled (fully offline)**

For example an offline app that uses the fast RTMPose model and never HRNet:

```bash
dart run animal_detection:download_models --models superanimal_ssdlite_float16.tflite,species_classifier_float16.tflite,superanimal_rtmpose_s_float16.tflite
```

```dart
final detector = AnimalDetector(poseModel: AnimalPoseModel.rtmpose);
await detector.initialize(loadModelBytes: AnimalModelAssetLoader().call);
```

The app is 57.3 MB lighter than with every model. Asking for a model that was
not bundled throws an `AnimalModelDownloadException` that names the missing
file and the command that adds it.

**C. Downloaded at runtime (the default)**

Lazily at first use, or whenever the app decides (for example when the user
turns on the more accurate pose model):

```dart
final downloader = AnimalModelDownloader(
  onProgress: (file, received, total) => print('$file $received/$total'),
);
await downloader.prefetch(
  AnimalDetector.modelFilesFor(poseModel: AnimalPoseModel.hrnet),
); // optional
final detector = AnimalDetector(poseModel: AnimalPoseModel.hrnet);
await detector.initialize(loadModelBytes: downloader.call);
// downloader.isCached(name), downloader.remove(name), downloader.clearCache()
```

Files come from the
[`models-v1` release](https://github.com/hugocornellier/animal_detection/releases/tag/models-v1),
are checked against their SHA-256 and cached in the app's support folder.

**D. Some bundled, some downloaded, the rest excluded**

Bundle the detector, classifier and RTMPose (the `--models` line of mode B),
download HRNet only if the user asks for it, and never fetch anything else:

```dart
final detector = AnimalDetector(poseModel: AnimalPoseModel.hrnet);
await detector.initialize(
  loadModelBytes: AnimalModelAssetLoader(
    fallback: AnimalModelDownloader(
      allowedModels: {'superanimal_hrnet_w32_float16.tflite'},
    ).call,
  ).call,
);
```

A model outside `allowedModels` fails at once with an
`AnimalModelDownloadException`, without touching the network.

**Your own source**

`loadModelBytes` is any `Future<Uint8List> Function(String modelFileName)`:
load the bytes from your own server, an expansion file or anywhere else.

### Network notes for runtime downloads

- **Android:** release builds need
  `<uses-permission android:name="android.permission.INTERNET"/>` in
  `android/app/src/main/AndroidManifest.xml` (debug builds have it already).
- **macOS:** a sandboxed app needs
  `<key>com.apple.security.network.client</key><true/>` in both
  `macos/Runner/DebugProfile.entitlements` and `Release.entitlements`.
- **iOS, Linux, Windows:** nothing to add.
- **Web:** this package does not run on the web (it uses OpenCV through FFI).
  For reference, the web download URL (`raw.githubusercontent.com`) serves
  only the files kept in the repository, so the HRNet model, which is a release
  asset only, fails there with an `AnimalModelDownloadException` that says so.

Without network access the download fails with an
`AnimalModelDownloadException` that says what to fix; bundle the models
(mode A or B) for apps that must work offline.

## Configuration Options

The `AnimalDetector` constructor accepts several configuration options:

```dart
final detector = AnimalDetector(
  poseModel: AnimalPoseModel.rtmpose,       // Pose model variant
  enablePose: true,                          // Enable body pose estimation
  cropMargin: 0.20,                          // Margin around detected body for pose crop
  detThreshold: 0.5,                         // SSD detection score threshold
  performanceConfig: const PerformanceConfig(), // Auto acceleration (default)
);
```

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `poseModel` | `AnimalPoseModel` | `rtmpose` | Pose model variant |
| `enablePose` | `bool` | `true` | Whether to run pose estimation |
| `cropMargin` | `double` | `0.20` | Margin around detected body crop (0.0-1.0) |
| `detThreshold` | `double` | `0.5` | SSD detection score threshold (0.0-1.0) |
| `performanceConfig` | `PerformanceConfig` | `auto` | Interpreter hardware acceleration config |

## Pose Model Variants

| Model | Size | Decoder | Accuracy |
|-------|------|---------|----------|
| **RTMPose-S** (default) | 11.6 MB | SimCC-based | Fast |
| **HRNet-w32** | 54.6 MB | Heatmap-based | Most accurate |

HRNet's weights are 57.3 MB. Bundle it (mode A) or download it when the user
picks it (modes C and D in [Getting the models](#getting-the-models)).

## Detection Result

Each detected animal is returned as an `Animal` object:

| Field | Type | Description |
|-------|------|-------------|
| `boundingBox` | `BoundingBox` | Body bounding box in absolute pixel coordinates |
| `score` | `double` | SSD detector confidence (0.0-1.0) |
| `species` | `String?` | Predicted species (e.g. `"dog"`, `"cat"`) |
| `breed` | `String?` | Predicted breed (e.g. `"golden_retriever"`, `"tabby"`) |
| `speciesConfidence` | `double?` | Species classifier confidence (0.0-1.0) |
| `pose` | `AnimalPose?` | Body pose keypoints (null if pose estimation disabled) |
| `imageWidth` | `int` | Width of the source image in pixels |
| `imageHeight` | `int` | Height of the source image in pixels |

## Supported Species

The classifier recognizes the following species and breeds (mapped from ImageNet classes):

| Species | Breed Count | Examples |
|---------|-------------|----------|
| Dog | 151 | Chihuahua, Labrador, German Shepherd, Golden Retriever, Pug, Dalmatian |
| Cat | 5 | Tabby, Tiger Cat, Persian, Siamese, Egyptian |
| Fox | 4 | Red Fox, Kit Fox, Arctic Fox, Grey Fox |
| Bear | 4 | Brown Bear, American Black Bear, Polar Bear, Sloth Bear |
| Rabbit | 3 | Wood Rabbit, Hare, Angora |
| Cow | 3 | Ox, Water Buffalo, Bison |
| Sheep | 3 | Ram, Bighorn, Ibex |
| Deer | 3 | Hartebeest, Impala, Gazelle |
| Horse | 1 | Sorrel |
| Zebra | 1 | Zebra |

Animals detected but not matching a known species are labeled `"unknown_animal"`.

## Requirements

- Dart 3.10+ and Flutter 3.47.5+ (`dartcv4 2.3.1` needs `meta 1.19.0`, which
  older `flutter_test` pins rule out).
- Android `minSdk` 24 and iOS 15.0 or newer, which `flutter_litert` 4.x needs.
  Both are Flutter's defaults for new apps.
- iOS builds on Xcode 27 need an iOS 15 deployment target. Set the Runner
  target (and `platform :ios` in `ios/Podfile`) to 15.0, add the block below to
  your app's `pubspec.yaml`, then run `flutter clean`:

  ```yaml
  hooks:
    user_defines:
      dartcv4:
        ios:
          deployment_target: '15.0'
  ```

  This has to live in the app: Dart only reads hook user-defines from the root
  package, so `animal_detection` cannot set it for you.

## Performance

### Hardware Acceleration

The package automatically selects the best acceleration strategy for each platform:

| Platform | Default Delegate | Speedup | Notes |
|----------|-----------------|---------|-------|
| **macOS** | XNNPACK | 2-5x | SIMD vectorization (NEON on ARM, AVX on x86) |
| **Linux** | XNNPACK | 2-5x | SIMD vectorization |
| **iOS** | Metal GPU | 2-4x | Hardware GPU acceleration |
| **Android** | XNNPACK | 2-5x | ARM NEON SIMD acceleration |
| **Windows** | XNNPACK | 2-5x | SIMD vectorization (AVX on x86) |

No configuration needed, just call `initialize()` and you get the optimal performance for your platform.

### Advanced Performance Configuration

```dart
// Auto mode (default), optimal for each platform
await detector.initialize();

// Force XNNPACK (all native platforms)
final detector = AnimalDetector(
  performanceConfig: PerformanceConfig.xnnpack(numThreads: 4),
);
await detector.initialize();

// Force the GPU delegate (Metal on iOS and macOS; XNNPACK on Android since flutter_litert 4.0.0)
final detector = AnimalDetector(
  performanceConfig: PerformanceConfig.gpu(),
);
await detector.initialize();

// CPU-only (maximum compatibility)
final detector = AnimalDetector(
  performanceConfig: PerformanceConfig.disabled,
);
await detector.initialize();
```

### LiteRT Next CompiledModel

CompiledModel is available through the same opt-in used by the other detection
packages and remains off by default:

```dart
// Try GPU first, with verified CPU/stage fallback.
await detector.initialize(useCompiledModel: true);

// Pin CompiledModel to CPU.
await detector.initialize(
  useCompiledModel: true,
  accelerators: {Accelerator.cpu},
);
```

Every requested compiled graph is compared with a plain-CPU Interpreter before
use. A numerically unsafe GPU graph retries on CompiledModel CPU; if that also
fails, only that stage uses Interpreter. `Precision.fp32` is the default.

## Body Pose Keypoints (24-Point)

The `pose` property returns an `AnimalPose` object with up to 24 SuperAnimal body keypoints.

### Keypoint Groups

| Group | Count | Points |
|-------|-------|--------|
| Neck/Throat | 4 | Neck base, neck end, throat base, throat end |
| Spine | 3 | Back base (withers), back middle, back end |
| Tail | 2 | Tail base, tail tip |
| Front legs | 6 | Left/right thigh, knee, paw |
| Back legs | 6 | Left/right thigh, knee, paw |
| Body | 3 | Belly bottom, body middle left/right |

### Accessing Keypoints

```dart
final Animal animal = animals.first;

if (animal.pose != null) {
  // Iterate through all keypoints
  for (final kp in animal.pose!.landmarks) {
    print('${kp.type.name}: (${kp.x}, ${kp.y}) confidence=${kp.confidence}');
  }

  // Access a specific keypoint
  final tail = animal.pose!.getLandmark(AnimalPoseLandmarkType.tailEnd);
  if (tail != null) {
    print('Tail tip at (${tail.x}, ${tail.y})');
  }
}
```

### Drawing the Skeleton

Use the `animalPoseConnections` constant to draw skeleton lines between connected keypoints:

```dart
for (final connection in animalPoseConnections) {
  final from = animal.pose!.getLandmark(connection[0]);
  final to = animal.pose!.getLandmark(connection[1]);
  if (from != null && to != null) {
    canvas.drawLine(Offset(from.x, from.y), Offset(to.x, to.y), paint);
  }
}
```

## Bounding Boxes

The `boundingBox` property returns a `BoundingBox` object representing the animal body bounding box in absolute pixel coordinates.

```dart
final BoundingBox boundingBox = animal.boundingBox;

// Access edges
final double left = boundingBox.left;
final double top = boundingBox.top;
final double right = boundingBox.right;
final double bottom = boundingBox.bottom;

// Calculate dimensions
final double width = boundingBox.right - boundingBox.left;
final double height = boundingBox.bottom - boundingBox.top;

print('Box: ($left, $top) to ($right, $bottom)');
print('Size: $width x $height');
```

## Model Details

| Model | Size | Input | Purpose |
|-------|------|-------|---------|
| SSD body detector | ~4 MB | 320x320 | Animal body detection and bounding box |
| Species classifier | ~9 MB | 224x224 | Species and breed classification |
| RTMPose-S | 11.6 MB | 256x256 | 24-point body pose estimation (fast) |
| HRNet-w32 | 54.6 MB | 256x256 | 24-point body pose estimation (accurate) |

## OpenCV Mat Input

For advanced use cases (e.g. camera frames), you can pass an OpenCV `Mat` directly:

```dart
import 'package:animal_detection/animal_detection.dart';

final mat = imdecode(imageBytes, IMREAD_COLOR);
final animals = await detector.detectFromMat(
  mat,
  imageWidth: mat.cols,
  imageHeight: mat.rows,
);
```

## Live Camera Detection

For real-time detection, pass each `camera` package image directly to the
detector. Packing happens on the caller, while color conversion, rotation,
downscaling, and inference stay in the detector worker isolate.

```dart
final animals = await detector.detectFromCameraImage(
  cameraImage,
  rotation: rotation,
  maxDim: 640,
);
```

On desktop, the frame's byte order (BGRA or RGBA) is read from
`CameraImage.format.raw`, so the same call works with camera_desktop 1.x and
2.x. Pass `isBgra` only to override it.

For lower-level integrations, use `prepareCameraFrame(...)` followed by
`detectFromCameraFrame(...)`.

## Background Isolates

`AnimalDetector` already runs inference in its own isolate. To build the
pipeline yourself in a background isolate, load the bytes on the main isolate
(for example with `AnimalModelDownloader().call` or
`AnimalModelAssetLoader().call`) and use `initializeFromBuffers`:

```dart
await detector.initializeFromBuffers(
  bodyDetectorBytes: bodyModelBytes,
  classifierBytes: classifierModelBytes,
  speciesMappingJson: speciesMappingJsonString,
  poseModelBytes: poseModelBytes,   // optional
);
```

## Model Cache Management

`AnimalModelDownloader` manages the download cache (bundled assets are not
part of it):

```dart
final downloader = AnimalModelDownloader();
final cached = await downloader.isCached('superanimal_hrnet_w32_float16.tflite');
await downloader.remove('superanimal_hrnet_w32_float16.tflite'); // one file
await downloader.clearCache(); // every cached model of this package
```

## Error Handling

| Exception | When |
|-----------|------|
| `StateError` | `detect()` or `detectFromMat()` called before `initialize()` |
| `AnimalModelDownloadException` | A model file is not bundled, cannot be downloaded, or fails its SHA-256 check (the message names the file and what to do) |

If image decoding fails or no animals are detected, `detect()` returns an empty list.

## Credits

The body detection and pose models are format conversions of the
[SuperAnimal-Quadruped](https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped)
checkpoints from the Mathis Laboratory, part of
[DeepLabCut](https://github.com/DeepLabCut/DeepLabCut). If you use them, please
cite:

```bibtex
@article{ye2024superanimal,
  title={SuperAnimal pretrained pose estimation models for behavioral analysis},
  author={Ye, Shaokai and Filippova, Anastasiia and Lauer, Jessy and
          Schneider, Steffen and Vidal, Maxime and Qiu, Tian and
          Mathis, Alexander and Mathis, Mackenzie Weygandt},
  journal={Nature Communications},
  volume={15},
  number={1},
  pages={5165},
  year={2024},
  doi={10.1038/s41467-024-48792-2}
}
```

The species classifier is converted from torchvision's
`MobileNet_V3_Small_Weights.IMAGENET1K_V1`.

## License

The Dart source code is **Apache 2.0**; see [`LICENSE`](LICENSE).

**The SuperAnimal models are an exception.**
`superanimal_ssdlite_float16.tflite`, `superanimal_rtmpose_s_float16.tflite`
and `superanimal_hrnet_w32_float16.tflite` (published in the `models-v1`
release; HRNet only as a release asset) are format conversions of the Mathis Laboratory's
SuperAnimal checkpoints. Those weights are licensed for **academic,
non-commercial purposes only**, and the licence is explicitly
**non-transferable**. It also forbids using the models to deliberately harm an
animal. See [`NOTICE`](NOTICE).

This means using this package in a commercial product is not something this
licence permits, because doing so runs those weights. The Dart code stays
Apache 2.0 and can be used commercially with pose and detection models you
supply yourself.

Commercial permission is not this package author's to give. The rights holders
provide a route: Prof. Mackenzie W. Mathis (mackenzie@post.harvard.edu) and the
EPFL Technology Transfer Office (tto@epfl.ch).

Not affected: `species_classifier_float16.tflite` is BSD-3-Clause via
torchvision, and `species_mapping.json` is this package's own work under
Apache 2.0. Both are fine for commercial use.

## Example

The [sample code](https://pub.dev/packages/animal_detection/example) includes
matching live-camera, still-image, and video-file demos. All three paint body
boxes, species labels, and 24-point pose keypoints; video output uses temporal
smoothing and can be replayed in the app.
