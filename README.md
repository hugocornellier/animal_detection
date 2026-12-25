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
// Reads the models your app bundled with
// `dart run animal_detection:download_models`; see "Getting the models".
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

The package ships no model files. By default your app bundles the models it
uses at build time, and `initialize()` reads them from the app's assets with no
network at runtime. Runtime downloads are opt-in.

| File | Size | Needed for | Weights licence |
|------|------|------------|-----------------|
| `superanimal_ssdlite_float16.tflite` | 4.5 MB | body detector, every call | academic non-commercial (SuperAnimal) |
| `species_classifier_float16.tflite` | 6.3 MB | species classifier, every call | BSD-3-Clause via torchvision (ImageNet caveat) |
| `superanimal_rtmpose_s_float16.tflite` | 12.2 MB | `AnimalPoseModel.rtmpose` (the default) | academic non-commercial (SuperAnimal) |
| `superanimal_hrnet_w32_float16.tflite` | 57.3 MB | `AnimalPoseModel.hrnet` | academic non-commercial (SuperAnimal) |

`initialize()` loads only what the detector's configuration needs: the body
detector and the classifier, plus the pose model you pick when `enablePose` is
true. `AnimalDetector.modelFilesFor(poseModel: ..., enablePose: ...)` returns
that list, and `dart run animal_detection:download_models --list` prints the
table with SHA-256 sums. See [License](#license) before shipping the
SuperAnimal weights. The species mapping (`species_mapping.json`) is small data
and stays inside the package.

The files come from the
[`models-v1` release](https://github.com/hugocornellier/animal_detection/releases/tag/models-v1),
with the classifier also on
[Hugging Face](https://huggingface.co/hugocornellier/animal_detection-models)
as a backup host. Every file is checked against its SHA-256, whichever host
served it.

**A. Bundled, chosen for you (the default)**

From your app's root folder:

```bash
dart run animal_detection:download_models
```

The command scans your `lib/` for the animal_detection API you use
(`AnimalDetector`, `AnimalPoseModel.hrnet`, `enablePose: false`, ...), prints
what it found and why, downloads only those files into
`assets/animal_detection/models/` and adds that folder to your `pubspec.yaml`
assets (`--no-pubspec` to skip). When a choice is not a constant (for example
`poseModel: userChoice`), it bundles every model that choice could need. Then:

```dart
final detector = AnimalDetector();
await detector.initialize(); // = models: AnimalModels.bundled()
```

Run the command again whenever you change which models your code uses.

**B. Bundled, chosen by you**

```bash
dart run animal_detection:download_models --models superanimal_ssdlite_float16.tflite,species_classifier_float16.tflite,superanimal_rtmpose_s_float16.tflite
# or every file:
dart run animal_detection:download_models --all
```

The runtime code is the same as A. Asking for a model that was not bundled
throws an `AnimalModelException` with reason `notBundled`, whose message gives
the exact command and `pubspec.yaml` line that add it.

**C. Downloaded at runtime**

No build step. The files are downloaded on first use (or when you call
`download`), checked and cached in the app's data folder (browser storage on the web;
see [Where downloads are stored](#where-downloads-are-stored)):

```dart
final models = AnimalModels.download();
final files = AnimalDetector.modelFilesFor(poseModel: AnimalPoseModel.hrnet);
if ((await models.missing(files)).isNotEmpty) {
  await models.download(files, onProgress: (p) {
    print('${p.file}: ${(p.fraction * 100).round()}%'); // reaches 1.0
  });
}
final detector = AnimalDetector(poseModel: AnimalPoseModel.hrnet);
await detector.initialize(models: models);
// models.isAvailable(file), models.remove(file), models.clearCache()
```

Every option of `AnimalModels.download()` (your own hosts, retries, timeout, cache
folder, your own HTTP client) is in
[Runtime download options](#runtime-download-options).

**D. Some bundled, some downloaded, the rest excluded**

Bundle the detector, classifier and RTMPose (the `--models` line of B, or A
with only RTMPose in your code), download HRNet only if the user asks for it,
and never fetch anything else:

```dart
final models = AnimalModels.bundledThenDownload(
  allowedModels: {'superanimal_hrnet_w32_float16.tflite'},
);
final detector = AnimalDetector(poseModel: AnimalPoseModel.hrnet);
await detector.initialize(models: models);
```

Bundled files are read from the assets; files in `allowedModels` are
downloaded as in C. Anything else fails at once with reason `notAllowed`,
without touching the network.

**Your own source**

```dart
final models = AnimalModels.custom((file) => myStorage.read(file));
final detector = AnimalDetector();
await detector.initialize(models: models);
```

The function gets a file name from the table above and returns its bytes
(your own server with authentication, an expansion file, ...). The bytes
are used as returned: there is no SHA-256 check and no cache, `missing()`
is always empty and `download()` downloads nothing.

### The `download_models` command

`dart run animal_detection:download_models` puts model files into your app's assets, so the
app bundles them and needs no network for them. Run it in your app's root
folder (the one with `pubspec.yaml` and `lib/`). It is plain Dart: it runs on
your computer, never inside the app.

| Flag | What it does |
|------|--------------|
| (none) | The same as `--auto`. |
| `--auto` | Scans `lib/` for the animal_detection API your code uses and bundles only the files that code needs. Prints every decision and the reason for it. |
| `--models <file>,<file>` | Bundles exactly these files (names from `--list`). Can be repeated. |
| `--all` | Bundles every model file. |
| `--list` | Prints every file with its size, what it is for, its SHA-256 and its hosts. Downloads nothing. |
| `--out <dir>` | Puts the files in `<dir>` instead of `assets/animal_detection/models/`. `<dir>` must be inside the app. Load the files with `AnimalModels.bundled(directory: '<dir>')`. |
| `--host <url>` | Downloads from this host instead of the default hosts. Repeat it for more hosts; they are tried in order. A default host's URL keeps its meaning (see [`hosts`](#hosts)). |
| `--force` | Downloads again even when a verified copy is already there. |
| `--no-pubspec` | Leaves `pubspec.yaml` alone and prints the lines to add. |
| `-h`, `--help` | Prints the help. |

Pass only one of `--auto`, `--models` and `--all`.

**How `--auto` decides.** The command reads every `.dart` file under `lib/`.
Comments and the text inside strings do not count. It is a text scan, not a
compiler, and when it cannot tell which value an argument has, it bundles
every file that argument could need and says so:

1. If neither `AnimalDetector` nor `AnimalDetectorCore` appears anywhere, it bundles nothing and exits with code 1.
2. For each call of it (`AnimalDetector(...)`, `AnimalDetector.create(...)`,
   `AnimalDetector.modelFilesFor(...)`, ...), it reads the named arguments in the
   table below. A missing argument means its default. A constant (`true`,
   `false`, `EnumType.value` or `.value`) bundles that value's files. Any
   other expression (a variable, a condition) bundles the files of every
   value. If the class is only mentioned and never called, the defaults are
   used once.
3. The names in the last rows add their files wherever they appear outside
   those arguments (for example a model passed through a variable).

| Code in your `lib/` | Files it bundles |
|---|---|
| Any use of `AnimalDetector` or `AnimalDetectorCore` | `superanimal_ssdlite_float16.tflite`, `species_classifier_float16.tflite` |
| `enablePose: true` (also when the argument is left out) | no extra file |
| `enablePose: false` | no extra file |
| `poseModel: AnimalPoseModel.rtmpose` (also when the argument is left out), unless `enablePose: false` | `superanimal_rtmpose_s_float16.tflite` |
| `poseModel: AnimalPoseModel.hrnet`, unless `enablePose: false` | `superanimal_hrnet_w32_float16.tflite` |
| `AnimalPoseModel.rtmpose` anywhere else in `lib/` | `superanimal_rtmpose_s_float16.tflite` |
| `AnimalPoseModel.hrnet` anywhere else in `lib/` | `superanimal_hrnet_w32_float16.tflite` |
| `AnimalPoseModel.values` anywhere else in `lib/` | `superanimal_rtmpose_s_float16.tflite`, `superanimal_hrnet_w32_float16.tflite` |

`poseModel:` is only read when `enablePose:` can be true: with
`enablePose: false` no pose model is bundled.

After downloading, `--auto` names the files in the package's folder (or the
`--out` folder) that your code no longer needs, so you can delete them to make
the app smaller. It never deletes anything itself. To bundle less than
`--auto` chooses, use `--models`.

**Checks and retries.** Every download is checked against its SHA-256. A file
that is already in the folder with the right SHA-256 is skipped (`--force`
downloads it again); a file with a wrong SHA-256 is downloaded again. Each
host gets 3 attempts, with waits of 1 s and then 2 s, for network errors,
timeouts (30 s), HTTP 408, 429 and 5xx, and wrong bytes. Any other HTTP status
(for example 403 or 404) moves to the next host at once. The command has no
flags for the attempts or the timeout.

**Exit codes.** `0` when every file is ready; `1` when a file failed, when
there is no `lib/` folder, or when `--auto` found no use; `64` for invalid
arguments (an unknown flag or file name, more than one of `--auto`, `--models`
and `--all`, or an `--out` that names the app's root folder).

**`pubspec.yaml`.** The command adds each folder it wrote to under
`flutter:` `assets:`, unless it is already listed:

```yaml
flutter:
  assets:
    - assets/animal_detection/models/
```

Flutter does not include subfolders of a listed folder, so the folder itself
must be listed. Rebuild the app after running the command: a hot reload does
not add assets. If `--out` names a folder outside the current folder, the
command prints a note and does not edit `pubspec.yaml`.

### Runtime download options

`AnimalModels.download()` and `AnimalModels.bundledThenDownload()` take the same options.
Every one is optional:

```dart
final models = AnimalModels.download(
  hosts: ['https://models.example.com/animal_detection', ...AnimalModels.defaultHosts],
  allowedModels: {'superanimal_hrnet_w32_float16.tflite'},
  cacheDirectory: '/path/to/a/folder/of/its/own',
  attemptsPerHost: 3,
  timeout: const Duration(seconds: 30),
  fetcher: ModelFetcher.platform(),
);
```

| Option | Default | What it does |
|--------|---------|--------------|
| `hosts` | `AnimalModels.defaultHosts` | The hosts to download from, in order. Replaces the default hosts. |
| `allowedModels` | every file | The only files this provider ever downloads. Any other file fails with reason `notAllowed`, without touching the network. A name that is not a file of the package throws `ArgumentError` at once. |
| `cacheDirectory` | the app's data folder | Where downloaded files are stored (see [Where downloads are stored](#where-downloads-are-stored)). Ignored on the web. |
| `attemptsPerHost` | `3` | Attempts at each host before the next one. Must be at least 1. |
| `timeout` | 30 seconds | How long to wait for a host to answer, and for the next part of a file once it is arriving. Must be more than zero. |
| `fetcher` | `ModelFetcher.platform(timeout: timeout)` | Performs every HTTP GET. Replaces the `httpClient` option of earlier versions. |
| `directory`, `bundle` | each file's asset folder, `rootBundle` | `bundledThenDownload` only: where the bundled files are, as in `AnimalModels.bundled()`. |

A bad `attemptsPerHost` or `timeout` throws `ArgumentError` when the provider
is created.

#### hosts

A host is a base URL: the file name is added to it, so
`https://models.example.com/animal_detection` serves
`https://models.example.com/animal_detection/superanimal_hrnet_w32_float16.tflite`. Your own host can carry any
subset of the files: every file is checked against its SHA-256, whichever host
served it. Spread `AnimalModels.defaultHosts` after your own to keep the defaults as
fallbacks.

The default hosts are the package's GitHub release and its Hugging Face mirror.
On the web, GitHub release downloads send no CORS headers, so the web default is
the same files on `raw.githubusercontent.com` at the release tag:

| Platform | `defaultHosts`, in order |
|---|---|
| Android, iOS, macOS, Windows, Linux | `https://github.com/hugocornellier/animal_detection/releases/download/models-v1`<br>`https://huggingface.co/hugocornellier/animal_detection-models/resolve/1c5222e3835ea4a3a5eb41b79adad58bc0473d75` |
| Web | `https://raw.githubusercontent.com/hugocornellier/animal_detection/models-v1/assets/models`<br>`https://huggingface.co/hugocornellier/animal_detection-models/resolve/1c5222e3835ea4a3a5eb41b79adad58bc0473d75` |

Not every file is on Hugging Face: `superanimal_hrnet_w32_float16.tflite`, `superanimal_rtmpose_s_float16.tflite`, `superanimal_ssdlite_float16.tflite` are on GitHub only, and Hugging Face is skipped for them.

A default host's URL in `hosts` stands for its kind (GitHub or Hugging Face),
not for that exact URL: for each file it means that file's own host of that
kind, and on the web the GitHub release URL means the `raw.githubusercontent.com`
one. A file the kind does not carry skips it. Trailing slashes
are ignored and the same URL is tried only once. With `hosts: []` nothing is
downloaded and every file fails with reason `notFound`.

#### Retries

Each host gets `attemptsPerHost` attempts (by default 3, with waits of 1 s and
then 2 s) for network errors, timeouts, HTTP 408, 429 and 5xx, and wrong bytes
(a SHA-256 that does not match, including a file cut short). Any other HTTP
status (for example 403 or 404) moves to the next host at once. When every
host has failed, loading throws an `AnimalModelException` (see [Errors](#errors)).

#### fetcher

On Android, iOS, macOS, Windows and Linux, downloads use `dart:io`'s
`HttpClient`, which follows redirects and uses the `http_proxy`,
`https_proxy` and `no_proxy` environment variables but not the system's proxy
settings. On the web they use the browser's `fetch`. To use your own HTTP stack
(a proxy, authentication headers, a test double), pass a `fetcher:`, a
`ModelFetcher` whose `get(uri)` returns a `ModelFetchResponse` (the status
code, the content length if known, and the body as a byte stream):

```dart
class MyFetcher extends ModelFetcher {
  @override
  Future<ModelFetchResponse> get(Uri uri) async {
    final response = await myHttp.get(uri); // your client
    return ModelFetchResponse(
      statusCode: response.statusCode,
      contentLength: response.contentLength,
      body: response.byteStream,
    );
  }
}

final models = AnimalModels.download(fetcher: MyFetcher());
```

`get` must follow redirects itself and return every status code as it is. It
throws only when there is no answer at all (no network, a DNS or TLS error, a
refused connection). The provider does the retries, the timeout and the
SHA-256 check. To add something to the default fetcher, wrap it:

```dart
class LoggingFetcher extends ModelFetcher {
  final ModelFetcher _inner = ModelFetcher.platform();

  @override
  Future<ModelFetchResponse> get(Uri uri) {
    print('GET $uri');
    return _inner.get(uri);
  }
}
```

### Checking, downloading and removing files

```dart
final models = AnimalModels.download();
final files = AnimalDetector.modelFilesFor(poseModel: AnimalPoseModel.hrnet);

final missing = await models.missing(files); // never uses the network
if (missing.isNotEmpty) {
  await models.download(files, onProgress: (p) {
    print('${p.file} (${p.fileIndex + 1} of ${p.fileCount}): '
        '${(p.fraction * 100).round()}% of all files');
  });
}
final detector = AnimalDetector(poseModel: AnimalPoseModel.hrnet);
await detector.initialize(models: models);

final cached = await models.isAvailable('superanimal_hrnet_w32_float16.tflite');
await models.remove('superanimal_hrnet_w32_float16.tflite'); // one cached file
await models.clearCache(); // this package's own cached model files only
```

| Member | What it does |
|--------|--------------|
| `AnimalDetector.modelFilesFor(...)` | The files a detector configuration needs. Takes the same configuration arguments as the detector. |
| `models.missing(files)` | The files among `files` that are neither bundled nor cached, so loading them would download them (or fail, with `AnimalModels.bundled()`). Never uses the network. Always empty for `AnimalModels.custom()`. |
| `models.download(files, onProgress: ...)` | Downloads and caches the missing files, without loading them into a detector. Every file is checked first: with `AnimalModels.bundled()` a missing file fails with `notBundled`, and a file not in `allowedModels` fails with `notAllowed`, before anything is downloaded. |
| `models.isAvailable(file)` | Whether `file` can be loaded without the network: bundled, or cached with the right SHA-256 (a cached copy with a wrong SHA-256 is deleted). Always true for `AnimalModels.custom()`. |
| `models.remove(file)` | Deletes the cached copy of `file`. Does nothing for `AnimalModels.bundled()` and `AnimalModels.custom()`; bundled files are never removed. |
| `models.clearCache()` | Deletes the cached copies of this package's own model files, and partial downloads of them. Nothing else is ever deleted (another file in a `cacheDirectory:` folder stays). Does nothing for `AnimalModels.bundled()` and `AnimalModels.custom()`. |
| `models.load(file)` | The bytes of `file`, from wherever this provider gets them. Detectors call it; you rarely need to. |
| `AnimalModels.files` | Every model file of the package (`ModelFile`: `name`, `sizeBytes`, `sha256`, `description`, ...). |
| `AnimalModels.defaultHosts` | The default hosts for the current platform (see [hosts](#hosts)). |

Every method throws `ArgumentError` for a name that is not a file of the
package.

`onProgress` receives a `ModelDownloadProgress` while each file arrives:

| Field | Meaning |
|-------|---------|
| `file` | The file being downloaded. |
| `fileIndex` | Its position among the files being downloaded, from 0. |
| `fileCount` | How many files are being downloaded (files already available are not counted). |
| `fileBytes`, `fileTotal` | Bytes of this file received so far, and its size. |
| `bytes`, `totalBytes` | Bytes of all files received so far, and their total size. |
| `fraction` | `bytes / totalBytes`, from 0.0 to 1.0, over all files. |

The last event always has a `fraction` of 1.0 when the download succeeds. When
nothing is missing there is a single event, with `fileCount` 0 and a `fraction`
of 1.0.

### Where downloads are stored

Downloaded files are stored in `<app folder>/<package>/<release tag>/`, here
`<app folder>/animal_detection/models-v1/`, where the app folder is:

| Platform | App folder |
|----------|------------|
| Android | The app's `files` folder (`/data/user/<user>/<application id>/files`), the folder `path_provider`'s `getApplicationSupportDirectory()` returns. |
| iOS | `Library/Application Support` in the app's container, as `getApplicationSupportDirectory()`. |
| macOS | `~/Library/Application Support/<bundle id>` (inside the app's container when it is sandboxed), as `getApplicationSupportDirectory()`. |
| Windows | `%LOCALAPPDATA%\<executable name>` |
| Linux | `$XDG_DATA_HOME/<executable name>`, or `~/.local/share/<executable name>` when `XDG_DATA_HOME` is not set to an absolute path. |
| Web | No folder: the browser's Cache Storage, in a cache named `animal_detection-models-v1`. |

- `cacheDirectory:` wins over all of these on native platforms: every
  downloaded file then goes straight into that folder, with no subfolders.
  It can be any folder of the app: `clearCache()` deletes only this package's
  own model files there (and partial downloads of them), never another file.
- On Android, if the app's folder cannot be found, files go to a folder under
  the temporary folder, and the app's log says so once.
- On the web, if Cache Storage is not available (an insecure origin, some
  private modes) or is full, files are kept in memory until the page is closed.
- If the folder cannot be found or written (for example `LOCALAPPDATA` or
  `HOME` is not set), loading fails with reason `cacheWriteFailed`; pass a
  writable `cacheDirectory:`.
- A file is written to a temporary name and then renamed, so a crash never
  leaves half a file. A cached file is checked against its SHA-256 each time it
  is read; a bad copy is deleted and downloaded again.
- Bundled files are never copied into the cache.

### Errors

Every model loading failure is an `AnimalModelException` (a subclass of
`ModelException`) with:

- `file`: the file that could not be loaded;
- `reason`: a `ModelErrorReason` (table below);
- `attempts`: every attempt in order (the bundle check, the `allowedModels`
  check, then each download), each a `ModelAttempt` with `host` (`GitHub`,
  `Hugging Face`, a host name, `bundle` or `cache`), `uri`, `reason`,
  `statusCode` and `detail`;
- `message`: a first line that sums up every attempt (for example
  `GitHub 3x offline; Hugging Face 3x offline`), then what to do.

```dart
try {
  final detector = AnimalDetector();
  await detector.initialize(models: AnimalModels.download());
} on AnimalModelException catch (e) {
  print('${e.file}: ${e.reason}');
  for (final attempt in e.attempts) {
    print(attempt); // host (url): what went wrong
  }
  print(e.message);
}
```

`AnimalModelException` extends `ModelException`, which this package also exports.
`ModelException`, `ModelErrorReason`, `ModelFile` and the other shared names
come from flutter_litert's model loading library (see
[Model loading types for packages](https://pub.dev/packages/flutter_litert#model-loading-types-for-packages)).
Detection packages built on flutter_litert 4.5.0 or later all export these same
types, so an app that imports two of them needs no import prefix for these
names.

| `reason` | When | What to do |
|----------|------|------------|
| `notBundled` | `AnimalModels.bundled()` and the file is not in the app's assets. | Run the command the message gives (`dart run animal_detection:download_models --models <file>`), check that `pubspec.yaml` lists the folder, and rebuild the app. Or download the file at run time (C or D). |
| `notAllowed` | The file is not in `allowedModels`. Nothing was downloaded. | Add it to `allowedModels`, bundle it, or use a configuration that does not need it. |
| `offline` | No host could be reached at all. | Check that the device is online. Android release builds need the `INTERNET` permission and sandboxed macOS apps the `network.client` entitlement (see [Platform notes](#platform-notes-for-runtime-downloads)). On the web, check that every host sends CORS headers. |
| `timeout` | No host answered in time, or a download stalled for longer than `timeout` (some hosts may have been unreachable). | Check the connection, or pass a longer `timeout:`. |
| `notFound` | Every host answered 404 (or `hosts` had none that carries the file). | Check that each of your hosts serves `<host>/<file>`, or spread `AnimalModels.defaultHosts` into `hosts`. |
| `httpError` | The hosts answered with other errors (such as 403 or 503, or a mix of errors). | Try again later; `attempts` shows each answer. |
| `checksumMismatch` | A host sent bytes that do not match the SHA-256 (a wrong or stale mirror, a captive portal, a file cut short). | Check your own hosts' files; on a public network, sign in to it first. |
| `cacheWriteFailed` | The file was downloaded and verified but could not be stored. | Free some storage, or pass a writable `cacheDirectory:`. |

Other errors:

| Exception | When |
|-----------|------|
| `ArgumentError` | A name that is not a file of the package (in `allowedModels`, `load`, `missing`, `download`, `isAvailable` or `remove`), or `attemptsPerHost` below 1 or a `timeout` that is not positive. |
| `StateError` | `detect()` or `detectFromMat()` called before `initialize()`, or a model or image processing error during detection (the message holds the original error). |

### Platform notes for runtime downloads

These apply to C and D only; bundled models need nothing.

- **Android:** release builds need
  `<uses-permission android:name="android.permission.INTERNET"/>` in
  `android/app/src/main/AndroidManifest.xml` (debug builds have it already).
- **macOS:** a sandboxed app needs
  `<key>com.apple.security.network.client</key><true/>` in both
  `macos/Runner/DebugProfile.entitlements` and `macos/Runner/Release.entitlements`.
- **iOS, Linux, Windows:** nothing to add.
- **Web:** the detector uses OpenCV through FFI and does not run on the web.
  The model loading API does: there, hosts must send CORS headers. The web
  default hosts (`raw.githubusercontent.com` and Hugging Face) do; GitHub
  release downloads do not.

Without network access a download fails with reason `offline` (or `timeout`).
Bundle the models (A or B) for apps that must work offline.

### No extra dependencies

Model loading adds no packages to your app: no `http`, no `crypto` and no
`path_provider`. The SHA-256 check is built in, downloads use `dart:io`'s
`HttpClient` (the browser's `fetch` on the web), and the cache folder is found
without a plugin. `download_models` is plain Dart and runs with the Flutter SDK
alone.

### Using several detection packages together

[cat_detection](https://pub.dev/packages/cat_detection) and
[dog_detection](https://pub.dev/packages/dog_detection) run four files of
animal_detection (`superanimal_ssdlite_float16.tflite`,
`species_classifier_float16.tflite` and the two pose models). They keep them in
animal_detection's own folder, so an app that uses animal_detection with
cat_detection or dog_detection bundles and downloads them only once:

| Files | Bundled in | Downloaded to |
|-------|------------|---------------|
| `superanimal_*.tflite`, `species_classifier_float16.tflite` | `assets/animal_detection/models/` | the `animal_detection` cache |

- `dart run animal_detection:download_models`,
  `dart run cat_detection:download_models` and
  `dart run dog_detection:download_models` all write these files to
  `assets/animal_detection/models/`. A file that is already there with the
  right SHA-256 is skipped, whichever command put it there.
- Runtime downloads (C and D) are cached per owner package: a file downloaded
  by `AnimalModels.download()` is the one `CatModels.download()` and
  `DogModels.download()` find, and `remove` on one is seen by the others.
  `AnimalModels.download().clearCache()` deletes them (they are its own
  files); `clearCache()` of cat_detection or dog_detection leaves them
  alone. A `cacheDirectory:` is the exception: it holds only the files
  downloaded through the provider it was given to.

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

HRNet's weights are 57.3 MB. Bundle it (A or B) or download it when the user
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

- Dart 3.10+ and Flutter 3.47.5+ (`dartcv4 2.3.3` needs `meta 1.19.0`, which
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
`CameraImage.format.raw`, so the same call works with camera_desktop 1.x,
2.x and 3.x. Pass `isBgra` only to override it.

For lower-level integrations, use `prepareCameraFrame(...)` followed by
`detectFromCameraFrame(...)`.

## Background Isolates

`AnimalDetector` already runs inference in its own isolate. To build the
pipeline yourself in a background isolate, load the bytes on the main isolate
(for example with `AnimalModels.bundled().load(file)` or
`AnimalModels.download().load(file)`) and use `initializeFromBuffers`:

```dart
await detector.initializeFromBuffers(
  bodyDetectorBytes: bodyModelBytes,
  classifierBytes: classifierModelBytes,
  speciesMappingJson: speciesMappingJsonString,
  poseModelBytes: poseModelBytes,   // optional
);
```

## Model Cache Management

See [Checking, downloading and removing files](#checking-downloading-and-removing-files)
and [Where downloads are stored](#where-downloads-are-stored).

## Error Handling

Model loading errors are described in [Errors](#errors).

If no animals are detected, `detect()` returns an empty list.

Every error during detection is thrown as a `StateError`, so an empty list
never hides a failed model or an unusable image. That includes bytes that cannot
be decoded and images that are too small or too thin (a side under 2 pixels, or
one side over 400 times the other). In a loop over many images or camera frames, catch
it per image: the detector stays usable for the next one.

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
release) are format conversions of the Mathis Laboratory's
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

`species_classifier_float16.tflite` is BSD-3-Clause via torchvision (see
[`LICENSES/BSD-3-Clause-torchvision.txt`](LICENSES/BSD-3-Clause-torchvision.txt)).
torchvision notes that pretrained weights may carry terms from their training
data (ImageNet); check your use. `species_mapping.json` is this package's own
work under Apache 2.0.

## Example

The [sample code](https://pub.dev/packages/animal_detection/example) includes
matching live-camera, still-image, and video-file demos. All three paint body
boxes, species labels, and 24-point pose keypoints; video output uses temporal
smoothing and can be replayed in the app.
