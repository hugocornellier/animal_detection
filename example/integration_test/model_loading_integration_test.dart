// Generated from the shared model-loading core's integration_test_template.dart
// by gen_wrapper.py --integration-test, then adapted by hand: fill in the
// three HOOK functions below with the package's real detection call.
//
// Run it like the package's other integration tests, for example
//   flutter test integration_test/model_loading_integration_test.dart -d macos
// and on the web with flutter drive and a chromedriver matching Chrome (or,
// without one, `flutter run -d chrome --web-browser-flag=--headless=new
// --target integration_test/model_loading_integration_test.dart`, which
// prints the results). The example app must first run
// `dart run animal_detection:download_models --all` and list the folder
// `assets/animal_detection/models/` under `flutter: assets:` (mode A).

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:integration_test/integration_test.dart';
import 'package:animal_detection/animal_detection.dart';

/// The type of every `loadModelBytes` parameter of the package.
typedef LoadModelBytes = Future<Uint8List> Function(String modelFileName);

/// A model file the standard detection loads. Downloaded at runtime in
/// modes C and D, so it must be in the repository (served on the web).
const String testFile = 'superanimal_ssdlite_float16.tflite';

/// A second model file, also in the repository.
const String otherFile = 'species_classifier_float16.tflite';

/// A file published only as a release asset ('' when there is none). On the
/// web the default downloader must refuse it with a clear message.
const String releaseOnlyFile = 'superanimal_hrnet_w32_float16.tflite';

/// HOOK: the model files the example app bundles in mode A. Keep it equal
/// to what the CI step `download_models --all` writes.
final List<String> bundledModels = AnimalModelDownloader.modelFiles;

/// The sample image the existing integration tests use.
const String _sampleImage = 'integration_test/test_images/cat.jpg';

/// HOOK: runs the package's standard detection on its standard sample
/// image with [loadModelBytes] (null: the package's default, the shared
/// runtime downloader) and returns a result [expectEquivalent] can compare.
///
/// The default pipeline: body detector, species classifier and RTMPose on
/// `cat.jpg`, on the CPU (as species_test.dart runs it) so every mode is
/// compared on the same backend.
Future<Object?> runDetection(LoadModelBytes? loadModelBytes) async {
  final detector = AnimalDetector(
    enablePose: true,
    poseModel: AnimalPoseModel.rtmpose,
    performanceConfig: PerformanceConfig.disabled,
  );
  await detector.initialize(loadModelBytes: loadModelBytes);
  try {
    final data = await rootBundle.load(_sampleImage);
    return await detector.detect(data.buffer.asUint8List());
  } finally {
    await detector.dispose();
  }
}

/// HOOK: the models [runDetection] loads; mode B bundles exactly these.
final Set<String> detectionModels = AnimalDetector.modelFilesFor(
  poseModel: AnimalPoseModel.rtmpose,
).toSet();

/// HOOK: fails unless [actual] and [expected] are the same detection
/// result, within the tolerances of the package's existing tests.
///
/// The same model bytes on the same backend give the same result, so the
/// tolerances only absorb float rounding: 0.5 px for boxes and keypoints,
/// 1e-3 for scores.
void expectEquivalent(Object? actual, Object? expected, String mode) {
  expect(actual, isA<List<Animal>>(), reason: mode);
  expect(expected, isA<List<Animal>>(), reason: '$mode: no mode A result');
  final a = actual! as List<Animal>;
  final e = expected! as List<Animal>;
  expect(a.length, e.length, reason: '$mode: detection count');
  for (var i = 0; i < a.length; i++) {
    final why = '$mode: animal $i';
    expect(a[i].species, e[i].species, reason: '$why species');
    expect(a[i].breed, e[i].breed, reason: '$why breed');
    expect(a[i].score, closeTo(e[i].score, 1e-3), reason: '$why score');
    final ab = a[i].boundingBox;
    final eb = e[i].boundingBox;
    expect(ab.left, closeTo(eb.left, 0.5), reason: '$why left');
    expect(ab.top, closeTo(eb.top, 0.5), reason: '$why top');
    expect(ab.right, closeTo(eb.right, 0.5), reason: '$why right');
    expect(ab.bottom, closeTo(eb.bottom, 0.5), reason: '$why bottom');
    final ap = a[i].pose?.landmarks ?? const [];
    final ep = e[i].pose?.landmarks ?? const [];
    expect(ap.length, ep.length, reason: '$why keypoint count');
    for (var k = 0; k < ap.length; k++) {
      expect(ap[k].x, closeTo(ep[k].x, 0.5), reason: '$why keypoint $k x');
      expect(ap[k].y, closeTo(ep[k].y, 0.5), reason: '$why keypoint $k y');
    }
  }
}

/// HOOK: fails unless [result] matches the expectations the package's
/// existing integration tests hold for the standard sample image (face
/// count, box positions, landmark tolerances, ...).
///
/// species_test.dart expects at least one detection on `cat.jpg`; with pose
/// on, each animal carries the 24 SuperAnimal body keypoints inside the image.
void expectBaseline(Object? result) {
  expect(result, isA<List<Animal>>());
  final animals = result! as List<Animal>;
  expect(animals, isNotEmpty, reason: 'cat.jpg: at least one animal');
  for (final animal in animals) {
    expect(animal.score, greaterThanOrEqualTo(0.5));
    final box = animal.boundingBox;
    expect(box.right, greaterThan(box.left));
    expect(box.bottom, greaterThan(box.top));
    expect(animal.pose, isNotNull);
    expect(animal.pose!.landmarks, hasLength(24));
  }
}

const Duration _noHang = Duration(minutes: 3);

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  Object? bundledResult;

  group('A: every model bundled at build time', () {
    test('each bundled file loads and matches its SHA-256', () async {
      final loader = AnimalModelAssetLoader(verifyChecksum: true);
      for (final name in bundledModels) {
        final bytes = await loader(name).timeout(_noHang);
        expect(bytes, isNotEmpty, reason: name);
      }
    });

    test('detection works with the asset loader', () async {
      bundledResult = await runDetection(
        AnimalModelAssetLoader().call,
      ).timeout(_noHang);
      expectBaseline(bundledResult);
    });
  });

  group('B: chosen models bundled, the others absent', () {
    test('detection works with only its own models bundled', () async {
      final bundle = _SubsetBundle(detectionModels);
      final result = await runDetection(
        AnimalModelAssetLoader(bundle: bundle).call,
      ).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'B');
      expect(bundle.served, isNotEmpty);
    });

    test('an absent model throws the clear exception, no hang', () async {
      final loader = AnimalModelAssetLoader(
        bundle: _SubsetBundle(detectionModels),
      );
      final absent = AnimalModelDownloader.modelFiles.firstWhere(
        (name) => !detectionModels.contains(name),
      );
      await _expectMessage(loader(absent), [
        'dart run animal_detection:download_models --models $absent',
        '- assets/animal_detection/models/$absent',
      ]);
    });

    test('the real asset bundle reports a missing file clearly', () async {
      final loader = AnimalModelAssetLoader(
        directory: 'assets/animal_detection/not_bundled',
      );
      await _expectMessage(loader(testFile), [
        'no asset "assets/animal_detection/not_bundled/$testFile"',
        '--out assets/animal_detection/not_bundled',
      ]);
    });
  });

  group('C: chosen models downloaded at runtime', () {
    setUp(() => AnimalModelDownloader().clearCache());
    tearDown(() => AnimalModelDownloader().clearCache());

    test('lazy first use, prefetch, cache, remove and clearCache', () async {
      final events = <String, int>{};
      final client = _CountingClient();
      addTearDown(client.close);
      final downloader = AnimalModelDownloader(
        httpClient: client,
        onProgress: (name, received, total) =>
            events[name] = (events[name] ?? 0) + 1,
      );
      expect(await downloader.isCached(testFile), isFalse);
      expect(await downloader.isCached(otherFile), isFalse);

      // Lazily, at first use.
      final first = await downloader(testFile).timeout(_noHang);
      expect(first, isNotEmpty);
      expect(events[testFile], greaterThan(0));
      expect(await downloader.isCached(testFile), isTrue);

      // Whenever the app decides.
      await downloader.prefetch([otherFile]).timeout(_noHang);
      expect(events[otherFile], greaterThan(0));
      expect(await downloader.isCached(otherFile), isTrue);
      final requests = client.requests;

      // Served from the cache: a client that throws is never used.
      final offline = AnimalModelDownloader(httpClient: _ThrowingClient());
      expect(await offline(testFile), first);
      expect(await offline(otherFile), isNotEmpty);
      expect(client.requests, requests);

      await downloader.remove(testFile);
      expect(await downloader.isCached(testFile), isFalse);
      expect(await downloader.isCached(otherFile), isTrue);
      await downloader.clearCache();
      expect(await downloader.isCached(otherFile), isFalse);
    });

    test('detection works with the downloader into a fresh cache', () async {
      final result = await runDetection(
        AnimalModelDownloader().call,
      ).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'C');
    });

    test('detection works with the default (no loadModelBytes)', () async {
      final result = await runDetection(null).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'default');
    });
  });

  group('D: bundled, downloaded and excluded together', () {
    setUp(() => AnimalModelDownloader().clearCache());
    tearDown(() => AnimalModelDownloader().clearCache());

    test('one bundled, one downloaded, one excluded', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      final excluded = AnimalModelDownloader.modelFiles
          .where((name) => name != testFile && name != otherFile)
          .firstOrNull;
      final bundle = _SubsetBundle({testFile});
      final loader = AnimalModelAssetLoader(
        bundle: bundle,
        fallback: AnimalModelDownloader(
          httpClient: client,
          allowedModels: {otherFile},
        ).call,
      );

      expect(await loader(testFile), isNotEmpty);
      expect(client.requests, 0, reason: 'bundled: no download');

      expect(await loader(otherFile).timeout(_noHang), isNotEmpty);
      expect(client.requests, greaterThan(0), reason: 'downloaded');

      final before = client.requests;
      if (excluded != null) {
        await _expectMessage(loader(excluded), [
          'excluded by this app\'s configuration',
        ]);
      } else {
        // Only two model files: exclude the first one in a second setup.
        final strict = AnimalModelAssetLoader(
          bundle: _SubsetBundle(const {}),
          fallback: AnimalModelDownloader(
            httpClient: client,
            allowedModels: {otherFile},
          ).call,
        );
        await _expectMessage(strict(testFile), [
          'excluded by this app\'s configuration',
        ]);
      }
      expect(client.requests, before, reason: 'excluded: no network');
    });
  });

  group('custom loadModelBytes', () {
    test('detection uses exactly the bytes the app supplies', () async {
      final requested = <String>[];
      final assets = AnimalModelAssetLoader();
      Future<Uint8List> custom(String name) {
        requested.add(name);
        return assets(name);
      }

      final result = await runDetection(custom).timeout(_noHang);
      expectEquivalent(result, bundledResult, 'custom');
      expect(requested.toSet(), containsAll(detectionModels));
    });

    test('a failing custom loader surfaces its error', () async {
      Future<Uint8List> broken(String name) =>
          Future.error(StateError('custom loader failed for $name'));
      await expectLater(
        runDetection(broken).timeout(_noHang),
        throwsA(predicate((Object e) => '$e'.contains('custom loader failed'))),
      );
    });
  });

  group('web', () {
    test('a release-only file fails with the clear web message', () async {
      final client = _CountingClient();
      addTearDown(client.close);
      await _expectMessage(
        AnimalModelDownloader(httpClient: client)(releaseOnlyFile),
        ['CORS', '--models $releaseOnlyFile'],
      );
      expect(client.requests, 0);
    }, skip: !kIsWeb || releaseOnlyFile.isEmpty);
  });
}

/// Expects [future] to throw a [AnimalModelDownloadException] whose
/// text contains every string in [fragments], without hanging.
Future<void> _expectMessage(
  Future<Object?> future,
  List<String> fragments,
) async {
  final Object? error = await future
      .timeout(_noHang)
      .then<Object?>((_) => null, onError: (Object e) => e);
  expect(error, isA<AnimalModelDownloadException>());
  for (final fragment in fragments) {
    expect('$error', contains(fragment));
  }
}

/// The app's real asset bundle, limited to [models] of the default asset
/// folder: other model files behave as if they were not bundled.
class _SubsetBundle extends CachingAssetBundle {
  _SubsetBundle(this.models);

  final Set<String> models;
  final List<String> served = [];

  @override
  Future<ByteData> load(String key) {
    const folder = 'assets/animal_detection/models/';
    final name = key.startsWith(folder) ? key.substring(folder.length) : '';
    if (!models.contains(name)) {
      return Future.error(FlutterError('Unable to load asset: "$key".'));
    }
    served.add(name);
    return rootBundle.load(key);
  }
}

/// A real HTTP client that counts the requests it sends.
class _CountingClient extends http.BaseClient {
  final http.Client _inner = http.Client();
  int requests = 0;

  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) {
    requests++;
    return _inner.send(request);
  }

  @override
  void close() => _inner.close();
}

/// A client that fails every request, to prove a load used no network.
class _ThrowingClient extends http.BaseClient {
  @override
  Future<http.StreamedResponse> send(http.BaseRequest request) =>
      throw StateError('network used for ${request.url}');
}
