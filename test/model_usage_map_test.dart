// The usage map that `download_models --auto` reads must pick exactly the
// files each detector configuration loads (AnimalDetector.modelFilesFor).

import 'package:animal_detection/src/animal_model_files.dart';
import 'package:animal_detection/src/model_loading/animal_detection_model_manifest.dart';
import 'package:animal_detection/src/model_loading/core/model_usage_scanner.dart';
import 'package:animal_detection/src/types.dart';
import 'package:flutter_test/flutter_test.dart';

List<String> _sorted(Iterable<String> files) => files.toList()..sort();

List<String> _scan(String source) {
  final scan = scanModelUsage(animalDetectionModelManifest, {
    'lib/main.dart': source,
  });
  expect(scan.used, isTrue, reason: source);
  return _sorted(scan.files);
}

void main() {
  for (final trigger in ['AnimalDetector', 'AnimalDetectorCore']) {
    for (final enablePose in [true, false]) {
      for (final pose in AnimalPoseModel.values) {
        final source =
            'final d = $trigger(enablePose: $enablePose, '
            'poseModel: AnimalPoseModel.${pose.name});';
        test(source, () {
          expect(
            _scan(source),
            _sorted(
              animalModelFilesFor(poseModel: pose, enablePose: enablePose),
            ),
          );
        });
      }
    }

    test('$trigger() with the defaults', () {
      expect(_scan('final d = $trigger();'), _sorted(animalModelFilesFor()));
    });
  }

  test('the enum shorthand is read as a constant', () {
    expect(
      _scan('final d = AnimalDetector(poseModel: .hrnet);'),
      _sorted(animalModelFilesFor(poseModel: AnimalPoseModel.hrnet)),
    );
  });

  test('a non-constant choice takes every file it could need', () {
    final scan = scanModelUsage(animalDetectionModelManifest, {
      'lib/main.dart': 'final d = AnimalDetector(poseModel: chosen);',
    });
    expect(
      _sorted(scan.files),
      _sorted({
        for (final pose in AnimalPoseModel.values)
          ...animalModelFilesFor(poseModel: pose),
      }),
    );
    expect(scan.reasons.join('\n'), contains('is not a constant'));
  });

  test('every model file of the manifest is reachable from the map', () {
    final all = _sorted({
      for (final pose in AnimalPoseModel.values)
        ...animalModelFilesFor(poseModel: pose),
    });
    expect(_sorted(animalDetectionModelManifest.files.map((f) => f.name)), all);
  });
}
