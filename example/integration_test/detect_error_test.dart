// A model error during detect() must reach the caller. It used to come back as
// an empty list, which looks the same as "nothing in this picture".

import 'package:animal_detection/animal_detection.dart';
// ignore: implementation_imports
import 'package:animal_detection/src/animal_detector_core.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

class _FailingCore extends AnimalDetectorCore {
  _FailingCore() : super(enablePose: false);

  @override
  Future<List<Animal>> detectFromMat(
    cv.Mat image, {
    required int imageWidth,
    required int imageHeight,
  }) async => throw StateError('the model failed');
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('detect() reports a model error, not "no animals"', (_) async {
    final photo = await rootBundle.load('integration_test/test_images/cat.jpg');
    final core = _FailingCore();
    await core.initialize(useIsolateInterpreter: false);
    addTearDown(core.dispose);

    await expectLater(
      core.detect(photo.buffer.asUint8List()),
      throwsA(
        isA<StateError>().having(
          (e) => e.message,
          'message',
          'the model failed',
        ),
      ),
    );
    // Bytes that are no image still mean "no animals".
    expect(await core.detect(Uint8List.fromList([0, 1, 2, 3])), isEmpty);
  });
}
