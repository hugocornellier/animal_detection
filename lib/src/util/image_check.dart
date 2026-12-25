import 'dart:math' as math;
import 'dart:typed_data';

import 'package:opencv_dart/opencv_dart.dart' as cv;

/// Shortest side, in pixels, of an image the detector accepts.
const int _minSide = 2;

/// How many times longer than its short side an image may be. A thinner image
/// shrinks to a side of zero pixels at the models' input sizes, and OpenCV
/// cannot resize to that.
const int _maxAspect = 400;

/// Whether an image or crop of this size can be resized for the models.
bool isUsableImageSize(int width, int height) {
  final short = math.min(width, height);
  return short >= _minSide && math.max(width, height) <= short * _maxAspect;
}

/// Throws a [StateError] when an image of this size cannot be used.
///
/// Call it before OpenCV sees the image. An error inside OpenCV is not always
/// catchable: on some Linux systems it ends the app.
void checkImageSize(int width, int height) {
  if (isUsableImageSize(width, height)) return;
  throw StateError(
    'The image is too small or too thin: $width x $height pixels. Each side '
    'must be at least $_minSide pixels, and the long side at most $_maxAspect '
    'times the short side.',
  );
}

/// Decodes [bytes] into a BGR image that the caller must dispose.
///
/// Throws a [StateError] when they are empty or not an image.
cv.Mat decodeImage(Uint8List bytes) {
  if (bytes.isNotEmpty) {
    try {
      final mat = cv.imdecode(bytes, cv.IMREAD_COLOR);
      if (!mat.isEmpty) return mat;
      mat.dispose();
    } on cv.CvException catch (_) {
      // Reported below, like any other bytes that are not an image.
    }
  }
  throw StateError('The image could not be decoded (${bytes.length} bytes).');
}
