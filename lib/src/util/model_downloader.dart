import 'dart:typed_data';

import '../animal_model_files.dart';
import '../model_loading/animal_detection_model_downloader.dart';

/// Downloads and caches the HRNet body pose model.
///
/// Since 5.0.0 this is a thin wrapper over [AnimalModelDownloader]: the model
/// comes from the `models-v1` release, is checked against its SHA-256 and is
/// kept in the shared model cache. The old `v0.0.1-models` cache folder is no
/// longer read.
@Deprecated(
  'Use AnimalModelDownloader: call(), prefetch(), isCached(), remove() and '
  'clearCache(). Removed in a future major.',
)
class ModelDownloader {
  ModelDownloader._();

  /// File name of the HRNet pose model.
  static const String modelHrnet = animalHrnetModelFile;

  /// Downloads the HRNet model if not cached, returning the raw bytes.
  ///
  /// [onProgress] receives (bytesReceived, totalBytes); totalBytes is -1 when
  /// the server does not send a length.
  static Future<Uint8List> getHrnetModel({
    void Function(int received, int total)? onProgress,
  }) => onProgress == null
      ? defaultModelDownloader(modelHrnet)
      : AnimalModelDownloader(
          onProgress: (_, received, total) => onProgress(received, total ?? -1),
        ).call(modelHrnet);

  /// Returns true if the HRNet model is already cached locally.
  static Future<bool> isHrnetCached() =>
      defaultModelDownloader.isCached(modelHrnet);

  /// Deletes all cached models of animal_detection.
  static Future<void> clearCache() => defaultModelDownloader.clearCache();
}
