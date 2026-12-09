import 'types.dart';

/// SuperAnimal SSDLite body detector.
const String animalBodyDetectorModelFile = 'superanimal_ssdlite_float16.tflite';

/// Species classifier.
const String animalSpeciesClassifierModelFile =
    'species_classifier_float16.tflite';

/// SuperAnimal RTMPose-S body pose model ([AnimalPoseModel.rtmpose]).
const String animalRtmposeModelFile = 'superanimal_rtmpose_s_float16.tflite';

/// SuperAnimal HRNet-W32 body pose model ([AnimalPoseModel.hrnet]).
const String animalHrnetModelFile = 'superanimal_hrnet_w32_float16.tflite';

/// Species mapping data file, still bundled as a package asset.
const String animalSpeciesMappingAsset =
    'packages/animal_detection/assets/models/species_mapping.json';

/// File name of the pose model for [model].
String animalPoseModelFile(AnimalPoseModel model) => switch (model) {
  AnimalPoseModel.rtmpose => animalRtmposeModelFile,
  AnimalPoseModel.hrnet => animalHrnetModelFile,
};

/// Model files a pipeline with these settings loads, in load order:
/// body detector, species classifier, then the pose model when [enablePose].
List<String> animalModelFilesFor({
  AnimalPoseModel poseModel = AnimalPoseModel.rtmpose,
  bool enablePose = true,
}) => [
  animalBodyDetectorModelFile,
  animalSpeciesClassifierModelFile,
  if (enablePose) animalPoseModelFile(poseModel),
];
