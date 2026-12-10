# model_loading_web

Web test harness for animal_detection's model loading. The example app uses
FFI (OpenCV, LiteRT) and cannot run on the web, so this app imports only the
model-loading library and checks, in a real browser, every mode and error
that the native integration test checks, plus that the default web hosts
(raw.githubusercontent.com and Hugging Face) send CORS headers.

```sh
dart run animal_detection:download_models --models superanimal_ssdlite_float16.tflite
chromedriver --port=4444 &
flutter drive --profile --driver=test_driver/integration_test.dart \
  --target=integration_test/model_loading_web_test.dart \
  -d web-server --browser-name=chrome
```

It is excluded from the published package (.pubignore).
