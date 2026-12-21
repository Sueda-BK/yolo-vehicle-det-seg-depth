<div align="center">
<img width="1200" height="475" alt="GHBanner" src="https://ai.google.dev/static/site-assets/images/share-ais-513315318.png" />
</div>

# Run and deploy your AI Studio app

This contains everything you need to run your app locally.

View your app in AI Studio: https://ai.studio/apps/6aafaef3-10cf-42b2-b4fa-3433fde4d964

## Run Locally

**Prerequisites:**  [Android Studio](https://developer.android.com/studio)


1. Open Android Studio
2. Select **Open** and choose the directory containing this project
3. Allow Android Studio to fix any incompatibilities as it imports the project.
4. Create a file named `.env` in the project directory and set `GEMINI_API_KEY` in that file to your Gemini API key (see `.env.example` for an example)
5. Remove this line from the app's `build.gradle.kts` file: `signingConfig = signingConfigs.getByName("debugConfig")`
6. Run the app on an emulator or physical device
7. If you have already published your app in AI Studio, please [request upload key reset](https://support.google.com/googleplay/android-developer/answer/9842756#zippy=%2Crequest-an-upload-key-reset) in Google Play Console.


---

## Araç Analiz AI Suite — bu sürümdeki değişiklikler

**Modeller (`app/src/main/assets/models/`)** — ayrıntı: `models/README.txt`
- `vehicle_detection.tflite` (last.tflite): 13 sınıflı tespit, `[1,17,8400]`
- `car_parts_yolo26_seg.tflite` (best.tflite, YOLO26m-seg): 0 car, 1 wheel, 2 front_windscreen; `[1,39,8400]` + `[1,32,160,160]`
- `yolo26m_depth_best_640_fp32.tflite`: `[1,3,640,640]` → `[1,1,640,640]` metre (SHA-256 oturum açılırken doğrulanır)
- Eski 80 sınıflı COCO örneği çıkarıldı; aynı adla eklenirse metadata denetimi reddeder.

**Mimari**
- `core/model`: profiller (`ModelProfiles.kt`), gömülü metadata okuyucu (`TfliteMetadata.kt`), doğrulayıcı (`ModelValidation.kt`), mod oturumları (`ModeSessions.kt`), `LiteRtRunner` (CPU, model başına 2 iş parçacığı).
- `core/session`: çalıştırıcı başına ayrı çıkarım kilidi, kısa yaşam döngüsü kilidi, tam bir kez kapatma.
- `core/analysis`: ortak `BaseAnalysisViewModel`, `AnalysisEngine` (Depth'te segmentasyon + derinlik aynı karede `async(Dispatchers.Default)` ile paralel).
- `core/yolo`, `core/geometry`, `core/depth`: YOLO çözümleme, letterbox/dönüşümler, maske konturları, ölçüm, araç seçimi ve takibi.
- `core/render/OverlayPainter.kt`: ekran, PNG ve MP4 için tek çizim katmanı.
- `core/recording`: `ProcessedVideoRecorder` (MediaCodec H.264) + `Mp4Writer` (API 24–25 dahil SAF hedefine doğrudan yazar).
- Her modda yalnızca **Fotoğraf yükle**, **Fotoğraf çek**, **Canlı kamera**. Galeri videosu ve GT ekranına erişim kaldırıldı (`DepthGtEvaluationScreen.kt` arşiv olarak korunur).
- Gizlilik: otomatik kalıcı geçmiş yok (yalnızca RAM), yedekleme kapalı, ağ izni yok. Kalıcı çıktı yalnızca kullanıcının seçtiği hedefe yazılan PNG/MP4.

**Testler**
- Birim testleri: `app/src/test/java/com/example/vehicle_vision_ai/` (saf Kotlin; Android gerektirmez).
- Enstrümantasyon: `app/src/androidTest/java/com/example/ModelAssetsInstrumentedTest.kt` (emülatörde gerçek modellerle).

```
./gradlew :app:assembleDebug :app:testDebugUnitTest :app:lintDebug
./gradlew :app:connectedDebugAndroidTest   # emülatör açıkken
```
