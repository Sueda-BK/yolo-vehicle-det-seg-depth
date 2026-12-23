# 🚗 Araç Analiz AI Suite

**Çevrimdışı, cihaz içinde çalışan üç modelli araç görüntü analizi uygulaması (Android)**

Nesne tespiti • Örnek segmentasyonu • Metrik derinlik tahmini

| | |
| :--- | :--- |
| **Üniversite / Bölüm** | Ostim Teknik Üniversitesi • Bilgisayar Mühendisliği |
| **Ders** | BİL 403 (1) – Mobil Sistemlerde Uygulama Geliştirme |
| **Öğretim Görevlisi** | Öğr. Gör. Cengizhan Dumlu |
| **Platform** | Android 7.0+ (API 24) • hedef API 36 |
| **Dil** | Kotlin • Jetpack Compose |

### 👥 Ekip

| Ad Soyad | Öğrenci No | Sorumlu olduğu modül |
| :--- | :---: | :--- |
| Nozima Nodirjonova | 230206921 | Nesne tespiti (YOLOv8m) |
| Süeda Berra Kuru | 230206026 | Segmentasyon (YOLO26m-seg) |
| İrem Gürsoy | 230206018 | Metrik derinlik (YOLO26m-Depth) |

---

## 📑 İçindekiler

1. [Proje hakkında](#-proje-hakkında)
2. [Özellikler](#-özellikler)
3. [Kullanılan teknolojiler](#-kullanılan-teknolojiler)
4. [Yapay zekâ modelleri](#-yapay-zekâ-modelleri)
5. [Mimari](#-mimari)
6. [Kurulum ve çalıştırma](#-kurulum-ve-çalıştırma)
7. [Kullanım](#-kullanım)
8. [Proje yapısı](#-proje-yapısı)
9. [Testler](#-testler)
10. [Gizlilik ve güvenlik](#-gizlilik-ve-güvenlik)
11. [Bilinen kısıtlar ve gelecek çalışmalar](#-bilinen-kısıtlar-ve-gelecek-çalışmalar)
12. [Lisans](#-lisans)

---

## 📌 Proje hakkında

**Araç Analiz AI Suite**, bir araç görüntüsünü üç farklı yapay zekâ modeliyle analiz eden bir Android uygulamasıdır. Üç model de **telefonun kendi işlemcisinde** çalışır. Bu yüzden internet bağlantısı, sunucu veya hesap gerekmez.

**Çözdüğü problem:** Araç görüntüsü analiz eden çözümlerin çoğu görüntüyü bir sunucuya gönderir. Bu yaklaşım internet gerektirir, gecikmeye yol açar ve plaka ya da yüz gibi kişisel verileri cihazın dışına çıkarır. Bu uygulamada görüntü telefondan hiç çıkmaz.

**Hedef kitle ve kullanım alanları:**
- Ekspertiz ve hasar inceleme: aracın dış parçalarını hızlıca işaretlemek
- Sürücü destek sistemleri üzerine araştırma: kameradan araca tahmini uzaklığı ölçmek
- Mobil yapay zekâ eğitimi: birden fazla modelin cihazda birlikte çalıştığı uçtan uca bir örnek
- Verinin cihazdan çıkmaması gereken sahalar

---

## ✨ Özellikler

| Mod | Ne yapar? | Girdi |
| :--- | :--- | :--- |
| **Object Detection** | Aracın 13 dış parçasını (kapı, far, ayna, tekerlek, stop lambası…) kutu ve güven skoruyla bulur | Fotoğraf yükle • Fotoğraf çek • Canlı kamera |
| **Segmentation** | Aracı, tekerlekleri ve ön camı piksel düzeyinde maskeler | Fotoğraf yükle • Fotoğraf çek • Canlı kamera |
| **Depth** | Her pikselin kameraya uzaklığını metre olarak tahmin eder; dokunulan aracın **en yakın görünür noktasını** ve uzaklığını gösterir | Fotoğraf yükle • Fotoğraf çek • Canlı kamera |

Tüm modlarda ortak olanlar:
- 📷 **Fotoğraf yükleme:** Photo Picker veya "Dosyalardan seç" ile
- 🎥 **Canlı analiz:** Akıcı önizleme, ekranda FPS ve işlem süresi göstergesi. Analizler arasında işaretler hareket takibiyle aracın üzerinde tutulur.
- ⏺️ **İşlenmiş video kaydı:** Canlı analiz, çizimleriyle birlikte H.264 MP4 olarak kaydedilir.
- 💾 **Dışa aktarma:** Sonuç PNG olarak, kullanıcının seçtiği konuma kaydedilir.
- 🎚️ **Ayarlar:** Araç sınıfı için ayrı güven eşiği (0,30–0,95). Maske, kenar çizgisi, etiket ve lejant açılıp kapatılabilir. Derinlikte otomatik ya da sabit renk aralığı seçilebilir.
- 🕘 **Oturum geçmişi:** Yalnızca bellekte (RAM) tutulur, uygulama kapanınca silinir.

---

## 🛠 Kullanılan teknolojiler

| Alan | Teknoloji | Sürüm |
| :--- | :--- | :--- |
| Dil | Kotlin | 2.4.21 |
| Derleme | Android Gradle Plugin / Gradle | 9.1.1 / 9.3.1 |
| Arayüz | Jetpack Compose + Material 3 | BOM 2024.09.00 |
| Gezinme | Navigation Compose | 2.8.9 |
| Durum yönetimi | ViewModel + StateFlow (Lifecycle) | 2.8.7 |
| Eşzamanlılık | Kotlin Coroutines | — |
| Kamera | CameraX (core, camera2, lifecycle, view) | 1.5.0 |
| Model çalıştırma | LiteRT (TensorFlow Lite) | 1.4.0 |
| Video kodlama | MediaCodec (H.264) + kendi yazdığımız MP4 yazıcı | — |
| Dosya erişimi | Photo Picker + Storage Access Framework (SAF) | — |
| Model eğitimi | Ultralytics YOLO, Google Colab (Tesla T4) | — |

---

## 🧠 Yapay zekâ modelleri

Modeller `app/src/main/assets/models/` klasöründe, APK'nın içinde gelir. Hepsi FP32 formatındadır ve `[1,3,640,640]` boyutunda RGB girdi alır.

| Model dosyası | Görev | Mimari | Sonuç |
| :--- | :--- | :--- | :--- |
| `vehicle_detection.tflite` | Nesne tespiti, 13 sınıf | YOLOv8m | mAP@50 **%98,4** • mAP@50-95 **%89,3** • P **%97,7** • R **%95,8** |
| `car_parts_yolo26_seg.tflite` | Segmentasyon: car, wheel, front_windscreen | YOLO26m-seg | Mask mAP@50 **%97,5** (car %98,7 • wheel %97,8 • front_windscreen %96,1) |
| `yolo26m_depth_best_640_fp32.tflite` | Metrik derinlik (metre) | YOLO26m-Depth | CARLA RMSE **4,25 → 2,80 m** • KITTI RMSE **1,85 → 1,82 m** |

**Eğitim özeti**
- **Nesne tespiti:** ~20.000 görsel, 60 epoch
- **Segmentasyon:** SAM ile maskelenmiş 2.163 görsel (1.730 eğitim / 216 doğrulama / 217 test), 120 epoch
- **Derinlik:** CARLA + KITTI ile ince ayar. AdamW optimizasyonu, öğrenme oranı 1e-6; bilgi damıtma (knowledge distillation) kullanıldı. 864 adım eğitildi, en iyi ağırlık 576. adımda elde edildi.

> 📄 Tensör şekilleri, sınıf listeleri, ön işleme, doğrulama kuralları ve SHA-256 değerleri için ayrıntılı model belgesine bakın: [`app/src/main/assets/models/README.txt`](app/src/main/assets/models/README.txt)

---

## 🏗 Mimari

Uygulama katmanlara ayrılmıştır. Analiz çekirdeği saf Kotlin'dir ve Android'e bağımlı değildir; bu sayede emülatör olmadan birim testleriyle doğrulanabilir.

```mermaid
flowchart TB
    subgraph UI["Sunum katmanı · Jetpack Compose"]
        D[Ana ekran] --> OD[Object Detection]
        D --> SG[Segmentation]
        D --> DP[Depth]
        D --> H[Geçmiş - RAM]
    end
    subgraph VM["Durum katmanı · ViewModel + StateFlow"]
        S[Mod oturumu]
        Q[LatestFrameQueue<br/>yalnızca en son kare]
        M[MotionEstimator<br/>analizler arası kayma]
    end
    subgraph CORE["Analiz çekirdeği · saf Kotlin"]
        P[Letterbox 640×640<br/>ön işleme]
        Y[YoloDecoder<br/>NMS + maske]
        DM[DepthMeasurement<br/>en yakın nokta]
        R[OverlayPainter<br/>ekran / PNG / MP4]
    end
    subgraph MODEL["Model katmanı"]
        MR[ModelRepository<br/>metadata + tensör doğrulama]
        L[LiteRT Interpreter<br/>her ekrana ayrı oturum]
    end
    IN[Kamera · Fotoğraf] --> Q
    UI <--> VM
    VM --> CORE
    CORE --> MODEL
    R --> OUT[PNG · MP4 · SAF]
```

**Önemli tasarım kararları**

| Karar | Neden? |
| :--- | :--- |
| Her ekranın kendi model oturumu ve kilidi var (`ModeSessions`, `GuardedRunner`) | Modeller birbirinin tamponunu bozamaz, ekrandan çıkınca bellek serbest kalır |
| Gömülü metadata ve tensör şekilleri doğrulanıyor (`ModelValidation`) | Aynı adla konmuş yanlış bir model (ör. 80 sınıflı COCO) sessizce çalışmaz, açık bir hatayla reddedilir |
| Depth modunda segmentasyon ve derinlik paralel çalışıyor (`async/await`) | Aynı kare iki modele birlikte verilir; sonuçlar aynı kare kimliğiyle eşleşmeden ekrana gelmez |
| Canlı modda yalnızca en son kare işleniyor (`CONFLATED` kuyruk) | Model yavaş olsa bile gecikme birikmez |
| Analizler arasında blok eşleştirmeyle hareket takibi (`MotionEstimator`) | Model saniyede bir sonuç verse bile kutu ve maskeler aracın üzerinde kalır |
| En yakın nokta: maske aşındırma + en düşük %3 + 5×5 medyan (`DepthMeasurement`) | Tek pikseldeki gürültü ve maske kenarındaki zemin sonucu bozamaz |
| Ekran, PNG ve MP4 aynı çizim koduyla üretiliyor (`OverlayPainter`) | Kaydedilen çıktı ekranda görünenle birebir aynı olur |

---

## 🚀 Kurulum ve çalıştırma

### Gereksinimler
- **Android Studio**: AGP 9.1 destekleyen güncel bir sürüm
- **Android SDK 36**: Android Studio ilk açılışta eksikse kurmayı önerir
- **Git**: `git-scm.com`
- **Bilgisayar**: en az 8 GB RAM önerilir. Üç model toplamda ~275 MB olduğu için diskte de yer gerekir.
- JDK'yı ayrıca kurmanız gerekmez. Gradle, gereken JDK'yı kendisi indirir (bkz. `gradle/gradle-daemon-jvm.properties`).

### 1. Projeyi indirin
**Android Studio ile:** `File › New › Project from Version Control` seçin ve şu adresi yapıştırın:
```
https://github.com/nozimandrjnv/yolo-vehicle-det-seg-depth.git
```
**veya terminalden:**
```bash
git clone https://github.com/nozimandrjnv/yolo-vehicle-det-seg-depth.git
```
> ⚠️ Model dosyaları büyük olduğu için ZIP olarak indirmek yerine `git clone` kullanmanız önerilir. Klonlamadan sonra `app/src/main/assets/models/` klasöründe **üç `.tflite` dosyası** olduğunu kontrol edin (~84–99 MB).

### 2. Android Studio'da açın
1. `File › Open` ile **`settings.gradle.kts` dosyasının bulunduğu klasörü** seçin.
2. Gradle senkronizasyonunun bitmesini bekleyin. İlk seferde bağımlılıklar indiği için birkaç dakika sürebilir.

### 3. Cihaz hazırlayın

**Seçenek A: Emülatör.** `Device Manager › + › Create Virtual Device` yolunu izleyin ve şu ayarları kullanın:

| Ayar | Önerilen değer |
| :--- | :--- |
| Cihaz | Pixel 7 veya Pixel 8 |
| Sistem görüntüsü | API 34/35 **Google APIs**, x86_64 |
| RAM | 4 GB veya üzeri |
| Dahili depolama | 8 GB veya üzeri |
| Kamera (arka) | `Webcam0` (bilgisayar kamerası) veya `VirtualScene` |

**Seçenek B: Fiziksel cihaz.** Telefonda `Ayarlar › Geliştirici seçenekleri › USB hata ayıklama` seçeneğini açın ve telefonu USB ile bağlayın.

### 4. Çalıştırın
Üstteki cihaz listesinden cihazınızı seçin, çalıştırma yapılandırmasının **`app`** olduğundan emin olun ve **▶ Run** (`Shift+F10`) düğmesine basın. Uygulama ilk açılışta kamera izni ister.

> ℹ️ Proje **debug** olarak çalıştırılır. Release derlemesi için kendi imza anahtarınızı (`KEYSTORE_PATH`) tanımlamanız gerekir.

### Sık karşılaşılan sorunlar

| Sorun | Çözüm |
| :--- | :--- |
| Bir mod devre dışı veya model hatası veriyor | `assets/models/` klasöründe üç `.tflite` dosyasının tam boyutta olduğunu kontrol edin |
| Gradle bellek hatası | Android Studio'yu yeniden başlatın. `gradle.properties` içindeki `-Xmx4g` ayarını silmeyin. |
| Emülatörde kamera siyah | AVD ayarlarında arka kamerayı `Webcam0` veya `VirtualScene` yapın, emülatörü **Cold Boot** ile açın |
| Analiz yavaş | Emülatörde CPU ile çalıştığı için normaldir. Gerçek cihazda daha hızlıdır. |

---

## 📱 Kullanım

1. **Ana ekrandan** bir mod seçin: Object Detection, Segmentation veya Depth.
2. Girdi seçin:
   - **Fotoğraf yükle:** galeriden veya dosyalardan bir araç fotoğrafı
   - **Fotoğraf çek:** kamerayla tek kare
   - **Canlı:** sürekli analiz. Sol üstte FPS ve işlem süresi görünür.
3. Depth modunda bir **araca dokunun**. Aracın en yakın noktası işaretlenir ve `Araç uzaklığı ≈ X,XX m` kartı açılır.
4. Sonucu **PNG olarak indirin** ya da canlı modda **kaydı başlatıp durdurun**. Her iki durumda da dosyayı nereye kaydedeceğinizi siz seçersiniz.

**Ölçülen süreler** (Android emülatörü, x86_64, yalnızca CPU):

| Mod | Kare başına süre |
| :--- | :--- |
| Nesne tespiti | ~4,2–5,2 sn |
| Segmentasyon | ~6,9–7,4 sn |
| Depth (iki model paralel) | segmentasyon ~3,5–4,9 sn + derinlik ~2,9 sn |
| Akıcı önizleme | 8–17 FPS |

---

## 📂 Proje yapısı

```text
app/src/main/
├── assets/models/                 # 3 adet .tflite model + model belgesi (README.txt)
└── java/com/example/
    ├── MainActivity.kt
    └── vehicle_vision_ai/
        ├── core/
        │   ├── analysis/          # AnalysisEngine, ayarlar, ortak ViewModel tabanı
        │   ├── depth/             # En yakın nokta ölçümü, renk ölçeği, araç takibi
        │   ├── export/            # PNG dışa aktarma (SAF)
        │   ├── geometry/          # Letterbox dönüşümleri, maske konturları
        │   ├── history/           # Yalnızca RAM'de oturum geçmişi
        │   ├── json/              # Gömülü metadata için küçük JSON okuyucu
        │   ├── model/             # ModelRepository, doğrulama, LiteRT oturumları
        │   ├── pipeline/          # LatestFrameQueue, FPS istatistikleri
        │   ├── recording/         # MP4 yazıcı, YUV dönüştürücü, video kaydedici
        │   ├── render/            # OverlayPainter (ekran / PNG / MP4)
        │   ├── session/           # Oturum ve yayın koruması
        │   ├── tracking/          # MotionEstimator (hareket takibi)
        │   ├── util/              # Bitmap okuma, EXIF
        │   └── yolo/              # YoloDecoder, InstanceMask
        ├── feature/
        │   ├── objectdetection/   # Nesne tespiti ekranları + ViewModel
        │   ├── segmentation/      # Segmentasyon ekranları + ViewModel
        │   └── depth/             # Derinlik ekranları + ViewModel
        └── ui/                    # Ana ekran, analiz ekranı, kamera, gezinme, tema
app/src/test/                      # Saf Kotlin birim testleri
app/src/androidTest/               # Cihaz üzerinde model yükleme testi
```

---

## 🧪 Testler

| Test türü | Kapsam |
| :--- | :--- |
| **Birim testleri** (`app/src/test/`) | Letterbox dönüşümleri, YOLO çözücü ve NMS, en yakın nokta ölçümü, model doğrulama, hareket takibi, kare kuyruğu, MP4 yazıcı (56 test) |
| **Cihaz testi** (`app/src/androidTest/`) | Üç modelin gerçekten yüklenip doğrulandığını ve çıktı ürettiğini kontrol eder |
| **Referans karşılaştırması** | Kotlin çözücünün çıktısı, üç gerçek görselde Python (LiteRT + NumPy) referansıyla piksel piksel aynı bulundu |
| **Video doğrulaması** | Kaydedilen MP4 dosyası ffmpeg ile açıldı; kareler ve zaman damgaları doğru |

Testleri çalıştırmak için:
- **Android Studio:** `app/src/test` klasörüne sağ tıklayıp `Run 'Tests in…'` seçin
- **Terminal (macOS/Linux):** `./gradlew testDebugUnitTest`

---

## 🔒 Gizlilik ve güvenlik

- ❌ **`INTERNET` izni yok.** Telemetri, giriş ve otomatik yükleme bulunmaz.
- 🧠 Görüntüler ve analiz geçmişi **yalnızca bellekte** tutulur.
- 💾 Diske yalnızca kullanıcının başlattığı PNG/MP4 dışa aktarımı yazılır. Kaydedilecek konumu kullanıcı SAF ile seçer; geniş depolama izni istenmez.
- 📷 Kamera izni yalnızca kamera açılırken, çalışma zamanında istenir.
- ☁️ `android:allowBackup="false"`: uygulama verisi bulut yedeğine gitmez.
- 🗂 Veri setleri ve GT (ground truth) dosyaları repoya ve APK'ya **dahil edilmemiştir**.
- 🔑 Repoda gizli anahtar, şifre veya imza dosyası bulunmaz (`.gitignore`: `local.properties`, `.env`, `debug.keystore`).

---

## ⚠️ Bilinen kısıtlar ve gelecek çalışmalar

**Kısıtlar**
- Modeller FP32 ve CPU üzerinde çalıştığı için kare başına süre saniyeler mertebesindedir.
- Derinlik değerleri **tahminidir**. Kamera açısı, odak uzaklığı ve ışık sonucu etkiler; uygulama güvenlik amaçlı kullanılmamalıdır.
- Nesne tespitinde arka açıdan, yansımalı camlarda nadiren sınıf karışıklığı görülür (ör. arka cam → sunroof).

**Gelecek çalışmalar**
- FP16/INT8 nicemleme ve GPU/NNAPI hızlandırmasıyla daha yüksek FPS
- Kamera kalibrasyonuyla daha doğru metrik mesafe
- Hasar sınıfları (çizik, göçük, kırık)
- Farklı telefonlarda geniş saha testi

---

## 📜 Lisans

Bu proje, BİL 403 dersi kapsamında eğitim amaçlı geliştirilmiştir. Modeller [Ultralytics](https://github.com/ultralytics/ultralytics) çerçevesiyle eğitilmiştir. Ultralytics **AGPL-3.0** lisansı ile dağıtılmaktadır ve bu projeyi kullanırken ya da dağıtırken bu lisansın koşullarına uyulmalıdır.
