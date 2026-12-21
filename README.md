===============================================================================
 ARAÇ ANALİZ AI SUITE — ÇEVRİMDIŞI MODEL PAKETİ
 app/src/main/assets/models/
===============================================================================
 
 Ostim Teknik Üniversitesi • Bilgisayar Mühendisliği
 BİL 403 Mobil Sistemlerde Uygulama Geliştirme • Öğr. Gör. Cengizhan Dumlu
 Ekip: Nozima Nodirjonova (nesne tespiti) • Süeda Berra Kuru (segmentasyon)
       İrem Gürsoy (metrik derinlik)
 
 
İÇİNDEKİLER
-----------
  1. Bu klasör ne işe yarar?
  2. Özet tablo
  3. Model kartları
       3.1 Nesne tespiti      — vehicle_detection.tflite
       3.2 Segmentasyon       — car_parts_yolo26_seg.tflite
       3.3 Metrik derinlik    — yolo26m_depth_best_640_fp32.tflite
  4. Ortak ön işleme ve geri dönüşüm
  5. Son işleme (çıkışların çözülmesi)
  6. Doğrulama kuralları (yanlış model nasıl reddedilir?)
  7. Eşikler ve ayarlar
  8. En yakın nokta ölçümü
  9. Renk ölçeği
 10. Canlı akıcılık ve performans
 11. Gizlilik ve çevrimdışı çalışma
 12. Bir modeli değiştirme / yeni model ekleme
 13. Sık karşılaşılan hatalar
 14. Bütünlük kontrolü (SHA-256)
 15. Sürüm notları
 
 
1. BU KLASÖR NE İŞE YARAR?
---------------------------
Uygulamanın kullandığı üç yapay zekâ modelinin tamamı bu klasörde, APK'nın
içinde gelir. Modeller cihazın işlemcisinde LiteRT (TensorFlow Lite 1.4)
ile çalışır.
 
  • İnternet bağlantısı, sunucu, giriş veya model indirme YOKTUR.
  • Eğitim, doğrulama, test veri seti veya GT (ground truth) dosyası
    pakete KONMAZ; uygulama veri seti istemez ve indirmez.
  • Klasörde yalnızca .tflite modelleri ve bu belge bulunur. Model
    bilgileri (görev, sınıf listesi, giriş boyutu) her .tflite dosyasının
    içine gömülü metadata.json'dan okunur.
 
 
2. ÖZET TABLO
-------------
 Dosya                                Görev     Mimari        Sınıf  Boyut     Kullanan mod(lar)
 ------------------------------------ --------- ------------- ------ --------- -------------------------
 vehicle_detection.tflite             detect    YOLOv8m       13     98,9 MB   Object Detection
 car_parts_yolo26_seg.tflite          segment   YOLO26m-seg   3      90,0 MB   Segmentation, Depth
 yolo26m_depth_best_640_fp32.tflite   depth     YOLO26m-depth —      84,4 MB   Depth
 
 Tüm modeller: FP32, giriş FLOAT32 [1,3,640,640] NCHW, RGB, piksel/255.0.
 
 
3. MODEL KARTLARI
-----------------
 
3.1 NESNE TESPİTİ — vehicle_detection.tflite                (Nozima Nodirjonova)
    Kaynak dosya : last.tflite
    Mimari       : YOLOv8m (Ultralytics), FP32
    Giriş        : FLOAT32 [1,3,640,640] NCHW
    Çıkış        : FLOAT32 [1,17,8400], ham (end2end=false)
                   = 4 kutu (cx, cy, w, h; [0,1] normalize) + 13 sınıf skoru
                   (sigmoid uygulanmış; NMS uygulamada yapılır)
    Sınıflar     : 0 car            1 headlamp       2 wheel_front_low
                   3 door           4 front_windscreen*  5 hood
                   6 rear_lamp      7 rear_windscreen*   8 side_mirror
                   9 side_window   10 tailgate      11 wheel
                  12 sunroof
                   (*) Export metadata'sında "front_windsceen" / "rear_winsceen"
                       yazımıyla geçer; doğrulamada takma ad olarak kabul edilir,
                       ekranda doğru yazım gösterilir.
    Eğitim       : ~20.000 görsel, 60 epoch, Google Colab (Tesla T4)
    Doğrulama    : mAP@50 %98,4 • mAP@50-95 %89,3
                   Precision %97,7 • Recall %95,8 (değerlendirme eşiği 0,25)
    Bilinen sınır: Arka açıda, özellikle yansımalı arka camda, nadiren
                   "sunroof" ile karışma ve arka tekerlekte sınıf karışıklığı
                   görülmüştür. Uygulamada araç sınıfı için ayrı ve yüksek
                   eşik (0,70) kullanılarak yanlış pozitifler azaltılır.
 
3.2 SEGMENTASYON — car_parts_yolo26_seg.tflite               (Süeda Berra Kuru)
    Kaynak dosya : best.tflite
    Mimari       : YOLO26m-seg (Ultralytics), FP32
    Giriş        : FLOAT32 [1,3,640,640] NCHW
    Çıkışlar     : [1,39,8400]      = 4 kutu + 3 sınıf + 32 maske katsayısı
                                      (ham, end2end=false)
                   [1,32,160,160]   = maske prototipleri (NCHW)
    Kesin sınıf sırası: 0 car • 1 wheel • 2 front_windscreen
    Veri seti    : yolo_3class_combined — SAM ile maskelenmiş 2.063 + 100 görsel
                   = 2.163 görsel; %80 eğitim (1.730) / %10 doğrulama (216) /
                   %10 test (217)
    Eğitim       : 120 epoch
    Doğrulama    : Mask mAP@50 %97,5
                   (car %98,7 • wheel %97,8 • front_windscreen %96,1)
                   Sınıflar arası karışıklık gözlenmedi.
    Not          : Segmentation ve Depth modları bu ortak üç sınıflı profili
                   kullanır. ZIP'teki eski car_parts_yolo26_seg.tflite
                   (YOLOv8n-seg, 80 sınıflı COCO örneği, SHA-256 faae9b52…7113)
                   uygulamadan çıkarıldı. Aynı adla tekrar eklenirse metadata
                   denetimi onu "80 sınıflı COCO örnek modeli" gerekçesiyle
                   reddeder; hiçbir modda yedek olarak kullanılmaz.
 
3.3 METRİK DERİNLİK — yolo26m_depth_best_640_fp32.tflite     (İrem Gürsoy)
    Mimari       : YOLO26m-depth-log, FP32
    Giriş        : sabit FLOAT32 [1,3,640,640] NCHW, RGB, piksel/255.0
                   (R, G, B düzlemleri ayrı)
    Çıkış        : FLOAT32 [1,1,640,640], satır öncelikli (indeks = y*640 + x),
                   doğrudan METRE
    Önemli       : EXP ve kalibrasyon modelin grafiğinde uygulanmıştır.
                   Uygulama ikinci bir exp, ters derinlik, sigmoid, ölçek,
                   a/b düzeltmesi veya 20 ile çarpma UYGULAMAZ.
    İnce ayar    : CARLA (sentetik) + KITTI (gerçek); AdamW, öğrenme oranı
                   1e-6; bilgi damıtma (knowledge distillation) ile önceki
                   başarım korundu; 864 adım, en iyi ağırlık 576. adımda.
    Sonuçlar     :
                     Veri    Metrik    Önce     Sonra
                     ------  --------  -------  -------
                     CARLA   RMSE (m)  4,249    2,804   (daha iyi)
                     CARLA   MAE (m)   3,887    2,413   (daha iyi)
                     CARLA   AbsRel    0,394    0,2667  (daha iyi)
                     CARLA   δ1        %31,15   %51,72  (daha iyi)
                     KITTI   RMSE (m)  1,853    1,822   (daha iyi)
                     KITTI   MAE (m)   1,208    1,154   (daha iyi)
                     KITTI   AbsRel    0,1129   0,1086  (daha iyi)
                     KITTI   δ1        %89,75   %89,40  (ihmal edilebilir düşüş)
    Metadata     : depth_model_info.json bu teslimde verilmedi; gömülü
                   metadata.json kullanılır. Dosya eklenirse Bölüm 12'deki yan
                   JSON kurallarıyla gömülü metadata ve tensörlerle karşılaştırılır.
    Bütünlük     : SHA-256 oturum açılırken doğrulanır (Bölüm 14).
    Sınır        : Değerler tahminidir; kamera açısı, odak uzaklığı ve ışık
                   koşulları sonucu etkiler. Güvenlik amaçlı kullanılmamalıdır.
 
 
4. ORTAK ÖN İŞLEME VE GERİ DÖNÜŞÜM
----------------------------------
 1) Yönlendirme bir kez uygulanır:
      • Fotoğraf : EXIF yönü
      • CameraX  : cropRect + rotationDegrees (+ ön kamerada yatay ayna)
 2) 640×640 letterbox:
      • En-boy oranı korunur, boşluk RGB(114,114,114) ile doldurulur.
      • Gerçek ölçeklenmiş boyutlar ve dört yöndeki tamsayı dolgular saklanır
        (tek sayılı dolguda sol/üst = floor).
 3) Tensör: RGB → [0,1] aralığına (/255.0) → NCHW düzlemleri.
 4) Geri dönüşüm: kutu, maske, kontur ve ölçüm noktası letterbox
    koordinatından, dolgu çıkarılıp ölçek bölünerek orijinal görüntüye
    taşınır. Dolgu bölgesi hiçbir ölçüme girmez.
 
 Depth modunda segmentasyon ve derinlik AYNI kare ve AYNI letterbox pikselleri
 üzerinde çalışır; derinlik ızgarası ile maske düzlemi aynı olduğundan aralarındaki
 eşleme birim dönüşümdür. Varsayım: derinlik modeli de Ultralytics LetterBox ile
 eğitildi/değerlendirildi. Referans ön işleme farklıysa ModelProfile'a eklenmeli
 ve ayrı bir ters dönüşüm kullanılmalıdır.
 
 
5. SON İŞLEME (ÇIKIŞLARIN ÇÖZÜLMESİ)
------------------------------------
 Tespit ve segmentasyon (core/yolo/YoloDecoder.kt):
   1) 8400 aday için en yüksek sınıf skoru alınır.
   2) Sınıfa özel güven eşiği uygulanır (Bölüm 7).
   3) cxcywh → x1y1x2y2 dönüşümü yapılır.
   4) Sınıf bazlı NMS (IoU 0,45).
   5) Segmentasyonda: maske = sigmoid(katsayılar · prototip), 160×160 → 640×640
      ölçeklenir, kutuya kırpılır, 0,50 eşiğiyle ikili maskeye çevrilir.
 Kotlin çözücünün çıktısı, üç gerçek görselde Python (LiteRT + NumPy) referans
 uygulamasıyla piksel piksel karşılaştırılmış ve aynı bulunmuştur.
 
 Derinlik: çıkış doğrudan metredir; yalnızca geçersiz değerler (NaN, ≤0,
 sonsuz) ölçümden çıkarılır.
 
 
6. DOĞRULAMA KURALLARI (ModelRepository / ModelValidator)
---------------------------------------------------------
 Amaç: yanlış veya uyumsuz bir modelin sessizce çalışıp hatalı sonuç
 vermesini engellemek.
 
  • Her .tflite için gömülü metadata.json (Ultralytics) okunur; yoksa
    doğrulanmış yan JSON aranır.
  • Görev, sınıf listesi ve sırası, imgsz (640), kanal (3), batch (1) profil
    ile birebir eşleşmelidir.
  • Oturum açılırken tensörler okunur:
      – Giriş [1,3,640,640] veya [1,640,640,3] FLOAT32 olmalıdır.
      – Çıkışlar şekillerine göre tanınır (sıra varsayılmaz).
      – Prototip NCHW/NHWC denetlenir.
      – Ham kanal sayısı = 4 + sınıf sayısı + katsayı sayısı olmalıdır.
      – end2end export'ta [1,K,6+32] satırı x1,y1,x2,y2,skor,sınıf,katsayı
        olarak okunur ve tekrar NMS yapılmaz.
  • Bilinmeyen veya çelişen model açık bir hata mesajıyla reddedilir.
  • Bir görev için birden fazla uyumlu dosya varsa ana ekranda açık profil
    seçimi çıkar.
  • Modlar birbirinden bağımsızdır:
      – vehicle_detection.tflite yoksa yalnızca Object Detection devre dışı
        kalır; diğer modlar etkilenmez.
      – Segmentasyon modeli yoksa Segmentation ve Depth modlarında
        "Üç sınıflı segmentasyon modeli bekleniyor" gösterilir.
      – Uyumlu dosya eklendiğinde kod değişikliği gerekmeden, yeniden
        derlemeyle çalışır.
  • Her ekran kendi model oturumunu (Interpreter, tamponlar, kilit) kullanır;
    modeller birbirinin bellek tamponunu bozamaz. Ekrandan çıkınca oturum
    kapatılır ve bellek serbest bırakılır.
 
 
7. EŞİKLER VE AYARLAR (AnalysisSettings — yalnızca bellekte)
------------------------------------------------------------
 Ayar               Varsayılan  Aralık      Açıklama
 -----------------  ----------  ----------  ----------------------------------
 Araç eşiği (car)   0,70        0,30–0,95   Yalnızca "car" sınıfı; ekrandan ayarlanır
 Güven eşiği        0,45        —           car dışındaki tüm sınıflar
 IoU eşiği          0,45        —           Sınıf bazlı NMS
 Maske eşiği        0,50        —           Segmentasyon maskesi
 Otomatik renk      Açık        Açık/Kapalı Derinlik renk aralığı (Bölüm 9)
 
 Ayarlar diske yazılmaz; uygulama kapanınca varsayılana döner.
 
 
8. EN YAKIN NOKTA ÖLÇÜMÜ (core/depth/DepthMeasurement.kt)
---------------------------------------------------------
 Kullanıcı Depth modunda bir araca dokunduğunda, kameraya en yakın noktası
 ve uzaklığı şu adımlarla bulunur:
 
  1) Araç maskesi 4 px aşındırılır. Böylece kenardaki zemin/gölge taşması ve
     derinlik kenar karışması atılır; küçük araçlarda aşındırma kademeli küçülür.
  2) Maske içindeki en düşük %3'lük derinlik değerleri aday olur.
  3) Her aday için 5×5 penceredeki maske içi geçerli değerlerin medyanı alınır.
  4) En küçük medyan seçilir; uzaklık "Araç uzaklığı ≈ X,XX m" olarak gösterilir.
 
 Neden doğrudan minimum değil? Tek piksellik aykırı değerler ve maske
 kenarındaki arka plan pikselleri sonucu bozar. Bu yöntemde sonucu tek bir
 piksel belirleyemez. Pencere desteği zayıfsa ekranda
 "Tekil tahmin • güven düşük" uyarısı gösterilir.
 
 
9. RENK ÖLÇEĞİ (iki panel ortak)
--------------------------------
  • Yakın kırmızı → turuncu → sarı → yeşil → camgöbeği → uzak mavi
    (Turbo paleti, ters çevrilmiş).
  • Varsayılan "Otomatik renk aralığı": karedeki derinliklerin %2–%98 dilimi
    kullanılır ve renkler dağılıma göre eşitlenir (16 yüzdelik düğüm).
    Böylece yakın aralıktaki (ör. 0–5 m) küçük farklar da ayırt edilir.
    Canlı modda titrememesi için aralık zaman içinde yumuşatılır.
  • Kapatılırsa sabit 0,5–20 m logaritmik skala kullanılır.
  • Lejant o karenin gerçek metre değerlerini gösterir.
  • Renk yalnızca görselleştirmedir; mesafe ölçümü her zaman ham metre
    değerinden yapılır.
 
 
10. CANLI AKICILIK VE PERFORMANS
--------------------------------
  • Kamera 640×480 analiz edilir ve her kare ekranda gösterilir
    ("Akıcı önizleme").
  • Kare kuyruğu yalnızca EN SON kareyi tutar (LatestFrameQueue, CONFLATED);
    model meşgulken gelen eski kareler beklemeden atılır, gecikme birikmez.
  • İki analiz arasında, son analiz karesi ile güncel kare arasındaki kayma
    küçük gri görüntülerde blok eşleştirmeyle bulunur ve kutu, maske, kontur
    ve işaretler o kadar kaydırılır (core/tracking/MotionEstimator.kt,
    ~3 ms/kare). Model çıktısı değişmez; kayıt ve PNG her zaman birebir
    eşleşmiş analiz karesini kullanır.
  • Depth modunda segmentasyon ve derinlik paralel çalışır (coroutine
    async/await); sonuçlar aynı kare kimliğiyle eşleşmeden yayınlanmaz.
  • FPS rozeti: görüntü FPS'i, analiz FPS'i ve kare başına işlem süresi.
  • İş parçacığı sayısı: derinlikte çekirdek/2, diğerlerinde en fazla 4.
 
 Ölçülen süreler (Android emülatörü, x86_64, yalnızca CPU):
   Nesne tespiti         ~4,2–5,2 sn/kare
   Segmentasyon          ~6,9–7,4 sn/kare
   Depth (paralel)       segmentasyon ~3,5–4,9 sn + derinlik ~2,9 sn
   Önizleme              8–17 FPS
 Gerçek telefonda ve donanım hızlandırmayla bu süreler kısalır.
 
 
11. GİZLİLİK VE ÇEVRİMDIŞI ÇALIŞMA
----------------------------------
  • INTERNET izni yoktur; telemetri ve otomatik yükleme yoktur.
  • Analiz geçmişi yalnızca RAM'de tutulur; uygulama kapanınca silinir.
  • Diske yalnızca kullanıcının kendisi başlattığı PNG/MP4 dışa aktarımı
    yazılır; konum SAF (Storage Access Framework) ile kullanıcı tarafından
    seçilir. Geniş depolama izni istenmez.
  • Kamera izni yalnızca kamera açılırken, çalışma zamanında istenir.
  • android:allowBackup="false" — uygulama verisi bulut yedeğine gitmez.
 
 
12. BİR MODELİ DEĞİŞTİRME / YENİ MODEL EKLEME
---------------------------------------------
 1) Ultralytics ile .tflite olarak export edin (imgsz=640, FP32 önerilir).
    Gömülü metadata.json dosyanın içinde olmalıdır.
 2) Dosyayı bu klasöre aynı adla koyun (veya yeni ad + profil seçimi).
 3) Sınıf listesi ve sırası Bölüm 3'tekiyle AYNI olmalıdır; değilse model
    reddedilir. Sınıf değiştiyse önce core/model/ModelProfiles.kt güncellenir.
 4) Derinlik modeli değiştiyse yeni SHA-256 değeri profilde güncellenir.
 5) Gradle ile yeniden derleyin; kod değişikliği gerekmez.
 
 İsteğe bağlı yan JSON: models/<ad>.json, models/<ad>_info.json veya derinlik
 için models/depth_model_info.json.
 Desteklenen anahtarlar: task, names (liste veya {"0": ...}), imgsz, channels,
 batch, end2end, input_shape, output_shapes.
 Gömülü metadata veya tensörlerle çelişen her alan modeli reddettirir.
 
 Örnek:
   {
     "task": "segment",
     "names": ["car", "wheel", "front_windscreen"],
     "imgsz": 640, "channels": 3, "batch": 1, "end2end": false
   }
 
 
13. SIK KARŞILAŞILAN HATALAR
----------------------------
 Belirti                                    Olası neden / çözüm
 -----------------------------------------  -----------------------------------------
 "80 sınıflı COCO örnek modeli" hatası      Eski örnek model kopyalanmış; doğru
                                            best.tflite dosyasını koyun.
 "Üç sınıflı segmentasyon modeli bekleniyor" car_parts_yolo26_seg.tflite eksik veya
                                            sınıf sırası farklı.
 "SHA-256 doğrulanamadı" (Depth)            Derinlik dosyası bozuk ya da farklı
                                            sürüm; dosyayı yeniden kopyalayın.
 Derleme sırasında bellek hatası            gradle.properties'teki -Xmx4g ayarı
                                            korunmalı; bilgisayarda yer açıp
                                            Gradle'ı yeniden senkronize edin.
 Model çok yavaş                            Emülatörde normaldir; gerçek cihazda
                                            deneyin, emülatöre ≥4 GB RAM verin.
 Mesafe "Tekil tahmin • güven düşük"        Araç çok küçük/uzak; yaklaşın veya
                                            daha net bir kare kullanın.
 
 
14. BÜTÜNLÜK KONTROLÜ (SHA-256)
-------------------------------
 vehicle_detection.tflite
   103.650.799 bayt
   813e28c48a239c4ecc9638c60366251bb8ce68e1f536b109bce18151affaa0dd
 car_parts_yolo26_seg.tflite
   94.414.127 bayt
   b9bbf9ff565bb9bea93c1fb331fa15df5f2ba2fb5933255e22753b1010559713
 yolo26m_depth_best_640_fp32.tflite
   88.488.781 bayt
   e02f0af3a7d5eb7c540ef1c7b297d182722ad58e9610a226ee8bc278fbaa2de5
   (oturum açılırken uygulama tarafından doğrulanır)
 
 Elle kontrol:
   Linux/macOS : sha256sum <dosya>
   Windows     : certutil -hashfile <dosya> SHA256
 
 
15. SÜRÜM NOTLARI
-----------------
 v3 • Fotoğraf yükleme hatası giderildi (decode-bounds); uyarlanan Turbo renk
      ölçeği; canlı modda hareket takibiyle işaretlerin araç üstünde kalması.
 v2 • Akıcı önizleme ve FPS rozeti; yalnızca araç sınıfı için ayarlanabilir
      eşik; sağlam en yakın nokta ölçümü.
 v1 • Üç modelin entegrasyonu; metadata/tensör doğrulaması; ekran başına ayrı
      oturum; eski 80 sınıflı COCO örnek modelinin çıkarılması.
 
 Lisans notu: Modeller Ultralytics çerçevesiyle eğitilmiştir. Ultralytics
 AGPL-3.0 lisanslıdır; projeyi yayımlarken bu lisansın koşullarına uyulmalıdır.
===============================================================================
 
