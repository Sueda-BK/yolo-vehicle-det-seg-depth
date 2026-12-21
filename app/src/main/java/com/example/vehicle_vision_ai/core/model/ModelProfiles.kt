package com.example.vehicle_vision_ai.core.model

import com.example.vehicle_vision_ai.core.json.MiniJson

/**
 * Model profilleri: her görev için dosya, sınıf adları, giriş düzeni, veri tipi, normalizasyon,
 * kutu biçimi, çıkış düzeni ve birim tek yerde tanımlanır. Yeni uyumlu bir model (aynı görev ve
 * aynı sınıf sırası) assets/models/ altına eklendiğinde ekran kodu değişmeden seçilebilir.
 *
 * Bu dosya Android bağımlılığı içermez; JVM birim testleriyle doğrulanır.
 */
enum class ModelTask(val metadataTask: String, val label: String) {
    DETECT("detect", "Nesne tespiti"),
    SEGMENT("segment", "Örnek segmentasyonu"),
    DEPTH("depth", "Metrik derinlik")
}

enum class InputLayout { NCHW, NHWC }

/** Ham (end2end=false) YOLO çıktısında kutu kodlaması. */
enum class BoxEncoding { CXCYWH, XYXY }

/** Kutu koordinatlarının birimi: model girişine göre [0,1] normalize ya da piksel. */
enum class BoxUnits { NORMALIZED, PIXELS }

enum class PixelNormalization(val description: String) {
    DIV_255("RGB, piksel/255.0, ortalama/sapma yok")
}

/** Bilinen ve kimliği doğrulanmış bir model dosyası (boyut + SHA-256). */
data class KnownAsset(val assetName: String, val sizeBytes: Long, val sha256: String)

data class ModelProfile(
    val id: String,
    val task: ModelTask,
    val displayName: String,
    /** assets/models/ altındaki varsayılan dosya adı. */
    val defaultAssetName: String,
    /** Kesin sınıf sırası (indeks = sınıf kimliği). */
    val classNames: List<String>,
    /** Export'taki yazım hatalarını kabul etmek için takma adlar (ör. front_windsceen). */
    val classAliases: Map<String, String> = emptyMap(),
    val inputSize: Int = 640,
    val inputDType: String = "FLOAT32",
    val normalization: PixelNormalization = PixelNormalization.DIV_255,
    val letterboxPadValue: Int = 114,
    val rawBoxEncoding: BoxEncoding = BoxEncoding.CXCYWH,
    /** end2end (NMS içeren) export'larda satır: x1,y1,x2,y2,skor,sınıf,(katsayılar). */
    val end2endBoxEncoding: BoxEncoding = BoxEncoding.XYXY,
    val boxUnits: BoxUnits = BoxUnits.NORMALIZED,
    /** Segmentasyon maskesi katsayı sayısı (proto kanal sayısı). Sadece SEGMENT. */
    val maskCoefficients: Int = 0,
    /** Derinlik çıkışı birimi. Sadece DEPTH. */
    val outputUnit: String = "",
    val knownAssets: List<KnownAsset> = emptyList()
) {
    val numClasses: Int get() = classNames.size

    fun canonicalClassName(raw: String): String {
        val n = raw.trim().lowercase()
        return classAliases[n] ?: n
    }

    fun knownAssetFor(assetName: String): KnownAsset? = knownAssets.firstOrNull { it.assetName == assetName }
}

object BuiltInProfiles {

    /** Object Detection: 13 araç parçası sınıfı (last.tflite → vehicle_detection.tflite). */
    val VEHICLE_PARTS_DETECTION = ModelProfile(
        id = "vehicle_parts_det13_640",
        task = ModelTask.DETECT,
        displayName = "Araç parçaları tespiti (13 sınıf)",
        defaultAssetName = "vehicle_detection.tflite",
        classNames = listOf(
            "car", "headlamp", "wheel_front_low", "door", "front_windscreen", "hood",
            "rear_lamp", "rear_windscreen", "side_mirror", "side_window", "tailgate", "wheel", "sunroof"
        ),
        classAliases = mapOf(
            "front_windsceen" to "front_windscreen",
            "rear_winsceen" to "rear_windscreen"
        )
    )

    /** Segmentation + Depth ortak profili: 0 car, 1 wheel, 2 front_windscreen. */
    val CAR_SEGMENTATION_3 = ModelProfile(
        id = "car_seg3_640",
        task = ModelTask.SEGMENT,
        displayName = "Üç sınıflı araç segmentasyonu",
        defaultAssetName = "car_parts_yolo26_seg.tflite",
        classNames = listOf("car", "wheel", "front_windscreen"),
        classAliases = mapOf("front_windsceen" to "front_windscreen"),
        maskCoefficients = 32
    )

    /** Metrik derinlik: EXP ve kalibrasyon grafikte uygulanmış, çıkış metre. */
    val METRIC_DEPTH = ModelProfile(
        id = "yolo26m_depth_640_fp32",
        task = ModelTask.DEPTH,
        displayName = "YOLO26m metrik derinlik (640, FP32)",
        defaultAssetName = "yolo26m_depth_best_640_fp32.tflite",
        classNames = listOf("depth"),
        outputUnit = "m",
        knownAssets = listOf(
            KnownAsset(
                assetName = "yolo26m_depth_best_640_fp32.tflite",
                sizeBytes = 88_488_781L,
                sha256 = "e02f0af3a7d5eb7c540ef1c7b297d182722ad58e9610a226ee8bc278fbaa2de5"
            )
        )
    )

    val all: List<ModelProfile> = listOf(VEHICLE_PARTS_DETECTION, CAR_SEGMENTATION_3, METRIC_DEPTH)

    fun forTask(task: ModelTask): List<ModelProfile> = all.filter { it.task == task }

    /** Depth sınıfı segmentasyonda "car" kimliği. */
    const val CAR_CLASS_ID = 0
    const val WHEEL_CLASS_ID = 1
    const val WINDSCREEN_CLASS_ID = 2
}

/** Ultralytics metadata.json (TFLite dosyasına gömülü ZIP) ya da doğrulanmış yan JSON. */
data class ModelMetadata(
    val task: String?,
    val names: List<String>?,
    val imgsz: List<Int>?,
    val end2end: Boolean?,
    val channels: Int?,
    val batch: Int?,
    val description: String?,
    val raw: Map<String, Any?>
) {
    companion object {
        fun fromJson(text: String): ModelMetadata = fromMap(MiniJson.parseObject(text))

        fun fromMap(map: Map<String, Any?>): ModelMetadata = ModelMetadata(
            task = map["task"] as? String,
            names = parseNames(map["names"]),
            imgsz = parseImgsz(map["imgsz"]),
            end2end = map["end2end"] as? Boolean,
            channels = (map["channels"] as? Number)?.toInt(),
            batch = (map["batch"] as? Number)?.toInt(),
            description = map["description"] as? String,
            raw = map
        )

        /** names hem {"0":"car",...} hem ["car",...] biçiminde olabilir. Boşluklu indeks reddedilir. */
        fun parseNames(value: Any?): List<String>? = when (value) {
            is List<*> -> value.map { it?.toString() ?: return null }
            is Map<*, *> -> {
                val entries = value.entries.mapNotNull { (k, v) ->
                    val idx = k?.toString()?.toIntOrNull() ?: return null
                    idx to (v?.toString() ?: return null)
                }.sortedBy { it.first }
                if (entries.isEmpty() || entries.indices.any { entries[it].first != it }) null
                else entries.map { it.second }
            }
            else -> null
        }

        fun parseImgsz(value: Any?): List<Int>? = when (value) {
            is Number -> listOf(value.toInt(), value.toInt())
            is List<*> -> value.map { (it as? Number)?.toInt() ?: return null }
            else -> null
        }
    }
}

/** Sınıf adlarının arayüzde gösterilecek Türkçe karşılıkları. */
object ClassDisplayNames {
    private val tr = mapOf(
        "car" to "Araç",
        "wheel" to "Tekerlek",
        "front_windscreen" to "Ön cam",
        "headlamp" to "Far",
        "wheel_front_low" to "Ön alt tekerlek",
        "door" to "Kapı",
        "hood" to "Kaput",
        "rear_lamp" to "Stop lambası",
        "rear_windscreen" to "Arka cam",
        "side_mirror" to "Yan ayna",
        "side_window" to "Yan cam",
        "tailgate" to "Bagaj kapağı",
        "sunroof" to "Sunroof"
    )

    fun turkish(canonicalName: String): String = tr[canonicalName] ?: canonicalName
}
