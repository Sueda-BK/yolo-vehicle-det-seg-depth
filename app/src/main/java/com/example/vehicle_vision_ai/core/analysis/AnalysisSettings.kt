package com.example.vehicle_vision_ai.core.analysis

import com.example.vehicle_vision_ai.core.depth.MeasurementConfig
import com.example.vehicle_vision_ai.core.model.ModelProfile
import com.example.vehicle_vision_ai.core.depth.TrackerConfig
import com.example.vehicle_vision_ai.core.yolo.YoloThresholds

/**
 * Merkezi ve ayarlanabilir analiz eşikleri (bellekte; diske yazılmaz).
 *  - YOLO: confidence 0.45, IoU 0.45, maske 0.50; yalnızca "car" sınıfı için [carConfidence] (0.70)
 *  - En yakın nokta: 4 px maske aşındırma, en düşük %3 aday, 5×5 medyan (bkz. MeasurementConfig)
 *  - Takip: maske IoU ≥ 0,30, belirsizlik payı 0,10, hareket ≤ 0,5 × kutu köşegeni
 */
object AnalysisSettings {
    @Volatile var yolo: YoloThresholds = YoloThresholds(confidence = 0.45f, iou = 0.45f, mask = 0.50f)
    @Volatile var measurement: MeasurementConfig = MeasurementConfig(maskThreshold = 0.50f)
    @Volatile var tracker: TrackerConfig = TrackerConfig(maskThreshold = 0.50f)
    /** Yalnızca car sınıfı için güven eşiği (araç olmayan nesnelerin araç sanılmasını azaltır). */
    @Volatile var carConfidence: Float = 0.70f

    const val DEFAULT_FILL_OPACITY = 0.30f

    /** Profile göre eşikler: car sınıfının kimliği profilden bulunur, diğer sınıflar ortak eşiği kullanır. */
    fun yoloFor(profile: ModelProfile): YoloThresholds {
        val carId = profile.classNames.indexOf("car")
        val base = yolo
        return if (carId >= 0) base.copy(classConfidence = mapOf(carId to carConfidence)) else base
    }
}
