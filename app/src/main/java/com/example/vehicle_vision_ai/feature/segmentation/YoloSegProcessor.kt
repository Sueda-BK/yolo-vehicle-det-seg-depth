package com.example.vehicle_vision_ai.feature.segmentation

import com.example.vehicle_vision_ai.core.analysis.AnalysisSettings
import com.example.vehicle_vision_ai.core.analysis.SegObject
import com.example.vehicle_vision_ai.core.geometry.MaskContours
import com.example.vehicle_vision_ai.core.model.ClassPalette
import com.example.vehicle_vision_ai.core.model.ModelProfile
import com.example.vehicle_vision_ai.core.yolo.InstanceMask
import com.example.vehicle_vision_ai.core.yolo.SegInstance
import com.example.vehicle_vision_ai.core.yolo.YoloThresholds

/**
 * YOLO segmentasyon sonrası işleme (ekran tarafı). Ham tensör çözümleme, sınıf bazlı NMS ve
 * prototip × katsayı maskeleri [com.example.vehicle_vision_ai.core.yolo.YoloDecoder] içindedir;
 * bu nesne eşikleri merkezileştirir ve gerçek maskelerden kontur, etiket ve renk üretir.
 *
 * Eşikler: confThreshold=0.45, iouThreshold=0.45, maskThreshold=0.50 ([AnalysisSettings.yolo]).
 */
object YoloSegProcessor {

    var thresholds: YoloThresholds
        get() = AnalysisSettings.yolo
        set(value) { AnalysisSettings.yolo = value }

    /** Her örnek için gerçek maskeden siluet konturu; maske renkten veya kutudan türetilmez. */
    fun toSegObjects(profile: ModelProfile, instances: List<SegInstance>, t: YoloThresholds = thresholds): List<SegObject> {
        val thr = InstanceMask.thresholdByte(t.mask)
        return instances.map { inst ->
            SegObject(
                instance = inst,
                label = ClassPalette.label(profile, inst.classId),
                argb = ClassPalette.argb(profile, inst.classId),
                contours = MaskContours.trace(inst.mask, thr)
            )
        }
    }
}
