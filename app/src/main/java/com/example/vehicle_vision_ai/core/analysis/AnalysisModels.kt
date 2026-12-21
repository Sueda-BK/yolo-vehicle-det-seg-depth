package com.example.vehicle_vision_ai.core.analysis

import android.graphics.Bitmap
import com.example.vehicle_vision_ai.core.depth.DepthGrid
import com.example.vehicle_vision_ai.core.depth.DepthRange
import com.example.vehicle_vision_ai.core.depth.MaskedObject
import com.example.vehicle_vision_ai.core.depth.VehicleDistance
import com.example.vehicle_vision_ai.core.geometry.LetterboxSpec
import com.example.vehicle_vision_ai.core.model.AiModule
import com.example.vehicle_vision_ai.core.model.ModelProfile
import com.example.vehicle_vision_ai.core.pipeline.FrameMeta
import com.example.vehicle_vision_ai.core.yolo.BoxF
import com.example.vehicle_vision_ai.core.yolo.SegInstance

/**
 * Bir kez yönü düzeltilmiş, değişmez RGB kaynak kare. İki model de bu kareden türetilen aynı
 * letterbox piksellerini kullanır. Bitmap yayınlandıktan sonra üzerine yazılmaz.
 */
class SourceFrame(val bitmap: Bitmap, val meta: FrameMeta) {
    val width: Int get() = bitmap.width
    val height: Int get() = bitmap.height
}

/** Letterbox'lanmış, iki model arasında salt okunur paylaşılan pikseller. */
class PreparedFrame(val source: SourceFrame, val letterbox: LetterboxSpec, val pixels: IntArray)

data class DetectionBox(
    val classId: Int,
    val label: String,
    val score: Float,
    /** Model düzlemi kutusu. */
    val box: BoxF,
    val argb: Int
)

/** Segmentasyon nesnesi: gerçek maske + siluet konturları (model düzlemi çokgenleri). */
data class SegObject(
    val instance: SegInstance,
    val label: String,
    val argb: Int,
    val contours: List<FloatArray>
)

/** Depth ekranında bağımsız araç (yalnızca car sınıfı). */
data class VehicleObject(
    /** Kararlı kimlik: canlıda takip kimliği, fotoğrafta örnek kimliği. */
    val id: Int,
    val obj: MaskedObject,
    val contours: List<FloatArray>
)

/** Tek birleşik sonuç: iki modelin aynı kareye ait çıktısı eşleşmeden yayınlanmaz. */
sealed class AnalysisResult {
    abstract val frame: SourceFrame
    abstract val letterbox: LetterboxSpec
    abstract val module: AiModule
    /** Karenin işlenmeye başlamasından yayına kadar geçen süre. */
    abstract val totalMillis: Double

    class Detection(
        override val frame: SourceFrame,
        override val letterbox: LetterboxSpec,
        val profile: ModelProfile,
        val boxes: List<DetectionBox>,
        val modelMillis: Double,
        override val totalMillis: Double
    ) : AnalysisResult() {
        override val module = AiModule.OBJECT_DETECTION
    }

    class Segmentation(
        override val frame: SourceFrame,
        override val letterbox: LetterboxSpec,
        val profile: ModelProfile,
        val objects: List<SegObject>,
        /** İçerik bölgesi boyutunda sınıf renkli maske katmanı. */
        val maskOverlay: Bitmap,
        val modelMillis: Double,
        override val totalMillis: Double
    ) : AnalysisResult() {
        override val module = AiModule.SEGMENTATION
    }

    class Depth(
        override val frame: SourceFrame,
        override val letterbox: LetterboxSpec,
        /** Ham derinlik (metre). Renk haritasından bağımsız. */
        val depth: DepthGrid,
        /** Tüm sahnenin renkli derinlik haritası (içerik bölgesi). */
        val depthMap: Bitmap,
        /** Araç içi derinlik dolgusu (içerik bölgesi, opak; saydamlık çizimde). */
        val vehicleFill: Bitmap,
        val vehicles: List<VehicleObject>,
        /** wheel / front_windscreen maskeleri: yalnızca dokunma yönlendirmesi için. */
        val parts: List<MaskedObject>,
        val segMillis: Double,
        val depthMillis: Double,
        override val totalMillis: Double,
        /** Bu karenin renk aralığı (otomatik veya sabit). */
        val range: DepthRange
    ) : AnalysisResult() {
        override val module = AiModule.DEPTH_ESTIMATION
    }
}

/** Çizim durumu: ekran, PNG ve MP4 aynı durumu kullanır. */
data class OverlayState(
    val selectedVehicleId: Int? = null,
    val measurement: VehicleDistance? = null,
    val fillOpacity: Float = 0.30f
)
