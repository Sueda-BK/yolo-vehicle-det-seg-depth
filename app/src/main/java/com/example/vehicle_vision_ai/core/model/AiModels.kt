package com.example.vehicle_vision_ai.core.model

import androidx.compose.ui.graphics.Color

/**
 * Uygulamanın üç modu. Her mod yalnızca ihtiyaç duyduğu model görevlerini çalıştırır:
 * OBJECT_DETECTION → tespit, SEGMENTATION → segmentasyon, DEPTH_ESTIMATION → segmentasyon + derinlik.
 */
enum class AiModule(
    val displayName: String,
    val accentColor: Color,
    val requiredTasks: List<ModelTask>
) {
    OBJECT_DETECTION(
        displayName = "Object Detection",
        accentColor = Color(0xFF536DFE),
        requiredTasks = listOf(ModelTask.DETECT)
    ),
    SEGMENTATION(
        displayName = "Segmentation",
        accentColor = Color(0xFF009688),
        requiredTasks = listOf(ModelTask.SEGMENT)
    ),
    DEPTH_ESTIMATION(
        displayName = "Depth Estimation",
        accentColor = Color(0xFF9C27B0),
        requiredTasks = listOf(ModelTask.SEGMENT, ModelTask.DEPTH)
    );

    companion object {
        val orderedList: List<AiModule> = listOf(OBJECT_DETECTION, SEGMENTATION, DEPTH_ESTIMATION)
    }
}

/** Her modda yalnızca bu üç giriş vardır. Galeriden video yükleme kaldırıldı. */
enum class InputSource(val title: String, val subtitle: String) {
    UPLOAD_IMAGE("Fotoğraf yükle", "Cihazdan tek bir fotoğraf seç"),
    TAKE_PHOTO("Fotoğraf çek", "Kamerayla anlık fotoğraf çek"),
    LIVE_CAMERA("Canlı kamera", "Sürekli canlı analiz, isteğe bağlı MP4 kaydı")
}

/** Profil bazlı sınıf renkleri. Tespit kataloğu ile segmentasyon kataloğu birbirini ezmez. */
object ClassPalette {
    private val detection = intArrayOf(
        0xFF3B82F6.toInt(), 0xFFFACC15.toInt(), 0xFFA855F7.toInt(), 0xFF4ADE80.toInt(),
        0xFF06B6D4.toInt(), 0xFFF43F5E.toInt(), 0xFF16A34A.toInt(), 0xFF38BDF8.toInt(),
        0xFFEAB308.toInt(), 0xFF94A3B8.toInt(), 0xFFE879F9.toInt(), 0xFFEA580C.toInt(),
        0xFF6366F1.toInt()
    )

    /** 0 car (mavi), 1 wheel (turuncu), 2 front_windscreen (camgöbeği). */
    private val segmentation = intArrayOf(0xFF3B82F6.toInt(), 0xFFFF9800.toInt(), 0xFF00E5FF.toInt())

    fun argb(profile: ModelProfile, classId: Int): Int {
        val table = if (profile.task == ModelTask.DETECT) detection else segmentation
        return table[Math.floorMod(classId, table.size)]
    }

    fun color(profile: ModelProfile, classId: Int): Color = Color(argb(profile, classId))

    fun label(profile: ModelProfile, classId: Int): String =
        profile.classNames.getOrNull(classId)?.let { ClassDisplayNames.turkish(it) } ?: "sınıf $classId"
}
