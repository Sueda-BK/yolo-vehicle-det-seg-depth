package com.example.vehicle_vision_ai.core.depth

import com.example.vehicle_vision_ai.core.geometry.LetterboxSpec
import com.example.vehicle_vision_ai.core.yolo.BoxF
import com.example.vehicle_vision_ai.core.yolo.InstanceMask
import kotlin.math.hypot
import kotlin.math.max

data class TrackerConfig(
    val maskThreshold: Float = 0.50f,
    /** Eşleşme için en düşük maske IoU'su. */
    val minIou: Float = 0.30f,
    /** İkinci aday en iyiye bu kadar yakınsa eşleşme belirsiz sayılır. */
    val ambiguityMargin: Float = 0.10f,
    /** Tahmini merkezden sapma / kutu köşegeni üst sınırı (hareket tutarlılığı). */
    val maxNormalizedMotion: Float = 0.5f,
    /** Bu kadar kare görülmeyen iz silinir. */
    val maxMissedFrames: Int = 3
)

/**
 * Canlı akışta car örneklerine kararlı takip kimliği verir (maske IoU + hareket tutarlılığı).
 * Liste indeksi takip kimliği olarak kullanılmaz. Seçili iz belirsizleşir veya kaybolursa seçim
 * düşürülür; çağıran eski sayıyı kaldırır.
 */
class VehicleTracker(private val config: TrackerConfig = TrackerConfig()) {

    data class Observation(val box: BoxF, val mask: InstanceMask)

    private class Track(
        val id: Int,
        var box: BoxF,
        var mask: InstanceMask,
        var cx: Float,
        var cy: Float,
        var vx: Float = 0f,
        var vy: Float = 0f,
        var missed: Int = 0
    )

    data class Update(
        /** Her gözlem için takip kimliği (gözlem sırasıyla). */
        val trackIds: IntArray,
        /** Seçili izin bu karedeki gözlem indeksi; yoksa null. */
        val selectedIndex: Int?,
        /** Seçim bu karede düşürüldü mü (kayıp veya belirsiz)? */
        val selectionDropped: Boolean
    )

    private val tracks = ArrayList<Track>()
    private var nextId = 1
    private var plane: LetterboxSpec? = null

    var selectedTrackId: Int? = null
        private set

    fun reset() {
        tracks.clear()
        selectedTrackId = null
        plane = null
    }

    fun select(trackId: Int?) { selectedTrackId = trackId }

    fun update(observations: List<Observation>, letterbox: LetterboxSpec): Update {
        if (plane != null && plane != letterbox) {
            // Çözünürlük/kamera değişti: maskeler karşılaştırılamaz.
            reset()
        }
        plane = letterbox
        val thr = InstanceMask.thresholdByte(config.maskThreshold)
        val centroids = observations.map { it.mask.centroid(thr) ?: ((it.box.x1 + it.box.x2) / 2f to (it.box.y1 + it.box.y2) / 2f) }

        fun gatedIou(t: Track, i: Int): Float {
            val (ox, oy) = centroids[i]
            val px = t.cx + t.vx
            val py = t.cy + t.vy
            val diag = max(1f, hypot(t.box.width, t.box.height))
            if (hypot(ox - px, oy - py) / diag > config.maxNormalizedMotion) return 0f
            return InstanceMask.iou(t.mask, observations[i].mask, thr)
        }

        val ious = Array(tracks.size) { ti -> FloatArray(observations.size) { oi -> gatedIou(tracks[ti], oi) } }
        val assigned = IntArray(observations.size) { -1 }
        val trackUsed = BooleanArray(tracks.size)
        var selectionDropped = false
        var selectedIndex: Int? = null

        // 1) Seçili iz önce ve belirsizlik denetimiyle eşlenir.
        val selId = selectedTrackId
        if (selId != null) {
            val ti = tracks.indexOfFirst { it.id == selId }
            if (ti < 0) {
                selectionDropped = true
            } else {
                val ranked = observations.indices.map { it to ious[ti][it] }
                    .filter { it.second >= config.minIou }
                    .sortedByDescending { it.second }
                if (ranked.isEmpty()) {
                    selectionDropped = true
                } else if (ranked.size > 1 && ranked[1].second >= ranked[0].second - config.ambiguityMargin) {
                    selectionDropped = true
                } else {
                    assigned[ranked[0].first] = ti
                    trackUsed[ti] = true
                    selectedIndex = ranked[0].first
                }
            }
            if (selectionDropped) selectedTrackId = null
        }

        // 2) Kalanlar açgözlü (yüksek IoU önce).
        val pairs = ArrayList<Triple<Int, Int, Float>>()
        for (ti in tracks.indices) if (!trackUsed[ti]) for (oi in observations.indices) {
            if (assigned[oi] < 0 && ious[ti][oi] >= config.minIou) pairs.add(Triple(ti, oi, ious[ti][oi]))
        }
        pairs.sortByDescending { it.third }
        for ((ti, oi, _) in pairs) {
            if (trackUsed[ti] || assigned[oi] >= 0) continue
            trackUsed[ti] = true
            assigned[oi] = ti
        }

        // 3) İzleri güncelle, yenilerini oluştur, kaybolanları yaşlandır.
        val ids = IntArray(observations.size)
        for (oi in observations.indices) {
            val (cx, cy) = centroids[oi]
            val ti = assigned[oi]
            if (ti >= 0) {
                val t = tracks[ti]
                t.vx = cx - t.cx; t.vy = cy - t.cy
                t.cx = cx; t.cy = cy
                t.box = observations[oi].box; t.mask = observations[oi].mask; t.missed = 0
                ids[oi] = t.id
            } else {
                val t = Track(nextId++, observations[oi].box, observations[oi].mask, cx, cy)
                tracks.add(t)
                ids[oi] = t.id
            }
        }
        for (ti in trackUsed.indices) if (!trackUsed[ti]) tracks[ti].missed++
        tracks.removeAll { it.missed > config.maxMissedFrames }
        return Update(ids, selectedIndex, selectionDropped)
    }
}
