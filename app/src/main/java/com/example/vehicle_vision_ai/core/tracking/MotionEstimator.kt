package com.example.vehicle_vision_ai.core.tracking

import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/** Küçültülmüş gri görüntü. [scale] = gri piksel / kaynak piksel. */
class GrayImage(val width: Int, val height: Int, val data: ByteArray, val scale: Float) {
    fun at(x: Int, y: Int): Int = data[y * width + x].toInt() and 0xFF
}

/** Kaynak piksel cinsinden kayma. */
data class Shift(val dx: Float, val dy: Float, val error: Float, val reliable: Boolean) {
    companion object {
        val ZERO = Shift(0f, 0f, 0f, true)
    }
}

/** Bir kutu, kaynak piksel koordinatında. */
data class SourceBox(val x1: Float, val y1: Float, val x2: Float, val y2: Float)

/**
 * İki analiz arasında katmanları kamera görüntüsüyle birlikte taşımak için hafif hareket tahmini.
 * Model çıktısı değiştirilmez; yalnızca ekrandaki çizim kaydırılır. Son analiz karesi (referans)
 * ile güncel önizleme karesi arasında, küçültülmüş gri görüntülerde blok eşleştirme (SAD) yapılır:
 * önce yarım çözünürlükte geniş arama ile genel kayma, sonra her nesne için onun etrafında ince
 * arama. Referans hep analiz karesi olduğundan hata birikmez.
 */
object MotionEstimator {

    const val DEFAULT_WIDTH = 160

    /** ARGB → gri, kutu ortalamalı küçültme. */
    fun fromArgb(argb: IntArray, srcW: Int, srcH: Int, targetWidth: Int = DEFAULT_WIDTH): GrayImage {
        val tw = min(targetWidth, srcW).coerceAtLeast(1)
        val th = max(1, (srcH.toLong() * tw / srcW).toInt())
        val out = ByteArray(tw * th)
        for (y in 0 until th) {
            val sy0 = (y.toLong() * srcH / th).toInt()
            val sy1 = max(sy0 + 1, ((y + 1).toLong() * srcH / th).toInt())
            for (x in 0 until tw) {
                val sx0 = (x.toLong() * srcW / tw).toInt()
                val sx1 = max(sx0 + 1, ((x + 1).toLong() * srcW / tw).toInt())
                var sum = 0
                var n = 0
                var yy = sy0
                while (yy < sy1) {
                    var xx = sx0
                    val row = yy * srcW
                    while (xx < sx1) {
                        val p = argb[row + xx]
                        sum += (((p shr 16) and 0xFF) * 77 + ((p shr 8) and 0xFF) * 150 + (p and 0xFF) * 29) shr 8
                        n++
                        xx += 1
                    }
                    yy += 1
                }
                out[y * tw + x] = (sum / n).toByte()
            }
        }
        return GrayImage(tw, th, out, tw.toFloat() / srcW)
    }

    fun half(g: GrayImage): GrayImage {
        val w = max(1, g.width / 2)
        val h = max(1, g.height / 2)
        val out = ByteArray(w * h)
        for (y in 0 until h) for (x in 0 until w) {
            val s = g.at(min(2 * x, g.width - 1), min(2 * y, g.height - 1)) + g.at(min(2 * x + 1, g.width - 1), min(2 * y, g.height - 1)) +
                g.at(min(2 * x, g.width - 1), min(2 * y + 1, g.height - 1)) + g.at(min(2 * x + 1, g.width - 1), min(2 * y + 1, g.height - 1))
            out[y * w + x] = (s / 4).toByte()
        }
        return GrayImage(w, h, out, g.scale * w / g.width)
    }

    /** Görüntünün orta %70'i üzerinden genel (kamera) kayması; yarım çözünürlük, geniş arama. */
    fun globalShift(ref: GrayImage, cur: GrayImage, searchFraction: Float = 0.25f): Shift {
        val r = half(ref)
        val c = half(cur)
        val box = SourceBox(r.width * 0.15f / r.scale, r.height * 0.15f / r.scale, r.width * 0.85f / r.scale, r.height * 0.85f / r.scale)
        val search = max(4, (r.width * searchFraction).roundToInt())
        return match(r, c, box, 0f, 0f, search, step = 2)
    }

    /** Bir nesne kutusunun kayması: [prior] (kaynak piksel) çevresinde ince arama. */
    fun objectShift(ref: GrayImage, cur: GrayImage, box: SourceBox, prior: Shift, search: Int = 6): Shift =
        match(ref, cur, box, prior.dx, prior.dy, search, step = 1)

    private fun match(ref: GrayImage, cur: GrayImage, box: SourceBox, priorDx: Float, priorDy: Float, search: Int, step: Int): Shift {
        val s = ref.scale
        // Kutunun iç %80'i (kenardaki arka plan eşleşmeyi bozmasın)
        val bw = (box.x2 - box.x1) * s
        val bh = (box.y2 - box.y1) * s
        val gx0 = (box.x1 * s + bw * 0.1f).toInt().coerceIn(0, ref.width - 1)
        val gy0 = (box.y1 * s + bh * 0.1f).toInt().coerceIn(0, ref.height - 1)
        val gx1 = (box.x2 * s - bw * 0.1f).toInt().coerceIn(gx0 + 1, ref.width)
        val gy1 = (box.y2 * s - bh * 0.1f).toInt().coerceIn(gy0 + 1, ref.height)
        val area = (gx1 - gx0) * (gy1 - gy0)
        if (area < 16) return Shift(priorDx, priorDy, Float.MAX_VALUE, false)
        val stride = max(1, ceil(sqrt(area / 900.0)).toInt())
        val cx = (priorDx * s).roundToInt()
        val cy = (priorDy * s).roundToInt()

        fun cost(ox: Int, oy: Int): Float {
            var sum = 0L
            var n = 0
            var total = 0
            var y = gy0
            while (y < gy1) {
                val ty = y + oy
                var x = gx0
                while (x < gx1) {
                    total++
                    val tx = x + ox
                    if (tx in 0 until cur.width && ty in 0 until cur.height) {
                        sum += abs(ref.at(x, y) - cur.at(tx, ty))
                        n++
                    }
                    x += stride
                }
                y += stride
            }
            return if (n * 2 < total || n == 0) Float.MAX_VALUE else sum.toFloat() / n
        }

        var best = Float.MAX_VALUE
        var bx = cx
        var by = cy
        var oy = cy - search
        while (oy <= cy + search) {
            var ox = cx - search
            while (ox <= cx + search) {
                val c = cost(ox, oy)
                // Eşitlikte önceki kaymaya yakın olan tercih edilir (titremeyi azaltır)
                if (c < best || (c == best && abs(ox - cx) + abs(oy - cy) < abs(bx - cx) + abs(by - cy))) {
                    best = c; bx = ox; by = oy
                }
                ox += step
            }
            oy += step
        }
        if (step > 1) {
            val ox0 = bx
            val oy0 = by
            for (dy in -1..1) for (dx in -1..1) {
                val c = cost(ox0 + dx, oy0 + dy)
                if (c < best) { best = c; bx = ox0 + dx; by = oy0 + dy }
            }
        }
        val reliable = best < RELIABLE_SAD
        return Shift(bx / s, by / s, best, reliable)
    }

    /** Ortalama mutlak gri fark eşiği: üstündeyse eşleşme güvenilmez sayılır. */
    const val RELIABLE_SAD = 28f
}

/**
 * Son analiz sonucuna göre katman kaymaları. [objectShifts] sonucun nesne listesiyle aynı sıradadır
 * (Detection kutuları / Segmentation nesneleri / Depth araçları). [dominant] birleşik maske/dolgu
 * görüntüleri için kullanılır.
 */
data class OverlayMotion(
    val resultFrameId: Long,
    val objectShifts: List<Shift>,
    val dominant: Shift
)

/** Bir analiz sonucunun referansı; her yeni önizleme karesi için kaymaları hesaplar. */
class OverlayTracker(
    private val resultFrameId: Long,
    private val ref: GrayImage,
    private val boxes: List<SourceBox>
) {
    private var priors: MutableList<Shift> = MutableList(boxes.size) { Shift.ZERO }
    private var lastGlobal: Shift = Shift.ZERO

    val frameId: Long get() = resultFrameId

    fun update(cur: GrayImage): OverlayMotion {
        if (cur.width != ref.width || cur.height != ref.height) {
            return OverlayMotion(resultFrameId, priors.toList(), lastGlobal)
        }
        val g = MotionEstimator.globalShift(ref, cur)
        if (g.reliable) lastGlobal = g
        val shifts = boxes.mapIndexed { i, b ->
            // Önceki kayma ile genel kaymadan hangisi daha iyi başlangıçsa onun çevresinde ara
            val a = MotionEstimator.objectShift(ref, cur, b, priors[i])
            val c = if (lastGlobal != priors[i]) MotionEstimator.objectShift(ref, cur, b, lastGlobal) else a
            val best = if (c.error < a.error) c else a
            if (best.reliable) priors[i] = best
            if (best.reliable) best else priors[i]
        }
        val dominant = if (shifts.isEmpty()) lastGlobal else {
            val xs = shifts.map { it.dx }.sorted()
            val ys = shifts.map { it.dy }.sorted()
            Shift(xs[xs.size / 2], ys[ys.size / 2], 0f, true)
        }
        return OverlayMotion(resultFrameId, shifts, dominant)
    }
}
