package com.example.vehicle_vision_ai.core.yolo

import com.example.vehicle_vision_ai.core.geometry.LetterboxSpec
import com.example.vehicle_vision_ai.core.model.BoxEncoding
import com.example.vehicle_vision_ai.core.model.BoxUnits
import com.example.vehicle_vision_ai.core.model.InputLayout
import com.example.vehicle_vision_ai.core.model.ResolvedModelSpec
import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/**
 * Merkezi ve ayarlanabilir YOLO eşikleri. [classConfidence] ile belirli sınıflar (ör. yalnızca
 * car) için daha yüksek güven eşiği verilebilir; diğer sınıflar [confidence] kullanır.
 */
data class YoloThresholds(
    val confidence: Float = 0.45f,
    val iou: Float = 0.45f,
    val mask: Float = 0.50f,
    val maxDetections: Int = 100,
    val preNmsTopK: Int = 2000,
    val classConfidence: Map<Int, Float> = emptyMap()
) {
    fun confidenceFor(classId: Int): Float = classConfidence[classId] ?: confidence

    /** Ön filtre: hiçbir sınıf bu değerin altında kabul edilmez. */
    val minConfidence: Float get() = minOf(confidence, classConfidence.values.minOrNull() ?: confidence)
}

/** Model düzlemi piksel kutusu (x2/y2 dahil değil, sürekli koordinat). */
data class BoxF(val x1: Float, val y1: Float, val x2: Float, val y2: Float) {
    val width: Float get() = max(0f, x2 - x1)
    val height: Float get() = max(0f, y2 - y1)
    val area: Float get() = width * height
    fun contains(x: Float, y: Float) = x >= x1 && x < x2 && y >= y1 && y < y2

    fun iou(o: BoxF): Float {
        val ix = max(0f, min(x2, o.x2) - max(x1, o.x1))
        val iy = max(0f, min(y2, o.y2) - max(y1, o.y1))
        val inter = ix * iy
        val union = area + o.area - inter
        return if (union <= 0f) 0f else inter / union
    }
}

data class YoloCandidate(
    val classId: Int,
    val score: Float,
    /** Model giriş düzleminde piksel kutusu. */
    val box: BoxF,
    /** Ham çıktıdaki aday indeksi (maske katsayıları buradan okunur). */
    val candidateIndex: Int
)

data class SegInstance(
    val id: Int,
    val classId: Int,
    val score: Float,
    val box: BoxF,
    val mask: InstanceMask
)

object YoloDecoder {

    /**
     * Ham veya end2end tahmin tensörünü adaylara çözer. Ham çıktıda sınıf bazlı NMS uygulanır,
     * end2end çıktıda tekrar bastırma yapılmaz.
     */
    fun decode(spec: ResolvedModelSpec, preds: FloatArray, t: YoloThresholds): List<YoloCandidate> {
        val n = spec.numCandidates
        val c = spec.numChannels
        require(preds.size >= n * c) { "Tahmin tamponu kısa: ${preds.size} < ${n * c}" }
        val cf = spec.predsChannelsFirst
        fun at(ch: Int, a: Int): Float = if (cf) preds[ch * n + a] else preds[a * c + ch]
        val unit = if (spec.profile.boxUnits == BoxUnits.NORMALIZED) spec.inputSize.toFloat() else 1f
        val nc = spec.numClasses
        val out = ArrayList<YoloCandidate>()

        if (spec.end2end) {
            for (a in 0 until n) {
                val score = at(4, a)
                if (!(score >= t.minConfidence)) continue
                val cls = at(5, a).let { if (it.isFinite()) it.toInt() else -1 }
                if (cls < 0 || cls >= nc) continue
                if (!(score >= t.confidenceFor(cls))) continue
                val box = toBox(spec.profile.end2endBoxEncoding, at(0, a), at(1, a), at(2, a), at(3, a), unit) ?: continue
                out.add(YoloCandidate(cls, score, box, a))
            }
            out.sortByDescending { it.score }
            return if (out.size > t.maxDetections) out.subList(0, t.maxDetections).toList() else out
        }

        for (a in 0 until n) {
            var best = -1
            var bestScore = Float.NEGATIVE_INFINITY
            for (k in 0 until nc) {
                val s = at(4 + k, a)
                if (s > bestScore) { bestScore = s; best = k }
            }
            if (best < 0 || !(bestScore >= t.confidenceFor(best))) continue
            val box = toBox(spec.profile.rawBoxEncoding, at(0, a), at(1, a), at(2, a), at(3, a), unit) ?: continue
            out.add(YoloCandidate(best, bestScore, box, a))
        }
        out.sortByDescending { it.score }
        val pre = if (out.size > t.preNmsTopK) out.subList(0, t.preNmsTopK) else out
        return classwiseNms(pre, t.iou, t.maxDetections)
    }

    private fun toBox(enc: BoxEncoding, a: Float, b: Float, c: Float, d: Float, unit: Float): BoxF? {
        if (!a.isFinite() || !b.isFinite() || !c.isFinite() || !d.isFinite()) return null
        val box = when (enc) {
            BoxEncoding.CXCYWH -> BoxF((a - c / 2f) * unit, (b - d / 2f) * unit, (a + c / 2f) * unit, (b + d / 2f) * unit)
            BoxEncoding.XYXY -> BoxF(a * unit, b * unit, c * unit, d * unit)
        }
        return if (box.width <= 0f || box.height <= 0f) null else box
    }

    /** Sınıf bazlı açgözlü NMS; girdi skora göre azalan sıralı olmalı. Sonuç da skor sıralı. */
    fun classwiseNms(sorted: List<YoloCandidate>, iouThreshold: Float, maxDetections: Int): List<YoloCandidate> {
        val keep = ArrayList<YoloCandidate>()
        val suppressed = BooleanArray(sorted.size)
        for (i in sorted.indices) {
            if (suppressed[i]) continue
            val a = sorted[i]
            keep.add(a)
            if (keep.size >= maxDetections) break
            for (j in i + 1 until sorted.size) {
                if (suppressed[j]) continue
                val b = sorted[j]
                if (b.classId == a.classId && a.box.iou(b.box) > iouThreshold) suppressed[j] = true
            }
        }
        return keep
    }

    /** Aday için maske katsayılarını okur. */
    fun coefficients(spec: ResolvedModelSpec, preds: FloatArray, candidateIndex: Int): FloatArray {
        val nm = spec.maskCoefficients
        val offset = if (spec.end2end) 6 else 4 + spec.numClasses
        val n = spec.numCandidates
        val c = spec.numChannels
        return FloatArray(nm) { k ->
            val ch = offset + k
            if (spec.predsChannelsFirst) preds[ch * n + candidateIndex] else preds[candidateIndex * c + ch]
        }
    }

    /**
     * Prototip × katsayı → logit (prototip çözünürlüğünde, yalnızca gereken pencere), sonra
     * align_corners=False çift doğrusal yukarı örnekleme ile model düzlemine taşınır, sigmoid
     * uygulanır ve kutuya kırpılır. (Doğrusal birleşimin çift doğrusal örneklemesi, örneklenmiş
     * prototiplerin doğrusal birleşimine eşittir; bu yüzden sonuç önce-yukarı-örnekle ile aynıdır.)
     * Dolgu bölgesi maskeye girmez.
     */
    fun buildMask(
        spec: ResolvedModelSpec,
        proto: FloatArray,
        coefs: FloatArray,
        box: BoxF,
        letterbox: LetterboxSpec
    ): InstanceMask {
        val ph = spec.protoHeight
        val pw = spec.protoWidth
        val nm = spec.maskCoefficients
        require(proto.size >= ph * pw * nm) { "Prototip tamponu kısa" }
        val rx0 = max(floor(box.x1).toInt(), letterbox.contentLeft)
        val ry0 = max(floor(box.y1).toInt(), letterbox.contentTop)
        val rx1 = min(ceil(box.x2).toInt(), letterbox.contentRight)
        val ry1 = min(ceil(box.y2).toInt(), letterbox.contentBottom)
        if (rx1 <= rx0 || ry1 <= ry0) return InstanceMask.empty()

        val sx = spec.inputSize.toFloat() / pw
        val sy = spec.inputSize.toFloat() / ph
        // Gerekli prototip penceresi
        val u0 = (rx0 + 0.5f) / sx - 0.5f
        val u1 = (rx1 - 0.5f) / sx - 0.5f
        val v0 = (ry0 + 0.5f) / sy - 0.5f
        val v1 = (ry1 - 0.5f) / sy - 0.5f
        val pcx0 = floor(u0).toInt().coerceIn(0, pw - 1)
        val pcx1 = (floor(u1).toInt() + 1).coerceIn(0, pw - 1)
        val pcy0 = floor(v0).toInt().coerceIn(0, ph - 1)
        val pcy1 = (floor(v1).toInt() + 1).coerceIn(0, ph - 1)
        val lw = pcx1 - pcx0 + 1
        val lh = pcy1 - pcy0 + 1
        val logits = FloatArray(lw * lh)
        val nchw = spec.protoLayout == InputLayout.NCHW
        val plane = ph * pw
        for (j in 0 until lh) {
            val py = pcy0 + j
            for (i in 0 until lw) {
                val px = pcx0 + i
                var s = 0f
                if (nchw) {
                    val base = py * pw + px
                    for (k in 0 until nm) s += coefs[k] * proto[k * plane + base]
                } else {
                    val base = (py * pw + px) * nm
                    for (k in 0 until nm) s += coefs[k] * proto[base + k]
                }
                logits[j * lw + i] = s
            }
        }

        val w = rx1 - rx0
        val h = ry1 - ry0
        val out = ByteArray(w * h)
        for (y in 0 until h) {
            val my = ry0 + y
            val cyc = my + 0.5f
            if (cyc < box.y1 || cyc > box.y2) continue
            val v = (cyc / sy - 0.5f).coerceIn(0f, (ph - 1).toFloat())
            val vy0 = floor(v).toInt()
            val vy1 = min(vy0 + 1, ph - 1)
            val fy = v - vy0
            val ly0 = (vy0 - pcy0).coerceIn(0, lh - 1)
            val ly1 = (vy1 - pcy0).coerceIn(0, lh - 1)
            for (x in 0 until w) {
                val mx = rx0 + x
                val cxc = mx + 0.5f
                if (cxc < box.x1 || cxc > box.x2) continue
                val u = (cxc / sx - 0.5f).coerceIn(0f, (pw - 1).toFloat())
                val ux0 = floor(u).toInt()
                val ux1 = min(ux0 + 1, pw - 1)
                val fx = u - ux0
                val lx0 = (ux0 - pcx0).coerceIn(0, lw - 1)
                val lx1 = (ux1 - pcx0).coerceIn(0, lw - 1)
                val top = logits[ly0 * lw + lx0] * (1f - fx) + logits[ly0 * lw + lx1] * fx
                val bot = logits[ly1 * lw + lx0] * (1f - fx) + logits[ly1 * lw + lx1] * fx
                val logit = top * (1f - fy) + bot * fy
                val p = 1f / (1f + exp(-logit))
                out[y * w + x] = (p * 255f + 0.5f).toInt().coerceIn(0, 255).toByte()
            }
        }
        return InstanceMask(rx0, ry0, w, h, out)
    }

    /** Segmentasyon: aday çözümleme + her örnek için gerçek maske. */
    fun decodeSegmentation(
        spec: ResolvedModelSpec,
        preds: FloatArray,
        proto: FloatArray,
        letterbox: LetterboxSpec,
        t: YoloThresholds
    ): List<SegInstance> {
        val cands = decode(spec, preds, t)
        val out = ArrayList<SegInstance>(cands.size)
        val thr = InstanceMask.thresholdByte(t.mask)
        for (cand in cands) {
            val clipped = clipToContent(cand.box, letterbox) ?: continue
            val mask = buildMask(spec, proto, coefficients(spec, preds, cand.candidateIndex), cand.box, letterbox)
            if (mask.width == 0 || mask.area(thr) == 0) continue
            out.add(SegInstance(out.size, cand.classId, cand.score, clipped, mask))
        }
        return out
    }

    /** Tespit: kutular içerik bölgesine kırpılır; tamamen dolguda kalanlar atılır. */
    fun decodeDetections(spec: ResolvedModelSpec, preds: FloatArray, letterbox: LetterboxSpec, t: YoloThresholds): List<YoloCandidate> =
        decode(spec, preds, t).mapNotNull { c -> clipToContent(c.box, letterbox)?.let { c.copy(box = it) } }

    fun clipToContent(b: BoxF, lb: LetterboxSpec): BoxF? {
        val r = BoxF(
            b.x1.coerceIn(lb.contentLeft.toFloat(), lb.contentRight.toFloat()),
            b.y1.coerceIn(lb.contentTop.toFloat(), lb.contentBottom.toFloat()),
            b.x2.coerceIn(lb.contentLeft.toFloat(), lb.contentRight.toFloat()),
            b.y2.coerceIn(lb.contentTop.toFloat(), lb.contentBottom.toFloat())
        )
        return if (r.width < 1f || r.height < 1f) null else r
    }
}
