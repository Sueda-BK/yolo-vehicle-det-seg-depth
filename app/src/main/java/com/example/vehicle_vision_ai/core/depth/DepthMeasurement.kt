package com.example.vehicle_vision_ai.core.depth

import com.example.vehicle_vision_ai.core.geometry.LetterboxSpec
import com.example.vehicle_vision_ai.core.geometry.Pt
import com.example.vehicle_vision_ai.core.yolo.BoxF
import com.example.vehicle_vision_ai.core.yolo.InstanceMask
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max

/**
 * Ham derinlik ızgarası (metre, satır öncelikli y*W+x). Renk haritasından bağımsızdır.
 * [letterbox], ızgaranın model düzlemini kaynak görüntüye bağlar; dolgu bölgesi ölçüme girmez.
 */
class DepthGrid(val width: Int, val height: Int, val values: FloatArray, val letterbox: LetterboxSpec) {
    init { require(values.size == width * height) { "Derinlik ızgarası boyutu tutarsız" } }

    fun at(x: Int, y: Int): Float = values[y * width + x]
    fun isContent(x: Int, y: Int): Boolean = letterbox.isContentPixel(x, y)
}

/**
 * En yakın nokta ölçümünün ayarlanabilir parametreleri.
 *
 * Ham minimum, maske kenarındaki taşmalar (zemin/gölge pikselleri) ve tek piksellik derinlik
 * gürültüsü yüzünden sıkça yanlış noktayı seçer. Bu yüzden:
 *  1. Araç maskesi [erosionPx] piksel aşındırılır (kenar taşması ve derinlik kenar karışması atılır).
 *     Küçük araçlarda aşındırılmış maske [minErodedPixels] altına düşerse aşındırma küçültülür.
 *  2. Aşındırılmış maskedeki geçerli değerlerin en düşük [candidatePercentile] dilimi aday olur
 *     (en az [minCandidates], en çok [maxCandidates]).
 *  3. Her aday için (2r+1)×(2r+1) penceredeki ([windowRadius]) aşındırılmış maske içi geçerli
 *     değerlerin medyanı hesaplanır (en az [minWindowSamples] örnek).
 *  4. Medyanı en küçük olan aday seçilir; sonuç o medyandır. Eşitlikte satır öncelikli ilk aday.
 * Penceredeki örneklerin |d − medyan| ≤ max([supportAbsoluteMeters], [supportRelative] × medyan)
 * koşulunu sağlayan oranı [minSupportRatio] altındaysa "güven düşük" işaretlenir.
 */
data class MeasurementConfig(
    val maskThreshold: Float = 0.50f,
    val erosionPx: Int = 4,
    val minErodedPixels: Int = 60,
    val candidatePercentile: Float = 0.03f,
    val minCandidates: Int = 40,
    val maxCandidates: Int = 3000,
    val windowRadius: Int = 2,
    val minWindowSamples: Int = 9,
    val supportAbsoluteMeters: Float = 0.25f,
    val supportRelative: Float = 0.10f,
    val minSupportRatio: Float = 0.6f
)

sealed class VehicleDistance {
    data class Measured(
        val meters: Float,
        /** Derinlik ızgarası piksel indeksi. */
        val gridX: Int,
        val gridY: Int,
        /** Kaynak (dik RGB) görüntüdeki konum (piksel merkezi). */
        val source: Pt,
        /** Ölçümde kullanılan (aşındırılmış maske içi) geçerli örnek sayısı. */
        val validSamples: Int,
        /** Seçilen noktanın penceresinde medyanı destekleyen örnek sayısı. */
        val supportNeighbors: Int,
        val lowConfidence: Boolean
    ) : VehicleDistance()

    data object NoValidSamples : VehicleDistance()
}

object DepthMeasurement {

    /**
     * Seçilen aracın görünür yüzeyindeki kameraya en yakın noktanın sağlam tahmini (bkz.
     * [MeasurementConfig]). Dolgu bölgesi, maske dışı pikseller ve NaN/sonsuz/≤0 değerler hiçbir
     * aşamada kullanılmaz. Derinlik ızgarası piksel merkezleri maske düzlemine en yakın komşu ile
     * eşlenir; iki model aynı letterbox'u kullandığında eşleme birim dönüşümdür.
     */
    fun nearestVisiblePoint(
        depth: DepthGrid,
        mask: InstanceMask,
        maskPlane: LetterboxSpec,
        config: MeasurementConfig = MeasurementConfig()
    ): VehicleDistance {
        val thr = InstanceMask.thresholdByte(config.maskThreshold)
        val identity = depth.letterbox == maskPlane
        val lb = depth.letterbox

        // Çalışma bölgesi (derinlik ızgarası koordinatı)
        val x0: Int; val x1: Int; val y0: Int; val y1: Int
        if (identity) {
            x0 = max(mask.left, lb.contentLeft); x1 = minOf(mask.right, lb.contentRight, depth.width)
            y0 = max(mask.top, lb.contentTop); y1 = minOf(mask.bottom, lb.contentBottom, depth.height)
        } else {
            x0 = lb.contentLeft; x1 = minOf(lb.contentRight, depth.width)
            y0 = lb.contentTop; y1 = minOf(lb.contentBottom, depth.height)
        }
        val w = x1 - x0
        val h = y1 - y0
        if (w <= 0 || h <= 0) return VehicleDistance.NoValidSamples

        val inMask = BooleanArray(w * h)
        var maskCount = 0
        for (y in 0 until h) for (x in 0 until w) {
            if (inMask(depth, mask, maskPlane, identity, x0 + x, y0 + y, thr)) { inMask[y * w + x] = true; maskCount++ }
        }
        if (maskCount == 0) return VehicleDistance.NoValidSamples

        // 1) Aşındırma (küçük araçlarda kademeli küçült)
        var region = inMask
        var r = config.erosionPx
        while (r > 0) {
            val e = erode(inMask, w, h, r)
            if (e.count { it } >= config.minErodedPixels) { region = e; break }
            r--
        }

        // 2) Geçerli değerler ve aday eşiği
        val values = FloatArray(w * h) { Float.NaN }
        var n = 0
        for (i in region.indices) {
            if (!region[i]) continue
            val d = depth.values[(y0 + i / w) * depth.width + x0 + i % w]
            if (d.isFinite() && d > 0f) { values[i] = d; n++ }
        }
        if (n == 0) return VehicleDistance.NoValidSamples
        val sorted = FloatArray(n)
        var k = 0
        for (v in values) if (!v.isNaN()) sorted[k++] = v
        sorted.sort()
        val want = (n * config.candidatePercentile).toInt().coerceIn(minOf(config.minCandidates, n), minOf(config.maxCandidates, n))
        val cutoff = sorted[(want - 1).coerceIn(0, n - 1)]

        // 3–4) Aday başına pencere medyanı, en küçüğü seç
        val rad = config.windowRadius
        val window = FloatArray((2 * rad + 1) * (2 * rad + 1))
        var best = Float.POSITIVE_INFINITY
        var bx = -1
        var by = -1
        var bestCount = 0
        var fallbackBest = Float.POSITIVE_INFINITY
        var fx = -1
        var fy = -1
        for (y in 0 until h) for (x in 0 until w) {
            val v = values[y * w + x]
            if (v.isNaN() || v > cutoff) continue
            var c = 0
            for (dy in -rad..rad) {
                val yy = y + dy
                if (yy < 0 || yy >= h) continue
                for (dx in -rad..rad) {
                    val xx = x + dx
                    if (xx < 0 || xx >= w) continue
                    val q = values[yy * w + xx]
                    if (!q.isNaN()) window[c++] = q
                }
            }
            if (c < config.minWindowSamples) {
                if (v < fallbackBest) { fallbackBest = v; fx = x; fy = y }
                continue
            }
            val med = median(window, c)
            if (med < best) { best = med; bx = x; by = y; bestCount = c }
        }
        var lowConfidence = false
        if (bx < 0) {
            // Çok ince maske: pencere ölçütü sağlanamadı → en düşük değer, güven düşük
            if (fx < 0) return VehicleDistance.NoValidSamples
            best = fallbackBest; bx = fx; by = fy; bestCount = 1; lowConfidence = true
        }

        // Destek: penceredeki değerlerin medyana yakınlığı
        val tol = max(config.supportAbsoluteMeters, config.supportRelative * best)
        var support = 0
        var total = 0
        for (dy in -rad..rad) for (dx in -rad..rad) {
            val xx = bx + dx
            val yy = by + dy
            if (xx < 0 || yy < 0 || xx >= w || yy >= h) continue
            val q = values[yy * w + xx]
            if (q.isNaN()) continue
            total++
            if (abs(q - best) <= tol) support++
        }
        if (total == 0 || support.toFloat() / total < config.minSupportRatio) lowConfidence = true
        if (bestCount < config.minWindowSamples) lowConfidence = true

        val gx = x0 + bx
        val gy = y0 + by
        return VehicleDistance.Measured(
            meters = best, gridX = gx, gridY = gy,
            source = lb.modelToSource(gx + 0.5f, gy + 0.5f),
            validSamples = n, supportNeighbors = support, lowConfidence = lowConfidence
        )
    }

    /** Kare yapı elemanıyla ikili aşındırma (ayrılabilir: önce yatay, sonra dikey). */
    fun erode(src: BooleanArray, w: Int, h: Int, r: Int): BooleanArray {
        if (r <= 0) return src.copyOf()
        val tmp = BooleanArray(w * h)
        for (y in 0 until h) {
            var run = 0
            val row = y * w
            // her piksel için sağa/sola r içinde hepsi açık mı: koşu uzunluğu ile
            val left = IntArray(w)
            for (x in 0 until w) { run = if (src[row + x]) run + 1 else 0; left[x] = run }
            run = 0
            for (x in w - 1 downTo 0) {
                run = if (src[row + x]) run + 1 else 0
                tmp[row + x] = left[x] > r && run > r
            }
        }
        val out = BooleanArray(w * h)
        val up = IntArray(h)
        for (x in 0 until w) {
            var run = 0
            for (y in 0 until h) { run = if (tmp[y * w + x]) run + 1 else 0; up[y] = run }
            run = 0
            for (y in h - 1 downTo 0) {
                run = if (tmp[y * w + x]) run + 1 else 0
                out[y * w + x] = up[y] > r && run > r
            }
        }
        return out
    }

    private fun median(a: FloatArray, n: Int): Float {
        java.util.Arrays.sort(a, 0, n)
        return if (n % 2 == 1) a[n / 2] else (a[n / 2 - 1] + a[n / 2]) / 2f
    }

    private fun inMask(depth: DepthGrid, mask: InstanceMask, plane: LetterboxSpec, identity: Boolean, x: Int, y: Int, thr: Int): Boolean {
        if (identity) return mask.isOn(x, y, thr)
        val s = depth.letterbox.modelToSource(x + 0.5f, y + 0.5f)
        val m = plane.sourceToModel(s.x, s.y)
        return mask.isOn(floor(m.x).toInt(), floor(m.y).toInt(), thr)
    }
}

/** Seçim için maskeli nesne (depth ekranında: car örnekleri ve parça örnekleri). */
data class MaskedObject(
    /** Kararlı kimlik: canlıda takip kimliği, fotoğrafta örnek kimliği. */
    val id: Int,
    val classId: Int,
    val score: Float,
    val box: BoxF,
    val mask: InstanceMask
)

object VehicleSelection {

    /**
     * Dokunulan model düzlemi pikselinin ait olduğu car maskesini seçer. Çakışmada önce o pikseldeki
     * yüksek maske olasılığı, eşitlikte yüksek nesne güveni, sonra küçük kimlik. Kutunun içi tek
     * başına yeterli değildir. Car maskesi yoksa ve dokunulan nokta bir parça (wheel /
     * front_windscreen) maskesindeyse, parça tek bir araca güvenle eşleşiyorsa o araca yönlendirilir.
     * Arka plan veya belirsiz durumda null.
     */
    fun selectAt(
        px: Int,
        py: Int,
        cars: List<MaskedObject>,
        parts: List<MaskedObject>,
        maskThreshold: Float,
        partOverlapRatio: Float = 0.6f
    ): Int? {
        val thr = InstanceMask.thresholdByte(maskThreshold)
        val hit = cars.filter { it.mask.isOn(px, py, thr) }
            .sortedWith(
                compareByDescending<MaskedObject> { it.mask.probAt(px, py) }
                    .thenByDescending { it.score }
                    .thenBy { it.id }
            )
        if (hit.isNotEmpty()) return hit.first().id

        val partHits = parts.filter { it.mask.isOn(px, py, thr) }
        if (partHits.isEmpty()) return null
        val matched = HashSet<Int>()
        for (part in partHits) {
            val area = part.mask.area(thr)
            if (area == 0) continue
            for (car in cars) {
                if (!car.box.contains(px + 0.5f, py + 0.5f)) continue
                var inside = 0
                val m = part.mask
                for (y in 0 until m.height) for (x in 0 until m.width) {
                    if ((m.prob[y * m.width + x].toInt() and 0xFF) >= thr &&
                        car.box.contains(m.left + x + 0.5f, m.top + y + 0.5f)
                    ) inside++
                }
                if (inside.toFloat() / area >= partOverlapRatio) matched.add(car.id)
            }
        }
        return if (matched.size == 1) matched.first() else null
    }
}
