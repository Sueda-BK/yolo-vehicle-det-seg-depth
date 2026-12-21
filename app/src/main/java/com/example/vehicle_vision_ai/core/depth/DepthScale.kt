package com.example.vehicle_vision_ai.core.depth

import java.util.Locale
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.sqrt

/**
 * Renklendirmede kullanılan derinlik aralığı (metre): [near] kırmızı, [far] mavi.
 * [knots] verilirse (otomatik mod) sahnenin derinlik dağılımının eşit aralıklı yüzdelikleridir
 * (artan, ilk = near, son = far): renkler piksellere eşit dağıtılır (histogram eşitleme), böylece
 * sahnede çok yer kaplayan aracın içindeki küçük derinlik farkları da ayrı renklerle görünür.
 */
class DepthRange(val near: Float, val far: Float, val adaptive: Boolean, val knots: FloatArray? = null) {
    init { require(near > 0f && far > near) { "Geçersiz aralık" } }

    override fun equals(other: Any?): Boolean = other is DepthRange && other.near == near && other.far == far &&
        other.adaptive == adaptive && (other.knots?.contentEquals(knots) ?: (knots == null))

    override fun hashCode(): Int = (near.hashCode() * 31 + far.hashCode()) * 31 + adaptive.hashCode()
}

/**
 * Derinlik renk skalası (iki panel ortak). Yakın nokta kırmızı, uzaklaştıkça turuncu → sarı →
 * yeşil → camgöbeği → mavi (Turbo paleti, ters). Otomatik modda aralık sahnedeki derinliklerin
 * %2–%98 dilimidir ve renkler dağılıma göre eşitlenir (canlıda yumuşatılır); böylece masa üstü
 * ya da 30 m'lik yol sahnesinde de tüm renk yelpazesi kullanılır. Sabit modda logaritmik 0,5–20 m. Renk yalnızca
 * görselleştirmedir; ölçüm ham metre değerinden yapılır.
 */
object DepthScale {

    /** Sabit mod: 0,5–20 m. Görsel skalanın üst sınırı 20 m'dir. */
    const val VISUAL_MAX_METERS = 20f
    val FIXED_RANGE = DepthRange(0.5f, VISUAL_MAX_METERS, adaptive = false)

    /** Geçersiz (NaN, sonsuz, ≤0) değerler için harita rengi. */
    const val INVALID_ARGB: Int = 0xFF4A4F5A.toInt()

    private const val LUT_SIZE = 1024
    /** lut[0] = yakın (kırmızı), lut[1023] = uzak (mavi). Turbo'nun çok koyu uçları kırpılır. */
    private val lut: IntArray = IntArray(LUT_SIZE) { i ->
        val t = i / (LUT_SIZE - 1f)
        turbo(0.95f - 0.87f * t)
    }

    fun isValid(meters: Float): Boolean = meters.isFinite() && meters > 0f

    /** 0 (yakın) … 1 (uzak) konum: düğümler varsa parçalı doğrusal (eşitlenmiş), yoksa logaritmik. */
    fun position(meters: Float, range: DepthRange): Float {
        val m = meters.coerceIn(range.near, range.far)
        val k = range.knots
        if (k != null && k.size >= 2) {
            var lo = 0
            var hi = k.size - 1
            while (hi - lo > 1) {
                val mid = (lo + hi) ushr 1
                if (k[mid] <= m) lo = mid else hi = mid
            }
            val span = k[hi] - k[lo]
            val f = if (span <= 0f) 0f else (m - k[lo]) / span
            return ((lo + f.coerceIn(0f, 1f)) / (k.size - 1)).coerceIn(0f, 1f)
        }
        return (ln(m / range.near) / ln(range.far / range.near)).coerceIn(0f, 1f)
    }

    fun metersAt(position: Float, range: DepthRange): Float {
        val p = position.coerceIn(0f, 1f)
        val k = range.knots
        if (k != null && k.size >= 2) {
            val x = p * (k.size - 1)
            val i = x.toInt().coerceAtMost(k.size - 2)
            return k[i] + (k[i + 1] - k[i]) * (x - i)
        }
        return range.near * exp(p * ln(range.far / range.near))
    }

    fun colorFor(meters: Float, range: DepthRange): Int {
        if (!isValid(meters)) return INVALID_ARGB
        return lut[(position(meters, range) * (LUT_SIZE - 1) + 0.5f).toInt().coerceIn(0, LUT_SIZE - 1)]
    }

    /** Sabit skala (0,5–20 m). */
    fun colorFor(meters: Float): Int = colorFor(meters, FIXED_RANGE)

    fun nearColor(): Int = lut[0]
    fun farColor(): Int = lut[LUT_SIZE - 1]

    /**
     * Sahnedeki (dolgu dışı) geçerli değerlerin [lowPercentile]–[highPercentile] dilimi.
     * Hız için ızgara [step] adımla örneklenir. Aralık en az %30 genişlikte tutulur.
     */
    fun robustRange(values: FloatArray, width: Int, x0: Int, y0: Int, x1: Int, y1: Int,
                    step: Int = 4, lowPercentile: Float = 0.02f, highPercentile: Float = 0.98f): DepthRange? {
        val samples = FloatArray(((x1 - x0) / step + 1) * ((y1 - y0) / step + 1))
        var n = 0
        var y = y0
        while (y < y1) {
            var x = x0
            while (x < x1) {
                val v = values[y * width + x]
                if (isValid(v)) samples[n++] = v
                x += step
            }
            y += step
        }
        if (n < 16) return null
        java.util.Arrays.sort(samples, 0, n)
        var lo = samples[((n - 1) * lowPercentile).toInt()]
        var hi = samples[((n - 1) * highPercentile).toInt()]
        lo = lo.coerceAtLeast(0.05f)
        if (hi < lo * 1.3f) {
            val mid = sqrt(lo * hi)
            lo = mid / 1.14f; hi = mid * 1.14f
        }
        // Eşit aralıklı yüzdelik düğümleri (KNOTS+1 adet), kesin artan ve [lo, hi] içinde
        val knots = FloatArray(KNOTS + 1)
        val minStep = (hi - lo) / (KNOTS * 20f)
        for (i in 0..KNOTS) {
            val q = lowPercentile + (highPercentile - lowPercentile) * i / KNOTS
            var v = samples[((n - 1) * q).toInt()].coerceIn(lo, hi)
            if (i > 0 && v < knots[i - 1] + minStep) v = knots[i - 1] + minStep
            knots[i] = v
        }
        knots[0] = lo
        if (knots[KNOTS] < hi) knots[KNOTS] = hi
        val far = knots[KNOTS]
        return DepthRange(lo, far, adaptive = true, knots = knots)
    }

    /** Otomatik moddaki yüzdelik düğüm aralığı sayısı. */
    const val KNOTS = 16

    /** Canlıda titremeyi önlemek için log uzayında üstel yumuşatma. */
    fun smooth(prev: DepthRange?, next: DepthRange, alpha: Float = 0.3f): DepthRange {
        if (prev == null || !prev.adaptive) return next
        fun mix(a: Float, b: Float) = exp((1 - alpha) * ln(a) + alpha * ln(b))
        val pk = prev.knots
        val nk = next.knots
        if (pk != null && nk != null && pk.size == nk.size) {
            val k = FloatArray(nk.size) { mix(pk[it], nk[it]) }
            for (i in 1 until k.size) if (k[i] <= k[i - 1]) k[i] = k[i - 1] * 1.001f
            return DepthRange(k.first(), k.last(), adaptive = true, knots = k)
        }
        val n = mix(prev.near, next.near)
        return DepthRange(n, maxOf(mix(prev.far, next.far), n * 1.3f), adaptive = true)
    }

    /** Turbo (Google, polinom yaklaşımı): 0 koyu mavi … 1 koyu kırmızı. */
    fun turbo(x: Float): Int {
        val t = x.coerceIn(0f, 1f).toDouble()
        val r = 0.13572138 + t * (4.61539260 + t * (-42.66032258 + t * (132.13108234 + t * (-152.94239396 + t * 59.28637943))))
        val g = 0.09140261 + t * (2.19418839 + t * (4.84296658 + t * (-14.18503333 + t * (4.27729857 + t * 2.82956604))))
        val b = 0.10667330 + t * (12.64194608 + t * (-60.58204836 + t * (110.36276771 + t * (-89.90310912 + t * 27.34824973))))
        fun c(v: Double) = (v.coerceIn(0.0, 1.0) * 255.0 + 0.5).toInt()
        return (0xFF shl 24) or (c(r) shl 16) or (c(g) shl 8) or c(b)
    }
}

/** Kare başına aralık politikası (ViewModel'e ait, durum tutar). */
class DepthRangePolicy {
    @Volatile var adaptive: Boolean = true
    @Volatile var smoothing: Boolean = false
    private var last: DepthRange? = null

    @Synchronized
    fun next(raw: DepthRange?): DepthRange {
        if (!adaptive || raw == null) return DepthScale.FIXED_RANGE.also { last = null }
        val r = if (smoothing) DepthScale.smooth(last, raw) else raw
        last = r
        return r
    }

    @Synchronized
    fun reset() { last = null }
}

/** Türkçe mesafe metinleri: ondalık virgül, iki basamak. */
object DistanceText {
    private val TR = Locale.forLanguageTag("tr-TR")

    /** 2.3449 → "2,34 m"; 0.004 → "< 0,01 m" (0,00 m gibi yanıltıcı gösterim yok). */
    fun meters(value: Float): String {
        if (!value.isFinite()) return "—"
        if (value < 0.01f) return "< 0,01 m"
        return String.format(TR, "%.2f m", value)
    }

    fun distanceTitle(value: Float): String = "Araca uzaklık ≈ ${meters(value)}"

    fun subtitle(value: Float, lowConfidence: Boolean): String = buildString {
        append("Görünen en yakın nokta • tahmini")
        if (value > DepthScale.VISUAL_MAX_METERS) append(" • 20 m üzeri")
        if (lowConfidence) append("\nTekil tahmin • güven düşük")
    }

    fun millis(value: Double): String = String.format(TR, "%.0f ms", value)

    fun fps(value: Double): String = String.format(TR, "%.1f FPS", value)
}
