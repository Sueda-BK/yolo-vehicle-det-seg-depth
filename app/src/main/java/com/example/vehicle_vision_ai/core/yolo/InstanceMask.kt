package com.example.vehicle_vision_ai.core.yolo

import kotlin.math.ceil

/**
 * Kompakt ROI maskesi. Model giriş düzleminde (ör. 640×640 letterbox) [left, left+width) ×
 * [top, top+height) bölgesindeki her piksel için 0..255 aralığında maske olasılığı tutar
 * (olasılık = sigmoid(proto × katsayı)). İkili karar, eşiğin bayt karşılığıyla verilir.
 * Maske çizim renginden veya kutudan geri türetilmez; doğrudan model çıktısından üretilir.
 */
class InstanceMask(
    val left: Int,
    val top: Int,
    val width: Int,
    val height: Int,
    /** Satır öncelikli olasılık baytları (işaretsiz), boyut = width*height. */
    val prob: ByteArray
) {
    init {
        require(width >= 0 && height >= 0 && prob.size == width * height) { "Maske boyutu tutarsız" }
    }

    val right: Int get() = left + width
    val bottom: Int get() = top + height

    /** Model düzlemindeki (px,py) pikselinin olasılık baytı; ROI dışında 0. */
    fun probAt(px: Int, py: Int): Int {
        val x = px - left
        val y = py - top
        if (x < 0 || y < 0 || x >= width || y >= height) return 0
        return prob[y * width + x].toInt() and 0xFF
    }

    fun isOn(px: Int, py: Int, thresholdByte: Int): Boolean = probAt(px, py) >= thresholdByte

    fun area(thresholdByte: Int): Int {
        var n = 0
        for (b in prob) if ((b.toInt() and 0xFF) >= thresholdByte) n++
        return n
    }

    /** Ağırlık merkezi (model düzlemi, piksel merkezleri); boşsa null. */
    fun centroid(thresholdByte: Int): Pair<Float, Float>? {
        var sx = 0.0
        var sy = 0.0
        var n = 0
        for (y in 0 until height) {
            val row = y * width
            for (x in 0 until width) {
                if ((prob[row + x].toInt() and 0xFF) >= thresholdByte) {
                    sx += x + 0.5; sy += y + 0.5; n++
                }
            }
        }
        if (n == 0) return null
        return (left + sx / n).toFloat() to (top + sy / n).toFloat()
    }

    companion object {
        /** Olasılık eşiği (0..1) → bayt eşiği. 0.5 → 128. */
        fun thresholdByte(threshold: Float): Int =
            ceil(threshold.coerceIn(0f, 1f) * 255f - 1e-4f).toInt().coerceIn(1, 255)

        fun empty() = InstanceMask(0, 0, 0, 0, ByteArray(0))

        /** Testler ve sentetik veriler için: ikili diziden maske. */
        fun fromBinary(left: Int, top: Int, width: Int, height: Int, on: (x: Int, y: Int) -> Boolean): InstanceMask {
            val p = ByteArray(width * height)
            for (y in 0 until height) for (x in 0 until width) {
                if (on(left + x, top + y)) p[y * width + x] = 255.toByte()
            }
            return InstanceMask(left, top, width, height, p)
        }

        /** Maske IoU'su (aynı model düzleminde). */
        fun iou(a: InstanceMask, b: InstanceMask, thresholdByte: Int): Float {
            val areaA = a.area(thresholdByte)
            val areaB = b.area(thresholdByte)
            if (areaA == 0 || areaB == 0) return 0f
            val x0 = maxOf(a.left, b.left)
            val y0 = maxOf(a.top, b.top)
            val x1 = minOf(a.right, b.right)
            val y1 = minOf(a.bottom, b.bottom)
            var inter = 0
            for (y in y0 until y1) for (x in x0 until x1) {
                if (a.isOn(x, y, thresholdByte) && b.isOn(x, y, thresholdByte)) inter++
            }
            val union = areaA + areaB - inter
            return if (union <= 0) 0f else inter.toFloat() / union
        }
    }
}
