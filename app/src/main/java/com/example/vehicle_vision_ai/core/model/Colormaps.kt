package com.example.vehicle_vision_ai.core.model

import android.graphics.Bitmap
import com.example.vehicle_vision_ai.core.depth.DepthGrid
import com.example.vehicle_vision_ai.core.depth.DepthRange
import com.example.vehicle_vision_ai.core.depth.DepthScale
import com.example.vehicle_vision_ai.core.yolo.InstanceMask

/**
 * Derinlik görselleri. İki panel aynı aralığı ve paleti ([DepthScale]) kullanır. Ham
 * FloatArray değiştirilmez; renkler ayrı bitmap'lere yazılır. Bitmap'ler yalnızca içerik
 * (dolgu dışı) bölge boyutundadır; araç başına tam çözünürlüklü bitmap oluşturulmaz.
 */
object Colormaps {

    /** Tüm sahnenin renkli derinlik haritası (içerik bölgesi). Geçersiz değerler gri. */
    fun renderDepthMap(grid: DepthGrid, range: DepthRange): Bitmap {
        val lb = grid.letterbox
        val w = lb.scaledWidth
        val h = lb.scaledHeight
        val px = IntArray(w * h)
        for (y in 0 until h) {
            val gy = lb.contentTop + y
            val row = gy * grid.width
            for (x in 0 until w) {
                px[y * w + x] = DepthScale.colorFor(grid.values[row + lb.contentLeft + x], range)
            }
        }
        return Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888)
    }

    /**
     * Yalnızca araç maskelerinin içini piksel bazında aynı derinlik renkleriyle boyar (opak);
     * çevre saydam kalır. Saydamlık (varsayılan %30) çizim sırasında uygulanır. Geçersiz derinlik
     * saydam bırakılır.
     */
    fun renderVehicleFill(grid: DepthGrid, masks: List<InstanceMask>, thresholdByte: Int, range: DepthRange): Bitmap {
        val lb = grid.letterbox
        val w = lb.scaledWidth
        val h = lb.scaledHeight
        val px = IntArray(w * h)
        for (m in masks) {
            val x0 = maxOf(m.left, lb.contentLeft)
            val x1 = minOf(m.right, lb.contentRight)
            val y0 = maxOf(m.top, lb.contentTop)
            val y1 = minOf(m.bottom, lb.contentBottom)
            for (y in y0 until y1) for (x in x0 until x1) {
                if (!m.isOn(x, y, thresholdByte)) continue
                val d = grid.values[y * grid.width + x]
                if (DepthScale.isValid(d)) px[(y - lb.contentTop) * w + (x - lb.contentLeft)] = DepthScale.colorFor(d, range)
            }
        }
        return Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888)
    }

    /** Segmentasyon maskeleri: düşük skordan yükseğe, sınıf rengiyle (opak; saydamlık çizimde). */
    fun renderClassMasks(
        contentLeft: Int, contentTop: Int, width: Int, height: Int,
        masks: List<Pair<InstanceMask, Int>>, thresholdByte: Int
    ): Bitmap {
        val px = IntArray(width * height)
        for ((m, argb) in masks) {
            val x0 = maxOf(m.left, contentLeft)
            val x1 = minOf(m.right, contentLeft + width)
            val y0 = maxOf(m.top, contentTop)
            val y1 = minOf(m.bottom, contentTop + height)
            for (y in y0 until y1) for (x in x0 until x1) {
                if (m.isOn(x, y, thresholdByte)) px[(y - contentTop) * width + (x - contentLeft)] = argb
            }
        }
        return Bitmap.createBitmap(px, width, height, Bitmap.Config.ARGB_8888)
    }
}
