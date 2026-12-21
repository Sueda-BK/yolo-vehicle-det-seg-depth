package com.example.vehicle_vision_ai.core.recording

import java.nio.ByteBuffer

/**
 * ARGB → YUV 4:2:0 (BT.601 sınırlı aralık). Hedef düzlemler satır/piksel adımlarıyla verilir;
 * MediaCodec.getInputImage() ile gelen I420, NV12 ve NV21 düzenlerinin hepsi desteklenir.
 */
object YuvConverter {

    fun argbToYuv420(
        argb: IntArray, width: Int, height: Int,
        y: ByteBuffer, yRowStride: Int, yPixelStride: Int,
        u: ByteBuffer, uRowStride: Int, uPixelStride: Int,
        v: ByteBuffer, vRowStride: Int, vPixelStride: Int
    ) {
        require(width % 2 == 0 && height % 2 == 0) { "Boyutlar çift olmalı" }
        for (row in 0 until height) {
            val yBase = row * yRowStride
            val src = row * width
            for (col in 0 until width) {
                val p = argb[src + col]
                val r = (p shr 16) and 0xFF
                val g = (p shr 8) and 0xFF
                val b = p and 0xFF
                y.put(yBase + col * yPixelStride, (((66 * r + 129 * g + 25 * b + 128) shr 8) + 16).toByte())
            }
        }
        for (row in 0 until height / 2) {
            for (col in 0 until width / 2) {
                var r = 0; var g = 0; var b = 0
                for (dy in 0..1) for (dx in 0..1) {
                    val p = argb[(row * 2 + dy) * width + col * 2 + dx]
                    r += (p shr 16) and 0xFF; g += (p shr 8) and 0xFF; b += p and 0xFF
                }
                r = (r + 2) shr 2; g = (g + 2) shr 2; b = (b + 2) shr 2
                val uu = ((-38 * r - 74 * g + 112 * b + 128) shr 8) + 128
                val vv = ((112 * r - 94 * g - 18 * b + 128) shr 8) + 128
                u.put(row * uRowStride + col * uPixelStride, uu.coerceIn(0, 255).toByte())
                v.put(row * vRowStride + col * vPixelStride, vv.coerceIn(0, 255).toByte())
            }
        }
    }
}
