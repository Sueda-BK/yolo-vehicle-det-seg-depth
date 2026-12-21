package com.example.vehicle_vision_ai.core.geometry

import kotlin.math.min
import kotlin.math.roundToInt

/** Sürekli (piksel kenarı tabanlı) koordinat. Piksel (i,j)'nin merkezi (i+0.5, j+0.5). */
data class Pt(val x: Float, val y: Float)

/**
 * Letterbox dönüşümü: kaynak görüntü en-boy oranı korunarak dstSize×dstSize kareye ölçeklenir,
 * kalan alan RGB(114,114,114) ile doldurulur. Dört yöndeki tamsayı dolgular ayrı saklanır; tek
 * sayılı toplam dolguda sol/üst = floor(toplam/2), sağ/alt = kalan (Ultralytics ile aynı).
 *
 * Eşleme, gerçek ölçeklenmiş boyutlardan türetilen eksen başına ölçek (scaledW/srcW,
 * scaledH/srcH) kullanır; böylece yuvarlanmış yeniden boyutlandırma ile birebir uyumludur.
 */
data class LetterboxSpec(
    val srcWidth: Int,
    val srcHeight: Int,
    val dstSize: Int,
    val scaledWidth: Int,
    val scaledHeight: Int,
    val padLeft: Int,
    val padTop: Int,
    val padRight: Int,
    val padBottom: Int
) {
    val scaleX: Float get() = scaledWidth.toFloat() / srcWidth
    val scaleY: Float get() = scaledHeight.toFloat() / srcHeight

    /** Model düzleminde içerik (dolgu olmayan) bölge: [left, right) × [top, bottom). */
    val contentLeft: Int get() = padLeft
    val contentTop: Int get() = padTop
    val contentRight: Int get() = padLeft + scaledWidth
    val contentBottom: Int get() = padTop + scaledHeight

    fun sourceToModel(x: Float, y: Float): Pt = Pt(padLeft + x * scaleX, padTop + y * scaleY)

    fun modelToSource(mx: Float, my: Float): Pt = Pt((mx - padLeft) / scaleX, (my - padTop) / scaleY)

    /** Model düzlemindeki tamsayı piksel, dolgu dışında mı? */
    fun isContentPixel(px: Int, py: Int): Boolean =
        px >= contentLeft && px < contentRight && py >= contentTop && py < contentBottom

    companion object {
        fun compute(srcWidth: Int, srcHeight: Int, dstSize: Int = 640): LetterboxSpec {
            require(srcWidth > 0 && srcHeight > 0) { "Kaynak boyutu geçersiz: ${srcWidth}x$srcHeight" }
            val r = min(dstSize.toFloat() / srcWidth, dstSize.toFloat() / srcHeight)
            val sw = (srcWidth * r).roundToInt().coerceIn(1, dstSize)
            val sh = (srcHeight * r).roundToInt().coerceIn(1, dstSize)
            val padW = dstSize - sw
            val padH = dstSize - sh
            val left = padW / 2
            val top = padH / 2
            return LetterboxSpec(
                srcWidth = srcWidth, srcHeight = srcHeight, dstSize = dstSize,
                scaledWidth = sw, scaledHeight = sh,
                padLeft = left, padTop = top, padRight = padW - left, padBottom = padH - top
            )
        }
    }
}

/**
 * Kamera sensör tamponundan dik (upright) kaynak görüntüye tek dönüşüm:
 * önce cropRect, sonra saat yönünde rotationDegrees, en son (ön kamerada) yatay ayna.
 * Fotoğraflarda EXIF yönü aynı modelle ifade edilir. Dik kaynak oluşturulduktan sonra iki model de
 * aynı fiziksel görüntü alanını görür.
 */
data class UprightTransform(
    val bufferWidth: Int,
    val bufferHeight: Int,
    val cropLeft: Int,
    val cropTop: Int,
    val cropWidth: Int,
    val cropHeight: Int,
    val rotationDegrees: Int,
    val mirrorHorizontal: Boolean
) {
    init {
        require(rotationDegrees in setOf(0, 90, 180, 270)) { "Desteklenmeyen döndürme: $rotationDegrees" }
        require(cropWidth > 0 && cropHeight > 0) { "Kırpma alanı boş" }
    }

    val uprightWidth: Int get() = if (rotationDegrees % 180 == 0) cropWidth else cropHeight
    val uprightHeight: Int get() = if (rotationDegrees % 180 == 0) cropHeight else cropWidth

    fun bufferToUpright(x: Float, y: Float): Pt {
        val cx = x - cropLeft
        val cy = y - cropTop
        val (u, v) = when (rotationDegrees) {
            0 -> cx to cy
            90 -> (cropHeight - cy) to cx
            180 -> (cropWidth - cx) to (cropHeight - cy)
            else -> cy to (cropWidth - cx)
        }
        return Pt(if (mirrorHorizontal) uprightWidth - u else u, v)
    }

    fun uprightToBuffer(x: Float, y: Float): Pt {
        val u = if (mirrorHorizontal) uprightWidth - x else x
        val v = y
        val (cx, cy) = when (rotationDegrees) {
            0 -> u to v
            90 -> v to (cropHeight - u)
            180 -> (cropWidth - u) to (cropHeight - v)
            else -> (cropWidth - v) to u
        }
        return Pt(cx + cropLeft, cy + cropTop)
    }

    companion object {
        fun identity(width: Int, height: Int) = UprightTransform(width, height, 0, 0, width, height, 0, false)

        /** EXIF yönü (1..8) → döndürme + ayna. */
        fun fromExif(width: Int, height: Int, exifOrientation: Int): UprightTransform {
            val (rot, mirror) = when (exifOrientation) {
                2 -> 0 to true      // FLIP_HORIZONTAL
                3 -> 180 to false   // ROTATE_180
                4 -> 180 to true    // FLIP_VERTICAL = 180 + yatay ayna
                5 -> 90 to true     // TRANSPOSE
                6 -> 90 to false    // ROTATE_90
                7 -> 270 to true    // TRANSVERSE
                8 -> 270 to false   // ROTATE_270
                else -> 0 to false
            }
            return UprightTransform(width, height, 0, 0, width, height, rot, mirror)
        }
    }
}

/**
 * Compose ContentScale.Fit ile çizilen görüntü dikdörtgeni. Dokunma bu dikdörtgene göre ters
 * dönüştürülür; dikdörtgen dışındaki dokunma kenara sıkıştırılmaz, null döner.
 */
data class FitRect(val left: Float, val top: Float, val width: Float, val height: Float, val scale: Float) {
    val right: Float get() = left + width
    val bottom: Float get() = top + height

    fun displayToImage(px: Float, py: Float, imageWidth: Int, imageHeight: Int): Pt? {
        if (px < left || py < top || px >= right || py >= bottom) return null
        val x = (px - left) / scale
        val y = (py - top) / scale
        if (x < 0f || y < 0f || x >= imageWidth || y >= imageHeight) return null
        return Pt(x, y)
    }

    fun imageToDisplay(x: Float, y: Float): Pt = Pt(left + x * scale, top + y * scale)

    companion object {
        fun fit(containerWidth: Float, containerHeight: Float, imageWidth: Int, imageHeight: Int): FitRect {
            if (imageWidth <= 0 || imageHeight <= 0 || containerWidth <= 0f || containerHeight <= 0f) {
                return FitRect(0f, 0f, 0f, 0f, 1f)
            }
            val s = min(containerWidth / imageWidth, containerHeight / imageHeight)
            val w = imageWidth * s
            val h = imageHeight * s
            return FitRect((containerWidth - w) / 2f, (containerHeight - h) / 2f, w, h, s)
        }
    }
}
