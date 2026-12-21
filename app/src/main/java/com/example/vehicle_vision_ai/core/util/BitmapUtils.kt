package com.example.vehicle_vision_ai.core.util

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.ImageDecoder
import android.net.Uri
import android.os.Build
import androidx.annotation.RequiresApi
import androidx.camera.core.ImageProxy
import androidx.exifinterface.media.ExifInterface
import com.example.vehicle_vision_ai.core.geometry.LetterboxSpec
import com.example.vehicle_vision_ai.core.geometry.UprightTransform
import com.example.vehicle_vision_ai.core.model.InputLayout
import java.nio.ByteBuffer
import java.nio.ByteOrder

class PhotoDecodeException(message: String) : Exception(message)

/** Dik (yönü düzeltilmiş), değişmez ARGB_8888 kaynak ve ona götüren tek dönüşüm. */
class UprightImage(val bitmap: Bitmap, val transform: UprightTransform)

object BitmapUtils {

    /** Fotoğraflar bu uzun kenara kadar çözülür (bellek sınırıyla birlikte). */
    const val MAX_PHOTO_DIMENSION = 2048

    /**
     * Kullanıcının seçtiği içeriğin tek bir fotoğraf olarak çözülebildiğini doğrular, büyük
     * fotoğrafları bellek sınırına göre alt örnekleyerek çözer ve EXIF yönünü bir kez uygular.
     * Video URI'leri reddedilir. URI kalıcı izni alınmaz; hiçbir şey diske yazılmaz.
     */
    fun decodePhoto(context: Context, uri: Uri, maxDim: Int = MAX_PHOTO_DIMENSION): UprightImage {
        val resolver = context.contentResolver
        val mime = resolver.getType(uri)
        if (mime != null && !mime.startsWith("image/")) {
            throw PhotoDecodeException(
                if (mime.startsWith("video/")) "Video desteklenmiyor. Lütfen tek bir fotoğraf seçin."
                else "Seçilen içerik bir fotoğraf değil ($mime)."
            )
        }
        // Not: inJustDecodeBounds ile decodeStream her zaman null döner; başarı outWidth/outHeight ile anlaşılır.
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        val boundsStream = resolver.openInputStream(uri) ?: throw PhotoDecodeException("Fotoğraf açılamadı (içerik okunamıyor).")
        boundsStream.use { BitmapFactory.decodeStream(it, null, bounds) }
        val boundsMime: String? = bounds.outMimeType
        if (boundsMime != null && !boundsMime.startsWith("image/")) {
            throw PhotoDecodeException("Seçilen içerik bir fotoğraf değil.")
        }
        if (bounds.outWidth <= 0 || bounds.outHeight <= 0) {
            // BitmapFactory'nin tanımadığı biçimler (ör. HEIF/AVIF) için Android 9+ ImageDecoder
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                return decodeWithImageDecoder(context, uri, maxDim)
            }
            throw PhotoDecodeException("İçerik tek bir fotoğraf olarak çözülemedi.")
        }

        val budgetBytes = (Runtime.getRuntime().maxMemory() / 6).coerceAtLeast(16L * 1024 * 1024)
        var sample = 1
        while (bounds.outWidth / sample > maxDim || bounds.outHeight / sample > maxDim ||
            (bounds.outWidth.toLong() / sample) * (bounds.outHeight.toLong() / sample) * 4 > budgetBytes
        ) sample *= 2

        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val decodeStream = resolver.openInputStream(uri) ?: throw PhotoDecodeException("Fotoğraf açılamadı (içerik okunamıyor).")
        val decoded: Bitmap = decodeStream.use { BitmapFactory.decodeStream(it, null, opts) }
            ?: if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) return decodeWithImageDecoder(context, uri, maxDim)
            else throw PhotoDecodeException("Fotoğraf çözülemedi.")

        val orientation = try {
            resolver.openInputStream(uri)?.use {
                ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
            } ?: ExifInterface.ORIENTATION_NORMAL
        } catch (_: Exception) {
            ExifInterface.ORIENTATION_NORMAL
        }
        val t = UprightTransform.fromExif(decoded.width, decoded.height, orientation)
        return UprightImage(applyTransform(decoded, t), t)
    }

    /** Android 9+: ImageDecoder EXIF yönünü kendisi uygular; ek dönüşüm gerekmez. */
    @RequiresApi(Build.VERSION_CODES.P)
    private fun decodeWithImageDecoder(context: Context, uri: Uri, maxDim: Int): UprightImage {
        val src = ImageDecoder.createSource(context.contentResolver, uri)
        val bmp = try {
            ImageDecoder.decodeBitmap(src) { decoder, info, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                val w = info.size.width
                val h = info.size.height
                val scale = minOf(1f, maxDim.toFloat() / maxOf(w, h))
                if (scale < 1f) decoder.setTargetSize(maxOf(1, (w * scale).toInt()), maxOf(1, (h * scale).toInt()))
            }
        } catch (e: Exception) {
            throw PhotoDecodeException("İçerik tek bir fotoğraf olarak çözülemedi (${e.javaClass.simpleName}).")
        }
        val t = UprightTransform.identity(bmp.width, bmp.height)
        return UprightImage(applyTransform(bmp, t), t)
    }

    /**
     * CameraX ImageAnalysis karesini (RGBA_8888 veya YUV) dik kaynağa dönüştürür: cropRect,
     * rotationDegrees ve ön kamerada aynalama tek Matrix ile bir kez uygulanır. Pikseller
     * kopyalandıktan sonra çağıran ImageProxy'yi finally içinde kapatmalıdır.
     */
    fun imageProxyToUpright(image: ImageProxy, mirror: Boolean): UprightImage {
        val full = image.toBitmap()
        val crop = image.cropRect
        val cropValid = crop.width() > 0 && crop.height() > 0 &&
            crop.right <= full.width && crop.bottom <= full.height
        val t = UprightTransform(
            bufferWidth = full.width, bufferHeight = full.height,
            cropLeft = if (cropValid) crop.left else 0,
            cropTop = if (cropValid) crop.top else 0,
            cropWidth = if (cropValid) crop.width() else full.width,
            cropHeight = if (cropValid) crop.height() else full.height,
            rotationDegrees = image.imageInfo.rotationDegrees,
            mirrorHorizontal = mirror
        )
        return UprightImage(applyTransform(full, t), t)
    }

    /** ImageCapture ile bellekte çekilen fotoğraf: CameraX'in bildirdiği yön kullanılır (EXIF'e ek olarak değil). */
    fun capturedPhotoToUpright(image: ImageProxy, mirror: Boolean): UprightImage = imageProxyToUpright(image, mirror)

    /**
     * Kaynağa tek dönüşümü uygular ve değişmez ARGB_8888 döndürür. Kaynak, sonuçtan farklı bir
     * nesneyse geri dönüştürülür; aynı nesne dönerse geri dönüştürülmez.
     */
    fun applyTransform(src: Bitmap, t: UprightTransform): Bitmap {
        val m = Matrix()
        if (t.rotationDegrees != 0) m.postRotate(t.rotationDegrees.toFloat())
        if (t.mirrorHorizontal) m.postScale(-1f, 1f)
        val out = Bitmap.createBitmap(src, t.cropLeft, t.cropTop, t.cropWidth, t.cropHeight, m, true)
        val result = if (out.config != Bitmap.Config.ARGB_8888 || out.isMutable) {
            val c = out.copy(Bitmap.Config.ARGB_8888, false)
            if (out !== src) out.recycle()
            c
        } else out
        if (result !== src && !src.isRecycled) src.recycle()
        return result
    }

    /**
     * 640×640 letterbox: en-boy oranı korunur, RGB(114,114,114) dolgu. Sonuç piksel dizisi iki
     * model tarafından salt okunur paylaşılabilir; her model kendi ByteBuffer'ını doldurur.
     */
    fun letterboxPixels(src: Bitmap, spec: LetterboxSpec, padValue: Int = 114): IntArray {
        val size = spec.dstSize
        val canvasBitmap = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(canvasBitmap)
        canvas.drawRGB(padValue, padValue, padValue)
        val scaled = if (src.width == spec.scaledWidth && src.height == spec.scaledHeight) src
        else Bitmap.createScaledBitmap(src, spec.scaledWidth, spec.scaledHeight, true)
        canvas.drawBitmap(scaled, spec.padLeft.toFloat(), spec.padTop.toFloat(), Paint(Paint.FILTER_BITMAP_FLAG))
        if (scaled !== src) scaled.recycle()
        val pixels = IntArray(size * size)
        canvasBitmap.getPixels(pixels, 0, size, 0, 0, size, size)
        canvasBitmap.recycle()
        return pixels
    }

    /**
     * Ortak letterbox piksellerinden modele özel FLOAT32 giriş: RGB, piksel/255.0.
     * NCHW'de önce R düzlemi, sonra G, sonra B. Konum/sıra başka modelle paylaşılmaz.
     */
    fun fillInput(pixels: IntArray, target: ByteBuffer, layout: InputLayout) {
        target.rewind()
        target.order(ByteOrder.nativeOrder())
        val fb = target.asFloatBuffer()
        val n = pixels.size
        val inv = 1f / 255f
        if (layout == InputLayout.NCHW) {
            for (i in 0 until n) {
                val p = pixels[i]
                fb.put(i, ((p shr 16) and 0xFF) * inv)
                fb.put(n + i, ((p shr 8) and 0xFF) * inv)
                fb.put(2 * n + i, (p and 0xFF) * inv)
            }
        } else {
            for (i in 0 until n) {
                val p = pixels[i]
                fb.put(3 * i, ((p shr 16) and 0xFF) * inv)
                fb.put(3 * i + 1, ((p shr 8) and 0xFF) * inv)
                fb.put(3 * i + 2, (p and 0xFF) * inv)
            }
        }
    }
}
