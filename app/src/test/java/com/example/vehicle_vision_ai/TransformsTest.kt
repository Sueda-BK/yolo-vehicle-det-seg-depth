package com.example.vehicle_vision_ai

import com.example.vehicle_vision_ai.core.geometry.FitRect
import com.example.vehicle_vision_ai.core.geometry.LetterboxSpec
import com.example.vehicle_vision_ai.core.geometry.UprightTransform
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.random.Random

class TransformsTest {

    @Test
    fun letterboxStoresAllFourPaddingsAndOddPaddingIsAsymmetric() {
        val lb = LetterboxSpec.compute(1200, 896)
        assertEquals(640, lb.scaledWidth)
        assertEquals(478, lb.scaledHeight)
        assertEquals(81, lb.padTop)
        assertEquals(81, lb.padBottom)
        val odd = LetterboxSpec.compute(641, 401)
        assertEquals(640, odd.padLeft + odd.scaledWidth + odd.padRight)
        assertEquals(640, odd.padTop + odd.scaledHeight + odd.padBottom)
        val total = 640 - odd.scaledHeight
        assertEquals(total / 2, odd.padTop)
        assertEquals(total - total / 2, odd.padBottom)
        assertTrue(odd.padTop != odd.padBottom || total % 2 == 0)
        // Dolgu pikseli içerik değildir
        assertFalse(lb.isContentPixel(10, 0))
        assertTrue(lb.isContentPixel(10, 81))
        assertFalse(lb.isContentPixel(10, 81 + 478))
    }

    /** kaynak → model → ekran → kaynak turu; 16:9, 9:16, kare, tek sayılı boyutlar, 0/90/180/270 ve ayna. */
    @Test
    fun roundTripStaysWithinOneAnalysisPixel() {
        val sizes = listOf(1920 to 1080, 1080 to 1920, 1000 to 1000, 641 to 479, 333 to 777, 1 to 1, 4032 to 3024)
        val rnd = Random(42)
        for ((bw, bh) in sizes) for (rot in listOf(0, 90, 180, 270)) for (mirror in listOf(false, true)) {
            val crop = if (bw > 8 && bh > 8) intArrayOf(3, 2, bw - 7, bh - 5) else intArrayOf(0, 0, bw, bh)
            val t = UprightTransform(bw, bh, crop[0], crop[1], crop[2], crop[3], rot, mirror)
            val lb = LetterboxSpec.compute(t.uprightWidth, t.uprightHeight)
            val fit = FitRect.fit(1080f, 1500f, t.uprightWidth, t.uprightHeight)
            repeat(200) {
                val bx = crop[0] + rnd.nextFloat() * crop[2] * 0.999f
                val by = crop[1] + rnd.nextFloat() * crop[3] * 0.999f
                val up = t.bufferToUpright(bx, by)
                val m = lb.sourceToModel(up.x, up.y)
                val s1 = lb.modelToSource(m.x, m.y)
                val d = fit.imageToDisplay(s1.x, s1.y)
                val s2 = fit.displayToImage(d.x, d.y, t.uprightWidth, t.uprightHeight)!!
                val back = t.uprightToBuffer(s2.x, s2.y)
                // Hata analiz (model) pikseli cinsinden
                val errModel = maxOf(abs(back.x - bx) * lb.scaleX, abs(back.y - by) * lb.scaleY)
                assertTrue("err=$errModel @ ${bw}x$bh rot=$rot mirror=$mirror", errModel <= 1f)
            }
        }
    }

    @Test
    fun rotationMapsCornersLikeAndroidMatrix() {
        val t = UprightTransform(4, 2, 0, 0, 4, 2, 90, false)
        assertEquals(2, t.uprightWidth)
        assertEquals(4, t.uprightHeight)
        val p = t.bufferToUpright(0.5f, 0.5f) // sol-üst piksel → sağ-üst
        assertEquals(1.5f, p.x, 1e-6f)
        assertEquals(0.5f, p.y, 1e-6f)
        val m = UprightTransform(4, 2, 0, 0, 4, 2, 0, true)
        assertEquals(3.5f, m.bufferToUpright(0.5f, 0.5f).x, 1e-6f)
        val exif = UprightTransform.fromExif(4, 2, 6)
        assertEquals(90, exif.rotationDegrees)
        assertTrue(UprightTransform.fromExif(4, 2, 5).mirrorHorizontal)
    }

    @Test
    fun touchOutsideImageRectIsNotClampedToEdge() {
        val fit = FitRect.fit(1000f, 1000f, 1600, 900) // yatay görüntü, üst/alt boşluk
        assertNull(fit.displayToImage(500f, 10f, 1600, 900))
        assertNull(fit.displayToImage(500f, 990f, 1600, 900))
        val inside = fit.displayToImage(500f, 500f, 1600, 900)!!
        assertEquals(800f, inside.x, 0.01f)
        assertEquals(450f, inside.y, 0.01f)
    }
}
