package com.example.vehicle_vision_ai

import com.example.vehicle_vision_ai.core.tracking.MotionEstimator
import com.example.vehicle_vision_ai.core.tracking.OverlayTracker
import com.example.vehicle_vision_ai.core.tracking.SourceBox
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.random.Random

class MotionEstimatorTest {

    private val w = 480
    private val h = 640

    /** Dokulu arka plan + dokulu "araç" bloğu; arka plan (kamera) ve araç ayrı kaydırılabilir. */
    private fun scene(camDx: Int, camDy: Int, carX: Int, carY: Int): IntArray {
        val bgRnd = Random(1)
        val bg = IntArray(w * 2 * h * 2) { bgRnd.nextInt(0, 255) }
        val carRnd = Random(2)
        val car = IntArray(120 * 80) { 120 + carRnd.nextInt(0, 135) }
        val out = IntArray(w * h)
        for (y in 0 until h) for (x in 0 until w) {
            val bx = (x - camDx + w / 2).coerceIn(0, 2 * w - 1)
            val by = (y - camDy + h / 2).coerceIn(0, 2 * h - 1)
            // arka planı 4×4 bloklarla yumuşat (gerçekçi doku)
            var v = bg[(by / 4) * (2 * w) + (bx / 4)]
            val cx = x - carX
            val cy = y - carY
            if (cx in 0 until 120 && cy in 0 until 80) v = car[(cy / 4) * 120 + (cx / 4)]
            out[y * w + x] = (0xFF shl 24) or (v shl 16) or (v shl 8) or v
        }
        return out
    }

    @Test
    fun cameraPanIsFollowedByObjectOverlay() {
        val ref = MotionEstimator.fromArgb(scene(0, 0, 180, 300), w, h)
        // Kamera sağa 45 px, aşağı 24 px kaydı → tüm sahne (araç dahil) kaydı
        val cur = MotionEstimator.fromArgb(scene(45, 24, 225, 324), w, h)
        val t = OverlayTracker(7, ref, listOf(SourceBox(180f, 300f, 300f, 380f)))
        val m = t.update(cur)
        assertEquals(7, m.resultFrameId)
        assertTrue("dx=${m.objectShifts[0].dx}", abs(m.objectShifts[0].dx - 45f) <= 3.5f)
        assertTrue("dy=${m.objectShifts[0].dy}", abs(m.objectShifts[0].dy - 24f) <= 3.5f)
        assertTrue(m.objectShifts[0].reliable)
    }

    @Test
    fun movingCarOnStaticBackgroundIsTrackedSeparately() {
        val ref = MotionEstimator.fromArgb(scene(0, 0, 100, 200), w, h)
        val cur = MotionEstimator.fromArgb(scene(0, 0, 112, 191), w, h)
        val t = OverlayTracker(1, ref, listOf(SourceBox(100f, 200f, 220f, 280f)))
        val m = t.update(cur)
        assertTrue("dx=${m.objectShifts[0].dx}", abs(m.objectShifts[0].dx - 12f) <= 3.5f)
        assertTrue("dy=${m.objectShifts[0].dy}", abs(m.objectShifts[0].dy + 9f) <= 3.5f)
        // Arka plan hareketsiz: genel kayma ~0
        assertTrue(abs(MotionEstimator.globalShift(ref, cur).dx) <= 3.5f)
    }

    @Test
    fun noMotionGivesZeroShift() {
        val img = MotionEstimator.fromArgb(scene(0, 0, 100, 200), w, h)
        val m = OverlayTracker(1, img, listOf(SourceBox(100f, 200f, 220f, 280f))).update(img)
        assertEquals(0f, m.objectShifts[0].dx, 0.01f)
        assertEquals(0f, m.objectShifts[0].dy, 0.01f)
    }
}
