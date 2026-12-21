package com.example.vehicle_vision_ai

import com.example.vehicle_vision_ai.core.depth.VehicleTracker
import com.example.vehicle_vision_ai.core.geometry.LetterboxSpec
import com.example.vehicle_vision_ai.core.geometry.UprightTransform
import com.example.vehicle_vision_ai.core.pipeline.FrameMeta
import com.example.vehicle_vision_ai.core.pipeline.LatestFrameQueue
import com.example.vehicle_vision_ai.core.pipeline.ParallelRunner
import com.example.vehicle_vision_ai.core.pipeline.PublishGuard
import com.example.vehicle_vision_ai.core.pipeline.RollingStats
import com.example.vehicle_vision_ai.core.recording.PtsNormalizer
import com.example.vehicle_vision_ai.core.session.GuardedRunner
import com.example.vehicle_vision_ai.core.session.ModeSession
import com.example.vehicle_vision_ai.core.session.SessionClosedException
import com.example.vehicle_vision_ai.core.session.SessionLifecycle
import com.example.vehicle_vision_ai.core.yolo.BoxF
import com.example.vehicle_vision_ai.core.yolo.InstanceMask
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicInteger

class TrackingAndPipelineTest {

    private val lb = LetterboxSpec.compute(640, 640)

    private fun obs(x: Int, y: Int, w: Int = 80, h: Int = 60) =
        VehicleTracker.Observation(BoxF(x.toFloat(), y.toFloat(), (x + w).toFloat(), (y + h).toFloat()),
            InstanceMask.fromBinary(x, y, w, h) { _, _ -> true })

    @Test
    fun trackKeepsIdentityAcrossMotionAndListReordering() {
        val t = VehicleTracker()
        val u1 = t.update(listOf(obs(100, 100), obs(400, 300)), lb)
        t.select(u1.trackIds[0])
        val u2 = t.update(listOf(obs(410, 305), obs(110, 104)), lb) // sıra değişti, hareket var
        assertEquals(1, u2.selectedIndex)
        assertEquals(u1.trackIds[0], u2.trackIds[1])
        assertFalse(u2.selectionDropped)
    }

    @Test
    fun selectionIsDroppedWhenLostOrAmbiguous() {
        val t = VehicleTracker()
        val u1 = t.update(listOf(obs(100, 100)), lb)
        t.select(u1.trackIds[0])
        val lost = t.update(listOf(obs(500, 500)), lb)
        assertTrue(lost.selectionDropped)
        assertNull(t.selectedTrackId)

        val t2 = VehicleTracker()
        val v1 = t2.update(listOf(obs(100, 100, 100, 100)), lb)
        t2.select(v1.trackIds[0])
        // İki eşit adayın ikisi de eski maskeyle aynı oranda örtüşüyor → belirsiz
        val amb = t2.update(listOf(obs(100, 100, 100, 50), obs(100, 150, 100, 50)), lb)
        assertTrue(amb.selectionDropped)
    }

    @Test
    fun trackerResetsWhenFramePlaneChanges() {
        val t = VehicleTracker()
        val u = t.update(listOf(obs(100, 100)), lb)
        t.select(u.trackIds[0])
        t.update(listOf(obs(100, 100)), LetterboxSpec.compute(640, 480))
        assertNull(t.selectedTrackId)
    }

    /** Sahte işlemcilerle iki işin aynı frameId için gerçekten örtüştüğünü doğrular. */
    @Test
    fun bothModelJobsOverlapForSameFrame() = runBlocking {
        val bothStarted = CountDownLatch(2)
        val running = AtomicInteger(0)
        val maxConcurrent = AtomicInteger(0)
        fun job(name: String): suspend () -> String = {
            val n = running.incrementAndGet()
            maxConcurrent.accumulateAndGet(n) { a, b -> maxOf(a, b) }
            bothStarted.countDown()
            // Diğeri başlamadan bitme: gerçek örtüşmeyi zorunlu kılar
            check(bothStarted.await(5, TimeUnit.SECONDS)) { "$name tek başına çalıştı" }
            running.decrementAndGet()
            name
        }
        val (a, b) = ParallelRunner.runBoth({ System.nanoTime() }, Dispatchers.Default, job("seg"), job("depth"))
        assertEquals("seg", a.value)
        assertEquals("depth", b.value)
        assertEquals(2, maxConcurrent.get())
        assertTrue(a.startNanos < b.endNanos && b.startNanos < a.endNanos)
    }

    @Test
    fun resultMatchingSurvivesCompletionOrderChange() = runBlocking {
        val frame = 42L
        val (seg, depth) = ParallelRunner.runBoth({ System.nanoTime() }, Dispatchers.Default,
            { delay(80); "seg#$frame" }, { delay(5); "depth#$frame" })
        assertEquals("seg#42", seg.value)
        assertEquals("depth#42", depth.value)
        assertTrue(depth.endNanos < seg.endNanos)
    }

    @Test
    fun failureInOneJobCancelsTheOtherAndPropagates() = runBlocking {
        val otherCancelled = CompletableDeferred<Boolean>()
        try {
            ParallelRunner.runBoth({ System.nanoTime() }, Dispatchers.Default,
                { delay(20); throw IllegalStateException("seg hatası") },
                {
                    try { delay(10_000); "x" } catch (e: kotlinx.coroutines.CancellationException) {
                        otherCancelled.complete(true); throw e
                    }
                })
            fail("hata yayılmalıydı")
        } catch (e: IllegalStateException) {
            assertEquals("seg hatası", e.message)
        }
        assertTrue(withTimeout(2000) { otherCancelled.await() })
    }

    @Test
    fun staleResultsAreNotPublished() {
        val guard = PublishGuard()
        val t = UprightTransform.identity(10, 10)
        val old = FrameMeta(1, sessionId = 7, generation = guard.current, sourceWidth = 10, sourceHeight = 10, timestampNanos = 0, transform = t)
        assertTrue(guard.isCurrent(old, 7))
        guard.advance() // kaynak değişti / geri dönüldü
        assertFalse(guard.isCurrent(old, 7))
        val fresh = old.copy(frameId = 2, generation = guard.current)
        assertTrue(guard.isCurrent(fresh, 7))
        assertFalse(guard.isCurrent(fresh, 8)) // yeni oturum
    }

    @Test
    fun latestFrameQueueKeepsOnlyNewestPendingAndCountsDrops() = runBlocking {
        val dropped = ArrayList<Int>()
        val q = LatestFrameQueue<Int> { dropped.add(it) }
        q.offer(1); q.offer(2); q.offer(3)
        assertEquals(3, q.take())
        assertEquals(2L, q.droppedCount)
        assertEquals(listOf(1, 2), dropped)
    }

    private class FakeRunner(val onRun: () -> Unit = {}) : AutoCloseable {
        val closes = AtomicInteger(0)
        fun run() = onRun()
        override fun close() { closes.incrementAndGet() }
    }

    @Test
    fun closeWaitsForRunningNativeCallAndClosesExactlyOnce() = runBlocking {
        val entered = CountDownLatch(1)
        val release = CountDownLatch(1)
        val fake = FakeRunner { entered.countDown(); release.await(5, TimeUnit.SECONDS) }
        val g = GuardedRunner("seg", fake)
        val run = async(Dispatchers.Default) { g.use { it.run(); "ok" } }
        assertTrue(entered.await(5, TimeUnit.SECONDS))
        val closer = launch(Dispatchers.Default) { g.close() }
        delay(100)
        assertEquals(0, fake.closes.get()) // çalışan çağrı bitmeden kapatılmadı
        release.countDown()
        assertEquals("ok", run.await())
        closer.join()
        g.close(); g.close()
        assertEquals(1, fake.closes.get())
        try { g.use { } ; fail("kapalı oturum kullanılmamalı") } catch (_: SessionClosedException) { }
    }

    @Test
    fun modeChangeDoesNotCloseAnotherSessionsRunningModel() = runBlocking {
        val lifecycle = SessionLifecycle()
        val release = CountDownLatch(1)
        val depthFake = FakeRunner { release.await(5, TimeUnit.SECONDS) }
        val depthSession = ModeSession(lifecycle.nextSessionId(), "depth", listOf(GuardedRunner("depth", depthFake)))
        val depthRunner = GuardedRunner("depth2", depthFake)
        val running = async(Dispatchers.Default) { depthRunner.use { it.run() } }
        // Yeni mod (segmentasyon) oturumu açılır
        val segFake = FakeRunner()
        val segSession = lifecycle.open { track -> track(segFake); ModeSession(lifecycle.nextSessionId(), "seg", listOf(GuardedRunner("seg", segFake))) }
        assertEquals(0, depthFake.closes.get())
        assertFalse(depthSession.isClosed)
        release.countDown(); running.await()
        depthSession.close(); segSession.close()
        assertEquals(1, segFake.closes.get())
    }

    @Test
    fun partialLoadFailureReleasesFirstOpenedModel() = runBlocking {
        val lifecycle = SessionLifecycle()
        val first = FakeRunner()
        try {
            lifecycle.open<ModeSession> { track ->
                track(first)
                throw IllegalStateException("ikinci model açılamadı")
            }
            fail()
        } catch (_: IllegalStateException) { }
        assertEquals(1, first.closes.get())
    }

    @Test
    fun rollingStatsDoNotSumParallelTimes() {
        val s = RollingStats(windowNanos = 10_000_000_000L)
        for (i in 0 until 5) {
            val pub = i * 500_000_000L
            s.record(RollingStats.Sample(pub, pub - 300_000_000L, processingMillis = 250.0, firstModelMillis = 200.0, secondModelMillis = 230.0))
        }
        val snap = s.snapshot(droppedFrames = 5)
        assertEquals(2.0, snap.processedFps, 1e-9)
        assertEquals(250.0, snap.avgProcessingMillis, 1e-9) // 200+230 değil
        assertEquals(300.0, snap.avgEndToEndMillis, 1e-9)
        assertEquals(0.5, snap.droppedRatio, 1e-9)
        s.reset()
        assertEquals(0L, s.snapshot(0).processedFrames)
    }

    @Test
    fun ptsFollowRealElapsedTimeAndStayMonotonic() {
        val p = PtsNormalizer()
        assertEquals(0L, p.next(5_000_000_000L))
        assertEquals(500_000L, p.next(5_500_000_000L)) // düşük FPS: süre korunur
        assertEquals(501_000L, p.next(5_500_000_000L)) // aynı zaman damgası → +1 ms
        assertEquals(2_500_000L, p.next(7_500_000_000L))
    }
}
