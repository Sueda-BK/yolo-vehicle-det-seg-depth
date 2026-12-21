package com.example.vehicle_vision_ai.core.pipeline

import com.example.vehicle_vision_ai.core.geometry.UprightTransform
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import java.util.concurrent.atomic.AtomicLong

/**
 * Bir karenin kimliği ve dönüşüm verisi. İki modelin sonucu yalnızca aynı frameId + sessionId +
 * generation için birleştirilir.
 */
data class FrameMeta(
    val frameId: Long,
    val sessionId: Long,
    val generation: Long,
    val sourceWidth: Int,
    val sourceHeight: Int,
    /** Monotonik saat (SystemClock.elapsedRealtimeNanos). */
    val timestampNanos: Long,
    val transform: UprightTransform
)

/** Bir iş için ölçülen süre ve sonuç. */
data class Timed<T>(val value: T, val startNanos: Long, val endNanos: Long) {
    val millis: Double get() = (endNanos - startNanos) / 1_000_000.0
}

object ParallelRunner {

    /**
     * İki işi aynı kaynak kare için birlikte başlatır, sonra ikisini de bekler. Hata veya iptal
     * yapılandırılmış eşzamanlılıkla diğer işe yayılır; CancellationException yutulmaz.
     */
    suspend fun <A, B> runBoth(
        clock: () -> Long,
        dispatcher: CoroutineDispatcher = Dispatchers.Default,
        first: suspend () -> A,
        second: suspend () -> B
    ): Pair<Timed<A>, Timed<B>> = coroutineScope {
        val a = async(dispatcher) { val s = clock(); val v = first(); Timed(v, s, clock()) }
        val b = async(dispatcher) { val s = clock(); val v = second(); Timed(v, s, clock()) }
        a.await() to b.await()
    }
}

/**
 * Kaynak değişimi, geri dönüş veya yeni oturumda kuşak artırılır; eski kuşaktan gelen sonuçlar
 * yayınlanmaz.
 */
class PublishGuard {
    private val generation = AtomicLong(0)

    val current: Long get() = generation.get()

    fun advance(): Long = generation.incrementAndGet()

    fun isCurrent(meta: FrameMeta, sessionId: Long): Boolean =
        meta.generation == generation.get() && meta.sessionId == sessionId
}

/**
 * En fazla bir işlenen ve bir bekleyen güncel kare. Yeni kare geldiğinde bekleyen eski kare atılır
 * ve sayılır (yalnızca uygulamanın ölçebildiği atlamalar; CameraX'in KEEP_ONLY_LATEST ile kendi
 * düşürdükleri bilinemez).
 */
class LatestFrameQueue<T : Any>(onDropped: (T) -> Unit = {}) {
    private val dropped = AtomicLong(0)
    private val pending = java.util.concurrent.atomic.AtomicBoolean(false)
    private val channel = Channel<T>(Channel.CONFLATED) { item ->
        dropped.incrementAndGet()
        onDropped(item)
    }

    val droppedCount: Long get() = dropped.get()

    /** Bekleyen (henüz alınmamış) bir kare var mı? */
    fun hasPending(): Boolean = pending.get()

    /** Kuyruğa girmeden (ör. dönüştürme öncesi) atlanan kareyi sayar. */
    fun countSkipped() { dropped.incrementAndGet() }

    fun offer(item: T): Boolean = channel.trySend(item).isSuccess.also { if (it) pending.set(true) }

    suspend fun take(): T = channel.receive().also { pending.set(false) }

    fun resetCounter() = dropped.set(0)

    fun close() { channel.close() }
}
