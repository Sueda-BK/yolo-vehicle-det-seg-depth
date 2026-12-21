package com.example.vehicle_vision_ai.core.session

import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

class SessionClosedException(name: String) : IllegalStateException("$name oturumu kapalı")

/**
 * Tek bir çıkarım çalıştırıcısını (ör. LiteRT Interpreter + kendi giriş/çıkış tamponları) kendi
 * çıkarım kilidiyle sarar. Kapatma, çalışan yerel çağrının bitmesini bekler ve kaynağı tam bir kez
 * kapatır. Farklı çalıştırıcılar birbirini beklemez; böylece Depth oturumunda segmentasyon ve
 * derinlik gerçekten paralel çalışır.
 */
class GuardedRunner<R : AutoCloseable>(val name: String, private val runner: R) {
    private val lock = Mutex()
    @Volatile
    private var closed = false

    val isClosed: Boolean get() = closed

    suspend fun <T> use(block: (R) -> T): T = lock.withLock {
        if (closed) throw SessionClosedException(name)
        block(runner)
    }

    /** Çalışan çağrının bitmesini bekler, sonra tam bir kez kapatır. Tekrarlı çağrı zararsızdır. */
    suspend fun close() {
        lock.withLock {
            if (!closed) {
                closed = true
                runner.close()
            }
        }
    }
}

/**
 * Bir mod oturumu: kendi çalıştırıcılarına sahiptir; başka bir oturum veya ekran onu kapatamaz.
 * Sadece sahibi (oluşturan ViewModel) [close] çağırır.
 */
open class ModeSession(
    val sessionId: Long,
    val label: String,
    private val runners: List<GuardedRunner<*>>
) {
    private val closing = AtomicBoolean(false)

    val isClosed: Boolean get() = closing.get()

    suspend fun close() {
        if (!closing.compareAndSet(false, true)) return
        for (r in runners) runCatching { r.close() }
    }
}

/**
 * Oturum açmayı kısa bir yaşam döngüsü kilidiyle sıraya koyar. Kilit yalnızca yükleme sırasında
 * tutulur, çıkarım sırasında asla. Yükleme yarıda kalırsa o ana kadar açılan kaynaklar ters sırada
 * kapatılır.
 */
class SessionLifecycle {
    private val lifecycleLock = Mutex()
    private val ids = AtomicLong(0)

    fun nextSessionId(): Long = ids.incrementAndGet()

    suspend fun <S> open(build: suspend (track: (AutoCloseable) -> Unit) -> S): S = lifecycleLock.withLock {
        val opened = ArrayList<AutoCloseable>()
        try {
            build { opened.add(it) }
        } catch (t: Throwable) {
            for (c in opened.asReversed()) runCatching { c.close() }
            throw t
        }
    }
}
