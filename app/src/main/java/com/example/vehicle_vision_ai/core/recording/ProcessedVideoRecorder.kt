package com.example.vehicle_vision_ai.core.recording

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.system.Os
import android.system.OsConstants
import com.example.vehicle_vision_ai.core.analysis.AnalysisResult
import com.example.vehicle_vision_ai.core.analysis.OverlayState
import com.example.vehicle_vision_ai.core.export.ExportManager
import com.example.vehicle_vision_ai.core.render.OverlayPainter
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.channels.FileChannel
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong

/** Kodlayıcıya gönderilen eşleşmiş kare: sonuç + aynı anki çizim durumu. */
class RecordFrame(val result: AnalysisResult, val overlay: OverlayState, val captureNanos: Long)

/**
 * İşlenmiş canlı analizi sessiz MP4 (H.264/AVC) olarak kullanıcının seçtiği hedefe doğrudan
 * yazar. Ham kamera kaydı, ekran yakalama veya ikinci model çıkarımı kullanılmaz: kodlayıcıya
 * yalnızca ekranda gösterilen eşleşmiş analiz kareleri, ortak [OverlayPainter] ile çizilerek
 * gönderilir. Kuyruk sınırlıdır (2); doluysa en eski kare atılır ve sayılır.
 */
class ProcessedVideoRecorder(private val context: Context, density: Float) {

    sealed class State {
        data object Idle : State()
        /** Hedef hazır; kamera hazır olduğunda ilk tamamlanmış yeni kareyle başlar. */
        data class Armed(val uri: Uri, val armedAtNanos: Long) : State()
        data class Recording(val uri: Uri, val startedAtNanos: Long, val frames: Long) : State()
        data object Finishing : State()
        data class Failed(val message: String) : State()
    }

    enum class Finish { COMPLETE, CANCEL }

    sealed class Outcome {
        data class Saved(val displayName: String, val durationMs: Long, val frames: Int) : Outcome()
        data object Cancelled : Outcome()
        data class Error(val message: String) : Outcome()
        data object NotRecording : Outcome()
    }

    private val executor = Executors.newSingleThreadExecutor()
    private val dispatcher = executor.asCoroutineDispatcher()
    private val scope = CoroutineScope(SupervisorJob() + dispatcher)
    private val painter = OverlayPainter(density)

    private val _state = MutableStateFlow<State>(State.Idle)
    val state: StateFlow<State> = _state.asStateFlow()

    private val dropped = AtomicLong(0)
    val droppedFrames: Long get() = dropped.get()

    private var queue: Channel<RecordFrame>? = null
    private var loop: Job? = null
    private var pfd: ParcelFileDescriptor? = null
    private var channel: FileChannel? = null
    private var codec: MediaCodec? = null
    private var writer: Mp4Writer? = null
    private var uri: Uri? = null
    private var canvasBitmap: Bitmap? = null
    private var pixels: IntArray = IntArray(0)
    private var outW = 0
    private var outH = 0
    private var normalizer = PtsNormalizer()
    private var sampleBuf = ByteArray(0)
    private var failure: Throwable? = null
    private val info = MediaCodec.BufferInfo()

    val isActive: Boolean get() = _state.value is State.Armed || _state.value is State.Recording

    /**
     * Hedefi açar. Hedef düz, konumlanabilir yerel bir dosya değilse (ör. akış/bulut sağlayıcısı)
     * kayıt başlatılmaz; çağıran kullanıcıdan yeni yerel hedef ister.
     */
    suspend fun prepare(target: Uri, nowNanos: Long): Result<Unit> = withContext(dispatcher) {
        if (isActive || _state.value is State.Finishing) return@withContext Result.failure(IllegalStateException("Kayıt zaten sürüyor"))
        try {
            val fd = context.contentResolver.openFileDescriptor(target, "rw")
                ?: throw IllegalStateException("Hedef açılamadı")
            val st = Os.fstat(fd.fileDescriptor)
            if (!OsConstants.S_ISREG(st.st_mode)) {
                fd.close()
                ExportManager.deleteQuietly(context, target)
                return@withContext Result.failure(IllegalArgumentException("Seçilen hedef doğrudan yazmaya uygun değil. Lütfen cihazda yerel bir konum (ör. İndirilenler) seçin."))
            }
            val ch = FileOutputStream(fd.fileDescriptor).channel
            ch.truncate(0)
            ch.position(0)
            pfd = fd; channel = ch; uri = target
            normalizer = PtsNormalizer(); dropped.set(0); failure = null
            val q = Channel<RecordFrame>(capacity = 2, onBufferOverflow = BufferOverflow.DROP_OLDEST) { dropped.incrementAndGet() }
            queue = q
            _state.value = State.Armed(target, nowNanos)
            loop = scope.launch {
                for (f in q) {
                    if (failure != null) continue
                    try {
                        encode(f)
                    } catch (t: Throwable) {
                        failure = t
                        _state.value = State.Failed(ExportManager.friendlyError(t))
                    }
                }
            }
            Result.success(Unit)
        } catch (t: Throwable) {
            closeTarget()
            ExportManager.deleteQuietly(context, target)
            _state.value = State.Idle
            Result.failure(t)
        }
    }

    /** Yalnızca hazırlıktan sonra tamamlanmış yeni kareler kabul edilir. Engellemez. */
    fun submit(frame: RecordFrame): Boolean {
        val s = _state.value
        val armedAt = when (s) {
            is State.Armed -> s.armedAtNanos
            is State.Recording -> Long.MIN_VALUE
            else -> return false
        }
        if (frame.captureNanos < armedAt) return false
        return queue?.trySend(frame)?.isSuccess == true
    }

    /**
     * Tek sonlandırma akışı: durdurma, geri çıkış, kamera değişimi, arka plana geçiş ve kodlayıcı
     * hatası hepsi buradan geçer. COMPLETE son kareleri boşaltır, akışı sonlandırır ve kapsayıcıyı
     * kapatır; CANCEL yalnızca bu kaydın yarım çıktısını siler.
     */
    suspend fun finish(mode: Finish): Outcome = withContext(NonCancellable) {
        val s = _state.value
        if (s !is State.Armed && s !is State.Recording && s !is State.Failed) return@withContext Outcome.NotRecording
        _state.value = State.Finishing
        queue?.close()
        loop?.join()
        withContext(dispatcher) {
            val target = uri
            val err = failure
            try {
                if (mode == Finish.CANCEL || err != null) {
                    releaseCodec()
                    closeTarget()
                    target?.let { ExportManager.deleteQuietly(context, it) }
                    if (err != null) Outcome.Error(ExportManager.friendlyError(err)) else Outcome.Cancelled
                } else {
                    val w = writer
                    if (codec != null) signalEndOfStream()
                    val ok = w?.finish() == true
                    val frames = w?.sampleCount ?: 0
                    val duration = normalizer.lastPtsUs / 1000
                    releaseCodec()
                    channel?.force(true)
                    closeTarget()
                    if (!ok) {
                        target?.let { ExportManager.deleteQuietly(context, it) }
                        Outcome.Error("Kayıt boş: hiç işlenmiş kare yazılmadı, dosya oluşturulmadı.")
                    } else {
                        Outcome.Saved(target?.let { ExportManager.displayName(context, it) } ?: "seçilen konum", duration, frames)
                    }
                }
            } catch (t: Throwable) {
                releaseCodec()
                closeTarget()
                target?.let { ExportManager.deleteQuietly(context, it) }
                Outcome.Error(ExportManager.friendlyError(t))
            } finally {
                writer = null; queue = null; loop = null; uri = null; failure = null
                canvasBitmap?.recycle(); canvasBitmap = null
                _state.value = State.Idle
            }
        }
    }

    fun release() {
        scope.launch(NonCancellable) {
            if (isActive) finish(Finish.COMPLETE)
            executor.shutdown()
        }
    }

    // ------------------------------------------------------------------ kodlayıcı

    private fun outputSizeFor(r: AnalysisResult): Pair<Int, Int> = when {
        r is AnalysisResult.Depth -> 720 to 1280
        r.frame.height >= r.frame.width -> 720 to 1280
        else -> 1280 to 720
    }

    private fun startEncoder(w: Int, h: Int) {
        val fmt = MediaFormat.createVideoFormat(MIME, w, h).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
            setInteger(MediaFormat.KEY_BIT_RATE, 4_000_000)
            setInteger(MediaFormat.KEY_FRAME_RATE, 30)
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
        }
        val c = MediaCodec.createEncoderByType(MIME)
        try {
            c.configure(fmt, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            c.start()
        } catch (t: Throwable) {
            c.release()
            throw t
        }
        codec = c
        outW = w; outH = h
        writer = Mp4Writer(ChannelSink(checkNotNull(channel)), w, h).also { it.start() }
        canvasBitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        pixels = IntArray(w * h)
    }

    private fun encode(f: RecordFrame) {
        if (codec == null) {
            val (w, h) = outputSizeFor(f.result)
            startEncoder(w, h)
        }
        val c = codec ?: return
        val bmp = checkNotNull(canvasBitmap)
        painter.drawComposite(Canvas(bmp), outW, outH, f.result, f.overlay)
        bmp.getPixels(pixels, 0, outW, 0, 0, outW, outH)

        val index = c.dequeueInputBuffer(INPUT_TIMEOUT_US)
        if (index < 0) {
            dropped.incrementAndGet()
            drain(false)
            return
        }
        val pts = normalizer.next(f.captureNanos)
        val image = c.getInputImage(index)
        if (image != null) {
            val p = image.planes
            YuvConverter.argbToYuv420(
                pixels, outW, outH,
                p[0].buffer, p[0].rowStride, p[0].pixelStride,
                p[1].buffer, p[1].rowStride, p[1].pixelStride,
                p[2].buffer, p[2].rowStride, p[2].pixelStride
            )
        } else {
            // Esnek görüntü yoksa düzlemsel I420 varsayımı
            val buf = checkNotNull(c.getInputBuffer(index))
            buf.clear()
            val ySize = outW * outH
            val y = buf.duplicate()
            val u = buf.duplicate().also { it.position(ySize) }.slice()
            val v = buf.duplicate().also { it.position(ySize + ySize / 4) }.slice()
            YuvConverter.argbToYuv420(pixels, outW, outH, y, outW, 1, u, outW / 2, 1, v, outW / 2, 1)
        }
        c.queueInputBuffer(index, 0, outW * outH * 3 / 2, pts, 0)
        val s = _state.value
        _state.value = when (s) {
            is State.Armed -> State.Recording(s.uri, f.captureNanos, 1)
            is State.Recording -> s.copy(frames = s.frames + 1)
            else -> s
        }
        drain(false)
    }

    private fun signalEndOfStream() {
        val c = codec ?: return
        var index = -1
        for (i in 0 until 50) {
            index = c.dequeueInputBuffer(INPUT_TIMEOUT_US)
            if (index >= 0) break
            drain(false)
        }
        if (index >= 0) c.queueInputBuffer(index, 0, 0, normalizer.lastPtsUs + 1_000, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
        drain(true)
    }

    private fun drain(endOfStream: Boolean) {
        val c = codec ?: return
        val w = writer ?: return
        var idle = 0
        while (true) {
            val out = c.dequeueOutputBuffer(info, if (endOfStream) OUTPUT_TIMEOUT_US else 0)
            when {
                out == MediaCodec.INFO_TRY_AGAIN_LATER -> {
                    if (!endOfStream || ++idle > 100) return
                }
                out == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                    val fmt = c.outputFormat
                    val csd0 = fmt.getByteBuffer("csd-0")
                    val csd1 = fmt.getByteBuffer("csd-1")
                    if (csd0 != null && csd1 != null) w.setCodecConfig(bytesOf(csd0), bytesOf(csd1))
                }
                out >= 0 -> {
                    val buf = c.getOutputBuffer(out)
                    if (buf != null && info.size > 0) {
                        if (sampleBuf.size < info.size) sampleBuf = ByteArray(info.size)
                        buf.position(info.offset)
                        buf.limit(info.offset + info.size)
                        buf.get(sampleBuf, 0, info.size)
                        if ((info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) != 0) {
                            w.setCodecConfig(sampleBuf.copyOf(info.size))
                        } else {
                            w.writeSample(sampleBuf, 0, info.size, info.presentationTimeUs,
                                (info.flags and MediaCodec.BUFFER_FLAG_KEY_FRAME) != 0)
                        }
                    }
                    c.releaseOutputBuffer(out, false)
                    if ((info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) return
                }
                else -> if (!endOfStream) return
            }
        }
    }

    private fun bytesOf(b: ByteBuffer): ByteArray {
        val d = b.duplicate()
        d.rewind()
        return ByteArray(d.remaining()).also { d.get(it) }
    }

    private fun releaseCodec() {
        try { codec?.stop() } catch (_: Throwable) {}
        try { codec?.release() } catch (_: Throwable) {}
        codec = null
    }

    private fun closeTarget() {
        try { channel?.close() } catch (_: Throwable) {}
        try { pfd?.close() } catch (_: Throwable) {}
        channel = null; pfd = null
    }

    private class ChannelSink(private val ch: FileChannel) : SeekableSink {
        override fun write(bytes: ByteArray, offset: Int, length: Int) {
            val bb = ByteBuffer.wrap(bytes, offset, length)
            while (bb.hasRemaining()) ch.write(bb)
        }
        override fun position(): Long = ch.position()
        override fun seek(position: Long) { ch.position(position) }
        override fun flush() { ch.force(false) }
    }

    companion object {
        private const val MIME = MediaFormat.MIMETYPE_VIDEO_AVC
        private const val INPUT_TIMEOUT_US = 50_000L
        private const val OUTPUT_TIMEOUT_US = 10_000L
    }
}
