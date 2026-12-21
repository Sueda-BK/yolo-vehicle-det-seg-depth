package com.example.vehicle_vision_ai.core.analysis

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.os.SystemClock
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import com.example.vehicle_vision_ai.core.depth.DepthMeasurement
import com.example.vehicle_vision_ai.core.depth.DepthRangePolicy
import com.example.vehicle_vision_ai.core.model.Colormaps
import com.example.vehicle_vision_ai.core.yolo.InstanceMask
import com.example.vehicle_vision_ai.core.tracking.MotionEstimator
import com.example.vehicle_vision_ai.core.tracking.OverlayMotion
import com.example.vehicle_vision_ai.core.tracking.OverlayTracker
import com.example.vehicle_vision_ai.core.tracking.SourceBox
import com.example.vehicle_vision_ai.core.yolo.BoxF
import kotlinx.coroutines.channels.Channel
import com.example.vehicle_vision_ai.core.depth.VehicleDistance
import com.example.vehicle_vision_ai.core.depth.VehicleSelection
import com.example.vehicle_vision_ai.core.depth.VehicleTracker
import com.example.vehicle_vision_ai.core.export.ExportManager
import com.example.vehicle_vision_ai.core.history.HistoryRepository
import com.example.vehicle_vision_ai.core.model.AiModule
import com.example.vehicle_vision_ai.core.model.InputSource
import com.example.vehicle_vision_ai.core.model.ModelRepository
import com.example.vehicle_vision_ai.core.model.ModelUnavailableException
import com.example.vehicle_vision_ai.core.pipeline.FrameMeta
import com.example.vehicle_vision_ai.core.pipeline.LatestFrameQueue
import com.example.vehicle_vision_ai.core.pipeline.PublishGuard
import com.example.vehicle_vision_ai.core.pipeline.RollingStats
import com.example.vehicle_vision_ai.core.recording.ProcessedVideoRecorder
import com.example.vehicle_vision_ai.core.recording.RecordFrame
import com.example.vehicle_vision_ai.core.render.OverlayPainter
import com.example.vehicle_vision_ai.core.session.ModeSession
import com.example.vehicle_vision_ai.core.util.BitmapUtils
import com.example.vehicle_vision_ai.core.util.PhotoDecodeException
import com.example.vehicle_vision_ai.core.util.UprightImage
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.floor

enum class SessionStatus { LOADING, READY, UNAVAILABLE, ERROR }

enum class ExportKind(val title: String, val prefix: String) {
    RESULT("Sonucu indir", "arac_analiz_sonuc"),
    FRAME("Kareyi indir", "arac_analiz_kare"),
    DEPTH_MAP("Derinlik haritasını indir", "arac_derinlik_haritasi")
}

data class RecordingUi(
    val state: ProcessedVideoRecorder.State = ProcessedVideoRecorder.State.Idle,
    val elapsedMs: Long = 0,
    val droppedFrames: Long = 0
) {
    val active: Boolean get() = state is ProcessedVideoRecorder.State.Armed || state is ProcessedVideoRecorder.State.Recording
    val busy: Boolean get() = active || state is ProcessedVideoRecorder.State.Finishing
}

data class AnalysisUiState(
    val module: AiModule,
    val source: InputSource? = null,
    val sessionStatus: SessionStatus = SessionStatus.LOADING,
    val sessionMessage: String? = null,
    val result: AnalysisResult? = null,
    val processing: Boolean = false,
    val error: String? = null,
    val retryable: Boolean = false,
    val overlay: OverlayState = OverlayState(fillOpacity = AnalysisSettings.DEFAULT_FILL_OPACITY),
    val stats: RollingStats.Snapshot = RollingStats.Snapshot.EMPTY,
    val recording: RecordingUi = RecordingUi(),
    val message: String? = null,
    val frontCamera: Boolean = false,
    val cameraError: String? = null,
    /** Canlı: kamera karesi her geldiğinde gösterilir, katmanlar son analizden bindirilir. */
    val smoothPreview: Boolean = true,
    /** Ekrana gelen kamera karesi hızı (önizleme FPS'i). */
    val previewFps: Double = 0.0,
    /** Yalnızca car sınıfı güven eşiği. */
    val carConfidence: Float = AnalysisSettings.carConfidence,
    /** Fotoğraf seçildi, model yüklenmesi bekleniyor. */
    val waitingForModel: Boolean = false,
    /** Derinlik renkleri: true = sahneye göre otomatik, false = sabit 0,5–20 m. */
    val adaptiveColors: Boolean = true
) {
    /** Depth: seçim yoksa ipucu, araç yoksa uyarı. */
    val selectionHint: String?
        get() {
            val r = result as? AnalysisResult.Depth ?: return null
            return when {
                r.vehicles.isEmpty() -> "Araç bulunamadı"
                overlay.selectedVehicleId == null -> "Mesafeyi görmek için araca dokun"
                else -> null
            }
        }
}

/**
 * Üç modun ortak ViewModel mantığı. Her ViewModel kendi mod oturumunu açar/kapatır; eski
 * ViewModel'in onCleared'ı yalnızca kendi oturumunu kapatır. Depth ekranlarında seçim ve ölçüm
 * kodu tektir (DepthLiveScreen, DepthMediaScreen ve DepthViewModel bunu kullanır).
 *
 * Gizlilik: girdi, sonuç, URI, maske, ham derinlik ve ölçümler diske, önbelleğe, loga,
 * SavedStateHandle'a veya rememberSaveable'a yazılmaz. Yalnızca kullanıcının açıkça başlattığı
 * PNG ve MP4 dışa aktarımları kalıcı çıktı oluşturur.
 */
abstract class BaseAnalysisViewModel(
    val module: AiModule,
    private val repository: ModelRepository,
    private val history: HistoryRepository,
    private val appContext: Context
) : ViewModel() {

    private val _state = MutableStateFlow(AnalysisUiState(module))
    val state: StateFlow<AnalysisUiState> = _state.asStateFlow()

    private val clock: () -> Long = { SystemClock.elapsedRealtimeNanos() }
    private val guard = PublishGuard()
    private val frameIds = AtomicLong(0)
    private val stats = RollingStats()
    private val tracker = VehicleTracker(AnalysisSettings.tracker)
    private val queue = LatestFrameQueue<SourceFrame>()
    private val rangePolicy = DepthRangePolicy()

    /** Akıcı önizleme için son kamera karesi (UI ayrı akıştan okur; ana durumu her karede değiştirmez). */
    private val _preview = MutableStateFlow<Bitmap?>(null)
    val preview: StateFlow<Bitmap?> = _preview.asStateFlow()
    private val previewTimes = ArrayDeque<Long>()

    /**
     * İki analiz arasında katmanların kamera görüntüsüyle birlikte kayması için hareket tahmini
     * (yalnızca akıcı önizlemede ve ekranda; kayıt/dışa aktarma eşleşmiş kareyi kullanır).
     */
    private val _motion = MutableStateFlow<OverlayMotion?>(null)
    val motion: StateFlow<OverlayMotion?> = _motion.asStateFlow()
    @Volatile private var overlayTracker: OverlayTracker? = null
    private val motionFrames = Channel<Bitmap>(Channel.CONFLATED)
    private var motionJob: Job? = null
    private var motionPixels = IntArray(0)
    @Volatile private var lastFpsPublish = 0L
    val recorder = ProcessedVideoRecorder(appContext, appContext.resources.displayMetrics.density)

    @Volatile private var session: ModeSession? = null
    private var openJob: Job? = null
    private var liveJob: Job? = null
    private var tickerJob: Job? = null
    @Volatile private var liveEnabled = false
    private var bound = false
    private var closedForBackground = false
    private var lastStill: UprightImage? = null
    private var pendingExport: Pair<AnalysisResult, OverlayState>? = null
    private var pendingExportKind: ExportKind? = null

    /** Sistem seçicisi açıkken gelen ON_STOP çıkış veya arka plan sayılmaz. */
    @Volatile var pickerOpen: Boolean = false

    /** "Fotoğraf yükle" ekranında seçici ilk girişte bir kez açılır. */
    var autoPickerConsumed: Boolean = false

    init {
        viewModelScope.launch {
            recorder.state.collect { rs ->
                _state.update { it.copy(recording = it.recording.copy(state = rs, droppedFrames = recorder.droppedFrames)) }
                if (rs is ProcessedVideoRecorder.State.Failed) finishRecording(ProcessedVideoRecorder.Finish.COMPLETE)
            }
        }
    }

    fun bind(source: InputSource) {
        if (bound) return
        bound = true
        rangePolicy.smoothing = source == InputSource.LIVE_CAMERA
        _state.update { it.copy(source = source) }
        openSession()
    }

    // ------------------------------------------------------------------ oturum

    private fun openSession() {
        if (openJob?.isActive == true) return
        // Durum, iş başlamadan önce LOADING yapılır: bekleyen fotoğraf analizi eski hata durumunu görmesin.
        _state.update { it.copy(sessionStatus = SessionStatus.LOADING, sessionMessage = "Model yükleniyor…") }
        openJob = viewModelScope.launch {
            try {
                val s = repository.openSession(module)
                session = s
                closedForBackground = false
                guard.advance()
                _state.update { it.copy(sessionStatus = SessionStatus.READY, sessionMessage = null, error = null) }
                if (liveEnabled) ensureLiveLoop()
            } catch (e: CancellationException) {
                throw e
            } catch (e: ModelUnavailableException) {
                _state.update { it.copy(sessionStatus = SessionStatus.UNAVAILABLE, sessionMessage = e.message) }
            } catch (e: Exception) {
                _state.update {
                    it.copy(sessionStatus = SessionStatus.ERROR, sessionMessage = "Model açılamadı: ${e.message ?: e.javaClass.simpleName}")
                }
            }
        }
    }

    private fun closeSession() {
        val s = session
        session = null
        repository.closeSessionAsync(s)
    }

    fun retry() {
        _state.update { it.copy(error = null, retryable = false) }
        if (session == null) {
            openSession()
            return
        }
        lastStill?.let { analyzeStill(it) }
    }

    // ------------------------------------------------------------------ fotoğraf

    fun onPhotoUri(uri: Uri) {
        pickerOpen = false
        viewModelScope.launch {
            _state.update { it.copy(processing = true, error = null) }
            try {
                val img = withContext(Dispatchers.IO) { BitmapUtils.decodePhoto(appContext, uri) }
                analyzeStill(img)
            } catch (e: CancellationException) {
                throw e
            } catch (e: PhotoDecodeException) {
                _state.update { it.copy(processing = false, error = e.message, retryable = false) }
            } catch (e: OutOfMemoryError) {
                _state.update { it.copy(processing = false, error = "Fotoğraf çok büyük; bellek yetersiz.", retryable = false) }
            } catch (e: Exception) {
                _state.update {
                    it.copy(processing = false, error = "Fotoğraf okunamadı (${e.javaClass.simpleName}): ${e.message ?: ""}", retryable = false)
                }
            }
        }
    }

    fun onPhotoCaptured(img: UprightImage) = analyzeStill(img)

    fun onPickerOpening() { pickerOpen = true }

    fun onPickerClosed() { pickerOpen = false }

    fun clearStill() {
        guard.advance()
        lastStill = null
        resetSelection()
        _state.update { it.copy(result = null, error = null, processing = false) }
    }

    /**
     * Model henüz yükleniyorsa hata vermek yerine yüklenmesini bekler (fotoğraf seçici genellikle
     * modeller yüklenmeden döner). Yükleme başarısızsa null.
     */
    private suspend fun awaitSession(): ModeSession? {
        session?.let { return it }
        if (openJob?.isActive != true && _state.value.sessionStatus != SessionStatus.LOADING) openSession()
        _state.first { it.sessionStatus != SessionStatus.LOADING }
        return session
    }

    private fun analyzeStill(img: UprightImage) {
        lastStill = img
        val generation = guard.advance()
        resetSelection()
        viewModelScope.launch {
            _state.update { it.copy(processing = true, error = null, result = null, waitingForModel = session == null) }
            val s = awaitSession()
            _state.update { it.copy(waitingForModel = false) }
            if (s == null) {
                _state.update {
                    it.copy(processing = false, error = "Model açılamadı: ${it.sessionMessage ?: "bilinmeyen hata"}", retryable = true)
                }
                return@launch
            }
            if (guard.current != generation) return@launch
            val frame = SourceFrame(img.bitmap, newMeta(img, s.sessionId, generation))
            try {
                val result = AnalysisEngine.process(s, frame, clock, rangePolicy)
                if (!guard.isCurrent(frame.meta, s.sessionId)) return@launch
                _state.update { it.copy(result = result, processing = false, error = null) }
                history.addRecord(module, _state.value.source ?: InputSource.UPLOAD_IMAGE, summarize(result))
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                if (guard.isCurrent(frame.meta, s.sessionId)) {
                    val msg = if (e is OutOfMemoryError) "Bellek yetersiz; emülatör RAM'ini artırın veya daha küçük bir fotoğraf deneyin."
                    else "${e.message ?: e.javaClass.simpleName}"
                    _state.update {
                        it.copy(processing = false, result = null, error = "Analiz hatası • $msg", retryable = true,
                            overlay = it.overlay.copy(selectedVehicleId = null, measurement = null))
                    }
                }
            }
        }
    }

    private fun newMeta(img: UprightImage, sessionId: Long, generation: Long) = FrameMeta(
        frameId = frameIds.incrementAndGet(), sessionId = sessionId, generation = generation,
        sourceWidth = img.bitmap.width, sourceHeight = img.bitmap.height,
        timestampNanos = clock(), transform = img.transform
    )

    // ------------------------------------------------------------------ canlı

    /** Canlı kamera ekranı görünür olduğunda çağrılır; analiz otomatik başlar. */
    fun setLiveEnabled(enabled: Boolean) {
        liveEnabled = enabled
        if (enabled) ensureLiveLoop() else {
            liveJob?.cancel(); liveJob = null
            motionJob?.cancel(); motionJob = null
            clearMotion()
        }
    }

    private fun ensureMotionLoop() {
        if (motionJob?.isActive == true) return
        motionJob = viewModelScope.launch(Dispatchers.Default) {
            for (bmp in motionFrames) {
                val tracker = overlayTracker ?: continue
                if (!_state.value.smoothPreview) continue
                try {
                    val n = bmp.width * bmp.height
                    if (motionPixels.size != n) motionPixels = IntArray(n)
                    bmp.getPixels(motionPixels, 0, bmp.width, 0, 0, bmp.width, bmp.height)
                    val gray = MotionEstimator.fromArgb(motionPixels, bmp.width, bmp.height)
                    val m = tracker.update(gray)
                    if (overlayTracker === tracker) _motion.value = m
                } catch (e: CancellationException) {
                    throw e
                } catch (_: Exception) {
                    // Hareket tahmini yalnızca görsel; hata olursa katman kaydırılmaz.
                }
            }
        }
    }

    /** Yeni analiz sonucu için hareket referansı (analiz karesi + nesne kutuları). */
    private fun armMotion(result: AnalysisResult) {
        val lb = result.letterbox
        fun src(b: BoxF): SourceBox {
            val p1 = lb.modelToSource(b.x1, b.y1)
            val p2 = lb.modelToSource(b.x2, b.y2)
            return SourceBox(p1.x, p1.y, p2.x, p2.y)
        }
        val boxes = when (result) {
            is AnalysisResult.Detection -> result.boxes.map { src(it.box) }
            is AnalysisResult.Segmentation -> result.objects.map { src(it.instance.box) }
            is AnalysisResult.Depth -> result.vehicles.map { src(it.obj.box) }
        }
        val bmp = result.frame.bitmap
        val px = IntArray(bmp.width * bmp.height)
        bmp.getPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
        overlayTracker = OverlayTracker(result.frame.meta.frameId, MotionEstimator.fromArgb(px, bmp.width, bmp.height), boxes)
        _motion.value = null
    }

    private fun clearMotion() {
        overlayTracker = null
        _motion.value = null
    }

    private fun ensureLiveLoop() {
        ensureMotionLoop()
        if (liveJob?.isActive == true) return
        liveJob = viewModelScope.launch(Dispatchers.Default) {
            while (isActive) {
                val frame = queue.take()
                processLive(frame)
            }
        }
    }

    /**
     * Analizör iş parçacığı, kareyi dönüştürmeden önce sorar. Zaten taze bir bekleyen kare varsa
     * (son 100 ms içinde) dönüştürme atlanır ve ölçülen atlama olarak sayılır.
     */
    fun shouldAcceptFrame(@Suppress("UNUSED_PARAMETER") nowNanos: Long): Boolean = liveEnabled

    /** Kamera analizörü iş parçacığından çağrılır; engellemez (en fazla bir bekleyen kare). */
    fun onLiveFrame(img: UprightImage, captureNanos: Long) {
        if (!liveEnabled) return
        _preview.value = img.bitmap
        notePreviewFrame(captureNanos)
        if (overlayTracker != null && _state.value.smoothPreview) motionFrames.trySend(img.bitmap)
        val s = session ?: return
        val meta = FrameMeta(
            frameId = frameIds.incrementAndGet(), sessionId = s.sessionId, generation = guard.current,
            sourceWidth = img.bitmap.width, sourceHeight = img.bitmap.height,
            timestampNanos = captureNanos, transform = img.transform
        )
        queue.offer(SourceFrame(img.bitmap, meta))
    }

    /** Önizleme FPS'i: son 1 sn'deki kare sayısı; durum en fazla saniyede 4 kez güncellenir. */
    private fun notePreviewFrame(nowNanos: Long) {
        val fps: Double
        synchronized(previewTimes) {
            previewTimes.addLast(nowNanos)
            while (previewTimes.size > 1 && nowNanos - previewTimes.first() > 1_000_000_000L) previewTimes.removeFirst()
            val span = nowNanos - previewTimes.first()
            fps = if (previewTimes.size >= 2 && span > 0) (previewTimes.size - 1) * 1e9 / span else 0.0
        }
        if (nowNanos - lastFpsPublish > 250_000_000L) {
            lastFpsPublish = nowNanos
            _state.update { it.copy(previewFps = fps) }
        }
    }

    /** Derinlik renk ölçeği: otomatik (sahneye göre) / sabit. Mevcut sonuç yeniden renklendirilir. */
    fun setAdaptiveColors(enabled: Boolean) {
        rangePolicy.adaptive = enabled
        rangePolicy.reset()
        _state.update { it.copy(adaptiveColors = enabled) }
        val r = _state.value.result as? AnalysisResult.Depth ?: return
        viewModelScope.launch(Dispatchers.Default) {
            val lb = r.letterbox
            val raw = com.example.vehicle_vision_ai.core.depth.DepthScale.robustRange(
                r.depth.values, r.depth.width, lb.contentLeft, lb.contentTop, lb.contentRight, lb.contentBottom
            )
            val range = rangePolicy.next(raw)
            val thr = InstanceMask.thresholdByte(AnalysisSettings.yolo.mask)
            val recolored = AnalysisResult.Depth(
                r.frame, r.letterbox, r.depth,
                Colormaps.renderDepthMap(r.depth, range),
                Colormaps.renderVehicleFill(r.depth, r.vehicles.map { it.obj.mask }, thr, range),
                r.vehicles, r.parts, r.segMillis, r.depthMillis, r.totalMillis, range
            )
            _state.update { if (it.result === r) it.copy(result = recolored) else it }
        }
    }

    fun setSmoothPreview(enabled: Boolean) {
        if (!enabled) clearMotion()
        _state.update { it.copy(smoothPreview = enabled) }
    }

    /** Yalnızca car sınıfı eşiği. Fotoğrafta bırakıldığında (commit) aynı fotoğraf yeniden analiz edilir. */
    fun setCarConfidence(value: Float, commit: Boolean) {
        val v = value.coerceIn(0.30f, 0.95f)
        AnalysisSettings.carConfidence = v
        _state.update { it.copy(carConfidence = v) }
        if (commit && _state.value.source != InputSource.LIVE_CAMERA) lastStill?.let { analyzeStill(it) }
    }

    private suspend fun processLive(frame: SourceFrame) {
        val s = session ?: return
        if (!guard.isCurrent(frame.meta, s.sessionId)) return
        val start = clock()
        try {
            var result = AnalysisEngine.process(s, frame, clock, rangePolicy)
            if (!guard.isCurrent(frame.meta, s.sessionId)) return
            var overlay = _state.value.overlay
            if (result is AnalysisResult.Depth) {
                val tracked = applyTracking(result)
                result = tracked.first
                overlay = tracked.second
            }
            val now = clock()
            val (first, second) = when (result) {
                is AnalysisResult.Depth -> result.segMillis to result.depthMillis
                is AnalysisResult.Segmentation -> result.modelMillis to null
                is AnalysisResult.Detection -> result.modelMillis to null
            }
            stats.record(RollingStats.Sample(now, frame.meta.timestampNanos, (now - start) / 1e6, first, second))
            val snapshot = stats.snapshot(queue.droppedCount)
            if (_state.value.smoothPreview) armMotion(result) else clearMotion()
            _state.update { it.copy(result = result, overlay = overlay, stats = snapshot, error = null, retryable = false) }
            recorder.submit(RecordFrame(result, overlay, frame.meta.timestampNanos))
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            _state.update {
                it.copy(
                    error = "Canlı analiz hatası • ${e.message ?: e.javaClass.simpleName}", retryable = true,
                    overlay = it.overlay.copy(selectedVehicleId = null, measurement = null)
                )
            }
            tracker.select(null)
        }
    }

    /** Canlıda car örneklerine takip kimliği verir ve seçili aracın minimumunu yeniden hesaplar. */
    private fun applyTracking(r: AnalysisResult.Depth): Pair<AnalysisResult.Depth, OverlayState> {
        val upd = tracker.update(r.vehicles.map { VehicleTracker.Observation(it.obj.box, it.obj.mask) }, r.letterbox)
        val vehicles = r.vehicles.mapIndexed { i, v ->
            val id = upd.trackIds[i]
            v.copy(id = id, obj = v.obj.copy(id = id))
        }
        val tracked = AnalysisResult.Depth(
            r.frame, r.letterbox, r.depth, r.depthMap, r.vehicleFill, vehicles, r.parts,
            r.segMillis, r.depthMillis, r.totalMillis, r.range
        )
        val prev = _state.value.overlay
        val selIdx = upd.selectedIndex
        val overlay = if (selIdx != null) {
            val v = vehicles[selIdx]
            prev.copy(selectedVehicleId = v.id, measurement = measure(tracked, v.id))
        } else {
            prev.copy(selectedVehicleId = null, measurement = null)
        }
        return tracked to overlay
    }

    fun toggleCamera() {
        guard.advance()
        resetSelection()
        stats.reset()
        queue.resetCounter()
        _preview.value = null
        clearMotion()
        _state.update { it.copy(frontCamera = !it.frontCamera, result = null, stats = RollingStats.Snapshot.EMPTY) }
    }

    fun onCameraError(message: String?) {
        _state.update { it.copy(cameraError = message) }
    }

    // ------------------------------------------------------------------ seçim

    /** Kaynak (dik RGB) görüntü koordinatında dokunma. Her iki panelden de çağrılabilir. */
    fun onTap(sourceX: Float, sourceY: Float) {
        val r = _state.value.result as? AnalysisResult.Depth ?: return
        // Akıcı önizlemede araç ekranda kaymış olabilir: dokunmayı son analiz karesine geri taşı.
        val mo = _motion.value?.takeIf { _state.value.smoothPreview && it.resultFrameId == r.frame.meta.frameId }
        val tapX = sourceX - (mo?.dominant?.dx ?: 0f)
        val tapY = sourceY - (mo?.dominant?.dy ?: 0f)
        viewModelScope.launch(Dispatchers.Default) {
            val m = r.letterbox.sourceToModel(tapX, tapY)
            val px = floor(m.x).toInt()
            val py = floor(m.y).toInt()
            val id = if (r.letterbox.isContentPixel(px, py)) {
                VehicleSelection.selectAt(px, py, r.vehicles.map { it.obj }, r.parts, AnalysisSettings.measurement.maskThreshold)
            } else null
            tracker.select(id)
            val measurement = id?.let { measure(r, it) }
            if (_state.value.result !== r) return@launch
            _state.update { it.copy(overlay = it.overlay.copy(selectedVehicleId = id, measurement = measurement)) }
        }
    }

    private fun measure(r: AnalysisResult.Depth, id: Int): VehicleDistance? {
        val v = r.vehicles.firstOrNull { it.id == id } ?: return null
        return DepthMeasurement.nearestVisiblePoint(r.depth, v.obj.mask, r.letterbox, AnalysisSettings.measurement)
    }

    private fun resetSelection() {
        tracker.reset()
        _state.update { it.copy(overlay = it.overlay.copy(selectedVehicleId = null, measurement = null)) }
    }

    fun setFillOpacity(value: Float) {
        _state.update { it.copy(overlay = it.overlay.copy(fillOpacity = value.coerceIn(0f, 1f))) }
    }

    fun consumeMessage() {
        _state.update { it.copy(message = null) }
    }

    private fun toast(msg: String) = _state.update { it.copy(message = msg) }

    // ------------------------------------------------------------------ PNG dışa aktarma

    /** İndirme seçimi sırasında bekleyen kare kaybolmasın diye anlık görüntü saklanır. */
    fun prepareExport(kind: ExportKind): String? {
        val r = _state.value.result ?: return null
        if (kind == ExportKind.DEPTH_MAP && r !is AnalysisResult.Depth) return null
        pendingExport = r to _state.value.overlay
        pendingExportKind = kind
        pickerOpen = true
        return ExportManager.suggestedName(kind.prefix, "png")
    }

    fun onExportTarget(uri: Uri?) {
        pickerOpen = false
        val snap = pendingExport
        val kind = pendingExportKind
        pendingExport = null
        pendingExportKind = null
        if (uri == null || snap == null || kind == null) {
            if (uri == null) toast("İndirme iptal edildi; dosya oluşturulmadı.")
            return
        }
        viewModelScope.launch {
            val painter = OverlayPainter(appContext.resources.displayMetrics.density)
            val bmp = withContext(Dispatchers.Default) {
                val (r, ov) = snap
                if (kind == ExportKind.DEPTH_MAP && r is AnalysisResult.Depth) painter.renderDepthMapBitmap(r, ov)
                else painter.renderCompositeBitmap(r, ov)
            }
            val res = ExportManager.writePng(appContext, uri, bmp)
            bmp.recycle()
            toast(res.fold({ "PNG kaydedildi: $it" }, { ExportManager.friendlyError(it) }))
        }
    }

    // ------------------------------------------------------------------ MP4 kayıt

    fun canStartRecording(): Boolean =
        _state.value.source == InputSource.LIVE_CAMERA && _state.value.result != null && !_state.value.recording.busy

    fun onRecordPickerOpening() { pickerOpen = true }

    fun onRecordTarget(uri: Uri?) {
        pickerOpen = false
        if (uri == null) {
            toast("Hedef seçilmedi; kayıt başlatılmadı.")
            return
        }
        viewModelScope.launch {
            val res = recorder.prepare(uri, clock())
            res.onSuccess { startTicker() }
            res.onFailure { toast(it.message ?: "Kayıt başlatılamadı") }
        }
    }

    private fun startTicker() {
        tickerJob?.cancel()
        tickerJob = viewModelScope.launch {
            while (isActive) {
                val rs = recorder.state.value
                val elapsed = if (rs is ProcessedVideoRecorder.State.Recording) (clock() - rs.startedAtNanos) / 1_000_000 else 0L
                _state.update { it.copy(recording = it.recording.copy(elapsedMs = elapsed, droppedFrames = recorder.droppedFrames)) }
                if (!recorder.isActive) break
                delay(250)
            }
        }
    }

    /** Tek sonlandırma akışı (durdur, iptal, geri, kamera değişimi, arka plan, hata). */
    fun finishRecording(mode: ProcessedVideoRecorder.Finish, after: (() -> Unit)? = null) {
        viewModelScope.launch {
            val outcome = recorder.finish(mode)
            tickerJob?.cancel()
            _state.update { it.copy(recording = it.recording.copy(elapsedMs = 0)) }
            when (outcome) {
                is ProcessedVideoRecorder.Outcome.Saved -> {
                    toast("Video kaydedildi: ${outcome.displayName} (${outcome.durationMs / 1000} sn, ${outcome.frames} kare)")
                    history.addRecord(module, InputSource.LIVE_CAMERA, "İşlenmiş MP4 kaydı • ${outcome.durationMs / 1000} sn")
                }
                ProcessedVideoRecorder.Outcome.Cancelled -> toast("Kayıt iptal edildi; yarım dosya silindi.")
                is ProcessedVideoRecorder.Outcome.Error -> toast(outcome.message)
                ProcessedVideoRecorder.Outcome.NotRecording -> Unit
            }
            after?.invoke()
        }
    }

    // ------------------------------------------------------------------ yaşam döngüsü

    /**
     * Ekran ON_STOP. Ekran dönüşü ve sistem dosya seçicisi çıkış sayılmaz. Gerçek arka plana
     * geçişte başlamış kayıt güvenle tamamlanır, kamera durur (lifecycle), oturum serbest bırakılır.
     */
    fun onScreenStopped(changingConfigurations: Boolean) {
        if (changingConfigurations || pickerOpen) return
        if (recorder.isActive) finishRecording(ProcessedVideoRecorder.Finish.COMPLETE)
        guard.advance()
        tracker.reset()
        stats.reset()
        queue.resetCounter()
        liveJob?.cancel(); liveJob = null
        motionJob?.cancel(); motionJob = null
        _preview.value = null
        clearMotion()
        if (_state.value.source == InputSource.LIVE_CAMERA) {
            _state.update { it.copy(result = null, stats = RollingStats.Snapshot.EMPTY, overlay = it.overlay.copy(selectedVehicleId = null, measurement = null)) }
        }
        closedForBackground = true
        closeSession()
    }

    fun onScreenStarted() {
        if (closedForBackground && bound) {
            closedForBackground = false
            openSession()
        }
    }

    override fun onCleared() {
        liveEnabled = false
        liveJob?.cancel()
        motionJob?.cancel()
        motionFrames.close()
        queue.close()
        recorder.release()
        closeSession()
        lastStill = null
        pendingExport = null
        super.onCleared()
    }

    private fun summarize(r: AnalysisResult): String = when (r) {
        is AnalysisResult.Detection -> "${r.boxes.size} nesne tespit edildi"
        is AnalysisResult.Segmentation -> r.objects.groupingBy { it.label }.eachCount()
            .entries.joinToString(", ") { "${it.value} ${it.key}" }.ifEmpty { "Nesne bulunamadı" }
        is AnalysisResult.Depth -> if (r.vehicles.isEmpty()) "Araç bulunamadı" else "${r.vehicles.size} araç"
    }
}
