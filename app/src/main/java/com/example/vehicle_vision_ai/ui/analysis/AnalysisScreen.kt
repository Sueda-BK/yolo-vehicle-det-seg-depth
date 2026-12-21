package com.example.vehicle_vision_ai.ui.analysis

import android.app.Activity
import android.content.Context
import android.content.ContextWrapper
import android.graphics.Bitmap
import android.graphics.RectF
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.CameraAlt
import androidx.compose.material.icons.rounded.Cameraswitch
import androidx.compose.material.icons.rounded.Download
import androidx.compose.material.icons.rounded.FiberManualRecord
import androidx.compose.material.icons.rounded.Folder
import androidx.compose.material.icons.rounded.Image
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.drawIntoCanvas
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import kotlinx.coroutines.flow.StateFlow
import com.example.vehicle_vision_ai.core.tracking.OverlayMotion
import com.example.vehicle_vision_ai.core.analysis.AnalysisResult
import com.example.vehicle_vision_ai.core.analysis.AnalysisUiState
import com.example.vehicle_vision_ai.core.analysis.BaseAnalysisViewModel
import com.example.vehicle_vision_ai.core.analysis.ExportKind
import com.example.vehicle_vision_ai.core.analysis.OverlayState
import com.example.vehicle_vision_ai.core.analysis.SessionStatus
import com.example.vehicle_vision_ai.core.depth.DistanceText
import com.example.vehicle_vision_ai.core.depth.VehicleDistance
import com.example.vehicle_vision_ai.core.export.ExportManager
import com.example.vehicle_vision_ai.core.geometry.FitRect
import com.example.vehicle_vision_ai.core.model.AiModule
import com.example.vehicle_vision_ai.core.model.InputSource
import com.example.vehicle_vision_ai.core.recording.ProcessedVideoRecorder
import com.example.vehicle_vision_ai.core.render.OverlayPainter
import com.example.vehicle_vision_ai.ui.components.AppSnackbarHost
import com.example.vehicle_vision_ai.ui.components.CameraPermissionGate
import com.example.vehicle_vision_ai.ui.components.ModelNoticeBanner
import com.example.vehicle_vision_ai.ui.theme.AppColors
import java.util.Locale

private enum class PendingAction { EXIT, SWITCH_CAMERA }

/**
 * Üç modun ortak analiz ekranı. Mod bazlı dosyalar (ör. DepthLiveScreen, DepthMediaScreen)
 * yalnızca bu ekranı kendi ViewModel'leriyle çağırır; seçim ve ölçüm kodu tektir.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AnalysisScreen(
    viewModel: BaseAnalysisViewModel,
    source: InputSource,
    onNavigateBack: () -> Unit
) {
    LaunchedEffect(viewModel, source) { viewModel.bind(source) }
    val state by viewModel.state.collectAsStateWithLifecycle()
    val context = LocalContext.current
    val activity = remember(context) { context.findActivity() }
    val snackbar = remember { SnackbarHostState() }
    var pendingAction by remember { mutableStateOf<PendingAction?>(null) }
    var showRecordInfo by remember { mutableStateOf(false) }

    // Yaşam döngüsü: ekran dönüşü ve dosya seçici çıkış sayılmaz.
    val lifecycleOwner = LocalLifecycleOwner.current
    DisposableEffect(lifecycleOwner, viewModel) {
        val obs = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_STOP -> viewModel.onScreenStopped(activity?.isChangingConfigurations == true)
                Lifecycle.Event.ON_START -> viewModel.onScreenStarted()
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(obs)
        onDispose { lifecycleOwner.lifecycle.removeObserver(obs) }
    }
    if (source == InputSource.LIVE_CAMERA) {
        DisposableEffect(viewModel) {
            viewModel.setLiveEnabled(true)
            onDispose { viewModel.setLiveEnabled(false) }
        }
    }

    // Sistem seçicileri (kalıcı URI izni alınmaz)
    val photoPicker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) viewModel.onPhotoUri(uri) else viewModel.onPickerClosed()
    }
    val documentPicker = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
        if (uri != null) viewModel.onPhotoUri(uri) else viewModel.onPickerClosed()
    }
    val pngTarget = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("image/png")) { uri ->
        viewModel.onExportTarget(uri)
    }
    val mp4Target = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("video/mp4")) { uri ->
        viewModel.onRecordTarget(uri)
    }
    val launchPhotoPicker: () -> Unit = {
        viewModel.onPickerOpening()
        if (ActivityResultContracts.PickVisualMedia.isPhotoPickerAvailable(context)) {
            photoPicker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
        } else {
            documentPicker.launch(arrayOf("image/*"))
        }
    }
    val launchDocumentPicker: () -> Unit = {
        viewModel.onPickerOpening()
        documentPicker.launch(arrayOf("image/*"))
    }
    val export: (ExportKind) -> Unit = { kind ->
        viewModel.prepareExport(kind)?.let { name -> pngTarget.launch(name) }
    }

    if (source == InputSource.UPLOAD_IMAGE) {
        LaunchedEffect(viewModel) {
            if (!viewModel.autoPickerConsumed && viewModel.state.value.result == null) {
                viewModel.autoPickerConsumed = true
                launchPhotoPicker()
            }
        }
    }

    LaunchedEffect(state.message) {
        state.message?.let {
            snackbar.showSnackbar(it)
            viewModel.consumeMessage()
        }
    }

    BackHandler(enabled = state.recording.busy) { pendingAction = PendingAction.EXIT }

    Scaffold(
        containerColor = AppColors.Background,
        snackbarHost = { AppSnackbarHost(snackbar) },
        topBar = {
            CenterAlignedTopAppBar(
                title = {
                    Text(
                        text = "${viewModel.module.displayName} • ${source.title}",
                        style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold, color = AppColors.White),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                },
                navigationIcon = {
                    IconButton(
                        onClick = { if (state.recording.busy) pendingAction = PendingAction.EXIT else onNavigateBack() },
                        modifier = Modifier.testTag("analysis_back_button")
                    ) {
                        Icon(Icons.AutoMirrored.Rounded.ArrowBack, contentDescription = "Geri", tint = AppColors.White)
                    }
                },
                colors = TopAppBarDefaults.centerAlignedTopAppBarColors(containerColor = AppColors.Surface)
            )
        }
    ) { inner ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(inner)
                .navigationBarsPadding()
                .padding(horizontal = 10.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            if (state.sessionStatus != SessionStatus.READY) {
                SessionBanner(state, onRetry = viewModel::retry)
            }
            when (source) {
                InputSource.UPLOAD_IMAGE -> StillContent(
                    state = state,
                    emptyLabel = "Analiz için bir fotoğraf seçin.\nGaleride görünmüyorsa \"Dosyalardan seç\" ile İndirilenler klasörüne bakın.",
                    emptyAction = "Fotoğraf seç",
                    onEmptyAction = launchPhotoPicker,
                    secondaryAction = "Dosyalardan seç",
                    onSecondaryAction = launchDocumentPicker,
                    onTap = viewModel::onTap,
                    onCarConfidence = viewModel::setCarConfidence,
                    onAdaptiveColors = viewModel::setAdaptiveColors,
                    controls = {
                        ControlButtons(
                            listOfNotNull(
                                ActionSpec("Galeriden seç", Icons.Rounded.Image, AppColors.Teal, true, launchPhotoPicker),
                                ActionSpec("Dosyalardan seç", Icons.Rounded.Folder, AppColors.Blue, true, launchDocumentPicker),
                                ActionSpec(ExportKind.RESULT.title, Icons.Rounded.Download, AppColors.Indigo, state.result != null) { export(ExportKind.RESULT) },
                                depthMapAction(state, export)
                            )
                        )
                    },
                    onFillOpacity = viewModel::setFillOpacity,
                    onRetry = viewModel::retry
                )

                InputSource.TAKE_PHOTO -> {
                    if (state.result == null && !state.processing && state.error == null) {
                        CameraPermissionGate {
                            Surface(
                                modifier = Modifier.fillMaxWidth().weight(1f),
                                shape = RoundedCornerShape(14.dp),
                                color = AppColors.Surface,
                                border = BorderStroke(1.dp, AppColors.White10)
                            ) {
                                PhotoCaptureCamera(
                                    onCaptured = viewModel::onPhotoCaptured,
                                    onError = { viewModel.onCameraError(it) }
                                )
                            }
                        }
                        state.cameraError?.let { ModelNoticeBanner(it) }
                    } else {
                        StillContent(
                            state = state,
                            emptyLabel = "",
                            emptyAction = null,
                            onEmptyAction = {},
                            secondaryAction = null,
                            onSecondaryAction = {},
                            onTap = viewModel::onTap,
                            onCarConfidence = viewModel::setCarConfidence,
                            onAdaptiveColors = viewModel::setAdaptiveColors,
                            controls = {
                                ControlButtons(
                                    listOfNotNull(
                                        ActionSpec("Yeniden çek", Icons.Rounded.CameraAlt, AppColors.Blue, true) { viewModel.clearStill() },
                                        ActionSpec(ExportKind.RESULT.title, Icons.Rounded.Download, AppColors.Indigo, state.result != null) { export(ExportKind.RESULT) },
                                        depthMapAction(state, export)
                                    )
                                )
                            },
                            onFillOpacity = viewModel::setFillOpacity,
                            onRetry = viewModel::retry
                        )
                    }
                }

                InputSource.LIVE_CAMERA -> CameraPermissionGate {
                    LiveAnalysisCamera(
                        frontCamera = state.frontCamera,
                        shouldAccept = viewModel::shouldAcceptFrame,
                        onFrame = viewModel::onLiveFrame,
                        onCameraError = viewModel::onCameraError
                    )
                    LiveContent(
                        state = state,
                        preview = viewModel.preview,
                        motion = viewModel.motion,
                        onAdaptiveColors = viewModel::setAdaptiveColors,
                        onSmoothPreview = viewModel::setSmoothPreview,
                        onCarConfidence = viewModel::setCarConfidence,
                        onTap = viewModel::onTap,
                        onFillOpacity = viewModel::setFillOpacity,
                        onRetry = viewModel::retry,
                        onStartRecording = { showRecordInfo = true },
                        onStopRecording = { viewModel.finishRecording(ProcessedVideoRecorder.Finish.COMPLETE) },
                        onCancelRecording = { viewModel.finishRecording(ProcessedVideoRecorder.Finish.CANCEL) },
                        onExportFrame = { export(ExportKind.FRAME) },
                        onExportDepth = { export(ExportKind.DEPTH_MAP) },
                        onSwitchCamera = {
                            if (state.recording.busy) pendingAction = PendingAction.SWITCH_CAMERA else viewModel.toggleCamera()
                        }
                    )
                }
            }
        }
    }

    if (showRecordInfo) {
        AlertDialog(
            onDismissRequest = { showRecordInfo = false },
            title = { Text("İşlenmiş video kaydı") },
            text = {
                Text("Durdurduğunuzda işlenmiş video cihazınıza kaydedilir. Kayda yalnızca analiz katmanları girer; kontroller, kayıt göstergesi ve bildirimler girmez. Ses kaydedilmez.")
            },
            confirmButton = {
                TextButton(onClick = {
                    showRecordInfo = false
                    if (viewModel.canStartRecording()) {
                        viewModel.onRecordPickerOpening()
                        mp4Target.launch(ExportManager.suggestedName("arac_analiz_canli", "mp4"))
                    }
                }) { Text("Konum seç") }
            },
            dismissButton = { TextButton(onClick = { showRecordInfo = false }) { Text("Vazgeç") } },
            containerColor = AppColors.Surface
        )
    }

    pendingAction?.let { action ->
        val after: () -> Unit = {
            when (action) {
                PendingAction.EXIT -> onNavigateBack()
                PendingAction.SWITCH_CAMERA -> viewModel.toggleCamera()
            }
        }
        AlertDialog(
            onDismissRequest = { pendingAction = null },
            title = { Text("Kayıt sürüyor") },
            text = { Text("Devam etmeden önce kaydı tamamlamak mı yoksa iptal etmek mi istersiniz?") },
            confirmButton = {
                TextButton(onClick = {
                    pendingAction = null
                    viewModel.finishRecording(ProcessedVideoRecorder.Finish.COMPLETE, after)
                }) { Text("Kaydı tamamla") }
            },
            dismissButton = {
                Row {
                    TextButton(onClick = {
                        pendingAction = null
                        viewModel.finishRecording(ProcessedVideoRecorder.Finish.CANCEL, after)
                    }) { Text("Kaydı iptal et", color = AppColors.RedAccent) }
                    TextButton(onClick = { pendingAction = null }) { Text("Vazgeç") }
                }
            },
            containerColor = AppColors.Surface
        )
    }
}

private fun depthMapAction(state: AnalysisUiState, export: (ExportKind) -> Unit): ActionSpec? =
    if (state.module == AiModule.DEPTH_ESTIMATION) {
        ActionSpec(ExportKind.DEPTH_MAP.title, Icons.Rounded.Download, AppColors.Purple, state.result is AnalysisResult.Depth) { export(ExportKind.DEPTH_MAP) }
    } else null

// ---------------------------------------------------------------------- içerikler

@Composable
private fun ColumnScope.StillContent(
    state: AnalysisUiState,
    emptyLabel: String,
    emptyAction: String?,
    onEmptyAction: () -> Unit,
    secondaryAction: String?,
    onSecondaryAction: () -> Unit,
    onTap: (Float, Float) -> Unit,
    onCarConfidence: (Float, Boolean) -> Unit,
    onAdaptiveColors: (Boolean) -> Unit,
    controls: @Composable () -> Unit,
    onFillOpacity: (Float) -> Unit,
    onRetry: () -> Unit
) {
    val result = state.result
    AdaptiveLayout(
        modifier = Modifier.fillMaxWidth().weight(1f),
        panels = {
            Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                when {
                    result != null -> ResultPanels(result, state.overlay, onTap, Modifier.fillMaxSize())
                    state.processing -> Unit
                    emptyAction != null -> EmptyState(emptyLabel, emptyAction, onEmptyAction, secondaryAction, onSecondaryAction)
                }
                if (state.processing) ProcessingBadge(
                    if (state.waitingForModel) "Model yükleniyor; fotoğraf ardından analiz edilecek…" else "Analiz ediliyor…"
                )
            }
        },
        controls = {
            StatusLine(state, onRetry)
            CarThresholdSlider(state.carConfidence, onCarConfidence)
            if (state.module == AiModule.DEPTH_ESTIMATION) ColorScaleSwitch(state.adaptiveColors, onAdaptiveColors)
            if (state.module == AiModule.DEPTH_ESTIMATION && result != null) OpacitySlider(state.overlay.fillOpacity, onFillOpacity)
            controls()
        }
    )
}

@Composable
private fun ColumnScope.LiveContent(
    state: AnalysisUiState,
    preview: StateFlow<Bitmap?>,
    motion: StateFlow<OverlayMotion?>,
    onAdaptiveColors: (Boolean) -> Unit,
    onSmoothPreview: (Boolean) -> Unit,
    onCarConfidence: (Float, Boolean) -> Unit,
    onTap: (Float, Float) -> Unit,
    onFillOpacity: (Float) -> Unit,
    onRetry: () -> Unit,
    onStartRecording: () -> Unit,
    onStopRecording: () -> Unit,
    onCancelRecording: () -> Unit,
    onExportFrame: () -> Unit,
    onExportDepth: () -> Unit,
    onSwitchCamera: () -> Unit
) {
    val result = state.result
    AdaptiveLayout(
        modifier = Modifier.fillMaxWidth().weight(1f),
        panels = {
            val previewFrame by preview.collectAsStateWithLifecycle()
            val overlayMotion by motion.collectAsStateWithLifecycle()
            Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
                val bg = if (state.smoothPreview) previewFrame else null
                if (result != null) {
                    ResultPanels(result, state.overlay, onTap, Modifier.fillMaxSize(), background = bg, motion = if (bg != null) overlayMotion else null)
                } else if (previewFrame != null) {
                    PlainImagePanel(previewFrame!!, Modifier.fillMaxSize())
                } else {
                    Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        if (state.cameraError == null && state.sessionStatus == SessionStatus.READY) CircularProgressIndicator(color = AppColors.PrimaryIndigo)
                        Text(
                            text = state.cameraError ?: when (state.sessionStatus) {
                                SessionStatus.READY -> "İlk kare analiz ediliyor…"
                                SessionStatus.LOADING -> "Model yükleniyor…"
                                else -> "Canlı analiz başlatılamadı"
                            },
                            style = MaterialTheme.typography.bodyMedium,
                            textAlign = TextAlign.Center
                        )
                    }
                }
                FpsBadge(state, Modifier.align(Alignment.TopStart).padding(8.dp))
            }
        },
        controls = {
            StatusLine(state, onRetry)
            StatsLine(state)
            RecordingBar(state, onStartRecording, onStopRecording, onCancelRecording)
            SmoothPreviewSwitch(state.smoothPreview, onSmoothPreview)
            CarThresholdSlider(state.carConfidence, onCarConfidence)
            if (state.module == AiModule.DEPTH_ESTIMATION) ColorScaleSwitch(state.adaptiveColors, onAdaptiveColors)
            if (state.module == AiModule.DEPTH_ESTIMATION && result != null) OpacitySlider(state.overlay.fillOpacity, onFillOpacity)
            ControlButtons(
                listOfNotNull(
                    ActionSpec(ExportKind.FRAME.title, Icons.Rounded.Download, AppColors.Indigo, result != null, onExportFrame),
                    if (state.module == AiModule.DEPTH_ESTIMATION)
                        ActionSpec(ExportKind.DEPTH_MAP.title, Icons.Rounded.Download, AppColors.Purple, result is AnalysisResult.Depth, onExportDepth)
                    else null,
                    ActionSpec(if (state.frontCamera) "Arka kamera" else "Ön kamera", Icons.Rounded.Cameraswitch, AppColors.Teal, true, onSwitchCamera)
                )
            )
        }
    )
}

/**
 * Dikeyde paneller üstte (kalan alanın tamamı), kontroller altta kaydırılabilir; yatayda paneller
 * solda, kontroller sağda. Büyük yazı boyutunda kontroller kayar, haritayı örtmez.
 */
@Composable
private fun AdaptiveLayout(
    modifier: Modifier,
    panels: @Composable () -> Unit,
    controls: @Composable ColumnScope.() -> Unit
) {
    BoxWithConstraints(modifier) {
        if (maxWidth > maxHeight) {
            Row(Modifier.fillMaxSize(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                Box(Modifier.weight(1f).fillMaxHeight()) { panels() }
                Column(
                    Modifier.width(280.dp).fillMaxHeight().verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                    content = controls
                )
            }
        } else {
            val controlsMax = maxHeight * 0.38f
            Column(Modifier.fillMaxSize(), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Box(Modifier.fillMaxWidth().weight(1f)) { panels() }
                Column(
                    Modifier.fillMaxWidth().heightIn(max = controlsMax).verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                    content = controls
                )
            }
        }
    }
}

/** Depth'te üstte RGB (~%65), altta aynı karenin derinlik haritası (~%35) ve lejant. */
@Composable
fun ResultPanels(
    result: AnalysisResult,
    overlay: OverlayState,
    onTap: (Float, Float) -> Unit,
    modifier: Modifier = Modifier,
    background: Bitmap? = null,
    motion: OverlayMotion? = null
) {
    val density = LocalDensity.current.density
    val painter = remember(density) { OverlayPainter(density) }
    if (result is AnalysisResult.Depth) {
        Column(modifier, verticalArrangement = Arrangement.spacedBy(6.dp)) {
            PanelCanvas(result, onTap, "RGB görüntü, ${result.vehicles.size} araç", Modifier.fillMaxWidth().weight(0.65f)) { c, r ->
                painter.drawImagePanel(c, r, result, overlay, background, motion)
            }
            PanelCanvas(result, onTap, "Derinlik haritası", Modifier.fillMaxWidth().weight(0.35f)) { c, r ->
                painter.drawDepthPanel(c, r, result, overlay)
            }
            Canvas(
                Modifier
                    .fillMaxWidth()
                    .height(48.dp)
                    .semantics { contentDescription = "Lejant: Yakın kırmızı, uzaklaştıkça turuncu, sarı, yeşil, camgöbeği ve mavi. Aralık " +
                            DistanceText.meters(result.range.near) + " ile " + DistanceText.meters(result.range.far) + " arası" }
            ) {
                drawIntoCanvas { painter.drawLegend(it.nativeCanvas, RectF(0f, 0f, size.width, size.height), result.range) }
            }
        }
    } else {
        PanelCanvas(result, onTap, "Analiz sonucu", modifier) { c, r -> painter.drawImagePanel(c, r, result, overlay, background, motion) }
    }
}

@Composable
private fun PanelCanvas(
    result: AnalysisResult,
    onTap: (Float, Float) -> Unit,
    description: String,
    modifier: Modifier,
    draw: (android.graphics.Canvas, RectF) -> Unit
) {
    Box(modifier.clip(RoundedCornerShape(12.dp)).background(AppColors.Surface)) {
        Canvas(
            Modifier
                .fillMaxSize()
                .semantics { contentDescription = description }
                .pointerInput(result) {
                    detectTapGestures { off ->
                        val fit = FitRect.fit(size.width.toFloat(), size.height.toFloat(), result.frame.width, result.frame.height)
                        fit.displayToImage(off.x, off.y, result.frame.width, result.frame.height)?.let { onTap(it.x, it.y) }
                    }
                }
        ) {
            drawIntoCanvas { draw(it.nativeCanvas, RectF(0f, 0f, size.width, size.height)) }
        }
    }
}

// ---------------------------------------------------------------------- kontroller

private data class ActionSpec(
    val label: String,
    val icon: ImageVector,
    val color: Color,
    val enabled: Boolean,
    val onClick: () -> Unit
)

@Composable
private fun ControlButtons(actions: List<ActionSpec>) {
    Row(
        modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(8.dp)
    ) {
        for (a in actions) {
            Button(
                onClick = a.onClick,
                enabled = a.enabled,
                shape = RoundedCornerShape(12.dp),
                colors = ButtonDefaults.buttonColors(containerColor = a.color, contentColor = AppColors.White),
                modifier = Modifier.heightIn(min = 44.dp)
            ) {
                Icon(a.icon, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text(a.label, fontSize = 12.sp, fontWeight = FontWeight.SemiBold, maxLines = 1)
            }
        }
    }
}

@Composable
private fun RecordingBar(
    state: AnalysisUiState,
    onStart: () -> Unit,
    onStop: () -> Unit,
    onCancel: () -> Unit
) {
    val rs = state.recording.state
    Surface(shape = RoundedCornerShape(12.dp), color = AppColors.Surface, modifier = Modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp).horizontalScroll(rememberScrollState()),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            when (rs) {
                is ProcessedVideoRecorder.State.Recording, is ProcessedVideoRecorder.State.Armed -> {
                    Box(Modifier.size(12.dp).clip(CircleShape).background(AppColors.RedAccent))
                    Text(
                        text = if (rs is ProcessedVideoRecorder.State.Armed) "Kamera hazırlanıyor…" else formatElapsed(state.recording.elapsedMs),
                        color = AppColors.White, fontWeight = FontWeight.Bold, fontSize = 13.sp,
                        modifier = Modifier.semantics { liveRegion = LiveRegionMode.Polite }
                    )
                    Button(
                        onClick = onStop,
                        shape = RoundedCornerShape(12.dp),
                        colors = ButtonDefaults.buttonColors(containerColor = AppColors.RedAccent)
                    ) {
                        Icon(Icons.Rounded.Stop, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(4.dp))
                        Text("Kaydı durdur ve indir", fontSize = 12.sp)
                    }
                    OutlinedButton(onClick = onCancel, shape = RoundedCornerShape(12.dp)) { Text("İptal", fontSize = 12.sp, color = AppColors.White) }
                }
                ProcessedVideoRecorder.State.Finishing -> {
                    CircularProgressIndicator(Modifier.size(18.dp), strokeWidth = 2.dp, color = AppColors.White)
                    Text("Video tamamlanıyor…", color = AppColors.Grey300, fontSize = 13.sp)
                }
                else -> {
                    Button(
                        onClick = onStart,
                        enabled = state.result != null && state.sessionStatus == SessionStatus.READY,
                        shape = RoundedCornerShape(12.dp),
                        colors = ButtonDefaults.buttonColors(containerColor = AppColors.RedAccent.copy(alpha = 0.85f))
                    ) {
                        Icon(Icons.Rounded.FiberManualRecord, contentDescription = null, modifier = Modifier.size(18.dp))
                        Spacer(Modifier.width(4.dp))
                        Text("Kaydı başlat", fontSize = 12.sp)
                    }
                    Text("Kayıt kapalı • MP4, sessiz", color = AppColors.Grey, fontSize = 11.sp)
                }
            }
        }
    }
}

@Composable
private fun StatusLine(state: AnalysisUiState, onRetry: () -> Unit) {
    val error = state.error
    val text: String?
    var color = AppColors.Grey300
    if (error != null) {
        text = error; color = AppColors.RedAccent
    } else {
        val meas = state.overlay.measurement
        text = when {
            state.result is AnalysisResult.Depth && meas is VehicleDistance.Measured ->
                DistanceText.distanceTitle(meas.meters) + " • " + DistanceText.subtitle(meas.meters, meas.lowConfidence).replace("\n", " • ")
            state.result is AnalysisResult.Depth && meas == VehicleDistance.NoValidSamples -> "Bu araç için geçerli mesafe bulunamadı"
            state.selectionHint != null -> state.selectionHint
            state.result is AnalysisResult.Segmentation -> "${(state.result as AnalysisResult.Segmentation).objects.size} örnek • araç / tekerlek / ön cam"
            state.result is AnalysisResult.Detection -> "${(state.result as AnalysisResult.Detection).boxes.size} nesne"
            else -> null
        }
        if (meas is VehicleDistance.Measured) color = AppColors.GreenAccent
    }
    if (text == null) return
    Surface(shape = RoundedCornerShape(12.dp), color = AppColors.Surface, modifier = Modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Text(
                text = text, color = color, fontSize = 13.sp, fontWeight = FontWeight.Medium,
                modifier = Modifier.weight(1f).semantics { liveRegion = LiveRegionMode.Polite }.testTag("analysis_status_line")
            )
            if (error != null && state.retryable) {
                TextButton(onClick = onRetry) {
                    Icon(Icons.Rounded.Refresh, contentDescription = null, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(4.dp))
                    Text("Yeniden dene")
                }
            }
        }
    }
}

@Composable
private fun StatsLine(state: AnalysisUiState) {
    val s = state.stats
    if (s.processedFrames == 0L) return
    val tr = Locale.forLanguageTag("tr-TR")
    val models = if (s.avgSecondModelMillis != null) {
        "Seg ${DistanceText.millis(s.avgFirstModelMillis)} / Depth ${DistanceText.millis(s.avgSecondModelMillis)} (paralel)"
    } else "Çıkarım ${DistanceText.millis(s.avgFirstModelMillis)}"
    val line = "${DistanceText.fps(s.processedFps)} • atlanan (ölçülen) ${s.droppedFrames} (${String.format(tr, "%%%.0f", s.droppedRatio * 100)}) • " +
        "$models • kare işleme ${DistanceText.millis(s.avgProcessingMillis)} • uçtan uca ${DistanceText.millis(s.avgEndToEndMillis)}"
    Text(line, color = AppColors.GreenAccent, fontSize = 11.sp, modifier = Modifier.fillMaxWidth().testTag("analysis_stats"))
}

@Composable
private fun OpacitySlider(value: Float, onChange: (Float) -> Unit) {
    Surface(shape = RoundedCornerShape(12.dp), color = AppColors.Surface, modifier = Modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 2.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Text("Araç dolgusu: %${(value * 100).toInt()}", fontSize = 11.5.sp, color = AppColors.Grey300)
            Slider(
                value = value,
                onValueChange = onChange,
                valueRange = 0f..0.8f,
                modifier = Modifier.weight(1f).testTag("fill_opacity_slider"),
                colors = SliderDefaults.colors(thumbColor = AppColors.PrimaryIndigo, activeTrackColor = AppColors.PrimaryIndigo)
            )
        }
    }
}

@Composable
private fun SessionBanner(state: AnalysisUiState, onRetry: () -> Unit) {
    Surface(
        shape = RoundedCornerShape(12.dp),
        color = AppColors.Surface,
        border = BorderStroke(1.dp, if (state.sessionStatus == SessionStatus.LOADING) AppColors.White10 else AppColors.RedAccent.copy(alpha = 0.5f)),
        modifier = Modifier.fillMaxWidth()
    ) {
        Row(Modifier.padding(12.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            if (state.sessionStatus == SessionStatus.LOADING) {
                CircularProgressIndicator(Modifier.size(18.dp), strokeWidth = 2.dp, color = AppColors.PrimaryIndigo)
            }
            Text(state.sessionMessage ?: "", fontSize = 12.sp, color = AppColors.Grey300, modifier = Modifier.weight(1f))
            if (state.sessionStatus == SessionStatus.ERROR) TextButton(onClick = onRetry) { Text("Yeniden dene") }
        }
    }
}

@Composable
private fun EmptyState(label: String, action: String, onAction: () -> Unit, secondary: String?, onSecondary: () -> Unit) {
    Column(
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(12.dp),
        modifier = Modifier.padding(16.dp)
    ) {
        Icon(Icons.Rounded.Image, contentDescription = null, tint = AppColors.Teal, modifier = Modifier.size(48.dp))
        Text(label, style = MaterialTheme.typography.bodyMedium, textAlign = TextAlign.Center)
        Button(onClick = onAction, shape = RoundedCornerShape(12.dp), colors = ButtonDefaults.buttonColors(containerColor = AppColors.Teal)) {
            Text(action)
        }
        if (secondary != null) {
            OutlinedButton(onClick = onSecondary, shape = RoundedCornerShape(12.dp)) {
                Icon(Icons.Rounded.Folder, contentDescription = null, modifier = Modifier.size(18.dp), tint = AppColors.White)
                Spacer(Modifier.width(6.dp))
                Text(secondary, color = AppColors.White)
            }
        }
    }
}

/** Analiz sonucu yokken akıcı önizleme karesi. */
@Composable
private fun PlainImagePanel(bitmap: Bitmap, modifier: Modifier) {
    val density = LocalDensity.current.density
    val painter = remember(density) { OverlayPainter(density) }
    Box(modifier.clip(RoundedCornerShape(12.dp)).background(AppColors.Surface)) {
        Canvas(Modifier.fillMaxSize().semantics { contentDescription = "Canlı kamera görüntüsü" }) {
            drawIntoCanvas { painter.drawPlainImage(it.nativeCanvas, RectF(0f, 0f, size.width, size.height), bitmap) }
        }
    }
}

/** Ekranda her zaman görünen FPS rozeti (kayda girmez; yalnızca arayüz). */
@Composable
private fun FpsBadge(state: AnalysisUiState, modifier: Modifier) {
    val tr = Locale.forLanguageTag("tr-TR")
    val analysis = state.stats.processedFps
    val text = buildString {
        append("Görüntü ").append(String.format(tr, "%.0f", state.previewFps)).append(" FPS")
        append(" • Analiz ").append(String.format(tr, "%.1f", analysis)).append(" FPS")
        if (state.stats.processedFrames > 0) append(" • ").append(DistanceText.millis(state.stats.avgProcessingMillis)).append("/kare")
    }
    Surface(shape = RoundedCornerShape(8.dp), color = Color(0xCC000000), modifier = modifier) {
        Text(
            text, color = AppColors.GreenAccent, fontSize = 11.sp, fontWeight = FontWeight.Bold,
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp).testTag("fps_badge")
        )
    }
}

@Composable
private fun SmoothPreviewSwitch(enabled: Boolean, onChange: (Boolean) -> Unit) {
    Surface(shape = RoundedCornerShape(12.dp), color = AppColors.Surface, modifier = Modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 2.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(Modifier.weight(1f)) {
                Text("Akıcı önizleme", fontSize = 12.sp, color = AppColors.White, fontWeight = FontWeight.SemiBold)
                Text(
                    if (enabled) "Kamera akıcı; katmanlar son analizden (biraz gecikmeli)" else "Yalnızca analiz edilen kareler (birebir eşleşmeli)",
                    fontSize = 10.5.sp, color = AppColors.Grey
                )
            }
            Switch(
                checked = enabled, onCheckedChange = onChange,
                colors = SwitchDefaults.colors(checkedTrackColor = AppColors.PrimaryIndigo),
                modifier = Modifier.testTag("smooth_preview_switch")
            )
        }
    }
}

@Composable
private fun ColorScaleSwitch(adaptive: Boolean, onChange: (Boolean) -> Unit) {
    Surface(shape = RoundedCornerShape(12.dp), color = AppColors.Surface, modifier = Modifier.fillMaxWidth()) {
        Row(Modifier.padding(horizontal = 12.dp, vertical = 2.dp), verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text("Otomatik renk aralığı", fontSize = 12.sp, color = AppColors.White, fontWeight = FontWeight.SemiBold)
                Text(
                    if (adaptive) "Sahnedeki en yakın kırmızı, en uzak mavi (hassas)" else "Sabit 0,5–20 m skalası",
                    fontSize = 10.5.sp, color = AppColors.Grey
                )
            }
            Switch(
                checked = adaptive, onCheckedChange = onChange,
                colors = SwitchDefaults.colors(checkedTrackColor = AppColors.PrimaryIndigo),
                modifier = Modifier.testTag("adaptive_colors_switch")
            )
        }
    }
}

/** Yalnızca "car" sınıfının güven eşiği. */
@Composable
private fun CarThresholdSlider(value: Float, onChange: (Float, Boolean) -> Unit) {
    var local by remember(value) { mutableStateOf(value) }
    Surface(shape = RoundedCornerShape(12.dp), color = AppColors.Surface, modifier = Modifier.fillMaxWidth()) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 2.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Text(
                "Araç eşiği: " + String.format(Locale.forLanguageTag("tr-TR"), "%.2f", local),
                fontSize = 11.5.sp, color = AppColors.Grey300
            )
            Slider(
                value = local,
                onValueChange = { local = it; onChange(it, false) },
                onValueChangeFinished = { onChange(local, true) },
                valueRange = 0.30f..0.95f,
                modifier = Modifier.weight(1f).testTag("car_threshold_slider"),
                colors = SliderDefaults.colors(thumbColor = AppColors.Teal, activeTrackColor = AppColors.Teal)
            )
        }
    }
}

@Composable
private fun ProcessingBadge(label: String) {
    Surface(shape = RoundedCornerShape(12.dp), color = AppColors.Surface.copy(alpha = 0.9f)) {
        Row(Modifier.padding(14.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.dp, color = AppColors.PrimaryIndigo)
            Text(label, color = AppColors.White, fontSize = 13.sp)
        }
    }
}

private fun formatElapsed(ms: Long): String {
    val total = ms / 1000
    return String.format(Locale.US, "%02d:%02d", total / 60, total % 60)
}

private tailrec fun Context.findActivity(): Activity? = when (this) {
    is Activity -> this
    is ContextWrapper -> baseContext.findActivity()
    else -> null
}
