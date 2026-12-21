package com.example.vehicle_vision_ai.ui.analysis

import android.os.SystemClock
import android.util.Size
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.example.vehicle_vision_ai.core.util.BitmapUtils
import com.example.vehicle_vision_ai.core.util.UprightImage
import com.example.vehicle_vision_ai.ui.theme.AppColors
import java.util.concurrent.Executors

/**
 * Yalnızca ImageAnalysis bağlar (önizleme yüzeyi yok). Her kare dik RGB'ye çevrilir: akıcı
 * önizlemede doğrudan gösterilir ve analiz kuyruğuna (en fazla bir bekleyen kare) verilir.
 * Model girişi zaten 640 olduğundan analiz çözünürlüğü 640×480'dir (dönüşüm maliyeti düşük).
 * STRATEGY_KEEP_ONLY_LATEST + RGBA_8888. ImageProxy pikselleri kopyalandıktan sonra finally ile
 * kapatılır. Kamera yaşam döngüsüne bağlıdır; arka plana geçişte durur.
 */
@Composable
fun LiveAnalysisCamera(
    frontCamera: Boolean,
    shouldAccept: (Long) -> Boolean,
    onFrame: (UprightImage, Long) -> Unit,
    onCameraError: (String?) -> Unit
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val executor = remember { Executors.newSingleThreadExecutor() }
    val accept by rememberUpdatedState(shouldAccept)
    val deliver by rememberUpdatedState(onFrame)
    val reportError by rememberUpdatedState(onCameraError)

    DisposableEffect(lifecycleOwner, frontCamera) {
        val future = ProcessCameraProvider.getInstance(context)
        var provider: ProcessCameraProvider? = null
        val analysis = ImageAnalysis.Builder()
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .setResolutionSelector(
                ResolutionSelector.Builder()
                    .setResolutionStrategy(
                        ResolutionStrategy(Size(640, 480), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)
                    )
                    .build()
            )
            .build()
        analysis.setAnalyzer(executor) { image: ImageProxy ->
            val now = SystemClock.elapsedRealtimeNanos()
            val img = try {
                if (accept(now)) BitmapUtils.imageProxyToUpright(image, frontCamera) else null
            } catch (_: Exception) {
                null
            } finally {
                image.close()
            }
            if (img != null) deliver(img, now)
        }
        future.addListener({
            try {
                val p = future.get()
                provider = p
                val selector = if (frontCamera) CameraSelector.DEFAULT_FRONT_CAMERA else CameraSelector.DEFAULT_BACK_CAMERA
                if (!p.hasCamera(selector)) {
                    reportError(if (frontCamera) "Ön kamera bulunamadı." else "Bu cihazda kamera bulunamadı.")
                    return@addListener
                }
                p.unbindAll()
                p.bindToLifecycle(lifecycleOwner, selector, analysis)
                reportError(null)
            } catch (e: Exception) {
                reportError("Kamera başlatılamadı: ${e.message ?: e.javaClass.simpleName}")
            }
        }, ContextCompat.getMainExecutor(context))

        onDispose {
            analysis.clearAnalyzer()
            provider?.unbind(analysis)
        }
    }
    DisposableEffect(Unit) { onDispose { executor.shutdown() } }
}

/** Fotoğraf çekimi: önizleme + deklanşör. Çekim bellekte işlenir, diske yazılmaz. */
@Composable
fun PhotoCaptureCamera(
    onCaptured: (UprightImage) -> Unit,
    onError: (String) -> Unit,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val executor = remember { Executors.newSingleThreadExecutor() }
    val imageCapture = remember {
        ImageCapture.Builder().setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY).build()
    }
    var capturing by remember { mutableStateOf(false) }
    val captured by rememberUpdatedState(onCaptured)
    val failed by rememberUpdatedState(onError)

    DisposableEffect(Unit) { onDispose { executor.shutdown() } }

    Box(modifier = modifier.fillMaxSize()) {
        AndroidView(
            factory = { ctx ->
                val previewView = PreviewView(ctx).apply {
                    scaleType = PreviewView.ScaleType.FIT_CENTER
                    implementationMode = PreviewView.ImplementationMode.COMPATIBLE
                }
                val future = ProcessCameraProvider.getInstance(ctx)
                future.addListener({
                    try {
                        val provider = future.get()
                        if (!provider.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA)) {
                            failed("Bu cihazda kamera bulunamadı.")
                            return@addListener
                        }
                        val preview = Preview.Builder().build().also { it.surfaceProvider = previewView.surfaceProvider }
                        provider.unbindAll()
                        provider.bindToLifecycle(lifecycleOwner, CameraSelector.DEFAULT_BACK_CAMERA, preview, imageCapture)
                    } catch (e: Exception) {
                        failed("Kamera başlatılamadı: ${e.message ?: "hata"}")
                    }
                }, ContextCompat.getMainExecutor(ctx))
                previewView
            },
            modifier = Modifier.fillMaxSize()
        )

        Box(
            modifier = Modifier
                .align(Alignment.BottomCenter)
                .padding(bottom = 18.dp)
                .size(70.dp)
                .clip(CircleShape)
                .background(if (capturing) AppColors.Grey300 else AppColors.White)
                .border(4.dp, AppColors.PrimaryIndigo, CircleShape)
                .clickable(enabled = !capturing) {
                    capturing = true
                    imageCapture.takePicture(executor, object : ImageCapture.OnImageCapturedCallback() {
                        override fun onCaptureSuccess(image: ImageProxy) {
                            val img = try {
                                BitmapUtils.capturedPhotoToUpright(image, mirror = false)
                            } catch (_: Exception) {
                                null
                            } finally {
                                image.close()
                            }
                            ContextCompat.getMainExecutor(context).execute {
                                capturing = false
                                if (img != null) captured(img) else failed("Fotoğraf dönüştürülemedi.")
                            }
                        }

                        override fun onError(exception: ImageCaptureException) {
                            ContextCompat.getMainExecutor(context).execute {
                                capturing = false
                                failed("Çekim hatası: ${exception.message ?: "bilinmeyen"}")
                            }
                        }
                    })
                }
                .semantics { contentDescription = "Fotoğraf çek" }
                .testTag("camera_shutter_button"),
            contentAlignment = Alignment.Center
        ) {
            Box(
                modifier = Modifier
                    .size(54.dp)
                    .clip(CircleShape)
                    .border(2.dp, AppColors.PrimaryIndigo.copy(alpha = 0.35f), CircleShape)
            )
        }
    }
}
