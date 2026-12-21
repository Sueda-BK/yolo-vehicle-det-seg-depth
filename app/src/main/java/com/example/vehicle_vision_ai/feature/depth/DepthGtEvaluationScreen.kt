package com.example.vehicle_vision_ai.feature.depth

// GT (Ground Truth) değerlendirme ekranı devre dışıdır.
//
// Gizlilik kararı gereği uygulama veri seti veya GT dosyası istemez, içe aktarmaz ve
// paketlemez. Bu ekrana MainDashboardScreen ve VehicleVisionNavGraph üzerinden erişim
// kaldırıldı. Kaynak dosya istek üzerine silinmedi; önceki uygulama aşağıda yalnızca
// referans olarak yorum içinde korunur ve derlemeye girmez (bağımlı olduğu GT değerlendirme
// API'leri ModelRepository'den kaldırıldı).

/*
----- ÖNCEKİ UYGULAMA (ARŞİV) -----

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.Analytics
import androidx.compose.material.icons.rounded.FileOpen
import androidx.compose.material.icons.rounded.Image
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.R
import com.example.vehicle_vision_ai.ui.components.ModelNoticeBanner
import com.example.vehicle_vision_ai.ui.components.SourceActionButton
import com.example.vehicle_vision_ai.ui.theme.AppColors
import java.util.Locale
import kotlin.math.abs

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun DepthGtEvaluationScreen(
    viewModel: DepthViewModel,
    onNavigateBack: () -> Unit
) {
    val context = LocalContext.current
    val state by viewModel.gtState.collectAsStateWithLifecycle()

    val rgbPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia()
    ) { uri ->
        if (uri != null) viewModel.onGtRgbSelected(context, uri)
    }

    // Use OpenDocument for lossless 16-bit single-channel uint16 PNG Ground Truth files
    val gtPngPicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) viewModel.onGtPngSelected(context, uri)
    }

    DisposableEffect(Unit) {
        onDispose {
            viewModel.releaseModel()
        }
    }

    Scaffold(
        containerColor = AppColors.Background,
        topBar = {
            CenterAlignedTopAppBar(
                title = {
                    Text(
                        text = "GT ile Metrik Testi (16-bit)",
                        style = MaterialTheme.typography.titleMedium.copy(
                            fontWeight = FontWeight.SemiBold,
                            color = AppColors.White
                        )
                    )
                },
                navigationIcon = {
                    IconButton(
                        onClick = onNavigateBack,
                        modifier = Modifier.testTag("gt_eval_back_button")
                    ) {
                        Icon(
                            imageVector = Icons.AutoMirrored.Rounded.ArrowBack,
                            contentDescription = stringResource(R.string.back_content_description),
                            tint = AppColors.White
                        )
                    }
                },
                colors = TopAppBarDefaults.centerAlignedTopAppBarColors(
                    containerColor = AppColors.Surface
                )
            )
        }
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .verticalScroll(rememberScrollState())
                .padding(16.dp)
                .navigationBarsPadding(),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            // Input Pair Selector Card
            Surface(
                shape = RoundedCornerShape(16.dp),
                color = AppColors.Surface,
                border = BorderStroke(1.dp, AppColors.White10),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(
                    modifier = Modifier.padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Text(
                        text = "Eşleşen RGB Görsel & 16-bit uint16 PNG (raw / 1000.0 = metre)",
                        style = MaterialTheme.typography.bodySmall,
                        color = AppColors.Grey300
                    )

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        SourceActionButton(
                            label = "RGB Seç",
                            icon = Icons.Rounded.Image,
                            containerColor = AppColors.Teal,
                            onClick = {
                                rgbPicker.launch(
                                    PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                )
                            },
                            modifier = Modifier.weight(1f),
                            testTag = "gt_pick_rgb_button"
                        )
                        SourceActionButton(
                            label = "16-bit GT PNG",
                            icon = Icons.Rounded.FileOpen,
                            containerColor = AppColors.PrimaryIndigo,
                            onClick = { gtPngPicker.launch(arrayOf("image/png")) },
                            modifier = Modifier.weight(1f),
                            testTag = "gt_pick_png_button"
                        )
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Text(
                            text = state.rgbLabel ?: "RGB: Seçilmedi",
                            fontSize = 11.sp,
                            color = if (state.rgbBitmap != null) AppColors.GreenAccent else AppColors.Grey
                        )
                        Text(
                            text = state.gtLabel ?: "GT PNG: Seçilmedi",
                            fontSize = 11.sp,
                            color = if (state.gtDecoded != null) AppColors.GreenAccent else AppColors.Grey
                        )
                    }

                    Button(
                        onClick = { viewModel.runGtEvaluation() },
                        enabled = state.rgbBitmap != null && state.gtDecoded != null && !state.isEvaluating,
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(48.dp)
                            .testTag("gt_run_evaluation_button"),
                        shape = RoundedCornerShape(12.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = AppColors.PrimaryIndigo,
                            disabledContainerColor = AppColors.White10
                        )
                    ) {
                        Icon(
                            imageVector = Icons.Rounded.Analytics,
                            contentDescription = null,
                            modifier = Modifier.size(18.dp)
                        )
                        Spacer(modifier = Modifier.width(8.dp))
                        Text(
                            text = "Metrik Testini Başlat (float64)",
                            fontWeight = FontWeight.SemiBold
                        )
                    }
                }
            }

            state.errorMessage?.let { ModelNoticeBanner(message = it) }

            if (state.isEvaluating) {
                Surface(
                    shape = RoundedCornerShape(14.dp),
                    color = AppColors.Surface,
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Row(
                        modifier = Modifier.padding(20.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.Center
                    ) {
                        CircularProgressIndicator(
                            color = AppColors.PrimaryIndigo,
                            modifier = Modifier.size(24.dp),
                            strokeWidth = 2.5.dp
                        )
                        Spacer(modifier = Modifier.width(12.dp))
                        Text(
                            text = "MAE, RMSE, AbsRel ve Delta1 (<1.25) hesaplanıyor...",
                            style = MaterialTheme.typography.bodyMedium,
                            color = AppColors.White
                        )
                    }
                }
            }

            val eval = state.result
            if (eval != null && !state.isEvaluating) {
                eval.statusNote?.let { ModelNoticeBanner(message = it) }

                // 4 Float64 Metric Cards (2x2 Grid)
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        MetricCard(
                            label = "MAE",
                            value = String.format(Locale.US, "%.4f m", eval.mae),
                            accent = AppColors.CyanAccent,
                            modifier = Modifier.weight(1f)
                        )
                        MetricCard(
                            label = "RMSE",
                            value = String.format(Locale.US, "%.4f m", eval.rmse),
                            accent = AppColors.PrimaryIndigo,
                            modifier = Modifier.weight(1f)
                        )
                    }
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        MetricCard(
                            label = "AbsRel",
                            value = String.format(Locale.US, "%.4f", eval.absRel),
                            accent = AppColors.Purple,
                            modifier = Modifier.weight(1f)
                        )
                        MetricCard(
                            label = "Delta1 (<1.25)",
                            value = String.format(Locale.US, "%.2f%%", eval.delta1 * 100.0),
                            accent = AppColors.GreenAccent,
                            modifier = Modifier.weight(1f)
                        )
                    }
                }

                // Pixel-level tap inspector readout (YOLO vs GT vs Hata)
                val uv = state.tappedUv ?: Pair(0.5f, 0.5f)
                val px = (uv.first * (eval.width - 1)).toInt().coerceIn(0, (eval.width - 1).coerceAtLeast(0))
                val py = (uv.second * (eval.height - 1)).toInt().coerceIn(0, (eval.height - 1).coerceAtLeast(0))
                val idx = py * eval.width + px
                val yoloVal = eval.predMeters.getOrElse(idx) { 0f }
                val gtVal = eval.gtMeters.getOrElse(idx) { 0f }
                val errVal = abs(yoloVal - gtVal)

                DepthReadoutBanner(
                    primaryText = String.format(
                        Locale.US,
                        "YOLO: %.2f m | GT: %.2f m | Hata: %.2f m",
                        yoloVal,
                        gtVal,
                        errVal
                    ),
                    secondaryText = "Piksel: ($px, $py) • Geçerli Piksel: ${eval.validPixelCount}"
                )

                // 4 Synchronized Comparison Panels: RGB, Prediction Turbo, GT Turbo, Absolute Error Inferno
                BoxWithConstraints(modifier = Modifier.fillMaxWidth()) {
                    val isWide = maxWidth >= 720.dp
                    if (isWide) {
                        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                                InteractiveDepthPanel(
                                    title = "1. RGB Görüntü",
                                    baseBitmap = eval.rgbBitmap,
                                    overlayBitmap = null,
                                    overlayAlpha = 0f,
                                    crosshairUv = uv,
                                    onTapUv = { u, v -> viewModel.setGtTappedUv(u, v) },
                                    modifier = Modifier.weight(1f)
                                )
                                InteractiveDepthPanel(
                                    title = "2. Tahmin (Turbo)",
                                    baseBitmap = eval.predTurboBitmap,
                                    overlayBitmap = null,
                                    overlayAlpha = 0f,
                                    crosshairUv = uv,
                                    onTapUv = { u, v -> viewModel.setGtTappedUv(u, v) },
                                    modifier = Modifier.weight(1f)
                                )
                            }
                            Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                                InteractiveDepthPanel(
                                    title = "3. Ground Truth (Turbo)",
                                    baseBitmap = eval.gtTurboBitmap,
                                    overlayBitmap = null,
                                    overlayAlpha = 0f,
                                    crosshairUv = uv,
                                    onTapUv = { u, v -> viewModel.setGtTappedUv(u, v) },
                                    modifier = Modifier.weight(1f)
                                )
                                InteractiveDepthPanel(
                                    title = "4. Mutlak Hata (Inferno)",
                                    baseBitmap = eval.absErrorInfernoBitmap,
                                    overlayBitmap = null,
                                    overlayAlpha = 0f,
                                    crosshairUv = uv,
                                    onTapUv = { u, v -> viewModel.setGtTappedUv(u, v) },
                                    modifier = Modifier.weight(1f)
                                )
                            }
                        }
                    } else {
                        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                            InteractiveDepthPanel(
                                title = "1. RGB Görüntü",
                                baseBitmap = eval.rgbBitmap,
                                overlayBitmap = null,
                                overlayAlpha = 0f,
                                crosshairUv = uv,
                                onTapUv = { u, v -> viewModel.setGtTappedUv(u, v) },
                                modifier = Modifier.fillMaxWidth()
                            )
                            InteractiveDepthPanel(
                                title = "2. Tahmin (Turbo)",
                                baseBitmap = eval.predTurboBitmap,
                                overlayBitmap = null,
                                overlayAlpha = 0f,
                                crosshairUv = uv,
                                onTapUv = { u, v -> viewModel.setGtTappedUv(u, v) },
                                modifier = Modifier.fillMaxWidth()
                            )
                            InteractiveDepthPanel(
                                title = "3. Ground Truth (Turbo)",
                                baseBitmap = eval.gtTurboBitmap,
                                overlayBitmap = null,
                                overlayAlpha = 0f,
                                crosshairUv = uv,
                                onTapUv = { u, v -> viewModel.setGtTappedUv(u, v) },
                                modifier = Modifier.fillMaxWidth()
                            )
                            InteractiveDepthPanel(
                                title = "4. Mutlak Hata (Inferno)",
                                baseBitmap = eval.absErrorInfernoBitmap,
                                overlayBitmap = null,
                                overlayAlpha = 0f,
                                crosshairUv = uv,
                                onTapUv = { u, v -> viewModel.setGtTappedUv(u, v) },
                                modifier = Modifier.fillMaxWidth()
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun MetricCard(
    label: String,
    value: String,
    accent: Color,
    modifier: Modifier = Modifier
) {
    Surface(
        modifier = modifier,
        shape = RoundedCornerShape(12.dp),
        color = AppColors.Surface,
        border = BorderStroke(1.dp, accent.copy(alpha = 0.35f))
    ) {
        Column(
            modifier = Modifier.padding(12.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp)
        ) {
            Text(
                text = label,
                fontSize = 11.sp,
                fontWeight = FontWeight.Medium,
                color = AppColors.Grey
            )
            Text(
                text = value,
                fontSize = 16.sp,
                fontWeight = FontWeight.Bold,
                color = accent
            )
        }
    }
}

*/
