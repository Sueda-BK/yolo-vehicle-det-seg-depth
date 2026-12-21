package com.example.vehicle_vision_ai.feature.depth

import androidx.compose.runtime.Composable
import com.example.vehicle_vision_ai.core.model.InputSource
import com.example.vehicle_vision_ai.ui.analysis.AnalysisScreen

/** Canlı kamera: analiz otomatik başlar, kayıt kapalı başlar; işlenmiş MP4 kaydı isteğe bağlıdır. */
@Composable
fun DepthLiveScreen(
    viewModel: DepthViewModel,
    onNavigateBack: () -> Unit
) {
    AnalysisScreen(viewModel = viewModel, source = InputSource.LIVE_CAMERA, onNavigateBack = onNavigateBack)
}
