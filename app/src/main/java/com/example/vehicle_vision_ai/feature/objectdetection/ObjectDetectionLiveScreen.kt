package com.example.vehicle_vision_ai.feature.objectdetection

import androidx.compose.runtime.Composable
import com.example.vehicle_vision_ai.core.model.InputSource
import com.example.vehicle_vision_ai.ui.analysis.AnalysisScreen

/** Canlı kamera: analiz otomatik başlar, kayıt kapalı başlar; işlenmiş MP4 kaydı isteğe bağlıdır. */
@Composable
fun ObjectDetectionLiveScreen(
    viewModel: ObjectDetectionViewModel,
    onNavigateBack: () -> Unit
) {
    AnalysisScreen(viewModel = viewModel, source = InputSource.LIVE_CAMERA, onNavigateBack = onNavigateBack)
}
