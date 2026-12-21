package com.example.vehicle_vision_ai.feature.objectdetection

import androidx.compose.runtime.Composable
import com.example.vehicle_vision_ai.core.model.InputSource
import com.example.vehicle_vision_ai.ui.analysis.AnalysisScreen

/** Fotoğraf yükle / Fotoğraf çek. Galeriden video yükleme kaldırıldı. */
@Composable
fun ObjectDetectionMediaScreen(
    source: InputSource,
    viewModel: ObjectDetectionViewModel,
    onNavigateBack: () -> Unit
) {
    require(source != InputSource.LIVE_CAMERA) { "Canlı kamera için ObjectDetectionLiveScreen kullanılır" }
    AnalysisScreen(viewModel = viewModel, source = source, onNavigateBack = onNavigateBack)
}
