package com.example.vehicle_vision_ai.feature.depth

import androidx.compose.runtime.Composable
import com.example.vehicle_vision_ai.core.model.InputSource
import com.example.vehicle_vision_ai.ui.analysis.AnalysisScreen

/** Fotoğraf yükle / Fotoğraf çek. Galeriden video yükleme kaldırıldı. */
@Composable
fun DepthMediaScreen(
    source: InputSource,
    viewModel: DepthViewModel,
    onNavigateBack: () -> Unit
) {
    require(source != InputSource.LIVE_CAMERA) { "Canlı kamera için DepthLiveScreen kullanılır" }
    AnalysisScreen(viewModel = viewModel, source = source, onNavigateBack = onNavigateBack)
}
