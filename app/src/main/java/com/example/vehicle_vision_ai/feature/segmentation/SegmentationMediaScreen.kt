package com.example.vehicle_vision_ai.feature.segmentation

import androidx.compose.runtime.Composable
import com.example.vehicle_vision_ai.core.model.InputSource
import com.example.vehicle_vision_ai.ui.analysis.AnalysisScreen

/** Fotoğraf yükle / Fotoğraf çek. Galeriden video yükleme kaldırıldı. */
@Composable
fun SegmentationMediaScreen(
    source: InputSource,
    viewModel: SegmentationViewModel,
    onNavigateBack: () -> Unit
) {
    require(source != InputSource.LIVE_CAMERA) { "Canlı kamera için SegmentationLiveScreen kullanılır" }
    AnalysisScreen(viewModel = viewModel, source = source, onNavigateBack = onNavigateBack)
}
