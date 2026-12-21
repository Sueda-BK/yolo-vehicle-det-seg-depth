package com.example.vehicle_vision_ai.feature.segmentation

import android.content.Context
import com.example.vehicle_vision_ai.core.analysis.BaseAnalysisViewModel
import com.example.vehicle_vision_ai.core.history.HistoryRepository
import com.example.vehicle_vision_ai.core.model.AiModule
import com.example.vehicle_vision_ai.core.model.ModelRepository

/**
 * Segmentation: yalnızca aktif üç sınıflı segmentasyon modeli çalışır.
 * Ortak oturum, analiz, dışa aktarma ve kayıt mantığı [BaseAnalysisViewModel] içindedir.
 */
class SegmentationViewModel(
    repository: ModelRepository,
    history: HistoryRepository,
    appContext: Context
) : BaseAnalysisViewModel(AiModule.SEGMENTATION, repository, history, appContext)
