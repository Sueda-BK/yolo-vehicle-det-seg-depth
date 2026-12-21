package com.example.vehicle_vision_ai.ui.navigation

import android.content.Context
import androidx.compose.runtime.Composable
import androidx.compose.ui.platform.LocalContext
import androidx.lifecycle.ViewModel
import androidx.lifecycle.ViewModelProvider
import androidx.lifecycle.viewmodel.compose.viewModel
import androidx.navigation.NavType
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import androidx.navigation.navArgument
import com.example.vehicle_vision_ai.core.history.HistoryRepository
import com.example.vehicle_vision_ai.core.model.AiModule
import com.example.vehicle_vision_ai.core.model.InputSource
import com.example.vehicle_vision_ai.core.model.ModelRepository
import com.example.vehicle_vision_ai.feature.depth.DepthLiveScreen
import com.example.vehicle_vision_ai.feature.depth.DepthMediaScreen
import com.example.vehicle_vision_ai.feature.depth.DepthViewModel
import com.example.vehicle_vision_ai.feature.objectdetection.ObjectDetectionLiveScreen
import com.example.vehicle_vision_ai.feature.objectdetection.ObjectDetectionMediaScreen
import com.example.vehicle_vision_ai.feature.objectdetection.ObjectDetectionViewModel
import com.example.vehicle_vision_ai.feature.segmentation.SegmentationLiveScreen
import com.example.vehicle_vision_ai.feature.segmentation.SegmentationMediaScreen
import com.example.vehicle_vision_ai.feature.segmentation.SegmentationViewModel
import com.example.vehicle_vision_ai.ui.dashboard.DashboardViewModel
import com.example.vehicle_vision_ai.ui.dashboard.MainDashboardScreen
import com.example.vehicle_vision_ai.ui.history.HistoryScreen
import com.example.vehicle_vision_ai.ui.history.HistoryViewModel

/** Rotalar: GT değerlendirme ve galeri videosu rotaları kaldırıldı. */
object AppRoutes {
    const val DASHBOARD = "dashboard"
    const val HISTORY = "history"
    const val OD_LIVE = "od_live"
    const val OD_MEDIA = "od_media/{source}"
    const val SEG_LIVE = "seg_live"
    const val SEG_MEDIA = "seg_media/{source}"
    const val DEPTH_LIVE = "depth_live"
    const val DEPTH_MEDIA = "depth_media/{source}"

    fun routeFor(module: AiModule, source: InputSource): String = when (module) {
        AiModule.OBJECT_DETECTION -> if (source == InputSource.LIVE_CAMERA) OD_LIVE else "od_media/${source.name}"
        AiModule.SEGMENTATION -> if (source == InputSource.LIVE_CAMERA) SEG_LIVE else "seg_media/${source.name}"
        AiModule.DEPTH_ESTIMATION -> if (source == InputSource.LIVE_CAMERA) DEPTH_LIVE else "depth_media/${source.name}"
    }
}

private class AppViewModelFactory(
    private val modelRepository: ModelRepository,
    private val historyRepository: HistoryRepository,
    private val appContext: Context
) : ViewModelProvider.Factory {
    @Suppress("UNCHECKED_CAST")
    override fun <T : ViewModel> create(modelClass: Class<T>): T = when {
        modelClass.isAssignableFrom(DashboardViewModel::class.java) -> DashboardViewModel(modelRepository) as T
        modelClass.isAssignableFrom(HistoryViewModel::class.java) -> HistoryViewModel(historyRepository) as T
        modelClass.isAssignableFrom(ObjectDetectionViewModel::class.java) ->
            ObjectDetectionViewModel(modelRepository, historyRepository, appContext) as T
        modelClass.isAssignableFrom(SegmentationViewModel::class.java) ->
            SegmentationViewModel(modelRepository, historyRepository, appContext) as T
        modelClass.isAssignableFrom(DepthViewModel::class.java) ->
            DepthViewModel(modelRepository, historyRepository, appContext) as T
        else -> throw IllegalArgumentException("Bilinmeyen ViewModel: ${modelClass.name}")
    }
}

@Composable
fun VehicleVisionNavGraph(
    modelRepository: ModelRepository,
    historyRepository: HistoryRepository
) {
    val navController = rememberNavController()
    val appContext = LocalContext.current.applicationContext
    val vmFactory = AppViewModelFactory(modelRepository, historyRepository, appContext)
    val dashboardViewModel: DashboardViewModel = viewModel(factory = vmFactory)
    val back: () -> Unit = { navController.popBackStack() }

    NavHost(navController = navController, startDestination = AppRoutes.DASHBOARD) {
        composable(AppRoutes.DASHBOARD) {
            MainDashboardScreen(
                viewModel = dashboardViewModel,
                onNavigateToHistory = { navController.navigate(AppRoutes.HISTORY) },
                onNavigateToSource = { module, source -> navController.navigate(AppRoutes.routeFor(module, source)) }
            )
        }
        composable(AppRoutes.HISTORY) {
            val vm: HistoryViewModel = viewModel(factory = vmFactory)
            HistoryScreen(viewModel = vm, onNavigateBack = back)
        }

        composable(AppRoutes.OD_LIVE) {
            val vm: ObjectDetectionViewModel = viewModel(factory = vmFactory)
            ObjectDetectionLiveScreen(viewModel = vm, onNavigateBack = back)
        }
        composable(AppRoutes.OD_MEDIA, arguments = listOf(navArgument("source") { type = NavType.StringType })) { entry ->
            val vm: ObjectDetectionViewModel = viewModel(factory = vmFactory)
            ObjectDetectionMediaScreen(source = parseSource(entry.arguments?.getString("source")), viewModel = vm, onNavigateBack = back)
        }

        composable(AppRoutes.SEG_LIVE) {
            val vm: SegmentationViewModel = viewModel(factory = vmFactory)
            SegmentationLiveScreen(viewModel = vm, onNavigateBack = back)
        }
        composable(AppRoutes.SEG_MEDIA, arguments = listOf(navArgument("source") { type = NavType.StringType })) { entry ->
            val vm: SegmentationViewModel = viewModel(factory = vmFactory)
            SegmentationMediaScreen(source = parseSource(entry.arguments?.getString("source")), viewModel = vm, onNavigateBack = back)
        }

        composable(AppRoutes.DEPTH_LIVE) {
            val vm: DepthViewModel = viewModel(factory = vmFactory)
            DepthLiveScreen(viewModel = vm, onNavigateBack = back)
        }
        composable(AppRoutes.DEPTH_MEDIA, arguments = listOf(navArgument("source") { type = NavType.StringType })) { entry ->
            val vm: DepthViewModel = viewModel(factory = vmFactory)
            DepthMediaScreen(source = parseSource(entry.arguments?.getString("source")), viewModel = vm, onNavigateBack = back)
        }
    }
}

private fun parseSource(raw: String?): InputSource {
    val s = InputSource.entries.firstOrNull { it.name == raw } ?: InputSource.UPLOAD_IMAGE
    return if (s == InputSource.LIVE_CAMERA) InputSource.UPLOAD_IMAGE else s
}
