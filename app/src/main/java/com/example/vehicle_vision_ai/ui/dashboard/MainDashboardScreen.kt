package com.example.vehicle_vision_ai.ui.dashboard

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.CameraAlt
import androidx.compose.material.icons.rounded.ExpandMore
import androidx.compose.material.icons.rounded.History
import androidx.compose.material.icons.rounded.Image
import androidx.compose.material.icons.rounded.Psychology
import androidx.compose.material.icons.rounded.Videocam
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.ViewModel
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.R
import com.example.vehicle_vision_ai.core.model.AiModule
import com.example.vehicle_vision_ai.core.model.InputSource
import com.example.vehicle_vision_ai.core.model.ModelCatalog
import com.example.vehicle_vision_ai.core.model.ModelRepository
import com.example.vehicle_vision_ai.core.model.ModelTask
import com.example.vehicle_vision_ai.ui.components.ModelSelectorDropdown
import com.example.vehicle_vision_ai.ui.theme.AppColors
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Ana ekran durumu. Model oturumlarını kapatmaz (her analiz ekranı kendi oturumunun sahibidir).
 * Uygulama her açılışta boş başlar; seçim yalnızca bellekte tutulur.
 */
class DashboardViewModel(private val modelRepository: ModelRepository) : ViewModel() {

    private val _selectedModule = MutableStateFlow(AiModule.OBJECT_DETECTION)
    val selectedModule: StateFlow<AiModule> = _selectedModule.asStateFlow()

    val catalog: StateFlow<ModelCatalog> = modelRepository.catalog

    fun selectModule(module: AiModule) {
        _selectedModule.value = module
    }

    fun selectAsset(task: ModelTask, asset: String) = modelRepository.selectAsset(task, asset)

    fun onDashboardEntered() {
        modelRepository.refresh()
    }
}

private data class InputSourceCardSpec(
    val source: InputSource,
    val icon: ImageVector,
    val accentColor: Color,
    val testTag: String
)

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun MainDashboardScreen(
    viewModel: DashboardViewModel,
    onNavigateToHistory: () -> Unit,
    onNavigateToSource: (AiModule, InputSource) -> Unit
) {
    val selectedModule by viewModel.selectedModule.collectAsStateWithLifecycle()
    val catalog by viewModel.catalog.collectAsStateWithLifecycle()
    LaunchedEffect(Unit) { viewModel.onDashboardEntered() }

    val readiness = catalog.readinessFor(selectedModule)
    val ready = readiness?.ready == true

    // Her modda yalnızca bu üç giriş vardır.
    val cards = listOf(
        InputSourceCardSpec(InputSource.UPLOAD_IMAGE, Icons.Rounded.Image, AppColors.Teal, "source_card_upload_image"),
        InputSourceCardSpec(InputSource.TAKE_PHOTO, Icons.Rounded.CameraAlt, AppColors.Blue, "source_card_take_photo"),
        InputSourceCardSpec(InputSource.LIVE_CAMERA, Icons.Rounded.Videocam, AppColors.Indigo, "source_card_live_camera")
    )

    Scaffold(
        containerColor = AppColors.Background,
        topBar = {
            CenterAlignedTopAppBar(
                title = {
                    Text(
                        text = stringResource(R.string.app_name),
                        style = MaterialTheme.typography.titleLarge.copy(fontWeight = FontWeight.SemiBold, color = AppColors.White),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                },
                actions = {
                    IconButton(onClick = onNavigateToHistory, modifier = Modifier.testTag("history_action_button")) {
                        Icon(Icons.Rounded.History, contentDescription = stringResource(R.string.history_tooltip), tint = AppColors.IndigoAccent)
                    }
                },
                colors = TopAppBarDefaults.centerAlignedTopAppBarColors(containerColor = AppColors.Surface, titleContentColor = AppColors.White)
            )
        }
    ) { innerPadding ->
        Box(Modifier.fillMaxSize().padding(innerPadding), contentAlignment = Alignment.TopCenter) {
            Column(
                modifier = Modifier
                    .fillMaxSize()
                    .widthIn(max = 680.dp)
                    .verticalScroll(rememberScrollState())
                    .padding(16.dp)
                    .navigationBarsPadding(),
                verticalArrangement = Arrangement.spacedBy(16.dp)
            ) {
                Surface(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(16.dp),
                    color = AppColors.Surface,
                    border = BorderStroke(1.dp, AppColors.White10)
                ) {
                    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Icon(Icons.Rounded.Psychology, contentDescription = null, tint = AppColors.PrimaryIndigo, modifier = Modifier.size(22.dp))
                            Text(stringResource(R.string.active_model_label), fontSize = 14.sp, fontWeight = FontWeight.Medium, color = AppColors.Grey)
                        }
                        ModelSelectorDropdown(
                            selectedModule = selectedModule,
                            onModuleSelected = { viewModel.selectModule(it) },
                            testTag = "dashboard_model_dropdown"
                        )
                        // Birden fazla uyumlu dosya varsa açık profil seçimi
                        readiness?.compatible?.forEach { (task, files) ->
                            if (files.size > 1) {
                                AssetSelector(task, files, readiness.selected[task]) { viewModel.selectAsset(task, it) }
                            }
                        }
                    }
                }

                Text(stringResource(R.string.select_input_source), fontSize = 18.sp, fontWeight = FontWeight.Bold, color = AppColors.Grey300)

                cards.forEach { card ->
                    InputSourceRowCard(
                        spec = card,
                        enabled = ready,
                        onClick = { onNavigateToSource(selectedModule, card.source) }
                    )
                }

                Surface(
                    modifier = Modifier.fillMaxWidth().testTag("system_status_card"),
                    shape = RoundedCornerShape(16.dp),
                    color = AppColors.Surface,
                    border = BorderStroke(1.dp, AppColors.White10)
                ) {
                    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                            Box(
                                Modifier.size(10.dp).clip(CircleShape)
                                    .background(if (ready) AppColors.GreenAccent else AppColors.RedAccent)
                            )
                            Text(
                                text = when {
                                    !catalog.scanned -> "Modeller denetleniyor…"
                                    ready -> stringResource(R.string.system_status_ready)
                                    else -> stringResource(R.string.system_status_fallback)
                                },
                                fontSize = 12.sp, fontWeight = FontWeight.Medium, color = AppColors.Grey300,
                                modifier = Modifier.weight(1f)
                            )
                            Text(selectedModule.displayName, fontSize = 11.sp, fontWeight = FontWeight.Bold, color = AppColors.IndigoAccent)
                        }
                        readiness?.let {
                            Text(it.message, fontSize = 11.sp, color = AppColors.Grey, modifier = Modifier.padding(start = 20.dp))
                        }
                        Text(
                            "Çevrimdışı LiteRT (CPU) • Veriler cihazdan çıkmaz; yalnızca indirdiğiniz PNG/MP4 dosyaları kalır.",
                            fontSize = 10.sp, color = AppColors.Grey, modifier = Modifier.padding(start = 20.dp)
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun AssetSelector(task: ModelTask, files: List<String>, selected: String?, onSelect: (String) -> Unit) {
    var expanded by remember { mutableStateOf(false) }
    Box {
        Row(
            modifier = Modifier
                .fillMaxWidth()
                .clip(RoundedCornerShape(12.dp))
                .background(AppColors.Background)
                .clickable { expanded = true }
                .padding(horizontal = 14.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            Column(Modifier.weight(1f)) {
                Text("${task.label} model dosyası", fontSize = 11.sp, color = AppColors.Grey)
                Text(selected ?: "—", fontSize = 13.sp, color = AppColors.White, maxLines = 1, overflow = TextOverflow.Ellipsis)
            }
            Icon(Icons.Rounded.ExpandMore, contentDescription = "Model dosyası seç", tint = AppColors.Grey300)
        }
        DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }, modifier = Modifier.background(AppColors.Surface)) {
            files.forEach { f ->
                DropdownMenuItem(text = { Text(f) }, onClick = { expanded = false; onSelect(f) })
            }
        }
    }
}

@Composable
private fun InputSourceRowCard(spec: InputSourceCardSpec, enabled: Boolean, onClick: () -> Unit) {
    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .heightIn(min = 76.dp)
            .clip(RoundedCornerShape(16.dp))
            .clickable(enabled = enabled, onClick = onClick)
            .alpha(if (enabled) 1f else 0.45f)
            .testTag(spec.testTag),
        shape = RoundedCornerShape(16.dp),
        color = AppColors.Surface,
        border = BorderStroke(1.dp, spec.accentColor.copy(alpha = 0.30f))
    ) {
        Row(Modifier.padding(16.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(
                Modifier.size(48.dp).clip(CircleShape).background(spec.accentColor.copy(alpha = 0.20f)),
                contentAlignment = Alignment.Center
            ) {
                Icon(spec.icon, contentDescription = null, tint = spec.accentColor, modifier = Modifier.size(28.dp))
            }
            Spacer(Modifier.width(14.dp))
            Column(Modifier.weight(1f)) {
                Text(spec.source.title, style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold, color = AppColors.White, fontSize = 15.sp))
                Text(
                    if (enabled) spec.source.subtitle else "Gerekli model hazır değil",
                    style = MaterialTheme.typography.bodySmall.copy(color = AppColors.Grey, fontSize = 12.sp)
                )
            }
        }
    }
}
