package com.example.vehicle_vision_ai.ui.history

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.DeleteSweep
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.ViewModel
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.R
import com.example.vehicle_vision_ai.core.history.AnalysisHistoryRecord
import com.example.vehicle_vision_ai.core.history.HistoryRepository
import com.example.vehicle_vision_ai.ui.theme.AppColors
import kotlinx.coroutines.flow.StateFlow

class HistoryViewModel(private val historyRepository: HistoryRepository) : ViewModel() {
    val records: StateFlow<List<AnalysisHistoryRecord>> = historyRepository.records
    fun clearHistory() = historyRepository.clear()
}

/** Oturum içi geçmiş (yalnızca RAM). Uygulamadan çıkınca boşalır; diske yazılmaz. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun HistoryScreen(viewModel: HistoryViewModel, onNavigateBack: () -> Unit) {
    val records by viewModel.records.collectAsStateWithLifecycle()
    Scaffold(
        containerColor = AppColors.Background,
        topBar = {
            CenterAlignedTopAppBar(
                title = { Text(stringResource(R.string.history_tooltip), style = MaterialTheme.typography.titleMedium) },
                navigationIcon = {
                    IconButton(onClick = onNavigateBack, modifier = Modifier.testTag("history_back_button")) {
                        Icon(Icons.AutoMirrored.Rounded.ArrowBack, contentDescription = stringResource(R.string.back_content_description), tint = AppColors.White)
                    }
                },
                actions = {
                    if (records.isNotEmpty()) {
                        IconButton(onClick = { viewModel.clearHistory() }, modifier = Modifier.testTag("clear_history_button")) {
                            Icon(Icons.Rounded.DeleteSweep, contentDescription = stringResource(R.string.clear_history_tooltip), tint = AppColors.RedAccent)
                        }
                    }
                },
                colors = TopAppBarDefaults.centerAlignedTopAppBarColors(containerColor = AppColors.Surface)
            )
        }
    ) { inner ->
        if (records.isEmpty()) {
            Box(Modifier.fillMaxSize().padding(inner).padding(24.dp), contentAlignment = Alignment.Center) {
                Text(
                    "${stringResource(R.string.empty_history_message)}\nGeçmiş yalnızca bu oturumda tutulur; uygulamadan çıkınca silinir.",
                    textAlign = TextAlign.Center, style = MaterialTheme.typography.bodyMedium
                )
            }
        } else {
            LazyColumn(
                modifier = Modifier.fillMaxSize().padding(inner).navigationBarsPadding(),
                contentPadding = PaddingValues(16.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                items(records, key = { it.id }) { r ->
                    Surface(shape = RoundedCornerShape(14.dp), color = AppColors.Surface, border = BorderStroke(1.dp, AppColors.White10), modifier = Modifier.fillMaxWidth()) {
                        Row(Modifier.padding(14.dp), verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                            Box(Modifier.size(10.dp).clip(CircleShape).background(r.module.accentColor))
                            Column(Modifier.weight(1f)) {
                                Text("${r.module.displayName} • ${r.source.title}", fontWeight = FontWeight.SemiBold, fontSize = 14.sp, color = AppColors.White)
                                Text(r.summary, fontSize = 12.sp, color = AppColors.Grey300)
                            }
                            Text(r.formattedTimestamp(), fontSize = 11.sp, color = AppColors.Grey)
                        }
                    }
                }
            }
        }
    }
}
