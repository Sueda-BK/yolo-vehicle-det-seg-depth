package com.example.vehicle_vision_ai.ui.theme

import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.unit.dp

private val DarkColorPalette = darkColorScheme(
    primary = AppColors.PrimaryIndigo,
    onPrimary = AppColors.White,
    primaryContainer = AppColors.Indigo,
    onPrimaryContainer = AppColors.White,
    secondary = AppColors.Teal,
    onSecondary = AppColors.White,
    tertiary = AppColors.Purple,
    onTertiary = AppColors.White,
    background = AppColors.Background,
    onBackground = AppColors.White,
    surface = AppColors.Surface,
    onSurface = AppColors.White,
    surfaceVariant = AppColors.Surface,
    onSurfaceVariant = AppColors.Grey300,
    outline = AppColors.White10,
    outlineVariant = AppColors.White24,
    error = AppColors.RedAccent,
    onError = AppColors.White,
    inverseSurface = AppColors.Surface,
    inverseOnSurface = AppColors.White,
    inversePrimary = AppColors.IndigoAccent
)

private val AppShapes = Shapes(
    small = RoundedCornerShape(8.dp),
    medium = RoundedCornerShape(12.dp),
    large = RoundedCornerShape(16.dp),
    extraLarge = RoundedCornerShape(20.dp)
)

@Composable
fun VehicleVisionTheme(
    content: @Composable () -> Unit
) {
    MaterialTheme(
        colorScheme = DarkColorPalette,
        typography = AppTypography,
        shapes = AppShapes,
        content = content
    )
}
