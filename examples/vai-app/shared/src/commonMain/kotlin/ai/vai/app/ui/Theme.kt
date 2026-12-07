/*=============================================================================
  Written by   (contributor)
  UI           (From examples/android-vla, unchanged but for the name.)
               The app's one Material 3 theme: a scheme from the indigo seed
               (#3F51B5), light and dark as the system is, and a type scale
               whose digits are tabular (tnum), so numbers line up in columns.
               Every colour on screen comes from here; "ok" is the tertiary
               role (green), "bad" the error role.
=============================================================================*/

package ai.vai.app.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.ReadOnlyComposable
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle

// Tonal values of the indigo seed (#3F51B5), with a green tertiary for "ok".
private val LightScheme = lightColorScheme(
    primary = Color(0xFF4355B9), onPrimary = Color(0xFFFFFFFF),
    primaryContainer = Color(0xFFDEE0FF), onPrimaryContainer = Color(0xFF00105C),
    secondary = Color(0xFF5B5D72), onSecondary = Color(0xFFFFFFFF),
    secondaryContainer = Color(0xFFE0E1F9), onSecondaryContainer = Color(0xFF181A2C),
    tertiary = Color(0xFF2E6A3F), onTertiary = Color(0xFFFFFFFF),
    tertiaryContainer = Color(0xFFB1F1BA), onTertiaryContainer = Color(0xFF00210B),
    error = Color(0xFFBA1A1A), onError = Color(0xFFFFFFFF),
    errorContainer = Color(0xFFFFDAD6), onErrorContainer = Color(0xFF410002),
    background = Color(0xFFFBF8FF), onBackground = Color(0xFF1B1B21),
    surface = Color(0xFFFBF8FF), onSurface = Color(0xFF1B1B21),
    surfaceVariant = Color(0xFFE3E1EC), onSurfaceVariant = Color(0xFF46464F),
    outline = Color(0xFF767680), outlineVariant = Color(0xFFC7C5D0),
    surfaceContainerLowest = Color(0xFFFFFFFF), surfaceContainerLow = Color(0xFFF5F2FA),
    surfaceContainer = Color(0xFFEFEDF4), surfaceContainerHigh = Color(0xFFE9E7EF),
    surfaceContainerHighest = Color(0xFFE4E1E9),
)

private val DarkScheme = darkColorScheme(
    primary = Color(0xFFBAC3FF), onPrimary = Color(0xFF08218A),
    primaryContainer = Color(0xFF293CA0), onPrimaryContainer = Color(0xFFDEE0FF),
    secondary = Color(0xFFC4C5DD), onSecondary = Color(0xFF2D2F42),
    secondaryContainer = Color(0xFF434659), onSecondaryContainer = Color(0xFFE0E1F9),
    tertiary = Color(0xFF96D5A0), onTertiary = Color(0xFF003916),
    tertiaryContainer = Color(0xFF125129), onTertiaryContainer = Color(0xFFB1F1BA),
    error = Color(0xFFFFB4AB), onError = Color(0xFF690005),
    errorContainer = Color(0xFF93000A), onErrorContainer = Color(0xFFFFDAD6),
    background = Color(0xFF121318), onBackground = Color(0xFFE4E1E9),
    surface = Color(0xFF121318), onSurface = Color(0xFFE4E1E9),
    surfaceVariant = Color(0xFF46464F), onSurfaceVariant = Color(0xFFC7C5D0),
    outline = Color(0xFF90909A), outlineVariant = Color(0xFF46464F),
    surfaceContainerLowest = Color(0xFF0D0E13), surfaceContainerLow = Color(0xFF1B1B21),
    surfaceContainer = Color(0xFF1F1F25), surfaceContainerHigh = Color(0xFF292A2F),
    surfaceContainerHighest = Color(0xFF34343A),
)

private fun TextStyle.tabular() = copy(fontFeatureSettings = "tnum")

private val Base = Typography()
private val AppTypography = Typography(
    displayLarge = Base.displayLarge.tabular(), displayMedium = Base.displayMedium.tabular(),
    displaySmall = Base.displaySmall.tabular(), headlineLarge = Base.headlineLarge.tabular(),
    headlineMedium = Base.headlineMedium.tabular(), headlineSmall = Base.headlineSmall.tabular(),
    titleLarge = Base.titleLarge.tabular(), titleMedium = Base.titleMedium.tabular(),
    titleSmall = Base.titleSmall.tabular(), bodyLarge = Base.bodyLarge.tabular(),
    bodyMedium = Base.bodyMedium.tabular(), bodySmall = Base.bodySmall.tabular(),
    labelLarge = Base.labelLarge.tabular(), labelMedium = Base.labelMedium.tabular(),
    labelSmall = Base.labelSmall.tabular(),
)

@Composable
fun VaiTheme(dark: Boolean = isSystemInDarkTheme(), content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = if (dark) DarkScheme else LightScheme, typography = AppTypography,
        content = content)
}

/** "ok" / "bad" / neutral, from the scheme. */
@Composable
@ReadOnlyComposable
fun statusColor(good: Boolean?): Color = when (good) {
    true -> MaterialTheme.colorScheme.tertiary
    false -> MaterialTheme.colorScheme.error
    null -> MaterialTheme.colorScheme.onSurface
}
