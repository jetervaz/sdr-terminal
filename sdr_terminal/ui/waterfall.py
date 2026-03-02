"""
Terminal waterfall display using ANSI colors and Unicode block characters.

Uses half-block characters to achieve 2 vertical pixels per character cell,
with true-color (24-bit) ANSI escape sequences for the color palette.
"""

import numpy as np
from typing import Optional


# Color palettes: each is a list of (R, G, B) tuples from low to high signal
PALETTES = {
    "classic": [
        (0, 0, 0),        # Black (noise floor)
        (0, 0, 40),       # Very dark blue
        (0, 0, 80),       # Dark blue
        (0, 0, 160),      # Blue
        (0, 60, 200),     # Light blue
        (0, 140, 200),    # Cyan-blue
        (0, 200, 160),    # Cyan
        (0, 220, 80),     # Cyan-green
        (40, 240, 0),     # Green
        (160, 240, 0),    # Yellow-green
        (240, 220, 0),    # Yellow
        (240, 160, 0),    # Orange
        (240, 80, 0),     # Red-orange
        (240, 0, 0),      # Red
        (255, 60, 60),    # Light red
        (255, 160, 160),  # Pink-white
    ],
    "viridis": [
        (68, 1, 84),
        (72, 35, 116),
        (64, 67, 135),
        (52, 94, 141),
        (41, 120, 142),
        (32, 144, 140),
        (34, 167, 132),
        (68, 190, 112),
        (121, 209, 81),
        (189, 222, 38),
        (253, 231, 37),
    ],
    "hot": [
        (0, 0, 0),
        (40, 0, 0),
        (80, 0, 0),
        (160, 0, 0),
        (220, 0, 0),
        (255, 60, 0),
        (255, 120, 0),
        (255, 200, 0),
        (255, 255, 60),
        (255, 255, 180),
        (255, 255, 255),
    ],
    "grayscale": [
        (0, 0, 0),
        (30, 30, 30),
        (60, 60, 60),
        (90, 90, 90),
        (120, 120, 120),
        (150, 150, 150),
        (180, 180, 180),
        (210, 210, 210),
        (240, 240, 240),
        (255, 255, 255),
    ],
}


class WaterfallRenderer:
    """Renders waterfall display using ANSI true-color escape sequences."""

    def __init__(
        self,
        width: int = 80,
        height: int = 30,
        palette: str = "classic",
        min_db: float = -120.0,
        max_db: float = -20.0,
    ):
        self.width = width
        self.height = height  # In character rows (actual pixel rows = height * 2)
        self.palette_name = palette
        self._palette = PALETTES.get(palette, PALETTES["classic"])
        self.min_db = min_db
        self.max_db = max_db

        # Waterfall buffer: stores color indices for each pixel row
        # Each character row has 2 pixel rows (using half-block chars)
        pixel_rows = height * 2
        self._buffer = np.zeros((pixel_rows, width, 3), dtype=np.uint8)
        self._row_ptr = 0

    def set_range(self, min_db: float, max_db: float):
        """Set the dB range for color mapping."""
        self.min_db = min_db
        self.max_db = max_db

    def set_palette(self, name: str):
        """Switch color palette."""
        if name in PALETTES:
            self.palette_name = name
            self._palette = PALETTES[name]

    def resize(self, width: int, height: int):
        """Resize the waterfall buffer."""
        self.width = width
        self.height = height
        pixel_rows = height * 2
        self._buffer = np.zeros((pixel_rows, width, 3), dtype=np.uint8)
        self._row_ptr = 0

    def add_line(self, fft_data: np.ndarray):
        """Add a new FFT line to the waterfall."""
        # Resample FFT data to match display width
        if len(fft_data) != self.width:
            indices = np.linspace(0, len(fft_data) - 1, self.width).astype(int)
            fft_data = fft_data[indices]

        # Map values to colors
        colors = self._map_to_colors(fft_data)

        # Scroll buffer down and insert new row at top
        pixel_rows = self.height * 2
        self._buffer = np.roll(self._buffer, 1, axis=0)
        self._buffer[0] = colors

    def _map_to_colors(self, values: np.ndarray) -> np.ndarray:
        """Map dB values to RGB colors using the current palette."""
        palette = np.array(self._palette, dtype=np.float32)
        n_colors = len(palette)

        # Normalize values to 0-1 range
        db_range = self.max_db - self.min_db
        if db_range == 0:
            db_range = 1.0
        normalized = (values - self.min_db) / db_range
        normalized = np.clip(normalized, 0.0, 1.0)

        # Map to palette indices (float for interpolation)
        indices_f = normalized * (n_colors - 1)
        idx_low = np.floor(indices_f).astype(int)
        idx_high = np.minimum(idx_low + 1, n_colors - 1)
        frac = (indices_f - idx_low).reshape(-1, 1)

        # Interpolate between adjacent colors
        colors = palette[idx_low] * (1 - frac) + palette[idx_high] * frac
        return colors.astype(np.uint8)

    def render(self) -> list[str]:
        """Render the waterfall as a list of ANSI-colored strings.

        Each string represents one character row. Uses the Unicode upper half
        block character (U+2580 '▀') to display two pixel rows per character row:
        the foreground color is the top pixel, the background color is the bottom pixel.
        """
        lines = []
        pixel_rows = self.height * 2

        for row in range(0, pixel_rows, 2):
            line_parts = []
            top_row = self._buffer[row]       # Foreground (▀ top half)
            bot_row = self._buffer[row + 1] if row + 1 < pixel_rows else np.zeros_like(top_row)

            for col in range(self.width):
                tr, tg, tb = top_row[col]
                br, bg, bb = bot_row[col]
                # ANSI true color: \033[38;2;R;G;Bm (fg) \033[48;2;R;G;Bm (bg)
                line_parts.append(
                    f"\033[38;2;{tr};{tg};{tb}m\033[48;2;{br};{bg};{bb}m\u2580"
                )
            line_parts.append("\033[0m")  # Reset
            lines.append("".join(line_parts))

        return lines


class SpectrumRenderer:
    """Renders a spectrum (frequency vs power) display."""

    def __init__(
        self,
        width: int = 80,
        height: int = 10,
        min_db: float = -120.0,
        max_db: float = -20.0,
    ):
        self.width = width
        self.height = height
        self.min_db = min_db
        self.max_db = max_db
        self._peak_hold: Optional[np.ndarray] = None
        self.peak_hold_enabled = True
        self._peak_decay = 0.05

    def set_range(self, min_db: float, max_db: float):
        """Set the dB range."""
        self.min_db = min_db
        self.max_db = max_db

    def resize(self, width: int, height: int):
        """Resize the spectrum display."""
        self.width = width
        self.height = height
        self._peak_hold = None

    def render(self, fft_data: np.ndarray) -> list[str]:
        """Render spectrum as ASCII bar chart with ANSI colors.

        Uses Unicode block characters for smooth vertical bars.
        """
        if len(fft_data) == 0:
            return ["" for _ in range(self.height)]

        # Resample to display width
        if len(fft_data) != self.width:
            indices = np.linspace(0, len(fft_data) - 1, self.width).astype(int)
            fft_data = fft_data[indices]

        # Normalize to display height
        db_range = self.max_db - self.min_db
        if db_range == 0:
            db_range = 1.0
        normalized = (fft_data - self.min_db) / db_range
        normalized = np.clip(normalized, 0.0, 1.0)

        # Update peak hold
        if self.peak_hold_enabled:
            if self._peak_hold is None or len(self._peak_hold) != len(normalized):
                self._peak_hold = normalized.copy()
            else:
                self._peak_hold = np.maximum(normalized, self._peak_hold - self._peak_decay)

        # Bar heights in sub-character units (8 levels per char: ▁▂▃▄▅▆▇█)
        bar_heights = normalized * self.height * 8
        peak_heights = self._peak_hold * self.height * 8 if self._peak_hold is not None else None

        # Block characters for sub-character precision
        blocks = " \u2581\u2582\u2583\u2584\u2585\u2586\u2587\u2588"

        lines = []
        for row in range(self.height):
            row_from_bottom = self.height - 1 - row
            line_parts = []
            for col in range(self.width):
                h = bar_heights[col]
                level_in_row = h - row_from_bottom * 8

                if level_in_row >= 8:
                    char = blocks[8]  # Full block
                elif level_in_row > 0:
                    char = blocks[int(level_in_row)]
                else:
                    char = " "

                # Color based on height
                frac = normalized[col]
                if frac > 0.8:
                    color = "\033[91m"  # Bright red
                elif frac > 0.6:
                    color = "\033[93m"  # Yellow
                elif frac > 0.4:
                    color = "\033[92m"  # Green
                elif frac > 0.2:
                    color = "\033[96m"  # Cyan
                else:
                    color = "\033[94m"  # Blue

                # Peak hold marker
                if peak_heights is not None:
                    pk = peak_heights[col]
                    pk_level = pk - row_from_bottom * 8
                    if 0 < pk_level < 8 and level_in_row < pk_level and char == " ":
                        char = "\u2500"  # Horizontal line for peak
                        color = "\033[97m"  # White

                line_parts.append(color + char)

            line_parts.append("\033[0m")
            lines.append("".join(line_parts))

        return lines
