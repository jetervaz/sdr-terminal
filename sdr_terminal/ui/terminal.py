"""
Terminal UI for the SDR client using curses.

Provides:
- Waterfall display (scrolling spectrogram)
- Spectrum display (frequency vs power)
- Status bar with frequency, sample rate, gain, mode
- Keyboard controls for tuning, gain, mode switching
"""

import curses
import sys
import time
import threading
import logging
from typing import Optional

import numpy as np

from .waterfall import WaterfallRenderer, SpectrumRenderer, PALETTES
from ..dsp.processing import DemodMode

logger = logging.getLogger(__name__)


def format_frequency(freq_hz: float) -> str:
    """Format frequency in human-readable form."""
    if freq_hz >= 1_000_000_000:
        return f"{freq_hz / 1_000_000_000:.6f} GHz"
    elif freq_hz >= 1_000_000:
        return f"{freq_hz / 1_000_000:.6f} MHz"
    elif freq_hz >= 1_000:
        return f"{freq_hz / 1_000:.3f} kHz"
    else:
        return f"{freq_hz:.0f} Hz"


def format_rate(rate: float) -> str:
    """Format sample rate."""
    if rate >= 1_000_000:
        return f"{rate / 1_000_000:.2f} MS/s"
    elif rate >= 1_000:
        return f"{rate / 1_000:.1f} kS/s"
    else:
        return f"{rate:.0f} S/s"


DEMOD_MODES = [DemodMode.NFM, DemodMode.WFM, DemodMode.AM, DemodMode.USB, DemodMode.LSB, DemodMode.RAW]
FREQ_STEPS = [1, 10, 100, 1_000, 5_000, 10_000, 25_000, 100_000, 1_000_000, 10_000_000]

HELP_TEXT = [
    "Keyboard Controls:",
    "",
    "  UP/DOWN     Tune frequency (by step size)",
    "  LEFT/RIGHT  Change frequency step size",
    "  g/G         Decrease/increase gain",
    "  m           Cycle demodulation mode",
    "  a           Toggle audio output",
    "  p           Toggle peak hold",
    "  c           Cycle color palette",
    "  +/-         Adjust dB range max/min",
    "  [/]         Adjust waterfall range",
    "  f           Enter frequency directly",
    "  r           Toggle between spectrum+waterfall views",
    "  h/?         Toggle this help",
    "  q/ESC       Quit",
]


class TerminalUI:
    """Curses-based terminal UI for the SDR client."""

    def __init__(self, app):
        """
        Args:
            app: The main SDRTerminalApp instance with .client, .dsp, etc.
        """
        self.app = app
        self.stdscr = None
        self._running = False

        # Display components
        self._waterfall: Optional[WaterfallRenderer] = None
        self._spectrum: Optional[SpectrumRenderer] = None

        # UI state
        self._freq_step_idx = 5  # Default to 10kHz steps
        self._show_help = False
        self._show_spectrum = True
        self._spectrum_ratio = 0.3  # Fraction of height for spectrum
        self._status_msg = ""
        self._status_time = 0.0
        self._input_mode = False
        self._input_buffer = ""
        self._input_prompt = ""
        self._palette_idx = 0
        self._palette_names = list(PALETTES.keys())

        # Min/max dB for display
        self.min_db = -120.0
        self.max_db = -20.0
        self._auto_range = True  # Auto-detect range from first data
        self._auto_range_frames = 0

        # Rendering
        self._render_lock = threading.Lock()
        self._last_render = 0.0
        self._target_fps = 30

    def run(self):
        """Start the terminal UI (blocking). Uses curses wrapper."""
        curses.wrapper(self._main)

    def _main(self, stdscr):
        """Main curses loop."""
        self.stdscr = stdscr
        self._running = True

        # Configure curses
        curses.curs_set(0)        # Hide cursor
        stdscr.nodelay(True)      # Non-blocking getch
        stdscr.timeout(33)        # ~30 FPS polling
        curses.start_color()
        curses.use_default_colors()

        # Initial sizing
        self._resize()

        # Main loop
        while self._running:
            self._handle_input()
            self._render()
            time.sleep(0.01)

        self.stdscr = None

    def stop(self):
        """Signal the UI to stop."""
        self._running = False

    def show_status(self, msg: str, duration: float = 3.0):
        """Show a temporary status message."""
        self._status_msg = msg
        self._status_time = time.time() + duration

    def _resize(self):
        """Handle terminal resize."""
        if not self.stdscr:
            return
        h, w = self.stdscr.getmaxyx()

        # Layout: status bar (2 rows) + spectrum + waterfall
        status_rows = 2
        available = h - status_rows

        if self._show_spectrum:
            spectrum_h = max(5, int(available * self._spectrum_ratio))
            waterfall_h = available - spectrum_h
        else:
            spectrum_h = 0
            waterfall_h = available

        display_w = w - 1  # Leave 1 col margin to avoid line wrap

        self._waterfall = WaterfallRenderer(
            width=display_w,
            height=max(1, waterfall_h),
            palette=self._palette_names[self._palette_idx],
            min_db=self.min_db,
            max_db=self.max_db,
        )
        self._spectrum = SpectrumRenderer(
            width=display_w,
            height=max(1, spectrum_h),
            min_db=self.min_db,
            max_db=self.max_db,
        )

        self._layout = {
            "width": display_w,
            "height": h,
            "status_row": 0,
            "spectrum_row": status_rows,
            "spectrum_h": spectrum_h,
            "waterfall_row": status_rows + spectrum_h,
            "waterfall_h": waterfall_h,
        }

    def _handle_input(self):
        """Process keyboard input."""
        if not self.stdscr:
            return

        try:
            key = self.stdscr.getch()
        except curses.error:
            return

        if key == -1:
            return

        if key == curses.KEY_RESIZE:
            self._resize()
            return

        # Input mode (e.g., entering frequency)
        if self._input_mode:
            self._handle_input_mode(key)
            return

        if key in (ord("q"), ord("Q"), 27):  # q or ESC
            self._running = False
            self.app.stop()

        elif key == curses.KEY_UP:
            self._tune(FREQ_STEPS[self._freq_step_idx])

        elif key == curses.KEY_DOWN:
            self._tune(-FREQ_STEPS[self._freq_step_idx])

        elif key == curses.KEY_RIGHT:
            self._freq_step_idx = min(self._freq_step_idx + 1, len(FREQ_STEPS) - 1)
            self.show_status(f"Step: {format_frequency(FREQ_STEPS[self._freq_step_idx])}")

        elif key == curses.KEY_LEFT:
            self._freq_step_idx = max(self._freq_step_idx - 1, 0)
            self.show_status(f"Step: {format_frequency(FREQ_STEPS[self._freq_step_idx])}")

        elif key == ord("g"):
            new_gain = max(0, self.app.client.state.gain - 1)
            self.app.client.set_gain(new_gain)
            self.app.client.state.gain = new_gain
            self.show_status(f"Gain: {new_gain}")

        elif key == ord("G"):
            max_g = 20
            if hasattr(self.app.client.state, "device_info") and self.app.client.state.device_info:
                max_g = self.app.client.state.device_info.max_gain_index
            new_gain = min(max_g, self.app.client.state.gain + 1)
            self.app.client.set_gain(new_gain)
            self.app.client.state.gain = new_gain
            self.show_status(f"Gain: {new_gain}")

        elif key == ord("m"):
            current_mode = self.app.dsp.demod_mode
            idx = DEMOD_MODES.index(current_mode) if current_mode in DEMOD_MODES else 0
            idx = (idx + 1) % len(DEMOD_MODES)
            self.app.dsp.demod_mode = DEMOD_MODES[idx]
            self.show_status(f"Mode: {DEMOD_MODES[idx].value.upper()}")

        elif key == ord("a"):
            if self.app.dsp.audio_enabled:
                self.app.dsp.stop_audio()
                self.show_status("Audio OFF")
            else:
                self.app.dsp.start_audio()
                self.show_status("Audio ON")

        elif key == ord("p"):
            if self._spectrum:
                self._spectrum.peak_hold_enabled = not self._spectrum.peak_hold_enabled
                self.show_status(
                    f"Peak hold: {'ON' if self._spectrum.peak_hold_enabled else 'OFF'}"
                )

        elif key == ord("c"):
            self._palette_idx = (self._palette_idx + 1) % len(self._palette_names)
            name = self._palette_names[self._palette_idx]
            if self._waterfall:
                self._waterfall.set_palette(name)
            self.show_status(f"Palette: {name}")

        elif key == ord("+") or key == ord("="):
            self.max_db = min(0, self.max_db + 5)
            self._update_db_range()

        elif key == ord("-"):
            self.max_db = max(self.min_db + 10, self.max_db - 5)
            self._update_db_range()

        elif key == ord("]"):
            self.min_db = min(self.max_db - 10, self.min_db + 5)
            self._update_db_range()

        elif key == ord("["):
            self.min_db = max(-160, self.min_db - 5)
            self._update_db_range()

        elif key == ord("f"):
            self._start_input("Frequency (MHz): ", self._apply_frequency_input)

        elif key == ord("r"):
            self._show_spectrum = not self._show_spectrum
            self._resize()

        elif key in (ord("h"), ord("?")):
            self._show_help = not self._show_help

    def _tune(self, delta: int):
        """Change frequency by delta Hz."""
        client = self.app.client
        new_freq = client.state.center_frequency + delta
        # Clamp to valid range
        if hasattr(client.state, "device_info") and client.state.device_info:
            info = client.state.device_info
            new_freq = max(info.min_frequency, min(info.max_frequency, new_freq))
        client.set_frequency(int(new_freq))
        client.state.center_frequency = int(new_freq)

    def _update_db_range(self):
        if self._waterfall:
            self._waterfall.set_range(self.min_db, self.max_db)
        if self._spectrum:
            self._spectrum.set_range(self.min_db, self.max_db)
        self.show_status(f"Range: {self.min_db:.0f} to {self.max_db:.0f} dB")

    def _start_input(self, prompt: str, callback):
        """Enter text input mode."""
        self._input_mode = True
        self._input_prompt = prompt
        self._input_buffer = ""
        self._input_callback = callback
        curses.curs_set(1)

    def _handle_input_mode(self, key):
        """Handle keystrokes in input mode."""
        if key == 27:  # ESC - cancel
            self._input_mode = False
            curses.curs_set(0)
        elif key in (10, 13):  # Enter - accept
            self._input_mode = False
            curses.curs_set(0)
            if hasattr(self, "_input_callback"):
                self._input_callback(self._input_buffer)
        elif key in (curses.KEY_BACKSPACE, 127, 8):
            self._input_buffer = self._input_buffer[:-1]
        elif 32 <= key < 127:
            self._input_buffer += chr(key)

    def _apply_frequency_input(self, text: str):
        """Parse and apply frequency input."""
        try:
            # Accept MHz, kHz, Hz
            text = text.strip().lower()
            if text.endswith("ghz"):
                freq = float(text[:-3]) * 1_000_000_000
            elif text.endswith("mhz"):
                freq = float(text[:-3]) * 1_000_000
            elif text.endswith("khz"):
                freq = float(text[:-3]) * 1_000
            elif text.endswith("hz"):
                freq = float(text[:-2])
            else:
                freq = float(text) * 1_000_000  # Default to MHz
            self.app.client.set_frequency(int(freq))
            self.app.client.state.center_frequency = int(freq)
            self.show_status(f"Tuned to {format_frequency(freq)}")
        except ValueError:
            self.show_status("Invalid frequency!")

    def _render(self):
        """Render the complete UI frame."""
        if not self.stdscr or not self._waterfall:
            return

        now = time.time()
        if now - self._last_render < 1.0 / self._target_fps:
            return
        self._last_render = now

        with self._render_lock:
            try:
                self.stdscr.erase()

                # Get FFT data
                fft_data = self.app.dsp.fft_data

                if fft_data is not None and len(fft_data) > 0:
                    # Auto-detect dB range from initial data
                    if self._auto_range and self._auto_range_frames < 30:
                        self._auto_range_frames += 1
                        data_min = float(np.min(fft_data))
                        data_max = float(np.max(fft_data))
                        margin = max(5.0, (data_max - data_min) * 0.1)
                        self.min_db = data_min - margin
                        self.max_db = data_max + margin
                        if self._waterfall:
                            self._waterfall.set_range(self.min_db, self.max_db)
                        if self._spectrum:
                            self._spectrum.set_range(self.min_db, self.max_db)
                        if self._auto_range_frames == 30:
                            self._auto_range = False

                    # Feed waterfall
                    self._waterfall.add_line(fft_data)

                    # Render spectrum
                    if self._show_spectrum and self._spectrum:
                        spectrum_lines = self._spectrum.render(fft_data)
                        for i, line in enumerate(spectrum_lines):
                            row = self._layout["spectrum_row"] + i
                            if row < self._layout["height"]:
                                try:
                                    self.stdscr.addstr(row, 0, line)
                                except curses.error:
                                    pass

                # Render waterfall
                wf_lines = self._waterfall.render()
                for i, line in enumerate(wf_lines):
                    row = self._layout["waterfall_row"] + i
                    if row < self._layout["height"] - 1:
                        try:
                            self.stdscr.addstr(row, 0, line)
                        except curses.error:
                            pass

                # Render status bar
                self._render_status()

                # Render help overlay
                if self._show_help:
                    self._render_help()

                # Render input line
                if self._input_mode:
                    self._render_input()

                self.stdscr.refresh()

            except curses.error:
                pass

    def _render_status(self):
        """Render the status bar at the top."""
        if not self.stdscr:
            return
        h, w = self.stdscr.getmaxyx()
        client = self.app.client

        freq = client.state.center_frequency
        rate = getattr(client.state, "sample_rate", 0)
        gain = getattr(client.state, "gain", 0)
        mode = self.app.dsp.demod_mode.value.upper()
        step = FREQ_STEPS[self._freq_step_idx]
        audio = "ON" if self.app.dsp.audio_enabled else "OFF"
        protocol = client.protocol_name

        # Top line: frequency and main info
        line1 = (
            f" {protocol} | "
            f"FREQ: {format_frequency(freq)} | "
            f"RATE: {format_rate(rate)} | "
            f"GAIN: {gain} | "
            f"MODE: {mode} | "
            f"AUDIO: {audio}"
        )

        # Second line: step and controls hint
        line2 = (
            f" Step: {format_frequency(step)} | "
            f"Range: {self.min_db:.0f}/{self.max_db:.0f}dB | "
            f"[h]elp [q]uit"
        )

        # Status message override
        if self._status_msg and time.time() < self._status_time:
            line2 = f" >> {self._status_msg}"

        try:
            # Status bar background
            self.stdscr.attron(curses.A_REVERSE)
            self.stdscr.addstr(0, 0, line1[:w-1].ljust(w-1))
            self.stdscr.addstr(1, 0, line2[:w-1].ljust(w-1))
            self.stdscr.attroff(curses.A_REVERSE)
        except curses.error:
            pass

    def _render_help(self):
        """Render help overlay in the center of the screen."""
        if not self.stdscr:
            return
        h, w = self.stdscr.getmaxyx()

        box_w = max(len(line) for line in HELP_TEXT) + 4
        box_h = len(HELP_TEXT) + 2
        start_y = max(0, (h - box_h) // 2)
        start_x = max(0, (w - box_w) // 2)

        try:
            for i in range(box_h):
                y = start_y + i
                if y >= h:
                    break
                if i == 0 or i == box_h - 1:
                    line = "+" + "-" * (box_w - 2) + "+"
                else:
                    text = HELP_TEXT[i - 1] if i - 1 < len(HELP_TEXT) else ""
                    line = "| " + text.ljust(box_w - 4) + " |"
                self.stdscr.addstr(y, start_x, line[:w - start_x])
        except curses.error:
            pass

    def _render_input(self):
        """Render the input line at the bottom."""
        if not self.stdscr:
            return
        h, w = self.stdscr.getmaxyx()
        prompt = self._input_prompt + self._input_buffer
        try:
            self.stdscr.attron(curses.A_REVERSE)
            self.stdscr.addstr(h - 1, 0, prompt[:w-1].ljust(w-1))
            self.stdscr.attroff(curses.A_REVERSE)
            curses.curs_set(1)
            self.stdscr.move(h - 1, min(len(prompt), w - 2))
        except curses.error:
            pass
