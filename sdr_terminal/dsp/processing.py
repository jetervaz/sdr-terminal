"""
DSP processing for SDR data.

Handles FFT computation, demodulation (AM, FM, USB, LSB), and audio output.
"""

import threading
import logging
from enum import Enum
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    import sounddevice as sd
    HAS_AUDIO = True
except (ImportError, OSError):
    HAS_AUDIO = False
    logger.warning("sounddevice not available, audio output disabled")


class DemodMode(Enum):
    RAW = "raw"
    AM = "am"
    NFM = "nfm"
    WFM = "wfm"
    USB = "usb"
    LSB = "lsb"


class DSPProcessor:
    """Processes IQ data: FFT computation, demodulation, audio output."""

    def __init__(self, sample_rate: float = 48000.0, fft_size: int = 2048):
        self.sample_rate = sample_rate
        self.fft_size = fft_size
        self.demod_mode = DemodMode.NFM
        self.audio_enabled = False
        self.audio_rate = 48000
        self.volume = 0.5

        # FFT state
        self._fft_window = np.hanning(fft_size)
        self._fft_result: Optional[np.ndarray] = None
        self._fft_avg: Optional[np.ndarray] = None
        self._fft_alpha = 0.3  # Averaging factor
        self._fft_lock = threading.Lock()

        # IQ buffer for FFT accumulation
        self._iq_buffer = np.array([], dtype=np.complex64)
        self._iq_lock = threading.Lock()

        # Demod state
        self._last_phase = 0.0
        self._dc_block_state = 0.0

        # Audio output
        self._audio_stream: Optional[sd.OutputStream] = None
        self._audio_buffer = np.array([], dtype=np.float32)
        self._audio_lock = threading.Lock()

        # VFO offset (for tuning within the bandwidth)
        self.vfo_offset = 0  # Hz
        self.filter_bandwidth = 12000  # Hz

    @property
    def fft_data(self) -> Optional[np.ndarray]:
        """Get the latest FFT magnitude data in dB."""
        with self._fft_lock:
            if self._fft_avg is not None:
                return self._fft_avg.copy()
        return None

    def set_sample_rate(self, rate: float):
        """Update the sample rate."""
        self.sample_rate = rate

    def set_fft_size(self, size: int):
        """Update FFT size and recompute window."""
        self.fft_size = size
        self._fft_window = np.hanning(size)
        with self._fft_lock:
            self._fft_avg = None

    def process_iq(self, iq_data: np.ndarray):
        """Process incoming IQ data: compute FFT, demodulate, output audio."""
        # Accumulate IQ data for FFT
        with self._iq_lock:
            self._iq_buffer = np.concatenate([self._iq_buffer, iq_data.astype(np.complex64)])

            # Process complete FFT blocks
            while len(self._iq_buffer) >= self.fft_size:
                block = self._iq_buffer[:self.fft_size]
                self._iq_buffer = self._iq_buffer[self.fft_size:]
                self._compute_fft(block)

        # Demodulate and output audio
        if self.audio_enabled and HAS_AUDIO and self.demod_mode != DemodMode.RAW:
            audio = self._demodulate(iq_data)
            if audio is not None:
                self._output_audio(audio)

    def process_server_fft(self, fft_data: np.ndarray):
        """Process FFT data received directly from server (SpyServer)."""
        with self._fft_lock:
            if self._fft_avg is None or len(self._fft_avg) != len(fft_data):
                self._fft_avg = fft_data.copy()
            else:
                self._fft_avg = (
                    self._fft_alpha * fft_data + (1 - self._fft_alpha) * self._fft_avg
                )

    def _compute_fft(self, block: np.ndarray):
        """Compute FFT of an IQ block and update the averaged result."""
        # Apply window
        windowed = block * self._fft_window

        # Compute FFT and shift DC to center
        fft_raw = np.fft.fftshift(np.fft.fft(windowed))

        # Magnitude in dB
        magnitude = np.abs(fft_raw)
        magnitude[magnitude < 1e-12] = 1e-12  # Avoid log(0)
        fft_db = 20.0 * np.log10(magnitude)

        with self._fft_lock:
            if self._fft_avg is None or len(self._fft_avg) != len(fft_db):
                self._fft_avg = fft_db.copy()
            else:
                self._fft_avg = (
                    self._fft_alpha * fft_db + (1 - self._fft_alpha) * self._fft_avg
                )

    def _demodulate(self, iq_data: np.ndarray) -> Optional[np.ndarray]:
        """Demodulate IQ data based on current mode."""
        if len(iq_data) == 0:
            return None

        # Apply VFO offset (frequency shift)
        if self.vfo_offset != 0:
            t = np.arange(len(iq_data)) / self.sample_rate
            iq_data = iq_data * np.exp(-2j * np.pi * self.vfo_offset * t)

        if self.demod_mode == DemodMode.AM:
            return self._demod_am(iq_data)
        elif self.demod_mode == DemodMode.NFM:
            return self._demod_fm(iq_data)
        elif self.demod_mode == DemodMode.WFM:
            return self._demod_fm(iq_data, wide=True)
        elif self.demod_mode == DemodMode.USB:
            return self._demod_ssb(iq_data, upper=True)
        elif self.demod_mode == DemodMode.LSB:
            return self._demod_ssb(iq_data, upper=False)
        return None

    def _demod_am(self, iq: np.ndarray) -> np.ndarray:
        """AM envelope demodulation."""
        audio = np.abs(iq).astype(np.float32)
        # Remove DC
        audio -= np.mean(audio)
        return self._apply_volume(audio)

    def _demod_fm(self, iq: np.ndarray, wide: bool = False) -> np.ndarray:
        """FM demodulation using phase differentiation."""
        # Compute instantaneous phase
        phase = np.angle(iq)

        # Phase difference (instantaneous frequency)
        dphi = np.diff(phase)
        # Unwrap phase jumps
        dphi = np.where(dphi > np.pi, dphi - 2 * np.pi, dphi)
        dphi = np.where(dphi < -np.pi, dphi + 2 * np.pi, dphi)

        audio = dphi.astype(np.float32)

        # Normalize
        max_dev = np.pi * (150000 if wide else 5000) / self.sample_rate
        if max_dev > 0:
            audio /= max_dev

        audio = np.clip(audio, -1.0, 1.0)
        return self._apply_volume(audio)

    def _demod_ssb(self, iq: np.ndarray, upper: bool = True) -> np.ndarray:
        """SSB demodulation (USB or LSB)."""
        if upper:
            audio = iq.real.astype(np.float32)
        else:
            audio = iq.real.astype(np.float32)
            # For LSB, conjugate the signal
            audio = np.conjugate(iq).real.astype(np.float32)

        # Normalize
        max_val = np.max(np.abs(audio))
        if max_val > 0:
            audio /= max_val
        return self._apply_volume(audio)

    def _apply_volume(self, audio: np.ndarray) -> np.ndarray:
        """Apply volume scaling."""
        return (audio * self.volume).astype(np.float32)

    def _output_audio(self, audio: np.ndarray):
        """Buffer and output audio samples."""
        if not HAS_AUDIO:
            return

        # Resample if needed (simple decimation for now)
        if self.sample_rate > self.audio_rate:
            ratio = int(self.sample_rate / self.audio_rate)
            if ratio > 1:
                audio = audio[::ratio]

        with self._audio_lock:
            self._audio_buffer = np.concatenate([self._audio_buffer, audio])

            # Write to audio stream in chunks
            chunk_size = 1024
            while len(self._audio_buffer) >= chunk_size:
                chunk = self._audio_buffer[:chunk_size]
                self._audio_buffer = self._audio_buffer[chunk_size:]
                if self._audio_stream is not None and self._audio_stream.active:
                    try:
                        self._audio_stream.write(chunk.reshape(-1, 1))
                    except sd.PortAudioError:
                        pass

    def start_audio(self):
        """Start audio output stream."""
        if not HAS_AUDIO:
            logger.warning("Cannot start audio: sounddevice not available")
            return
        try:
            self._audio_stream = sd.OutputStream(
                samplerate=self.audio_rate,
                channels=1,
                dtype="float32",
                blocksize=1024,
            )
            self._audio_stream.start()
            self.audio_enabled = True
            logger.info("Audio output started")
        except Exception as e:
            logger.error(f"Failed to start audio: {e}")

    def stop_audio(self):
        """Stop audio output stream."""
        self.audio_enabled = False
        if self._audio_stream:
            try:
                self._audio_stream.stop()
                self._audio_stream.close()
            except Exception:
                pass
            self._audio_stream = None

    def cleanup(self):
        """Clean up resources."""
        self.stop_audio()
