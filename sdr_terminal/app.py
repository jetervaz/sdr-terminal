"""
Main SDR Terminal application.

Wires together the protocol client, DSP processor, and terminal UI.
"""

import logging
import threading
import signal
from typing import Optional, Union

import numpy as np

from .protocols.spyserver import SpyServerClient, IQFormat, StreamingMode
from .protocols.sdrpp_server import SDRppServerClient, PCMType
from .dsp.processing import DSPProcessor, DemodMode
from .ui.terminal import TerminalUI

logger = logging.getLogger(__name__)


class SDRTerminalApp:
    """Main application coordinating client, DSP, and UI."""

    def __init__(
        self,
        host: str,
        port: int,
        protocol: str = "spyserver",
        frequency: int = 100_000_000,
        sample_rate: Optional[int] = None,
        gain: int = 0,
        demod_mode: str = "nfm",
        audio: bool = False,
        fft_size: int = 2048,
    ):
        self.host = host
        self.port = port
        self.protocol = protocol
        self._frequency = frequency
        self._sample_rate = sample_rate
        self._gain = gain
        self._audio = audio
        self._fft_size = fft_size

        # Create protocol client
        if protocol == "spyserver":
            self.client: Union[SpyServerClient, SDRppServerClient] = SpyServerClient()
        elif protocol == "sdrpp":
            self.client = SDRppServerClient()
        else:
            raise ValueError(f"Unknown protocol: {protocol}")

        # Create DSP processor
        self.dsp = DSPProcessor(fft_size=fft_size)

        # Set demod mode
        try:
            self.dsp.demod_mode = DemodMode(demod_mode.lower())
        except ValueError:
            self.dsp.demod_mode = DemodMode.NFM

        # Create UI
        self.ui = TerminalUI(self)

        # Wire callbacks
        self.client.on_iq_data = self._on_iq_data
        if hasattr(self.client, "on_fft_data"):
            self.client.on_fft_data = self._on_fft_data
        self.client.on_disconnect = self._on_disconnect

        self._running = False

    def run(self):
        """Run the application (blocking)."""
        self._running = True

        # Set up signal handling
        original_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, self._signal_handler)

        try:
            # Connect
            logger.info(f"Connecting to {self.host}:{self.port} ({self.protocol})...")
            if not self.client.connect(self.host, self.port):
                print(f"Failed to connect to {self.host}:{self.port}")
                return

            logger.info("Connected successfully")

            # Update DSP sample rate from device info
            if isinstance(self.client, SpyServerClient) and self.client.state.device_info:
                info = self.client.state.device_info
                logger.info(
                    f"Device: {info.device_type.name}, "
                    f"Freq range: {info.min_frequency}-{info.max_frequency} Hz"
                )

            # Start streaming
            if isinstance(self.client, SpyServerClient):
                self.client.start_streaming(
                    center_freq=self._frequency,
                    sample_rate=self._sample_rate,
                    gain=self._gain,
                    iq_format=IQFormat.FLOAT32,
                    streaming_mode=StreamingMode.FFT_IQ,
                )
                self.dsp.set_sample_rate(self.client.state.sample_rate)
            elif isinstance(self.client, SDRppServerClient):
                self.client.start_streaming(
                    center_freq=self._frequency,
                    sample_type=PCMType.FLOAT32,
                    compression=False,
                )
                if self.client.state.sample_rate > 0:
                    self.dsp.set_sample_rate(self.client.state.sample_rate)

            # Start audio if requested
            if self._audio:
                self.dsp.start_audio()

            # Run UI (blocking)
            self.ui.run()

        except Exception as e:
            logger.error(f"Application error: {e}")
            raise
        finally:
            self.cleanup()
            signal.signal(signal.SIGINT, original_sigint)

    def stop(self):
        """Signal the application to stop."""
        self._running = False
        self.ui.stop()

    def cleanup(self):
        """Clean up all resources."""
        logger.info("Cleaning up...")
        try:
            self.client.stop_streaming()
        except Exception:
            pass
        try:
            self.client.disconnect()
        except Exception:
            pass
        self.dsp.cleanup()

    def _signal_handler(self, signum, frame):
        """Handle Ctrl+C."""
        self.stop()

    def _on_iq_data(self, iq: np.ndarray):
        """Handle incoming IQ data from the client."""
        if self._running:
            self.dsp.process_iq(iq)

    def _on_fft_data(self, fft_data: np.ndarray):
        """Handle incoming FFT data from the server."""
        if self._running:
            self.dsp.process_server_fft(fft_data)

    def _on_disconnect(self):
        """Handle server disconnect."""
        logger.warning("Disconnected from server")
        if self._running:
            self.ui.show_status("DISCONNECTED from server!", duration=10.0)
