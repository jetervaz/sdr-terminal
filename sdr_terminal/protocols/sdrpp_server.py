"""
SDR++ Server protocol client implementation.

Implements the native SDR++ server protocol (default port 5259).
Based on the protocol defined in SDR++ core/src/server_protocol.h.
"""

import socket
import struct
import threading
import logging
from enum import IntEnum
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    import zstandard as zstd
    HAS_ZSTD = True
except ImportError:
    HAS_ZSTD = False


class PacketType(IntEnum):
    COMMAND = 0
    COMMAND_ACK = 1
    BASEBAND = 2
    BASEBAND_COMPRESSED = 3
    VFO = 4
    FFT = 5
    ERROR = 6


class Command(IntEnum):
    GET_UI = 0x00
    UI_ACTION = 0x01
    START = 0x02
    STOP = 0x03
    SET_FREQUENCY = 0x04
    GET_SAMPLERATE = 0x05
    SET_SAMPLE_TYPE = 0x06
    SET_COMPRESSION = 0x07
    # Server-to-client
    SET_SAMPLERATE = 0x80
    DISCONNECT = 0x81


class PCMType(IntEnum):
    INT8 = 0
    INT16 = 1
    FLOAT32 = 2


class ErrorType(IntEnum):
    NONE = 0x00
    INVALID_PACKET = 0x01
    INVALID_COMMAND = 0x02
    INVALID_ARGUMENT = 0x03


# Struct formats (all little-endian, packed)
PACKET_HEADER_FMT = "<II"      # type, size
PACKET_HEADER_SIZE = 8

COMMAND_HEADER_FMT = "<I"       # cmd
COMMAND_HEADER_SIZE = 4


@dataclass
class SDRppServerState:
    connected: bool = False
    streaming: bool = False
    center_frequency: float = 100_000_000.0
    sample_rate: float = 0.0
    sample_type: PCMType = PCMType.FLOAT32
    compression: bool = False


class SDRppServerClient:
    """Client for SDR++ native server protocol."""

    def __init__(self):
        self._sock: Optional[socket.socket] = None
        self._recv_thread: Optional[threading.Thread] = None
        self._running = False
        self.state = SDRppServerState()

        # Callbacks
        self.on_iq_data: Optional[Callable[[np.ndarray], None]] = None
        self.on_fft_data: Optional[Callable[[np.ndarray], None]] = None
        self.on_samplerate_change: Optional[Callable[[float], None]] = None
        self.on_disconnect: Optional[Callable[[], None]] = None

        self._lock = threading.Lock()
        self._zstd_decompressor = None
        if HAS_ZSTD:
            self._zstd_decompressor = zstd.ZstdDecompressor()

    @property
    def is_connected(self) -> bool:
        return self.state.connected

    @property
    def protocol_name(self) -> str:
        return "SDR++ Server"

    def connect(self, host: str, port: int = 5259, timeout: float = 10.0) -> bool:
        """Connect to an SDR++ server."""
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.settimeout(timeout)
            self._sock.connect((host, port))
            logger.info(f"Connected to SDR++ Server at {host}:{port}")

            # Start receive thread
            self._running = True
            self._recv_thread = threading.Thread(
                target=self._receive_loop, daemon=True
            )
            self._recv_thread.start()

            # Request UI to complete handshake
            self._send_command(Command.GET_UI)

            # Request sample rate
            self._send_command(Command.GET_SAMPLERATE)

            self.state.connected = True
            return True

        except (socket.error, OSError) as e:
            logger.error(f"Connection failed: {e}")
            self.disconnect()
            return False

    def disconnect(self):
        """Disconnect from the server."""
        self._running = False
        self.state.connected = False
        self.state.streaming = False
        if self._sock:
            try:
                self._sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self.on_disconnect:
            self.on_disconnect()

    def start_streaming(
        self,
        center_freq: Optional[int] = None,
        sample_type: PCMType = PCMType.FLOAT32,
        compression: bool = False,
        **kwargs,
    ):
        """Start IQ streaming."""
        if not self.state.connected:
            raise RuntimeError("Not connected")

        # Set sample type
        self.state.sample_type = sample_type
        self._send_command(Command.SET_SAMPLE_TYPE, bytes([sample_type]))

        # Set compression
        if compression and not HAS_ZSTD:
            logger.warning("ZSTD not available, disabling compression")
            compression = False
        self.state.compression = compression
        self._send_command(Command.SET_COMPRESSION, bytes([1 if compression else 0]))

        # Set frequency
        if center_freq is not None:
            self.set_frequency(center_freq)

        # Start
        self._send_command(Command.START)
        self.state.streaming = True
        logger.info(f"Streaming started: type={sample_type.name}, compression={compression}")

    def stop_streaming(self):
        """Stop IQ streaming."""
        if self.state.streaming:
            self._send_command(Command.STOP)
            self.state.streaming = False

    def set_frequency(self, freq: int):
        """Change center frequency."""
        self.state.center_frequency = float(freq)
        freq_bytes = struct.pack("<d", float(freq))
        self._send_command(Command.SET_FREQUENCY, freq_bytes)

    def set_gain(self, gain: int):
        """Set gain (not directly supported by protocol, requires UI action)."""
        # SDR++ server uses the UI action system for gain control.
        # For now this is a no-op placeholder.
        logger.debug("Gain control requires UI actions on SDR++ server")

    # -- Internal protocol methods --

    def _send_command(self, cmd: Command, payload: bytes = b""):
        """Send a command packet."""
        cmd_header = struct.pack(COMMAND_HEADER_FMT, cmd)
        total_size = PACKET_HEADER_SIZE + COMMAND_HEADER_SIZE + len(payload)
        pkt_header = struct.pack(PACKET_HEADER_FMT, PacketType.COMMAND, total_size)
        with self._lock:
            if self._sock:
                try:
                    self._sock.sendall(pkt_header + cmd_header + payload)
                except OSError as e:
                    logger.error(f"Send error: {e}")
                    self.disconnect()

    def _recv_exact(self, n: int) -> bytes:
        """Read exactly n bytes from socket."""
        data = bytearray()
        while len(data) < n:
            chunk = self._sock.recv(n - len(data))
            if not chunk:
                raise ConnectionError("Connection closed")
            data.extend(chunk)
        return bytes(data)

    def _receive_loop(self):
        """Main receive loop running in a background thread."""
        try:
            while self._running:
                # Read packet header
                header_data = self._recv_exact(PACKET_HEADER_SIZE)
                pkt_type, pkt_size = struct.unpack(PACKET_HEADER_FMT, header_data)

                # Read payload
                payload_size = pkt_size - PACKET_HEADER_SIZE
                payload = self._recv_exact(payload_size) if payload_size > 0 else b""

                # Dispatch
                self._handle_packet(pkt_type, payload)

        except (ConnectionError, OSError) as e:
            if self._running:
                logger.error(f"Receive error: {e}")
        finally:
            if self._running:
                self.disconnect()

    def _handle_packet(self, pkt_type: int, payload: bytes):
        """Handle a received packet."""
        if pkt_type == PacketType.COMMAND_ACK:
            self._handle_command_ack(payload)

        elif pkt_type == PacketType.BASEBAND:
            self._handle_baseband(payload, compressed=False)

        elif pkt_type == PacketType.BASEBAND_COMPRESSED:
            self._handle_baseband(payload, compressed=True)

        elif pkt_type == PacketType.FFT:
            self._handle_fft(payload)

        elif pkt_type == PacketType.ERROR:
            if len(payload) >= 4:
                err = struct.unpack("<I", payload[:4])[0]
                logger.error(f"Server error: {ErrorType(err).name}")

    def _handle_command_ack(self, payload: bytes):
        """Handle command acknowledgment."""
        if len(payload) < COMMAND_HEADER_SIZE:
            return
        cmd = struct.unpack(COMMAND_HEADER_FMT, payload[:COMMAND_HEADER_SIZE])[0]
        data = payload[COMMAND_HEADER_SIZE:]

        if cmd == Command.GET_SAMPLERATE and len(data) >= 8:
            self.state.sample_rate = struct.unpack("<d", data[:8])[0]
            logger.info(f"Sample rate: {self.state.sample_rate}")
            if self.on_samplerate_change:
                self.on_samplerate_change(self.state.sample_rate)

        elif cmd == Command.SET_SAMPLERATE and len(data) >= 8:
            self.state.sample_rate = struct.unpack("<d", data[:8])[0]
            logger.info(f"Sample rate changed to: {self.state.sample_rate}")
            if self.on_samplerate_change:
                self.on_samplerate_change(self.state.sample_rate)

    def _handle_baseband(self, payload: bytes, compressed: bool):
        """Handle baseband IQ data."""
        if compressed:
            if not self._zstd_decompressor:
                logger.warning("Received compressed data but ZSTD not available")
                return
            try:
                payload = self._zstd_decompressor.decompress(payload)
            except Exception as e:
                logger.error(f"ZSTD decompress error: {e}")
                return

        if self.state.sample_type == PCMType.FLOAT32:
            samples = np.frombuffer(payload, dtype=np.float32)
            iq = samples[0::2] + 1j * samples[1::2]
        elif self.state.sample_type == PCMType.INT16:
            samples = np.frombuffer(payload, dtype=np.int16).astype(np.float32) / 32768.0
            iq = samples[0::2] + 1j * samples[1::2]
        elif self.state.sample_type == PCMType.INT8:
            samples = np.frombuffer(payload, dtype=np.int8).astype(np.float32) / 128.0
            iq = samples[0::2] + 1j * samples[1::2]
        else:
            return

        if self.on_iq_data:
            self.on_iq_data(iq)

    def _handle_fft(self, payload: bytes):
        """Handle FFT data from the server."""
        fft_data = np.frombuffer(payload, dtype=np.float32)
        if self.on_fft_data:
            self.on_fft_data(fft_data)
