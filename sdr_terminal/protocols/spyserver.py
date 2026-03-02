"""
SpyServer protocol client implementation.

Implements the binary TCP protocol used by Airspy SpyServer (default port 5555).
Based on the protocol defined in SDR++ spyserver_protocol.h.
"""

import socket
import struct
import threading
import logging
from enum import IntEnum
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Protocol version: (2 << 24) | (0 << 16) | 1700
SPYSERVER_PROTOCOL_VERSION = 0x020006A4
APP_NAME = "sdr-terminal"


class DeviceType(IntEnum):
    INVALID = 0
    AIRSPY_ONE = 1
    AIRSPY_HF = 2
    RTLSDR = 3


class CommandType(IntEnum):
    CMD_HELLO = 0
    CMD_GET_SETTING = 1
    CMD_SET_SETTING = 2
    CMD_PING = 3


class SettingType(IntEnum):
    STREAMING_MODE = 0
    STREAMING_ENABLED = 1
    GAIN = 2
    IQ_FORMAT = 100
    IQ_FREQUENCY = 101
    IQ_DECIMATION = 102
    IQ_DIGITAL_GAIN = 103
    FFT_FORMAT = 200
    FFT_FREQUENCY = 201
    FFT_DECIMATION = 202
    FFT_DB_OFFSET = 203
    FFT_DB_RANGE = 204
    FFT_DISPLAY_PIXELS = 205


class StreamingMode(IntEnum):
    IQ_ONLY = 1
    AF_ONLY = 2
    FFT_ONLY = 4
    FFT_IQ = 5
    FFT_AF = 6


class StreamType(IntEnum):
    STATUS = 0
    IQ = 1
    AF = 2
    FFT = 4


class IQFormat(IntEnum):
    UINT8 = 1
    INT16 = 2
    INT24 = 3
    FLOAT32 = 4


class MessageType(IntEnum):
    MSG_TYPE_DEVICE_INFO = 0
    MSG_TYPE_CLIENT_SYNC = 1
    MSG_TYPE_PONG = 2
    MSG_TYPE_READ_SETTING = 3
    MSG_TYPE_UINT8_IQ = 100
    MSG_TYPE_INT16_IQ = 101
    MSG_TYPE_INT24_IQ = 102
    MSG_TYPE_FLOAT_IQ = 103
    MSG_TYPE_UINT8_AF = 200
    MSG_TYPE_INT16_AF = 201
    MSG_TYPE_INT24_AF = 202
    MSG_TYPE_FLOAT_AF = 203
    MSG_TYPE_DINT4_FFT = 300
    MSG_TYPE_UINT8_FFT = 301


# Struct formats (all little-endian)
COMMAND_HEADER_FMT = "<II"       # CommandType, BodySize
COMMAND_HEADER_SIZE = 8

MESSAGE_HEADER_FMT = "<IIIII"    # ProtocolID, MessageType, StreamType, Sequence, BodySize
MESSAGE_HEADER_SIZE = 20

CLIENT_HANDSHAKE_FMT = "<I"      # ProtocolVersion
CLIENT_HANDSHAKE_SIZE = 4

SETTING_TARGET_FMT = "<II"       # Setting, Value
SETTING_TARGET_SIZE = 8

DEVICE_INFO_FMT = "<IIIIIIIIIIII"  # 12 uint32s, 48 bytes
DEVICE_INFO_SIZE = 48

CLIENT_SYNC_FMT = "<IIIIIIIII"    # 9 uint32s, 36 bytes
CLIENT_SYNC_SIZE = 36


@dataclass
class DeviceInfo:
    device_type: DeviceType = DeviceType.INVALID
    device_serial: int = 0
    max_sample_rate: int = 0
    max_bandwidth: int = 0
    decimation_stage_count: int = 0
    gain_stage_count: int = 0
    max_gain_index: int = 0
    min_frequency: int = 0
    max_frequency: int = 0
    resolution: int = 0
    min_iq_decimation: int = 0
    forced_iq_format: int = 0

    @classmethod
    def from_bytes(cls, data: bytes) -> "DeviceInfo":
        fields = struct.unpack(DEVICE_INFO_FMT, data[:DEVICE_INFO_SIZE])
        return cls(
            device_type=DeviceType(fields[0]),
            device_serial=fields[1],
            max_sample_rate=fields[2],
            max_bandwidth=fields[3],
            decimation_stage_count=fields[4],
            gain_stage_count=fields[5],
            max_gain_index=fields[6],
            min_frequency=fields[7],
            max_frequency=fields[8],
            resolution=fields[9],
            min_iq_decimation=fields[10],
            forced_iq_format=fields[11],
        )

    def available_sample_rates(self) -> list[int]:
        rates = []
        for i in range(self.min_iq_decimation, self.decimation_stage_count + 1):
            rates.append(self.max_sample_rate // (1 << i))
        return sorted(rates, reverse=True)


@dataclass
class ClientSync:
    can_control: int = 0
    gain: int = 0
    device_center_frequency: int = 0
    iq_center_frequency: int = 0
    fft_center_frequency: int = 0
    min_iq_center_frequency: int = 0
    max_iq_center_frequency: int = 0
    min_fft_center_frequency: int = 0
    max_fft_center_frequency: int = 0

    @classmethod
    def from_bytes(cls, data: bytes) -> "ClientSync":
        fields = struct.unpack(CLIENT_SYNC_FMT, data[:CLIENT_SYNC_SIZE])
        return cls(*fields)


@dataclass
class SpyServerState:
    connected: bool = False
    streaming: bool = False
    device_info: Optional[DeviceInfo] = None
    client_sync: Optional[ClientSync] = None
    center_frequency: int = 100_000_000  # 100 MHz default
    sample_rate: int = 0
    decimation: int = 0
    gain: int = 0
    iq_format: IQFormat = IQFormat.FLOAT32
    streaming_mode: StreamingMode = StreamingMode.IQ_ONLY


class SpyServerClient:
    """Client for Airspy SpyServer protocol."""

    def __init__(self):
        self._sock: Optional[socket.socket] = None
        self._recv_thread: Optional[threading.Thread] = None
        self._running = False
        self.state = SpyServerState()

        # Callbacks
        self.on_iq_data: Optional[Callable[[np.ndarray], None]] = None
        self.on_fft_data: Optional[Callable[[np.ndarray], None]] = None
        self.on_device_info: Optional[Callable[[DeviceInfo], None]] = None
        self.on_sync: Optional[Callable[[ClientSync], None]] = None
        self.on_disconnect: Optional[Callable[[], None]] = None

        self._lock = threading.Lock()

    @property
    def is_connected(self) -> bool:
        return self.state.connected

    @property
    def protocol_name(self) -> str:
        return "SpyServer"

    def connect(self, host: str, port: int = 5555, timeout: float = 10.0) -> bool:
        """Connect to a SpyServer and perform handshake."""
        try:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._sock.settimeout(timeout)
            self._sock.connect((host, port))
            logger.info(f"Connected to SpyServer at {host}:{port}")

            # Send hello
            self._send_hello()

            # Start receive thread
            self._running = True
            self._recv_thread = threading.Thread(
                target=self._receive_loop, daemon=True
            )
            self._recv_thread.start()

            # Wait for device info
            deadline = threading.Event()
            original_cb = self.on_device_info

            def _on_info(info):
                if original_cb:
                    original_cb(info)
                deadline.set()

            self.on_device_info = _on_info
            if not deadline.wait(timeout=timeout):
                logger.warning("Timeout waiting for device info")
            self.on_device_info = original_cb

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
        center_freq: int,
        sample_rate: Optional[int] = None,
        gain: int = 0,
        iq_format: IQFormat = IQFormat.FLOAT32,
        streaming_mode: StreamingMode = StreamingMode.FFT_IQ,
        fft_pixels: int = 1024,
    ):
        """Configure and start IQ streaming."""
        if not self.state.connected or not self.state.device_info:
            raise RuntimeError("Not connected or no device info received")

        info = self.state.device_info

        # Find decimation stage for requested sample rate
        decimation = info.min_iq_decimation
        if sample_rate is not None:
            for i in range(info.min_iq_decimation, info.decimation_stage_count + 1):
                rate = info.max_sample_rate // (1 << i)
                if rate <= sample_rate:
                    decimation = i
                    break

        actual_rate = info.max_sample_rate // (1 << decimation)
        self.state.sample_rate = actual_rate
        self.state.decimation = decimation
        self.state.center_frequency = center_freq
        self.state.gain = min(gain, info.max_gain_index)
        self.state.iq_format = iq_format
        self.state.streaming_mode = streaming_mode

        # Compute digital gain
        if info.device_type == DeviceType.AIRSPY_HF:
            digital_gain = int(decimation * 3.01)
        else:
            digital_gain = int((info.max_gain_index - self.state.gain) + decimation * 3.01)

        # Send all settings
        self._set_setting(SettingType.STREAMING_MODE, streaming_mode)
        self._set_setting(SettingType.IQ_FORMAT, iq_format)
        self._set_setting(SettingType.IQ_FREQUENCY, center_freq)
        self._set_setting(SettingType.IQ_DECIMATION, decimation)
        self._set_setting(SettingType.IQ_DIGITAL_GAIN, digital_gain)
        self._set_setting(SettingType.GAIN, self.state.gain)

        # FFT settings if applicable
        if streaming_mode in (StreamingMode.FFT_ONLY, StreamingMode.FFT_IQ, StreamingMode.FFT_AF):
            self._set_setting(SettingType.FFT_FORMAT, IQFormat.UINT8)
            self._set_setting(SettingType.FFT_FREQUENCY, center_freq)
            self._set_setting(SettingType.FFT_DECIMATION, decimation)
            self._set_setting(SettingType.FFT_DB_OFFSET, 0)
            self._set_setting(SettingType.FFT_DB_RANGE, 120)
            self._set_setting(SettingType.FFT_DISPLAY_PIXELS, fft_pixels)

        # Enable streaming
        self._set_setting(SettingType.STREAMING_ENABLED, 1)
        self.state.streaming = True
        logger.info(
            f"Streaming started: freq={center_freq}Hz, rate={actual_rate}Hz, "
            f"gain={self.state.gain}, format={iq_format.name}"
        )

    def stop_streaming(self):
        """Stop IQ streaming."""
        if self.state.streaming:
            self._set_setting(SettingType.STREAMING_ENABLED, 0)
            self.state.streaming = False

    def set_frequency(self, freq: int):
        """Change center frequency."""
        self.state.center_frequency = freq
        if self.state.streaming:
            self._set_setting(SettingType.IQ_FREQUENCY, freq)
            if self.state.streaming_mode in (
                StreamingMode.FFT_ONLY, StreamingMode.FFT_IQ, StreamingMode.FFT_AF
            ):
                self._set_setting(SettingType.FFT_FREQUENCY, freq)

    def set_gain(self, gain: int):
        """Change device gain."""
        if self.state.device_info:
            gain = max(0, min(gain, self.state.device_info.max_gain_index))
        self.state.gain = gain
        if self.state.streaming:
            self._set_setting(SettingType.GAIN, gain)

    # -- Internal protocol methods --

    def _send_command(self, cmd_type: CommandType, body: bytes = b""):
        """Send a command to the server."""
        header = struct.pack(COMMAND_HEADER_FMT, cmd_type, len(body))
        with self._lock:
            if self._sock:
                try:
                    self._sock.sendall(header + body)
                except OSError as e:
                    logger.error(f"Send error: {e}")
                    self.disconnect()

    def _send_hello(self):
        """Send the handshake hello command."""
        app_name_bytes = APP_NAME.encode("utf-8")
        body = struct.pack(CLIENT_HANDSHAKE_FMT, SPYSERVER_PROTOCOL_VERSION) + app_name_bytes
        self._send_command(CommandType.CMD_HELLO, body)

    def _set_setting(self, setting: SettingType, value: int):
        """Send a SET_SETTING command."""
        body = struct.pack(SETTING_TARGET_FMT, setting, value & 0xFFFFFFFF)
        self._send_command(CommandType.CMD_SET_SETTING, body)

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
                # Read message header (20 bytes)
                header_data = self._recv_exact(MESSAGE_HEADER_SIZE)
                protocol_id, msg_type_raw, stream_type, sequence, body_size = struct.unpack(
                    MESSAGE_HEADER_FMT, header_data
                )

                # Extract actual message type (lower 16 bits) and flags (upper 16 bits)
                msg_type = msg_type_raw & 0xFFFF
                flags = (msg_type_raw >> 16) & 0xFFFF

                # Read body
                body = self._recv_exact(body_size) if body_size > 0 else b""

                # Dispatch
                self._handle_message(msg_type, stream_type, flags, body)

        except (ConnectionError, OSError) as e:
            if self._running:
                logger.error(f"Receive error: {e}")
        finally:
            if self._running:
                self.disconnect()

    def _handle_message(self, msg_type: int, stream_type: int, flags: int, body: bytes):
        """Handle a received message."""
        if msg_type == MessageType.MSG_TYPE_DEVICE_INFO:
            self.state.device_info = DeviceInfo.from_bytes(body)
            logger.info(
                f"Device: {self.state.device_info.device_type.name}, "
                f"max_rate={self.state.device_info.max_sample_rate}, "
                f"freq={self.state.device_info.min_frequency}-{self.state.device_info.max_frequency}"
            )
            if self.on_device_info:
                self.on_device_info(self.state.device_info)

        elif msg_type == MessageType.MSG_TYPE_CLIENT_SYNC:
            self.state.client_sync = ClientSync.from_bytes(body)
            logger.debug(f"Client sync: can_control={self.state.client_sync.can_control}")
            if self.on_sync:
                self.on_sync(self.state.client_sync)

        elif msg_type == MessageType.MSG_TYPE_FLOAT_IQ:
            self._process_iq_float32(body, flags)

        elif msg_type == MessageType.MSG_TYPE_INT16_IQ:
            self._process_iq_int16(body, flags)

        elif msg_type == MessageType.MSG_TYPE_UINT8_IQ:
            self._process_iq_uint8(body, flags)

        elif msg_type == MessageType.MSG_TYPE_UINT8_FFT:
            self._process_fft_uint8(body, flags)

        elif msg_type == MessageType.MSG_TYPE_DINT4_FFT:
            self._process_fft_dint4(body, flags)

        elif msg_type == MessageType.MSG_TYPE_PONG:
            pass  # Keepalive response

    def _compute_gain(self, flags: int) -> float:
        """Compute linear gain from flags (dB in upper 16 bits)."""
        if flags == 0:
            return 1.0
        return 10.0 ** (flags / 20.0)

    def _process_iq_float32(self, body: bytes, flags: int):
        gain = self._compute_gain(flags)
        samples = np.frombuffer(body, dtype=np.float32)
        iq = (samples[0::2] + 1j * samples[1::2]) / gain
        if self.on_iq_data:
            self.on_iq_data(iq)

    def _process_iq_int16(self, body: bytes, flags: int):
        gain = self._compute_gain(flags)
        samples = np.frombuffer(body, dtype=np.int16).astype(np.float32)
        iq = (samples[0::2] + 1j * samples[1::2]) / (32768.0 * gain)
        if self.on_iq_data:
            self.on_iq_data(iq)

    def _process_iq_uint8(self, body: bytes, flags: int):
        gain = self._compute_gain(flags)
        samples = np.frombuffer(body, dtype=np.uint8).astype(np.float32) - 128.0
        iq = (samples[0::2] + 1j * samples[1::2]) / (128.0 * gain)
        if self.on_iq_data:
            self.on_iq_data(iq)

    def _process_fft_uint8(self, body: bytes, flags: int):
        """Process UINT8 FFT data. Values are 0-255 mapped to dB range."""
        fft_data = np.frombuffer(body, dtype=np.uint8).astype(np.float32)
        # Map from 0-255 to dB range (offset controlled by FFT_DB_OFFSET/FFT_DB_RANGE)
        if self.on_fft_data:
            self.on_fft_data(fft_data)

    def _process_fft_dint4(self, body: bytes, flags: int):
        """Process DINT4 FFT data (packed 4-bit deltas)."""
        # Each byte contains two 4-bit signed deltas
        raw = np.frombuffer(body, dtype=np.uint8)
        # Unpack: high nibble first, then low nibble
        high = ((raw >> 4) & 0x0F).astype(np.int8)
        low = (raw & 0x0F).astype(np.int8)
        # Sign-extend 4-bit to 8-bit
        high[high > 7] -= 16
        low[low > 7] -= 16
        # Interleave
        deltas = np.empty(len(raw) * 2, dtype=np.float32)
        deltas[0::2] = high.astype(np.float32)
        deltas[1::2] = low.astype(np.float32)
        # Cumulative sum to reconstruct absolute values
        fft_data = np.cumsum(deltas)
        if self.on_fft_data:
            self.on_fft_data(fft_data)
