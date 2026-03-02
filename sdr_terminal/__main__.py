"""
CLI entry point for sdr-terminal.

Usage:
    sdr-terminal <host> [options]
    python -m sdr_terminal <host> [options]
"""

import argparse
import logging
import sys

from .app import SDRTerminalApp


def parse_frequency(s: str) -> int:
    """Parse a frequency string like '100.5M', '7.2MHz', '14070kHz'."""
    s = s.strip().lower()
    multipliers = {
        "ghz": 1_000_000_000, "g": 1_000_000_000,
        "mhz": 1_000_000, "m": 1_000_000,
        "khz": 1_000, "k": 1_000,
        "hz": 1,
    }
    for suffix, mult in multipliers.items():
        if s.endswith(suffix):
            return int(float(s[:-len(suffix)]) * mult)
    # Default: plain number treated as Hz if > 30000, else MHz
    val = float(s)
    if val < 30000:
        return int(val * 1_000_000)
    return int(val)


def main():
    parser = argparse.ArgumentParser(
        prog="sdr-terminal",
        description="Terminal-based SDR client for SpyServer and SDR++ servers",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  sdr-terminal 192.168.1.100                   Connect to SpyServer on default port
  sdr-terminal sdr.example.com:5555 -f 100M    Tune to 100 MHz
  sdr-terminal 10.0.0.1 -p sdrpp -P 5259       Connect to SDR++ server
  sdr-terminal server.local -f 7.2M -m usb     Listen to 40m ham band in USB mode
  sdr-terminal server.local -f 98.5M -m wfm -a Listen to FM radio with audio
""",
    )

    parser.add_argument(
        "server",
        help="Server address in host[:port] format (default port: 5555 for SpyServer, 5259 for SDR++)",
    )
    parser.add_argument(
        "-p", "--protocol",
        choices=["spyserver", "sdrpp"],
        default="spyserver",
        help="Server protocol (default: spyserver)",
    )
    parser.add_argument(
        "-P", "--port",
        type=int,
        default=None,
        help="Override server port",
    )
    parser.add_argument(
        "-f", "--frequency",
        default="100M",
        help="Center frequency (e.g., 100M, 7.2MHz, 14070kHz, 433.92M). Default: 100 MHz",
    )
    parser.add_argument(
        "-r", "--rate",
        type=int,
        default=None,
        help="Requested sample rate in Hz (server will use nearest available)",
    )
    parser.add_argument(
        "-g", "--gain",
        type=int,
        default=0,
        help="Device gain index (default: 0)",
    )
    parser.add_argument(
        "-m", "--mode",
        choices=["nfm", "wfm", "am", "usb", "lsb", "raw"],
        default="nfm",
        help="Demodulation mode (default: nfm)",
    )
    parser.add_argument(
        "-a", "--audio",
        action="store_true",
        help="Enable audio output",
    )
    parser.add_argument(
        "--fft-size",
        type=int,
        default=2048,
        choices=[512, 1024, 2048, 4096, 8192],
        help="FFT size (default: 2048)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="count",
        default=0,
        help="Increase verbosity (-v for INFO, -vv for DEBUG)",
    )

    args = parser.parse_args()

    # Configure logging
    log_level = logging.WARNING
    if args.verbose == 1:
        log_level = logging.INFO
    elif args.verbose >= 2:
        log_level = logging.DEBUG

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        filename="/tmp/sdr-terminal.log",
    )

    # Parse server address
    host = args.server
    port = args.port
    if ":" in host and port is None:
        parts = host.rsplit(":", 1)
        host = parts[0]
        try:
            port = int(parts[1])
        except ValueError:
            pass

    if port is None:
        port = 5555 if args.protocol == "spyserver" else 5259

    # Parse frequency
    try:
        frequency = parse_frequency(args.frequency)
    except ValueError:
        print(f"Invalid frequency: {args.frequency}", file=sys.stderr)
        sys.exit(1)

    print(f"sdr-terminal v0.1.0")
    print(f"Connecting to {host}:{port} ({args.protocol})...")
    print(f"Frequency: {frequency / 1e6:.6f} MHz | Mode: {args.mode.upper()}")
    print()

    # Create and run application
    app = SDRTerminalApp(
        host=host,
        port=port,
        protocol=args.protocol,
        frequency=frequency,
        sample_rate=args.rate,
        gain=args.gain,
        demod_mode=args.mode,
        audio=args.audio,
        fft_size=args.fft_size,
    )

    try:
        app.run()
    except KeyboardInterrupt:
        pass
    except ConnectionRefusedError:
        print(f"\nConnection refused: {host}:{port}", file=sys.stderr)
        print("Make sure the SDR server is running and accessible.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        logging.exception("Fatal error")
        sys.exit(1)
    finally:
        print("\nGoodbye!")


if __name__ == "__main__":
    main()
