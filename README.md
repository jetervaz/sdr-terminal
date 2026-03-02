# sdr-terminal

A terminal-based SDR (Software Defined Radio) client with waterfall display. Connects to remote SDR servers using the SpyServer protocol (Airspy) or SDR++ Server protocol and displays a live waterfall spectrogram and spectrum analyzer directly in your terminal.

```
 SpyServer | FREQ: 98.500000 MHz | RATE: 768.00 kS/s | GAIN: 5 | MODE: WFM | AUDIO: ON
 Step: 100.000 kHz | Range: -120/-20dB | [h]elp [q]uit
╔════════════════════════════════════════════════════════╗
║  ▁    ▂▃▄▅▆▇██▇▆▅▄▃▂▁      ▁▂▃▂▁                    ║  <- Spectrum
║                                                        ║
╠════════════════════════════════════════════════════════╣
║  ░░▒▒▓████████████▓▒▒░░    ░▒▓▓▒░                    ║  <- Waterfall
║  ░░▒▒▓████████████▓▒▒░░    ░▒▓▓▒░                    ║     (scrolling)
║  ░░▒▒▓████████████▓▒▒░░    ░▒▓▓▒░                    ║
╚════════════════════════════════════════════════════════╝
```

## Features

- **SpyServer protocol** — connect to Airspy SpyServer instances (default port 5555)
- **SDR++ Server protocol** — connect to SDR++ server instances (default port 5259)
- **Waterfall display** — true-color ANSI spectrogram with multiple color palettes
- **Spectrum analyzer** — real-time frequency vs power display with peak hold
- **Demodulation** — AM, NFM, WFM, USB, LSB modes
- **Audio output** — listen to demodulated audio through your speakers
- **Keyboard controls** — tune frequency, adjust gain, switch modes, all from the keyboard

## Installation

### Requirements

- Python 3.9+
- A terminal with true-color (24-bit) support (iTerm2, kitty, WezTerm, Windows Terminal, most modern terminals)

### Install from source

```bash
git clone https://github.com/jetervaz/sdr-terminal.git
cd sdr-terminal
pip install -e .
```

### Optional: ZSTD compression support (for SDR++ Server)

```bash
pip install -e ".[zstd]"
```

## Usage

```bash
# Connect to a SpyServer
sdr-terminal 192.168.1.100

# Connect to a SpyServer with specific frequency
sdr-terminal sdr.example.com -f 98.5M

# Connect to SDR++ server
sdr-terminal 10.0.0.1 -p sdrpp -P 5259

# Listen to FM radio with audio
sdr-terminal server.local -f 98.5M -m wfm -a

# 40m ham band in USB mode
sdr-terminal server.local -f 7.2M -m usb -a

# With custom gain and sample rate
sdr-terminal server.local -f 433.92M -g 10 -r 192000
```

### Command-line options

| Option | Description |
|---|---|
| `server` | Server address as `host[:port]` |
| `-p, --protocol` | Protocol: `spyserver` (default) or `sdrpp` |
| `-P, --port` | Override server port |
| `-f, --frequency` | Center frequency (e.g., `100M`, `7.2MHz`, `14070kHz`) |
| `-r, --rate` | Requested sample rate in Hz |
| `-g, --gain` | Device gain index |
| `-m, --mode` | Demod mode: `nfm`, `wfm`, `am`, `usb`, `lsb`, `raw` |
| `-a, --audio` | Enable audio output |
| `--fft-size` | FFT size: 512, 1024, 2048, 4096, 8192 |
| `-v, --verbose` | Verbose logging (to `/tmp/sdr-terminal.log`) |

### Keyboard Controls

| Key | Action |
|---|---|
| `UP/DOWN` | Tune frequency by step size |
| `LEFT/RIGHT` | Change frequency step size |
| `g/G` | Decrease/increase gain |
| `m` | Cycle demodulation mode |
| `a` | Toggle audio output |
| `p` | Toggle peak hold on spectrum |
| `c` | Cycle color palette (classic, viridis, hot, grayscale) |
| `+/-` | Adjust dB range upper limit |
| `[/]` | Adjust dB range lower limit |
| `f` | Enter frequency directly |
| `r` | Toggle spectrum display |
| `h` or `?` | Toggle help overlay |
| `q` or `ESC` | Quit |

## Supported Servers

### SpyServer (Airspy)

SpyServer is the official streaming server for Airspy SDR devices. It runs on the machine connected to the SDR hardware and streams IQ data over TCP.

- Default port: **5555**
- Supports: Airspy HF+, Airspy Mini, Airspy R2, RTL-SDR (via SpyServer)
- Public servers: [airspy.com/directory](https://airspy.com/directory/)

### SDR++ Server

SDR++ has a built-in server mode that can stream IQ data from any source it supports.

- Default port: **5259**
- Enable in SDR++: Source > SDR++ Server
- Supports optional ZSTD compression

## Architecture

```
┌─────────────┐     TCP      ┌──────────────┐
│  SpyServer  │◄────────────►│              │
│  or SDR++   │   IQ Data    │  sdr-terminal│
│   Server    │              │              │
└─────────────┘              │  ┌────────┐  │
                             │  │Protocol│  │
                             │  │ Client │  │
                             │  └───┬────┘  │
                             │      │IQ     │
                             │  ┌───▼────┐  │
                             │  │  DSP   │  │
                             │  │  FFT   │  │
                             │  │ Demod  │  │
                             │  └───┬────┘  │
                             │      │FFT/   │
                             │      │Audio  │
                             │  ┌───▼────┐  │
                             │  │Terminal│  │
                             │  │  UI    │  │
                             │  └────────┘  │
                             └──────────────┘
```

## License

MIT
