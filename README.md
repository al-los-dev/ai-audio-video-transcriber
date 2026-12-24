# AI Audio & Video Transcription

A locally hosted, browser-based transcription application built with Python, Gradio, GigaAM, PyTorch, and FFmpeg.

The application was created to make audio and video transcription easier for a team: users can submit recordings through a browser, process batches, monitor progress, and download timestamped text results.

## Features

- **Three input modes:** upload multiple files, select a folder on the host machine, or provide a media URL.
- **Russian speech recognition:** uses the GigaAM `v3_e2e_rnnt` model.
- **GPU acceleration:** selects CUDA when available and falls back to CPU.
- **Stereo-channel processing:** extracts and transcribes separate channels when a recording contains two distinct audio channels, then combines the recognized speech in timestamp order.
- **Timestamped transcripts:** writes recognized speech with time markers; stereo output labels the two channels as `SPEAKER_00` and `SPEAKER_01`.
- **Batch processing:** handles multiple recordings in one run.
- **Queue and progress estimates:** displays queue position, elapsed time, and an estimated remaining time based on prior runs.
- **Duplicate-work avoidance:** skips a recording when a sufficiently large, newer transcript already exists.
- **Downloadable results:** provides individual `.txt` files and a ZIP archive for browser-upload and URL workflows.

## How it works

1. The Gradio interface accepts audio/video files, a host-side folder, or a media URL.
2. FFmpeg extracts and normalizes audio where needed. URL input is handled by `yt-dlp`.
3. GigaAM performs speech recognition locally on the host machine.
4. For recordings with two useful channels, the application processes each channel and merges the resulting timestamped utterances.
5. Transcripts are saved as UTF-8 text files and can be downloaded individually or as a ZIP archive.

> **Speaker-labeling note:** the current two-speaker workflow relies on separate stereo channels. It is not a general-purpose speaker-diarization system for arbitrary mono recordings.

## Technology

- Python
- Gradio
- GigaAM `v3_e2e_rnnt`
- PyTorch
- FFmpeg / FFprobe
- yt-dlp

## Local setup

The current launcher is `transcribe/start_server.bat`. It expects Windows and a virtual environment at `transcribe/venv`. GigaAM itself requires Python 3.10 or newer ([upstream installation guide](https://github.com/salute-developers/GigaAM#setup)).

1. Install FFmpeg and FFprobe on the host machine.
2. Make sure the FFmpeg `bin` directory is available on `PATH`, or set `FFMPEG_BIN` to that directory before starting the application.
3. Install the Python dependencies in the virtual environment. GigaAM is declared as a Git dependency in `requirements.txt`; `GIGAAM_DIR` is only needed when using a separate local checkout.
4. The URL input mode uses `yt-dlp`, which is included in the requirements.
5. If a model dependency requires Hugging Face authentication, provide `HF_TOKEN` through the process environment. Credentials are not stored in the source code.

For example, in PowerShell, configure FFmpeg before starting the app:

```powershell
$env:FFMPEG_BIN = "C:\tools\ffmpeg\bin"
cd .\transcribe
.\start_server.bat
```

The application has been tested in its working Windows environment. A clean installation on another machine may require adjustments for its specific Python, PyTorch, and CUDA configuration. `requirements.txt` pins PyTorch to `2.12.0`; `constraints.txt` is an alternate CUDA 12.8 pin for `2.11.0+cu128`. Do not apply the two files together: select the target PyTorch/CUDA build and validate the complete environment on the target machine. The current [TorchAudio compatibility guide](https://docs.pytorch.org/audio/stable/installation.html) states that TorchAudio 2.11 supports PyTorch 2.11 and later, so the `torch==2.12.0` / `torchaudio==2.11.0` pair in `requirements.txt` is intentional; the separate CUDA 12.8 constraint is the conflicting alternative.

The Gradio app currently binds to `0.0.0.0:7860` and has no built-in authentication. This makes it reachable from other devices that can access the host's network interface. **Do not expose this port directly to the public internet.** For shared use, place the app behind an authenticated gateway or restrict access to a trusted network.

## Privacy

Speech recognition is performed by the locally running model. In URL mode, media is retrieved from the supplied external URL before transcription. Uploaded recordings and generated transcripts may contain personal or confidential information; keep them out of source control and use an appropriately secured host.

Do not commit:
- audio or video recordings;
- transcripts or other personal data;
- model weights and generated artifacts;
- access tokens, private keys, or local environment files;
- internal company configuration or deployment details.

## Repository layout

```text
.
├── .gitignore
└── transcribe/
    ├── app.py
    ├── transcriber_core.py
    ├── requirements.txt
    ├── constraints.txt
    ├── speed_stats.json
    └── start_server.bat
```

## License

No open-source license has been selected yet. Until a license is added, the default copyright rules apply and reuse is not automatically permitted.
