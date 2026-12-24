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

## Current project status

This repository contains the application source and its initial dependency snapshot. The project has been used in an internal workflow; the public repository is being prepared as a clean portfolio version.

A clean-machine installation guide is not included yet. Before publishing a reproducible setup, the local FFmpeg configuration, optional Hugging Face token handling, the `yt-dlp` dependency, and the PyTorch/CUDA version pins need to be consolidated and tested together. The machine-specific paths were intentionally replaced with placeholders before the source was pushed.

## Running and deployment notes

The current launcher is `transcribe/start_server.bat`. It expects a Windows environment and a virtual environment at `transcribe/venv`. FFmpeg and FFprobe must also be installed and configured for the host machine.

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
