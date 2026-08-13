# System Audio Transcriber

A Windows desktop app that listens to the system output device, transcribes what it hears, and writes the transcript to a reviewable Markdown file.

The first PC version uses:

- Python + Tkinter for a simple desktop UI.
- WASAPI loopback through `soundcard` to capture speaker/output audio.
- `faster-whisper` for local English and Portuguese transcription.
- Rolling audio chunks so long YouTube videos, calls, lectures, and podcasts can be captured continuously.

## Why This Stack

Windows exposes speaker/output capture through WASAPI loopback. Python is the fastest way to build and iterate on this because `soundcard` wraps the native audio APIs cleanly, and Whisper-family models already have strong Python support.

For transcription accuracy:

- Best local quality: `large-v3`.
- Best local speed/quality balance: `large-v3-turbo`.
- Good CPU starter model: `small` or `medium`.
- Best future cloud backend: OpenAI transcription models such as `gpt-4o-transcribe` or `gpt-transcribe`.

This app starts with local transcription so your audio does not leave the PC.

## Install

Install Python 3.10 or newer from <https://www.python.org/downloads/windows/>. During install, enable **Add Python to PATH**.

Then, from this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On first run, the selected Whisper model will be downloaded. Larger models are more accurate but need more disk, RAM, and time.

## Run

```powershell
python transcriber_app.py
```

Choose the speaker/output device that YouTube or your media player is using, choose English, Portuguese, or Auto, then press **Start**.

## Output

By default transcripts are saved in:

```text
transcripts/
```

Each session creates a Markdown file with timestamped transcript blocks.

## Notes

- The app records whatever is routed to the selected Windows output device.
- Bluetooth headsets and apps with custom audio routing may appear as separate output devices.
- For best results, use headphones or mute the microphone if you later add mic capture, because this version is designed for system output audio only.
- Android support should be a separate build. Android system-audio capture normally requires MediaProjection APIs and foreground-service permissions, so it should be designed natively rather than shoehorned into the PC app.
