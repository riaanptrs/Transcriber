from __future__ import annotations

import datetime as dt
import queue
import threading
import time
import traceback
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

try:
    import numpy as np
    import soundcard as sc
    from faster_whisper import WhisperModel
except ImportError as exc:  # Shown in the GUI if dependencies are missing.
    np = None
    sc = None
    WhisperModel = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None

try:
    import yt_dlp
except ImportError as exc:
    yt_dlp = None
    YTDLP_IMPORT_ERROR = exc
else:
    YTDLP_IMPORT_ERROR = None

import tkinter as tk
from tkinter import filedialog, messagebox, ttk


APP_TITLE = "System Audio Transcriber"
SAMPLE_RATE = 48_000
WHISPER_RATE = 16_000
DEFAULT_SEGMENT_SECONDS = 15
SILENCE_RMS = 0.003

LANGUAGES = {
    "Auto": None,
    "English": "en",
    "Portuguese": "pt",
}

MODELS = [
    "small",
    "medium",
    "large-v3-turbo",
    "large-v3",
]


@dataclass(frozen=True)
class TranscriberConfig:
    speaker_name: str
    language: str | None
    model_name: str
    output_path: Path
    segment_seconds: int = DEFAULT_SEGMENT_SECONDS


@dataclass(frozen=True)
class FileTranscriberConfig:
    audio_path: Path
    language: str | None
    model_name: str
    output_path: Path


@dataclass(frozen=True)
class AudioDownloadConfig:
    url: str
    output_dir: Path


class TranscriptionWorker(threading.Thread):
    def __init__(
        self,
        config: TranscriberConfig,
        on_status: Callable[[str], None],
        on_text: Callable[[str], None],
        on_error: Callable[[str], None],
    ) -> None:
        super().__init__(daemon=True)
        self.config = config
        self.on_status = on_status
        self.on_text = on_text
        self.on_error = on_error
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        try:
            self._run_inner()
        except Exception:
            self.on_error(traceback.format_exc())

    def _run_inner(self) -> None:
        if sc is None or WhisperModel is None or np is None:
            raise RuntimeError(f"Missing dependency: {IMPORT_ERROR}")

        self.config.output_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_header()

        self.on_status(f"Loading {self.config.model_name} on CPU...")
        model = WhisperModel(self.config.model_name, device="cpu", compute_type="int8")

        recorder_device = self._find_loopback_recorder(self.config.speaker_name)
        self.on_status(f"Listening to {recorder_device.name}")

        block_frames = int(SAMPLE_RATE * 0.5)
        segment_frames = int(SAMPLE_RATE * self.config.segment_seconds)
        collected: list[np.ndarray] = []
        collected_frames = 0
        started = time.monotonic()

        with recorder_device.recorder(samplerate=SAMPLE_RATE, channels=2) as recorder:
            while not self._stop_event.is_set():
                frames = recorder.record(numframes=block_frames)
                if frames is None or len(frames) == 0:
                    continue

                audio = np.asarray(frames, dtype=np.float32)
                collected.append(audio)
                collected_frames += len(audio)

                if collected_frames < segment_frames:
                    continue

                chunk = np.concatenate(collected, axis=0)
                collected = []
                collected_frames = 0
                chunk_start = time.monotonic() - started - self.config.segment_seconds
                self._transcribe_chunk(model, chunk, max(0.0, chunk_start))

        if collected:
            chunk = np.concatenate(collected, axis=0)
            chunk_start = time.monotonic() - started - (len(chunk) / SAMPLE_RATE)
            self._transcribe_chunk(model, chunk, max(0.0, chunk_start))

        self.on_status("Stopped")

    def _find_loopback_recorder(self, name: str):
        try:
            return sc.get_microphone(name, include_loopback=True)
        except Exception:
            pass

        for microphone in sc.all_microphones(include_loopback=True):
            if microphone.name == name:
                return microphone

        default_speaker = sc.default_speaker()
        if default_speaker is not None:
            return sc.get_microphone(default_speaker.name, include_loopback=True)

        raise RuntimeError(
            "Could not open a Windows loopback recorder for the selected output device."
        )

    def _transcribe_chunk(self, model, audio: np.ndarray, chunk_start_seconds: float) -> None:
        mono = audio.mean(axis=1) if audio.ndim == 2 else audio
        rms = float(np.sqrt(np.mean(np.square(mono)))) if mono.size else 0.0
        if rms < SILENCE_RMS:
            self.on_status("Listening... silence")
            return

        whisper_audio = resample_linear(mono, SAMPLE_RATE, WHISPER_RATE)
        self.on_status("Transcribing...")

        segments, info = model.transcribe(
            whisper_audio,
            language=self.config.language,
            task="transcribe",
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=False,
        )

        lines: list[str] = []
        for segment in segments:
            text = segment.text.strip()
            if not text:
                continue
            start = format_timestamp(chunk_start_seconds + float(segment.start))
            end = format_timestamp(chunk_start_seconds + float(segment.end))
            lines.append(f"[{start} - {end}] {text}")

        if not lines:
            self.on_status("Listening...")
            return

        detected = f" ({info.language})" if getattr(info, "language", None) else ""
        text_block = "\n".join(lines)
        with self.config.output_path.open("a", encoding="utf-8") as handle:
            handle.write(text_block + "\n\n")

        self.on_text(text_block + "\n")
        self.on_status(f"Listening...{detected}")

    def _write_header(self) -> None:
        started_at = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.config.output_path.open("w", encoding="utf-8") as handle:
            handle.write(f"# Transcript\n\nStarted: {started_at}\n\n")


class FileTranscriptionWorker(threading.Thread):
    def __init__(
        self,
        config: FileTranscriberConfig,
        on_status: Callable[[str], None],
        on_text: Callable[[str], None],
        on_error: Callable[[str], None],
    ) -> None:
        super().__init__(daemon=True)
        self.config = config
        self.on_status = on_status
        self.on_text = on_text
        self.on_error = on_error
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        try:
            self._run_inner()
        except Exception:
            self.on_error(traceback.format_exc())

    def _run_inner(self) -> None:
        if WhisperModel is None:
            raise RuntimeError(f"Missing dependency: {IMPORT_ERROR}")
        if not self.config.audio_path.exists():
            raise RuntimeError(f"Audio file does not exist: {self.config.audio_path}")

        self.config.output_path.parent.mkdir(parents=True, exist_ok=True)
        started_at = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self.config.output_path.open("w", encoding="utf-8") as handle:
            handle.write(
                f"# Transcript\n\nStarted: {started_at}\n\n"
                f"Source file: {self.config.audio_path}\n\n"
            )

        self.on_status(f"Loading {self.config.model_name} on CPU...")
        model = WhisperModel(self.config.model_name, device="cpu", compute_type="int8")
        self.on_status(f"Transcribing {self.config.audio_path.name}...")

        segments, info = model.transcribe(
            str(self.config.audio_path),
            language=self.config.language,
            task="transcribe",
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=False,
        )

        for segment in segments:
            if self._stop_event.is_set():
                self.on_status("Stopped")
                return

            text = segment.text.strip()
            if not text:
                continue

            start = format_timestamp(float(segment.start))
            end = format_timestamp(float(segment.end))
            line = f"[{start} - {end}] {text}"
            with self.config.output_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
            self.on_text(line + "\n")

        detected = f" ({info.language})" if getattr(info, "language", None) else ""
        self.on_status(f"Done{detected}")


class AudioDownloadWorker(threading.Thread):
    def __init__(
        self,
        config: AudioDownloadConfig,
        on_status: Callable[[str], None],
        on_done: Callable[[Path], None],
        on_error: Callable[[str], None],
    ) -> None:
        super().__init__(daemon=True)
        self.config = config
        self.on_status = on_status
        self.on_done = on_done
        self.on_error = on_error

    def run(self) -> None:
        try:
            self._run_inner()
        except Exception:
            self.on_error(traceback.format_exc())

    def _run_inner(self) -> None:
        if yt_dlp is None:
            raise RuntimeError(f"Missing dependency: {YTDLP_IMPORT_ERROR}")

        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        before = {path.resolve() for path in self.config.output_dir.glob("*") if path.is_file()}

        def progress_hook(status: dict) -> None:
            if status.get("status") == "downloading":
                percent = status.get("_percent_str", "").strip()
                speed = status.get("_speed_str", "").strip()
                self.on_status(f"Getting audio... {percent} {speed}".strip())
            elif status.get("status") == "finished":
                self.on_status("Audio downloaded. Finalizing...")

        options = {
            "format": "bestaudio/best",
            "noplaylist": True,
            "outtmpl": str(self.config.output_dir / "%(title).150B-%(id)s.%(ext)s"),
            "quiet": True,
            "no_warnings": True,
            "progress_hooks": [progress_hook],
        }

        self.on_status("Getting audio...")
        with yt_dlp.YoutubeDL(options) as downloader:
            info = downloader.extract_info(self.config.url, download=True)
            prepared = Path(downloader.prepare_filename(info)).resolve()

        candidates = [path for path in self.config.output_dir.glob("*") if path.is_file()]
        new_files = [path for path in candidates if path.resolve() not in before]
        audio_path = newest_file(new_files) or (prepared if prepared.exists() else newest_file(candidates))
        if audio_path is None:
            raise RuntimeError("Audio download finished, but no output file was found.")

        self.on_status(f"Audio ready: {audio_path.name}")
        self.on_done(audio_path)


def resample_linear(audio: "np.ndarray", source_rate: int, target_rate: int) -> "np.ndarray":
    if source_rate == target_rate:
        return audio.astype(np.float32, copy=False)
    duration = len(audio) / source_rate
    source_positions = np.linspace(0.0, duration, num=len(audio), endpoint=False)
    target_length = max(1, int(duration * target_rate))
    target_positions = np.linspace(0.0, duration, num=target_length, endpoint=False)
    return np.interp(target_positions, source_positions, audio).astype(np.float32)


def format_timestamp(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def safe_filename_part(value: str) -> str:
    safe = "".join(char if char.isalnum() or char in {"-", "_"} else "-" for char in value)
    safe = "-".join(part for part in safe.split("-") if part)
    return safe[:60] or "transcript"


def default_output_path(label: str | None = None) -> Path:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{safe_filename_part(label)}-{stamp}.md" if label else f"transcript-{stamp}.md"
    return Path.cwd() / "transcripts" / name


def default_audio_dir() -> Path:
    return Path.cwd() / "downloads"


def newest_file(paths: list[Path]) -> Path | None:
    if not paths:
        return None
    return max(paths, key=lambda path: path.stat().st_mtime)


class TranscriberApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("920x640")
        self.minsize(780, 520)

        self.worker: TranscriptionWorker | None = None
        self.events: queue.Queue[tuple[str, str]] = queue.Queue()

        self.speaker_var = tk.StringVar()
        self.language_var = tk.StringVar(value="Auto")
        self.model_var = tk.StringVar(value="large-v3-turbo")
        self.segment_var = tk.IntVar(value=DEFAULT_SEGMENT_SECONDS)
        self.url_var = tk.StringVar()
        self.source_file_var = tk.StringVar()
        self.output_var = tk.StringVar(value=str(default_output_path()))
        self.status_var = tk.StringVar(value="Ready")

        self._build_ui()
        self._load_devices()
        self.after(100, self._poll_events)

        if IMPORT_ERROR is not None:
            self._show_missing_deps()

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        top = ttk.Frame(self, padding=16)
        top.grid(row=0, column=0, sticky="ew")
        top.columnconfigure(1, weight=1)
        top.columnconfigure(3, weight=1)

        ttk.Label(top, text="Output device").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.device_combo = ttk.Combobox(top, textvariable=self.speaker_var, state="readonly")
        self.device_combo.grid(row=0, column=1, sticky="ew", padx=(0, 16))

        ttk.Button(top, text="Refresh", command=self._load_devices).grid(row=0, column=2, sticky="w", padx=(0, 16))

        ttk.Label(top, text="Language").grid(row=0, column=3, sticky="w", padx=(0, 8))
        ttk.Combobox(
            top,
            textvariable=self.language_var,
            state="readonly",
            values=list(LANGUAGES.keys()),
            width=14,
        ).grid(row=0, column=4, sticky="ew")

        ttk.Label(top, text="Model").grid(row=1, column=0, sticky="w", padx=(0, 8), pady=(12, 0))
        ttk.Combobox(
            top,
            textvariable=self.model_var,
            state="readonly",
            values=MODELS,
        ).grid(row=1, column=1, sticky="ew", padx=(0, 16), pady=(12, 0))

        ttk.Label(top, text="Chunk seconds").grid(row=1, column=2, sticky="w", padx=(0, 8), pady=(12, 0))
        ttk.Spinbox(top, from_=5, to=60, textvariable=self.segment_var, width=8).grid(
            row=1, column=3, sticky="w", pady=(12, 0)
        )

        url_frame = ttk.Frame(top)
        url_frame.grid(row=2, column=0, columnspan=5, sticky="ew", pady=(12, 0))
        url_frame.columnconfigure(1, weight=1)
        ttk.Label(url_frame, text="Source URL").grid(row=0, column=0, sticky="w", padx=(0, 8))
        ttk.Entry(url_frame, textvariable=self.url_var).grid(row=0, column=1, sticky="ew", padx=(0, 8))
        ttk.Button(url_frame, text="Open", command=self._open_url).grid(row=0, column=2, padx=(0, 8))
        self.get_audio_button = ttk.Button(url_frame, text="Get Audio", command=self._get_audio)
        self.get_audio_button.grid(row=0, column=3)

        file_frame = ttk.Frame(top)
        file_frame.grid(row=3, column=0, columnspan=5, sticky="ew", pady=(12, 0))
        file_frame.columnconfigure(1, weight=1)
        ttk.Label(file_frame, text="Audio file").grid(row=0, column=0, sticky="w", padx=(0, 8))
        ttk.Entry(file_frame, textvariable=self.source_file_var).grid(row=0, column=1, sticky="ew", padx=(0, 8))
        ttk.Button(file_frame, text="Choose", command=self._choose_audio_file).grid(row=0, column=2, padx=(0, 8))
        self.transcribe_file_button = ttk.Button(file_frame, text="Transcribe File", command=self._transcribe_file)
        self.transcribe_file_button.grid(row=0, column=3)

        output_frame = ttk.Frame(top)
        output_frame.grid(row=4, column=0, columnspan=5, sticky="ew", pady=(12, 0))
        output_frame.columnconfigure(1, weight=1)
        ttk.Label(output_frame, text="Transcript file").grid(row=0, column=0, sticky="w", padx=(0, 8))
        ttk.Entry(output_frame, textvariable=self.output_var).grid(row=0, column=1, sticky="ew", padx=(0, 8))
        ttk.Button(output_frame, text="Choose", command=self._choose_output).grid(row=0, column=2)

        transcript_frame = ttk.Frame(self, padding=(16, 0, 16, 0))
        transcript_frame.grid(row=1, column=0, sticky="nsew")
        transcript_frame.columnconfigure(0, weight=1)
        transcript_frame.rowconfigure(0, weight=1)

        self.transcript = tk.Text(transcript_frame, wrap="word", undo=False)
        self.transcript.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(transcript_frame, orient="vertical", command=self.transcript.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.transcript.configure(yscrollcommand=scroll.set)

        bottom = ttk.Frame(self, padding=16)
        bottom.grid(row=2, column=0, sticky="ew")
        bottom.columnconfigure(1, weight=1)

        self.start_button = ttk.Button(bottom, text="Start Capture", command=self._start)
        self.start_button.grid(row=0, column=0, padx=(0, 8))
        self.stop_button = ttk.Button(bottom, text="Stop", command=self._stop, state="disabled")
        self.stop_button.grid(row=0, column=1, sticky="w")
        ttk.Label(bottom, textvariable=self.status_var).grid(row=0, column=2, sticky="e")

    def _load_devices(self) -> None:
        if sc is None:
            self.device_combo.configure(values=[])
            return

        try:
            speakers = sc.all_speakers()
            names = [speaker.name for speaker in speakers]
            self.device_combo.configure(values=names)
            default = sc.default_speaker()
            self.speaker_var.set(default.name if default else (names[0] if names else ""))
            self.status_var.set(f"Found {len(names)} output devices")
        except Exception as exc:
            messagebox.showerror(APP_TITLE, f"Could not list audio devices:\n\n{exc}")

    def _choose_output(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Save transcript",
            defaultextension=".md",
            filetypes=[("Markdown", "*.md"), ("Text", "*.txt"), ("All files", "*.*")],
            initialfile=Path(self.output_var.get()).name,
        )
        if path:
            self.output_var.set(path)

    def _open_url(self) -> None:
        url = self.url_var.get().strip()
        if not url:
            messagebox.showwarning(APP_TITLE, "Paste a URL first.")
            return

        if "://" not in url:
            url = f"https://{url}"
            self.url_var.set(url)

        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            messagebox.showwarning(APP_TITLE, "Paste a valid http or https URL.")
            return

        self.output_var.set(str(default_output_path(parsed.netloc)))
        webbrowser.open(url)
        self.status_var.set("URL opened. Press Start when audio is playing.")

    def _get_audio(self) -> None:
        if self.worker is not None:
            return

        url = self.url_var.get().strip()
        if not url:
            messagebox.showwarning(APP_TITLE, "Paste a URL first.")
            return

        if "://" not in url:
            url = f"https://{url}"
            self.url_var.set(url)

        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            messagebox.showwarning(APP_TITLE, "Paste a valid http or https URL.")
            return

        self.output_var.set(str(default_output_path(parsed.netloc)))
        self._set_running(True)
        self.worker = AudioDownloadWorker(
            config=AudioDownloadConfig(url=url, output_dir=default_audio_dir()),
            on_status=lambda text: self.events.put(("status", text)),
            on_done=lambda path: self.events.put(("download_done", str(path))),
            on_error=lambda text: self.events.put(("error", text)),
        )
        self.worker.start()

    def _choose_audio_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Choose audio or video file",
            filetypes=[
                ("Media files", "*.mp3 *.m4a *.wav *.mp4 *.mkv *.webm *.opus *.ogg *.flac *.aac"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return

        self.source_file_var.set(path)
        self.output_var.set(str(default_output_path(Path(path).stem)))

    def _transcribe_file(self) -> None:
        if self.worker is not None:
            return
        if IMPORT_ERROR is not None:
            self._show_missing_deps()
            return

        audio_path = Path(self.source_file_var.get()).expanduser()
        if not audio_path.exists():
            messagebox.showwarning(APP_TITLE, "Choose an audio or video file first.")
            return

        config = FileTranscriberConfig(
            audio_path=audio_path,
            language=LANGUAGES[self.language_var.get()],
            model_name=self.model_var.get(),
            output_path=Path(self.output_var.get()).expanduser(),
        )

        self.transcript.delete("1.0", tk.END)
        self._set_running(True)
        self.worker = FileTranscriptionWorker(
            config=config,
            on_status=lambda text: self.events.put(("status", text)),
            on_text=lambda text: self.events.put(("text", text)),
            on_error=lambda text: self.events.put(("error", text)),
        )
        self.worker.start()

    def _start(self) -> None:
        if IMPORT_ERROR is not None:
            self._show_missing_deps()
            return
        if self.worker is not None:
            return
        if not self.speaker_var.get():
            messagebox.showwarning(APP_TITLE, "Choose an output device first.")
            return

        config = TranscriberConfig(
            speaker_name=self.speaker_var.get(),
            language=LANGUAGES[self.language_var.get()],
            model_name=self.model_var.get(),
            output_path=Path(self.output_var.get()).expanduser(),
            segment_seconds=int(self.segment_var.get()),
        )

        self.transcript.delete("1.0", tk.END)
        self._set_running(True)
        self.worker = TranscriptionWorker(
            config=config,
            on_status=lambda text: self.events.put(("status", text)),
            on_text=lambda text: self.events.put(("text", text)),
            on_error=lambda text: self.events.put(("error", text)),
        )
        self.worker.start()

    def _stop(self) -> None:
        if self.worker is not None:
            self.status_var.set("Stopping...")
            self.worker.stop()

    def _poll_events(self) -> None:
        while True:
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break

            if kind == "status":
                self.status_var.set(value)
            elif kind == "text":
                self.transcript.insert(tk.END, value + "\n")
                self.transcript.see(tk.END)
            elif kind == "download_done":
                self.source_file_var.set(value)
                self.status_var.set("Audio ready. Click Transcribe File.")
                self._set_running(False)
                self.worker = None
            elif kind == "error":
                self._set_running(False)
                self.worker = None
                messagebox.showerror(APP_TITLE, value)

        if self.worker is not None and not self.worker.is_alive():
            self._set_running(False)
            self.worker = None

        self.after(100, self._poll_events)

    def _set_running(self, running: bool) -> None:
        state = "disabled" if running else "normal"
        self.start_button.configure(state=state)
        self.stop_button.configure(state="normal" if running else "disabled")
        self.device_combo.configure(state="disabled" if running else "readonly")
        self.get_audio_button.configure(state=state)
        self.transcribe_file_button.configure(state=state)

    def _show_missing_deps(self) -> None:
        messagebox.showinfo(
            APP_TITLE,
            "Python packages are not installed yet.\n\n"
            "Run these commands in this folder:\n\n"
            "python -m venv .venv\n"
            ".\\.venv\\Scripts\\Activate.ps1\n"
            "python -m pip install --upgrade pip\n"
            "python -m pip install -r requirements.txt",
        )


if __name__ == "__main__":
    app = TranscriberApp()
    app.mainloop()
