import os
import sys
import shutil
import glob
import subprocess
import tempfile
import wave
import difflib
import traceback

from array import array
from pathlib import Path

# Optional path to a local GigaAM checkout. Normally GigaAM is installed
# from requirements.txt, so this variable can be left unset.
GIGAAM_DIR = os.getenv("GIGAAM_DIR")
if GIGAAM_DIR:
    gigaam_path = Path(GIGAAM_DIR).expanduser()
    if not gigaam_path.is_dir():
        raise FileNotFoundError(
            f"GIGAAM_DIR does not point to a directory: {gigaam_path}"
        )
    sys.path.insert(0, str(gigaam_path))

# FFmpeg can be discovered from PATH or configured with FFMPEG_BIN.
_ffmpeg_bin_setting = os.getenv("FFMPEG_BIN")
if _ffmpeg_bin_setting:
    FFMPEG_BIN = Path(_ffmpeg_bin_setting).expanduser()
else:
    _ffmpeg_from_path = shutil.which("ffmpeg")
    if not _ffmpeg_from_path:
        raise FileNotFoundError(
            "FFmpeg was not found. Add it to PATH or set FFMPEG_BIN "
            "to the directory containing ffmpeg and ffprobe."
        )
    FFMPEG_BIN = Path(_ffmpeg_from_path).resolve().parent

FFMPEG_EXE = FFMPEG_BIN / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")

if not FFMPEG_EXE.is_file():
    raise FileNotFoundError(f"FFmpeg executable not found: {FFMPEG_EXE}")

if os.name == "nt":
    os.environ["PATH"] = (
        str(FFMPEG_BIN) + os.pathsep + os.environ.get("PATH", "")
    )
    FFMPEG_DLL_HANDLE = os.add_dll_directory(str(FFMPEG_BIN))
else:
    FFMPEG_DLL_HANDLE = None

# HF_TOKEN, when required by a model dependency, must be supplied through
# the process environment. Never hard-code credentials in source control.

# ============================================================
# 4. ИМПОРТ GIGAAM И ПРОВЕРКА PYANNOTE
# ============================================================

import gigaam

try:
    from pyannote.audio.core import io as pyannote_io

    print(
        "PYANNOTE TORCHCODEC AVAILABLE:",
        pyannote_io.TORCHCODEC_AVAILABLE
    )

    if not pyannote_io.TORCHCODEC_AVAILABLE:
        raise RuntimeError(
            "PyAnnote не обнаружил TorchCodec."
        )

except Exception as e:
    raise RuntimeError(
        "Ошибка проверки TorchCodec в PyAnnote: "
        + repr(e)
    ) from e


# ============================================================
# 5. ОБЩИЕ НАСТРОЙКИ
# ============================================================

SPEAKER_BY_CH = {
    0: "SPEAKER_00",
    1: "SPEAKER_01",
}

SUPPORTED_EXTS = [
    "*.wav",
    "*.mp3",
    "*.ogg",
    "*.flac",
    "*.m4a",
    "*.mp4",
    "*.mkv",
]

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


# ============================================================
# 6. ВРЕМЕННЫЕ МЕТКИ
# ============================================================

def fmt_ts(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))

    h = ms // 3_600_000
    ms %= 3_600_000

    m = ms // 60_000
    ms %= 60_000

    s = ms // 1000
    ms %= 1000

    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


# ============================================================
# 7. FFmpeg
# ============================================================

def run_ffmpeg(cmd):
    p = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=CREATE_NO_WINDOW,
    )

    return (
        p.returncode,
        (p.stderr or b"").decode("utf-8", errors="replace"),
    )


def wav_ok(path):
    p = Path(path)

    return (
        p.exists()
        and p.stat().st_size > 1000
    )


def try_extract_stream(audio_path, stream_index, out_wav):
    cmd = [
        str(FFMPEG_EXE),
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        "-i", str(audio_path),
        "-map", f"0:a:{stream_index}",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(out_wav),
    ]

    rc, err = run_ffmpeg(cmd)

    if rc != 0:
        print(
            f"\nFFmpeg: не удалось извлечь аудиопоток "
            f"{stream_index}:\n{err}"
        )

    return rc == 0 and wav_ok(out_wav)


def try_extract_pan_channel(audio_path, ch_index, out_wav):
    cmd = [
        str(FFMPEG_EXE),
        "-y",
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        "-i", str(audio_path),
        "-map", "0:a:0",
        "-af", f"pan=mono|c0=c{ch_index}",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(out_wav),
    ]

    rc, err = run_ffmpeg(cmd)

    if rc != 0:
        print(
            f"\nFFmpeg: не удалось извлечь канал "
            f"{ch_index}:\n{err}"
        )

    return rc == 0 and wav_ok(out_wav)


def extract_two_channel_wavs(audio_path, tmp_dir):
    stem = Path(audio_path).stem

    ch0 = str(Path(tmp_dir) / f"{stem}__ch0.wav")
    ch1 = str(Path(tmp_dir) / f"{stem}__ch1.wav")

    # Сначала проверяем отдельные аудиопотоки
    if (
        try_extract_stream(audio_path, 0, ch0)
        and try_extract_stream(audio_path, 1, ch1)
    ):
        return ch0, ch1

    # Если аудиопоток один, проверяем каналы внутри него
    if (
        try_extract_pan_channel(audio_path, 0, ch0)
        and try_extract_pan_channel(audio_path, 1, ch1)
    ):
        return ch0, ch1

    # Моно или разделение не удалось
    return None, None


# ============================================================
# 8. АКУСТИЧЕСКАЯ ПРОВЕРКА
# ============================================================

def _read_samples(wav_path, stride=50):
    with wave.open(str(wav_path), "rb") as w:
        n = w.getnframes()
        sampwidth = w.getsampwidth()
        data = w.readframes(n)

    if sampwidth != 2:
        return array("b", data)[::stride]

    samples = array("h")
    samples.frombytes(data)

    return samples[::stride]


def _rms(samples) -> float:
    if not samples:
        return 0.0

    total = sum(s * s for s in samples)

    return (total / len(samples)) ** 0.5


def is_silent(wav_path, threshold=60.0) -> bool:
    try:
        samples = _read_samples(wav_path)

    except Exception:
        return True

    return _rms(samples) < threshold


def channels_identical_acoustic(
    ch0_wav,
    ch1_wav,
    rel_threshold=0.08,
) -> bool:
    """
    Быстрая проверка по сэмплам.
    Определяет дублированные каналы.
    """

    try:
        s0 = _read_samples(ch0_wav)
        s1 = _read_samples(ch1_wav)

    except Exception:
        return False

    n = min(len(s0), len(s1))

    if n == 0:
        return False

    s0 = s0[:n]
    s1 = s1[:n]

    rms0 = _rms(s0)
    rms1 = _rms(s1)

    ref = max(rms0, rms1, 1.0)

    diff_sq_sum = sum(
        (a - b) ** 2
        for a, b in zip(s0, s1)
    )

    diff_rms = (diff_sq_sum / n) ** 0.5

    return (diff_rms / ref) < rel_threshold


# ============================================================
# 9. ТЕКСТОВАЯ ПРОВЕРКА ДУБЛИКАТОВ
# ============================================================

def words_to_plain_text(words) -> str:
    return " ".join(
        (w.get("text") or "").strip()
        for w in words
        if w.get("text")
    )


def transcripts_too_similar(
    words_a,
    words_b,
    similarity_threshold=0.75,
) -> bool:
    """
    Если тексты двух каналов почти совпадают,
    считаем запись дублированным моно.
    """

    text_a = words_to_plain_text(words_a)
    text_b = words_to_plain_text(words_b)

    if not text_a or not text_b:
        return False

    ratio = difflib.SequenceMatcher(
        None,
        text_a,
        text_b,
    ).ratio()

    return ratio >= similarity_threshold


# ============================================================
# 10. ФОРМИРОВАНИЕ РЕПЛИК
# ============================================================

SENT_END = (".", "!", "?", "…")

NO_SPACE_BEFORE = set(".,!?…:;)]}»")
NO_SPACE_AFTER = set("([{«\"")


def ends_sentence(token):
    return (
        (token or "")
        .rstrip("\"'»)]}")
        .strip()
        .endswith(SENT_END)
    )


def words_to_text(words):
    out = ""

    for w in words:
        t = (w.get("text") or "").strip()

        if not t:
            continue

        if not out:
            out = t
            continue

        if (
            t[0] in NO_SPACE_BEFORE
            or out[-1] in NO_SPACE_AFTER
        ):
            out += t

        else:
            out += " " + t

    return out.strip()


def build_cues_from_words(
    words,
    speaker,
    pause_split_sec=0.85,
    max_words=12,
    max_cue_sec=6.0,
):
    cues = []
    cur = []

    def flush():
        nonlocal cur

        if not cur:
            return

        text = words_to_text(cur)

        if text:
            cues.append({
                "start": float(cur[0]["start"]),
                "end": float(cur[-1]["end"]),
                "speaker": speaker,
                "text": text,
            })

        cur = []

    for w in words:
        txt = (w.get("text") or "").strip()

        if not txt:
            continue

        w = {
            "text": txt,
            "start": float(w["start"]),
            "end": float(w["end"]),
        }

        if not cur:
            cur = [w]
            continue

        gap = w["start"] - float(cur[-1]["end"])

        dur = w["end"] - float(cur[0]["start"])

        if (
            gap > pause_split_sec
            or dur > max_cue_sec
            or len(cur) >= max_words
        ):
            flush()
            cur = [w]
            continue

        cur.append(w)

        if len(cur) >= 3 and ends_sentence(cur[-1]["text"]):
            flush()

    flush()

    return cues


def cues_to_lines(cues):
    lines = []
    cur_spk = None

    for c in cues:
        if c["speaker"] != cur_spk:
            if cur_spk is not None:
                lines.append("")

            lines.append(f"{c['speaker']}:")
            cur_spk = c["speaker"]

        lines.append(
            f"[{fmt_ts(c['start'])} - "
            f"{fmt_ts(c['end'])}] {c['text']}"
        )

    return lines


# ============================================================
# 11. GIGAAM — РАСПОЗНАВАНИЕ КАНАЛА
# ============================================================

def transcribe_channel_words(model, wav_path):
    result = model.transcribe_longform(
        wav_path,
        word_timestamps=True,
        max_duration=8.0,
        min_duration=3.0,
        strict_limit_duration=10.0,
        new_chunk_threshold=0.15,
    )

    segments = getattr(result, "segments", result)

    words_all = []

    for seg in segments:
        for w in (getattr(seg, "words", None) or []):
            t = str(getattr(w, "text", "")).strip()

            if t:
                words_all.append({
                    "text": t,
                    "start": float(getattr(w, "start", 0.0)),
                    "end": float(getattr(w, "end", 0.0)),
                })

    words_all.sort(
        key=lambda x: (x["start"], x["end"])
    )

    return words_all


# ============================================================
# 12. ПРОВЕРКА: ФАЙЛ УЖЕ РАСПОЗНАН?
# ============================================================

def already_transcribed(audio_path, out_dir, min_bytes=50):
    out_path = (
        Path(out_dir)
        / f"{Path(audio_path).stem}.txt"
    )

    if (
        not out_path.exists()
        or out_path.stat().st_size < min_bytes
    ):
        return False, out_path

    is_newer = (
        out_path.stat().st_mtime
        >= Path(audio_path).stat().st_mtime
    )

    return is_newer, out_path


# ============================================================
# 13. ОБРАБОТКА ОДНОГО ФАЙЛА
# ============================================================

def transcribe_one(model, audio_path, out_dir):
    """
    Возвращает:
        (Path к .txt, mode_str)

    mode_str:
        skip   — файл уже обработан
        mono   — один спикер
        stereo — два спикера
    """

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    done, out_path = already_transcribed(
        audio_path,
        out_dir,
    )

    if done:
        return out_path, "skip"

    with tempfile.TemporaryDirectory() as tmp:

        ch0_wav, ch1_wav = extract_two_channel_wavs(
            audio_path,
            tmp,
        )

        mono_source = None
        need_full_dialog = False

        # ----------------------------------------------------
        # Если удалось извлечь оба канала
        # ----------------------------------------------------

        if ch0_wav and ch1_wav:

            silent0 = is_silent(ch0_wav)
            silent1 = is_silent(ch1_wav)

            if silent0 and silent1:
                mono_source = None

            elif silent0 and not silent1:
                mono_source = ch1_wav

            elif silent1 and not silent0:
                mono_source = ch0_wav

            elif channels_identical_acoustic(
                ch0_wav,
                ch1_wav,
            ):
                mono_source = ch0_wav

            else:
                need_full_dialog = True

        # ----------------------------------------------------
        # Кандидат на диалог:
        # распознаём оба канала и сравниваем тексты
        # ----------------------------------------------------

        if need_full_dialog:

            w0 = transcribe_channel_words(
                model,
                ch0_wav,
            )

            w1 = transcribe_channel_words(
                model,
                ch1_wav,
            )

            if transcripts_too_similar(w0, w1):

                cues = build_cues_from_words(
                    w0,
                    SPEAKER_BY_CH[0],
                )

                out_path.write_text(
                    "\n".join(cues_to_lines(cues)),
                    encoding="utf-8",
                )

                return out_path, "mono"

            cues = sorted(
                build_cues_from_words(
                    w0,
                    SPEAKER_BY_CH[0],
                )
                +
                build_cues_from_words(
                    w1,
                    SPEAKER_BY_CH[1],
                ),
                key=lambda c: (c["start"], c["end"]),
            )

            out_path.write_text(
                "\n".join(cues_to_lines(cues)),
                encoding="utf-8",
            )

            return out_path, "stereo"

        # ----------------------------------------------------
        # Один валидный канал
        # ----------------------------------------------------

        if mono_source is not None:

            words = transcribe_channel_words(
                model,
                mono_source,
            )

            cues = build_cues_from_words(
                words,
                SPEAKER_BY_CH[0],
            )

            out_path.write_text(
                "\n".join(cues_to_lines(cues)),
                encoding="utf-8",
            )

            return out_path, "mono"

        # ----------------------------------------------------
        # Моно или разделение не удалось:
        # обычная длинная транскрибация исходного файла
        # ----------------------------------------------------

        result = model.transcribe_longform(audio_path)

        lines = [
            f"[{fmt_ts(seg.start)} - "
            f"{fmt_ts(seg.end)}]: {seg.text}"
            for seg in result
        ]

        out_path.write_text(
            "\n".join(lines),
            encoding="utf-8",
        )

        return out_path, "mono"


# ============================================================
# 14. СБОР АУДИОФАЙЛОВ ИЗ ПАПКИ
# ============================================================

def collect_audio_files(folder):
    files = []

    for ext in SUPPORTED_EXTS:
        files.extend(
            glob.glob(
                os.path.join(folder, ext)
            )
        )

    return sorted(files)
