import sys
from urllib.parse import urlparse
print("PYTHON EXE:", sys.executable)
import time
import json
import subprocess
import gradio as gr
import threading
import os
import tempfile
import concurrent.futures
import zipfile
from pathlib import Path

from transcriber_core import collect_audio_files, transcribe_one, FFMPEG_BIN

import sys

GIGAAM_DIR = r"C:\ваш_путь"

if GIGAAM_DIR not in sys.path:
    sys.path.insert(0, GIGAAM_DIR)

print("GIGAAM_DIR:", GIGAAM_DIR)
print("Папка существует:", os.path.exists(GIGAAM_DIR))
print("Содержимое:", os.listdir(GIGAAM_DIR) if os.path.exists(GIGAAM_DIR) else "Папка не найдена")
print("Python:", sys.executable)
print("sys.path:", sys.path[:5])

import gigaam

FFPROBE_EXE = FFMPEG_BIN / "ffprobe.exe"
STATS_FILE  = Path(__file__).parent / "speed_stats.json"

# ==== Модель ====
print("⏳ Загрузка модели GigaAM...")
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Устройство: {DEVICE}")

MODEL = gigaam.load_model("v3_e2e_rnnt").float().to(DEVICE)

print(f"Модель загружена на: {next(MODEL.parameters()).device}")
print("✅ Модель загружена.")

# ==================================================================
# Очередь + общее состояние "что сейчас обрабатывается"
# ==================================================================

_queue_lock = threading.Lock()
_proc_lock  = threading.Lock()

# Каждый элемент очереди: {"event": Event, "estimate": float}
# estimate — сколько секунд, по нашей прикидке, займёт ВСЯ задача этого человека
# -1.0 — оценка неизвестна (нет статистики RTF или не удалось узнать длительность)
_waiting: list[dict] = []

# Остаток времени у задачи, которая обрабатывается ПРЯМО СЕЧАС
# -1.0 — сервер простаивает или остаток неизвестен
_current = {"remaining": -1.0}


def _enqueue(estimate: float):
    with _queue_lock:
        if _proc_lock.acquire(blocking=False):
            return None, 0
        ev = threading.Event()
        _waiting.append({"event": ev, "estimate": estimate})
        return ev, len(_waiting)


def _dequeue():
    with _queue_lock:
        if _waiting:
            _waiting.pop(0)["event"].set()
        else:
            _proc_lock.release()


def _wait_ahead_seconds(ev) -> float | None:
    """
    Сколько примерно ждать ДО начала своей обработки:
    остаток текущей задачи + оценки всех, кто стоит впереди в очереди.
    None — если хотя бы одна из нужных оценок неизвестна.
    """
    with _queue_lock:
        try:
            pos = next(i for i, item in enumerate(_waiting) if item["event"] is ev)
        except StopIteration:
            pos = 0
        ahead_estimates = [item["estimate"] for item in _waiting[:pos]]

    cur_remaining = _current["remaining"]

    if cur_remaining < 0 or any(e < 0 for e in ahead_estimates):
        return None

    return cur_remaining + sum(ahead_estimates)


# ==================================================================
# Тема
# ==================================================================

theme = gr.themes.Default(
    primary_hue=gr.themes.Color(
        c50="#fff7ed", c100="#ffedd5", c200="#fed7aa",
        c300="#fdba74", c400="#fb923c", c500="#f97316",
        c600="#ea6c0a", c700="#c2570a", c800="#9a3d0a",
        c900="#7c2d12", c950="#431407",
    ),
).set(
    body_background_fill="#ffffff",
    block_background_fill="#ffffff",
    button_primary_background_fill="#f97316",
    button_primary_background_fill_hover="#ea6c0a",
    button_primary_text_color="#ffffff",
    input_background_fill="#fff7ed",
    block_border_color="#fed7aa",
)

CSS = """
body, .gradio-container { background: #ffffff !important; }
#header {
    background: linear-gradient(135deg, #f97316, #fb923c);
    border-radius: 16px; padding: 28px 36px;
    margin-bottom: 12px; box-shadow: 0 4px 24px #f9731640;
}
#header h1 { color:#fff !important; font-size:2.2em !important; font-weight:800 !important; margin:0 !important; }
#header p  { color:#fff7ed !important; margin:6px 0 0 !important; font-size:1em !important; }
#btn-run    { font-weight:700 !important; font-size:1.1em !important; border-radius:10px !important; padding:14px !important; border:none !important; }
#btn-cancel { background:#ef4444 !important; color:#fff !important; font-weight:700 !important; border-radius:10px !important; padding:12px !important; border:none !important; }
#btn-cancel:hover { background:#dc2626 !important; }
#log-box textarea { font-family:Consolas,monospace !important; font-size:0.88em !important; background:#fff7ed !important; border:1px solid #fed7aa !important; }
.result-ok     { background:#dcfce7; color:#166534; border:1.5px solid #86efac; border-radius:10px; padding:16px; font-size:1.1em; font-weight:700; text-align:center; }
.result-err    { background:#fee2e2; color:#991b1b; border:1.5px solid #fca5a5; border-radius:10px; padding:16px; font-size:1.1em; font-weight:700; text-align:center; }
.result-cancel { background:#fef9c3; color:#854d0e; border:1.5px solid #fde047; border-radius:10px; padding:16px; font-size:1.1em; font-weight:700; text-align:center; }
@keyframes spin { 100% { transform:rotate(360deg); } }
.spinner-wrap { display:flex; align-items:center; gap:16px; background:#fff7ed; border:1.5px solid #fb923c; border-radius:10px; padding:14px 20px; font-weight:600; color:#c2570a; font-size:1em; }
.spinner      { width:28px; height:28px; flex-shrink:0; border:4px solid #fed7aa; border-top:4px solid #f97316; border-radius:50%; animation:spin 1s linear infinite; }
.eta-row      { font-size:0.85em; font-weight:400; color:#92400e; margin-top:4px; }
.queue-wrap   { background:#fff7ed; border:2px solid #fb923c; border-radius:10px; padding:14px 20px; font-weight:600; color:#92400e; text-align:center; }
.queue-wrap .wait-time { font-size:1.05em; margin-top:6px; }
"""

# ==================================================================
# Утилиты форматирования
# ==================================================================

def fmt_time(seconds: float) -> str:
    if seconds < 0:
        return "вычисляем..."
    seconds = max(0, int(seconds))
    m, s = divmod(seconds, 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h} ч {m} мин"
    if m > 0:
        return f"{m} мин {s:02d} сек"
    if seconds < 5:
        return "меньше 5 сек"
    return f"{s} сек"


def spinner_html(idx=0, total=0, eta_sec=-1.0, elapsed_sec=0.0) -> str:
    if total > 0:
        eta_str  = fmt_time(eta_sec)
        elap_str = fmt_time(elapsed_sec)
        body = (
            f'<div>'
            f'<div>Файл <b>{idx}</b> из <b>{total}</b> &nbsp;·&nbsp; Идёт транскрибация...</div>'
            f'<div class="eta-row">'
            f'⏳ Прошло: <b>{elap_str}</b>'
            f' &nbsp;|&nbsp; '
            f'⏱ Осталось: <b>{eta_str}</b>'
            f'</div>'
            f'</div>'
        )
    else:
        body = '<div>Идёт подготовка...</div>'
    return f'<div class="spinner-wrap"><div class="spinner"></div>{body}</div>'


def queue_html(pos: int, wait_seconds) -> str:
    if wait_seconds is None or wait_seconds < 0:
        time_line = "Примерное время ожидания: <b>уточняется…</b>"
    else:
        time_line = f"Примерное время ожидания: <b>{fmt_time(wait_seconds)}</b>"
    return (
        f'<div class="queue-wrap">'
        f'🕐 Сервер занят. Вы в очереди — <b>#{pos}</b><br>'
        f'<span class="wait-time">{time_line}</span><br>'
        f'<span style="font-weight:400;font-size:0.9em">Страницу не закрывайте, начнётся автоматически</span>'
        f'</div>'
    )


def can_write_to(folder: str) -> bool:
    try:
        f = Path(folder) / ".wt_tmp"
        f.touch()
        f.unlink()
        return True
    except Exception:
        return False


def make_zip(txt_paths: list[str]) -> str:
    d  = tempfile.mkdtemp(prefix="transcribator_zip_")
    zp = os.path.join(d, "транскрибации.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in txt_paths:
            zf.write(p, arcname=Path(p).name)
    return zp


def check_folder_access(folder_path):
    fp = (folder_path or "").strip()
    if not fp:
        return gr.update(visible=False), gr.update(value="")
    if not os.path.isdir(fp):
        return gr.update(visible=False), gr.update(value='<div class="result-err" style="padding:8px">❌ Папка не найдена</div>')
    if can_write_to(fp):
        return gr.update(visible=False), gr.update(value='<div class="result-ok" style="padding:8px">✅ Папка доступна для записи</div>')
    return gr.update(visible=True), gr.update(value='<div class="result-cancel" style="padding:8px">⚠️ Папка защищена. Укажите другую ниже.</div>')


# ==================================================================
# ETA: длительность аудио + накопленный RTF
# ==================================================================

def audio_duration(path) -> float | None:
    try:
        CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
        p = subprocess.run(
            [str(FFPROBE_EXE), "-v", "error",
             "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1",
             str(path)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=30, creationflags=CREATE_NO_WINDOW,
        )
        return float(p.stdout.decode().strip())
    except Exception:
        return None


def load_rtf() -> float | None:
    try:
        d = json.loads(STATS_FILE.read_text("utf-8"))
        if d.get("audio_sec", 0) > 0:
            return d["proc_sec"] / d["audio_sec"]
    except Exception:
        pass
    return None


def save_rtf_sample(proc_sec: float, audio_sec: float):
    try:
        d = json.loads(STATS_FILE.read_text("utf-8"))
    except Exception:
        d = {"proc_sec": 0.0, "audio_sec": 0.0}
    d["proc_sec"] += proc_sec
    d["audio_sec"] += audio_sec
    STATS_FILE.write_text(json.dumps(d), "utf-8")


def calc_eta(rtf, dur_current, elapsed, dur_rest) -> float:
    if rtf is None or dur_current is None:
        return -1.0
    remaining_current = max(0.0, rtf * dur_current - elapsed)
    remaining_rest    = rtf * (dur_rest or 0.0)
    return remaining_current + remaining_rest

def download_audio(url: str, download_dir: str) -> str:
    """
    Скачивает аудио по ссылке и конвертирует его в WAV.
    Возвращает путь к готовому WAV-файлу.
    """
    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Укажите корректную ссылку, начинающуюся с http:// или https://")

    output_template = str(
        Path(download_dir) / "%(title).150B [%(id)s].%(ext)s"
    )

    command = [
        sys.executable,
        "-m", "yt_dlp",
        "--no-playlist",
        "--extract-audio",
        "--audio-format", "wav",
        "--audio-quality", "0",
        "--windows-filenames",
        "--no-progress",
        "--ffmpeg-location", str(FFMPEG_BIN),
        "--output", output_template,
        "--print", "after_move:filepath",
        url,
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=0x08000000 if os.name == "nt" else 0,
    )

    if result.returncode != 0:
        error = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(
            "Не удалось скачать аудио.\n\n" + error[-3000:]
        )

    # yt-dlp печатает итоговый путь после конвертации.
    downloaded_path = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else ""

    if downloaded_path and Path(downloaded_path).is_file():
        return downloaded_path

    # Резервный поиск WAV в папке загрузки.
    wav_files = list(Path(download_dir).glob("*.wav"))

    if wav_files:
        return str(max(wav_files, key=lambda p: p.stat().st_mtime))

    raise RuntimeError("yt-dlp завершился, но готовый WAV-файл не найден.")

# ==================================================================
# Главная функция
# ==================================================================

def process(files, folder_path, out_folder_path, mode, url):

    log_lines = []

    # ---- Шаг 1: собираем список файлов ДО постановки в очередь ----

    if mode == "url":

        url = (url or "").strip()

        if not url:
            yield (
                "", "⚠️ Вставь ссылку на видео или аудио.", "",
                gr.update(visible=False), gr.update(visible=False),
                gr.update(visible=False)
            )
            return

        download_tmp = tempfile.mkdtemp(prefix="transcribator_download_")
        out_tmp = tempfile.mkdtemp(prefix="transcribator_")

        # Показываем пользователю, что началось скачивание.
        yield (
            spinner_html(), "🔗 Скачиваем аудио по ссылке...",
            "",
            gr.update(visible=False), gr.update(visible=False),
            gr.update(visible=True)
        )

        try:
            downloaded_audio = download_audio(url, download_tmp)

        except Exception as e:
            yield (
                "",
                f"❌ Ошибка скачивания:\n{e}",
                '<div class="result-err">❌ Не удалось скачать аудио</div>',
                gr.update(visible=False),
                gr.update(visible=False),
                gr.update(visible=False)
            )
            return

        audio_paths = [downloaded_audio]
        out_dirs = [out_tmp]
        downloadable = True

        log_lines.append(
            f"🔗 Скачано: {Path(downloaded_audio).name}\n"
        )

    elif mode == "files":

        if not files:
            yield ("", "⚠️ Файлы не выбраны.", "",
                   gr.update(visible=False), gr.update(visible=False),
                   gr.update(visible=False))
            return

        audio_paths = [f.name if hasattr(f, "name") else str(f) for f in files]
        out_tmp = tempfile.mkdtemp(prefix="transcribator_")
        out_dirs = [out_tmp] * len(audio_paths)
        downloadable = True

    else:
        fp = (folder_path or "").strip()
        if not fp or not os.path.isdir(fp):
            yield ("", "⚠️ Папка не найдена. Проверьте путь.", "",
                   gr.update(visible=False), gr.update(visible=False),
                   gr.update(visible=False))
            return

        audio_paths = collect_audio_files(fp)
        if not audio_paths:
            yield ("", f"⚠️ В папке нет аудиофайлов:\n{fp}", "",
                   gr.update(visible=False), gr.update(visible=False),
                   gr.update(visible=False))
            return

        if can_write_to(fp):
            out_dirs = [str(Path(p).parent) for p in audio_paths]
        else:
            out_fp = (out_folder_path or "").strip()
            if not out_fp:
                yield ("",
                       "⛔ Папка защищена от записи. Укажите папку для сохранения ниже.",
                       '<div class="result-err">⛔ Укажите папку для сохранения результатов</div>',
                       gr.update(visible=False), gr.update(visible=False),
                       gr.update(visible=False))
                return
            try:
                os.makedirs(out_fp, exist_ok=True)
            except Exception as e:
                yield ("", f"❌ Не удалось создать папку:\n{out_fp}\n{e}", "",
                       gr.update(visible=False), gr.update(visible=False),
                       gr.update(visible=False))
                return
            if not can_write_to(out_fp):
                yield ("",
                       f"❌ Нет прав на запись в папку:\n{out_fp}",
                       '<div class="result-err">❌ Нет прав на запись в указанную папку</div>',
                       gr.update(visible=False), gr.update(visible=False),
                       gr.update(visible=False))
                return
            out_dirs = [out_fp] * len(audio_paths)

        downloadable = False

    total = len(audio_paths)

    # ---- Шаг 2: оцениваем длительность и своё общее время ДЛЯ ОЧЕРЕДИ ----
    durations = [audio_duration(p) for p in audio_paths]
    rtf = load_rtf()

    if rtf is not None and all(d is not None for d in durations):
        my_estimate = rtf * sum(durations)
    else:
        my_estimate = -1.0   # нет статистики RTF или не удалось узнать длительность

    # ---- Шаг 3: встаём в очередь уже со своей оценкой ----
    ev, pos = _enqueue(my_estimate)

    if ev is not None:
        while not ev.wait(timeout=1.0):
            wait_total = _wait_ahead_seconds(ev)
            with _queue_lock:
                try:
                    pos = next(i for i, item in enumerate(_waiting) if item["event"] is ev) + 1
                except StopIteration:
                    pos = 1
            yield (
                queue_html(pos, wait_total), "", "",
                gr.update(visible=False), gr.update(visible=False),
                gr.update(visible=False),
            )

    try:
        _current["remaining"] = my_estimate

        yield (spinner_html(), "", "",
               gr.update(visible=False), gr.update(visible=False),
               gr.update(visible=True))

        ok = 0; skipped = 0; errors = 0; txt_paths = []

        log_lines.append(f"📋 Файлов к обработке: {total}\n")
        yield (spinner_html(), "\n".join(log_lines), "",
               gr.update(visible=False), gr.update(visible=False),
               gr.update(visible=True))

        for idx, (audio_path, out_dir) in enumerate(zip(audio_paths, out_dirs), 1):
            name     = Path(audio_path).name
            dur_cur  = durations[idx - 1]
            dur_rest = sum(d for d in durations[idx:] if d is not None)

            log_lines.append(f"[{idx}/{total}] 🎙️ {name}")

            t0 = time.monotonic()
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
            future   = executor.submit(transcribe_one, MODEL, audio_path, out_dir)
            executor.shutdown(wait=False)

            while not future.done():
                elapsed = time.monotonic() - t0
                eta     = calc_eta(rtf, dur_cur, elapsed, dur_rest)
                _current["remaining"] = eta if eta >= 0 else 0.0
                yield (
                    spinner_html(idx, total, eta, elapsed),
                    "\n".join(log_lines), "",
                    gr.update(visible=False), gr.update(visible=False),
                    gr.update(visible=True),
                )
                time.sleep(1.0)

            elapsed = time.monotonic() - t0

            try:
                result_path, mode_str = future.result()

                if mode_str == "skip":
                    log_lines.append(f"  ⏭️ Пропуск — уже есть {result_path.name}\n")
                    skipped += 1
                else:
                    if dur_cur is not None:
                        save_rtf_sample(elapsed, dur_cur)
                        rtf = load_rtf()
                    tag = "моно" if mode_str == "mono" else "2 канала"
                    log_lines.append(
                        f"  ✅ Готово ({tag}, {elapsed:.0f} с) → {result_path.name}\n"
                    )
                    ok += 1
                    txt_paths.append(str(result_path))

            except Exception as e:
                import traceback

                error_details = traceback.format_exc()
                print("\n========== ОШИБКА ТРАНСКРИБАЦИИ ==========")
                print(f"Файл: {audio_path}")
                print(error_details)
                print("==========================================\n")

                log_lines.append(
                    f"  ❌ Ошибка: {e}\n"
                    f"Подробности записаны в консоль.\n"
                )
                errors += 1

            eta_after = calc_eta(rtf, None, 0, dur_rest)
            _current["remaining"] = eta_after if eta_after >= 0 else 0.0
            yield (
                spinner_html(idx, total, eta_after, 0.0),
                "\n".join(log_lines), "",
                gr.update(visible=False), gr.update(visible=False),
                gr.update(visible=True),
            )

        # ---- Итог ----
        parts = []
        if ok:      parts.append(f"✅ Обработано: <b>{ok}</b>")
        if skipped: parts.append(f"⏭️ Пропущено: <b>{skipped}</b>")
        if errors:  parts.append(f"❌ Ошибок: <b>{errors}</b>")

        css_class     = "result-ok" if errors == 0 else "result-err"
        download_note = ".<br>📥 Скачайте файлы ниже." if (downloadable and txt_paths) else "."
        result_html   = (
            f'<div class="{css_class}">'
            f"🎉 Готово! Всего файлов: {total}<br>"
            + " &nbsp;|&nbsp; ".join(parts)
            + download_note
            + "</div>"
        )

        if downloadable and txt_paths:
            dl_each  = gr.update(value=txt_paths, visible=True)
            zip_path = make_zip(txt_paths)
            dl_all   = gr.update(value=zip_path, visible=True)
        else:
            dl_each = gr.update(value=None, visible=False)
            dl_all  = gr.update(value=None, visible=False)

        yield (
            "", "\n".join(log_lines), result_html,
            dl_each, dl_all,
            gr.update(visible=False),
        )

    finally:
        _current["remaining"] = -1.0
        _dequeue()


def on_cancel():
    return (
        "",
        '<div class="result-cancel">🛑 Остановлено пользователем.</div>',
        gr.update(visible=False),
    )


# ==================================================================
# Интерфейс
# ==================================================================

with gr.Blocks(title="Транскрибатор", theme=theme, css=CSS) as demo:

    with gr.Row(elem_id="header"):
        gr.HTML('<h1>🎙️ Транскрибатор</h1><p>Автоматическая транскрибация · GigaAM · всё локально</p>')

    mode = gr.Radio(
        choices=[
            ("📤 Загрузить со своего компьютера", "files"),
            ("📁 Указать папку на сервере", "folder"),
            ("🔗 Скачать по ссылке", "url"),
        ],
        value="files",
        label="Режим",
    )

    with gr.Group(visible=True) as grp_files:
        file_input = gr.File(
            label="Аудиофайлы",
            file_count="multiple",
            file_types=[".wav", ".mp3", ".ogg", ".flac", ".m4a", ".mp4", ".mkv"],
            height=160,
        )

    with gr.Group(visible=False) as grp_folder:
        folder_input     = gr.Textbox(label="Путь к папке", placeholder=r"Например: D:\Записи", lines=1)
        folder_hint      = gr.HTML("")
        out_folder_input = gr.Textbox(
            label="Папка для сохранения (если исходная защищена)",
            visible=False, lines=1,
        )

    with gr.Group(visible=False) as grp_url:
        url_input = gr.Textbox(
            label="Ссылка на видео или аудио",
            placeholder="Вставь ссылку на YouTube или другой поддерживаемый сайт",
            lines=1,
        )

    with gr.Row():
        btn        = gr.Button("▶ Запустить", elem_id="btn-run", variant="primary", scale=3)
        cancel_btn = gr.Button("⏹ Остановить", elem_id="btn-cancel", visible=False, scale=1)

    status_out       = gr.HTML("")
    log_box          = gr.Textbox(label="Лог", lines=14, interactive=False, elem_id="log-box")
    result_out       = gr.HTML()
    download_box     = gr.File(label="📥 Скачать (поштучно)", file_count="multiple", interactive=False, visible=False)
    download_all_box = gr.File(label="📥 Скачать (архив)",    file_count="single",   interactive=False, visible=False)

    mode.change(
        fn=lambda m: (
            gr.update(visible=(m == "files")),
            gr.update(visible=(m == "folder")),
            gr.update(visible=(m == "url")),
        ),
        inputs=[mode],
        outputs=[grp_files, grp_folder, grp_url],
    )

    folder_input.change(
        fn=check_folder_access,
        inputs=[folder_input],
        outputs=[out_folder_input, folder_hint],
    )

    run_ev = btn.click(
        fn=process,
        inputs=[file_input, folder_input, out_folder_input, mode, url_input],
        outputs=[status_out, log_box, result_out, download_box, download_all_box, cancel_btn],
        show_progress=False,
        concurrency_limit=None,
    )

    cancel_btn.click(
        fn=on_cancel,
        outputs=[status_out, result_out, cancel_btn],
        cancels=[run_ev],
    )


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, inbrowser=True, share=False)