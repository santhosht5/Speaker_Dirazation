"""Subprocess runner for Step 5 ML stages (Whisper and NVIDIA NeMo).

Running each heavy stage in its own short-lived Python subprocess guarantees the OS
reclaims 100% of CUDA contexts, GPU VRAM, and system RAM as soon as the stage exits,
preventing long-lived Streamlit processes from exhausting 4 GB GPU / 8 GB RAM hosts.
"""

from __future__ import annotations

from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
from typing import Any, Callable

from src.config import APP_ROOT
from src.diarization import diarize_with_nemo
from src.models import PreprocessInfo
from src.transcription import MissingDependencyError, transcribe_with_whisper

_PROGRESS_PREFIX = "__PROGRESS__:"


def _run_stage_task(
    task_kind: str,
    payload: dict[str, Any],
    progress_callback: Callable[[float, str], None],
) -> list[dict[str, Any]]:
    """Dispatch a Step 5 ML task inside the worker process."""
    preprocess_info = PreprocessInfo.from_dict(payload["preprocess_info"])
    if task_kind == "whisper":
        return transcribe_with_whisper(
            preprocess_info,
            model_name=str(payload.get("model_name", "base")),
            language=payload.get("language"),
            progress_callback=progress_callback,
        )
    if task_kind == "nemo":
        return diarize_with_nemo(
            preprocess_info,
            model_name=str(payload.get("model_name", "nvidia/diar_streaming_sortformer_4spk-v2.1")),
            num_speakers=int(payload.get("num_speakers", 2)),
            progress_callback=progress_callback,
        )
    raise ValueError(f"Unsupported pipeline worker task: {task_kind!r}")


def run_stage_in_subprocess(
    task_kind: str,
    payload: dict[str, Any],
    progress_callback: Callable[[float, str], None] | None = None,
) -> list[dict[str, Any]]:
    """Execute a Step 5 ML task in a clean Python subprocess and return its JSON output."""
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    with tempfile.TemporaryDirectory(prefix=f"gt_{task_kind}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        payload_path = tmp_path / "payload.json"
        output_path = tmp_path / "output.json"
        payload_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                "src.pipeline_worker",
                task_kind,
                str(payload_path),
                str(output_path),
            ],
            cwd=str(APP_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        recent_logs: deque[str] = deque(maxlen=30)
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip("\r\n")
            if line.startswith(_PROGRESS_PREFIX):
                if progress_callback is not None:
                    try:
                        event = json.loads(line[len(_PROGRESS_PREFIX):])
                        progress_callback(float(event.get("pct", 0.0)), str(event.get("msg", "")))
                    except Exception:
                        pass
            elif line.strip():
                recent_logs.append(line)

        return_code = proc.wait()

        data: dict[str, Any] = {}
        if output_path.exists():
            try:
                data = json.loads(output_path.read_text(encoding="utf-8"))
            except Exception:
                data = {}

        if return_code != 0:
            err_type = str(data.get("error_type") or "").strip()
            err_msg = str(data.get("error_message") or "").strip()
            if err_type == "MissingDependencyError":
                raise MissingDependencyError(err_msg or "Missing required dependency.")

            hex_code = f"0x{return_code & 0xFFFFFFFF:08X}"
            if err_msg:
                detail = f"{err_type}: {err_msg}" if err_type else err_msg
            elif recent_logs:
                detail = f"Worker '{task_kind}' failed (exit {return_code} / {hex_code}): " + " | ".join(list(recent_logs)[-5:])
            else:
                detail = f"Worker '{task_kind}' terminated unexpectedly with exit code {return_code} ({hex_code})."
            raise RuntimeError(detail)

        if "result" not in data:
            raise RuntimeError(f"Worker '{task_kind}' exited cleanly but produced no output payload.")
        return list(data["result"])


def _emit_progress(pct: float, msg: str) -> None:
    print(f"{_PROGRESS_PREFIX}{json.dumps({'pct': pct, 'msg': msg}, ensure_ascii=False)}", flush=True)


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 3:
        print("Usage: python -m src.pipeline_worker <whisper|nemo> <payload.json> <output.json>", file=sys.stderr)
        return 2

    task_kind, payload_file, output_file = args
    payload_path = Path(payload_file)
    output_path = Path(output_file)

    try:
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        result = _run_stage_task(task_kind, payload, _emit_progress)
        output_path.write_text(json.dumps({"result": result}, ensure_ascii=False), encoding="utf-8")
        return 0
    except Exception as exc:
        err_msg = str(exc).strip() or repr(exc)
        err_payload = {
            "error_type": type(exc).__name__,
            "error_message": err_msg,
            "traceback": traceback.format_exc(),
        }
        try:
            output_path.write_text(json.dumps(err_payload, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
        print(f"{type(exc).__name__}: {err_msg}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
