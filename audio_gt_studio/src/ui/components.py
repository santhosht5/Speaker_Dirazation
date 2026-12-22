"""Shared UI components: status badges and Audacity-inspired interactive waveform timeline player."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import streamlit as st
import streamlit.components.v1 as components

from src.audio_utils import compute_waveform_peaks, format_timestamp, load_audio_array
from src.config import (
    SPEAKER_1,
    SPEAKER_2,
    SPEAKER_COLORS,
    STATUS_COMPLETED,
    STATUS_NEEDS_REVIEW,
    STATUS_PENDING,
    STATUS_PROCESSING,
)
from src.models import TranscriptSegment

STATUS_BADGE_STYLES = {
    STATUS_PENDING: ("#F3F4F6", "#374151", "Pending"),
    STATUS_PROCESSING: ("#DBEAFE", "#1D4ED8", "Processing"),
    STATUS_COMPLETED: ("#DCFCE7", "#15803D", "Completed"),
    STATUS_NEEDS_REVIEW: ("#FEF3C7", "#B45309", "Needs Review"),
}


def render_status_badge(status: str) -> str:
    bg, fg, label = STATUS_BADGE_STYLES.get(status, ("#F3F4F6", "#374151", status))
    return (
        f'<span style="background:{bg};color:{fg};padding:2px 9px;border-radius:999px;'
        f'font-size:0.78rem;font-weight:600;">{label}</span>'
    )


def render_step_header(step_title: str, status: str, subtitle: str) -> None:
    col1, col2 = st.columns([4, 1])
    with col1:
        st.markdown(f"### {step_title}")
        st.caption(subtitle)
    with col2:
        st.markdown(
            f"<div style='text-align:right;padding-top:8px;'>{render_status_badge(status)}</div>",
            unsafe_allow_html=True,
        )


def _encode_preview_wav_base64(audio_path: str | Path, max_bytes: int = 16 * 1024 * 1024) -> str | None:
    """Create a lightweight mono WAV data URI for the interactive waveform player."""
    try:
        samples, sr = load_audio_array(audio_path, target_sr=16000, mono=True)
        if len(samples) == 0:
            return None
        # Downsample to 8 kHz if 16 kHz PCM_16 would exceed max_bytes
        if len(samples) * 2 > max_bytes:
            samples, sr = load_audio_array(audio_path, target_sr=8000, mono=True)
        if len(samples) * 2 > max_bytes:
            return None
        buf = io.BytesIO()
        sf.write(buf, np.clip(samples, -1.0, 1.0), sr, format="WAV", subtype="PCM_16")
        return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def get_cached_waveform_and_preview(
    audio_path: str,
    mtime: float,
) -> tuple[list[float], float, str | None]:
    """Cache waveform peaks and preview WAV base64 keyed by path + file mtime."""
    _ = mtime
    peaks, duration = compute_waveform_peaks(audio_path, num_bins=1200)
    b64 = _encode_preview_wav_base64(audio_path)
    return peaks, duration, b64


def render_audacity_timeline_player(
    audio_path: str | Path,
    segments: list[TranscriptSegment],
    focus_start: float | None = None,
    focus_end: float | None = None,
    autoplay_focus: bool = False,
    height: int = 310,
) -> None:
    """Render an Audacity-inspired interactive waveform, color-coded speaker timeline, and audio player."""
    path_obj = Path(audio_path)
    if not path_obj.exists():
        st.warning("Audio file not found for timeline player.")
        return

    mtime = path_obj.stat().st_mtime
    peaks, duration, audio_b64 = get_cached_waveform_and_preview(str(path_obj), mtime)

    seg_payload = [
        {
            "id": s.segment_id,
            "start": float(s.start),
            "end": float(s.end),
            "speaker": s.speaker,
            "text": s.text[:90],
            "is_overlap": bool(s.is_overlap),
            "color": SPEAKER_COLORS.get(s.speaker, "#6B7280"),
        }
        for s in segments
    ]

    peaks_json = json.dumps(peaks)
    segs_json = json.dumps(seg_payload)
    focus_s = "null" if focus_start is None else f"{float(focus_start):.3f}"
    focus_e = "null" if focus_end is None else f"{float(focus_end):.3f}"
    auto_flag = "true" if autoplay_focus else "false"
    duration_fmt = format_timestamp(duration)

    audio_src_html = (
        f'<audio id="gtAudio" preload="auto" src="data:audio/wav;base64,{audio_b64}"></audio>'
        if audio_b64
        else '<div style="color:#B45309;font-size:12px;">Audio exceeds inline preview limit; use segment Play buttons below.</div>'
    )

    html = f"""
    <div id="gtTimelineWrap" style="font-family:Inter,system-ui,-apple-system,sans-serif;background:#0F172A;color:#F8FAFC;border-radius:12px;padding:12px 14px;border:1px solid #1E293B;">
      {audio_src_html}
      <div style="display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;margin-bottom:10px;">
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
          <button id="btnPlayPause" style="background:#2563EB;color:white;border:none;border-radius:8px;padding:6px 14px;font-weight:600;cursor:pointer;">Play / Pause</button>
          <button id="btnReplay" title="Replay the current or last played clip" style="background:#0F766E;color:white;border:none;border-radius:8px;padding:6px 12px;font-weight:600;cursor:pointer;">↻ Replay</button>
          <button id="btnStop" style="background:#334155;color:white;border:none;border-radius:8px;padding:6px 10px;cursor:pointer;">Stop</button>
          <button id="btnBack" style="background:#334155;color:white;border:none;border-radius:8px;padding:6px 10px;cursor:pointer;">-2s</button>
          <button id="btnFwd" style="background:#334155;color:white;border:none;border-radius:8px;padding:6px 10px;cursor:pointer;">+2s</button>
          <label style="font-size:12px;color:#CBD5E1;margin-left:6px;">Speed
            <select id="selSpeed" style="background:#1E293B;color:#F8FAFC;border:1px solid #475569;border-radius:6px;padding:3px 6px;">
              <option value="0.75">0.75x</option>
              <option value="1" selected>1.0x</option>
              <option value="1.25">1.25x</option>
              <option value="1.5">1.5x</option>
            </select>
          </label>
          <label style="font-size:12px;color:#CBD5E1;margin-left:6px;">Jump (s)
            <input id="inpJump" type="number" step="0.1" min="0" max="{duration:.2f}" placeholder="0.0" style="width:72px;background:#1E293B;color:#F8FAFC;border:1px solid #475569;border-radius:6px;padding:3px 6px;" />
            <button id="btnJump" style="background:#475569;color:white;border:none;border-radius:6px;padding:4px 8px;cursor:pointer;">Go</button>
          </label>
        </div>
        <div style="display:flex;align-items:center;gap:12px;font-size:12px;">
          <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;background:{SPEAKER_COLORS[SPEAKER_1]};border-radius:2px;display:inline-block;"></span>Speaker 1</span>
          <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;background:{SPEAKER_COLORS[SPEAKER_2]};border-radius:2px;display:inline-block;"></span>Speaker 2</span>
          <span style="display:inline-flex;align-items:center;gap:4px;"><span style="width:10px;height:10px;background:{SPEAKER_COLORS['Overlap']};border-radius:2px;display:inline-block;"></span>Overlap</span>
          <span id="timeLabel" style="font-family:monospace;font-size:13px;background:#1E293B;padding:4px 8px;border-radius:6px;">00:00.00 / {duration_fmt}</span>
        </div>
      </div>

      <div style="position:relative;overflow-x:auto;border:1px solid #334155;border-radius:8px;background:#020617;">
        <canvas id="waveCanvas" height="190" style="display:block;cursor:pointer;"></canvas>
      </div>

      <div style="display:flex;align-items:center;justify-content:space-between;margin-top:8px;font-size:12px;color:#94A3B8;">
        <div id="hoverInfo">Click anywhere on the waveform to seek, or click a colored speaker block to play that segment.</div>
        <div>Zoom: <input id="zoomRange" type="range" min="1" max="8" step="0.5" value="1" style="vertical-align:middle;" /> <span id="zoomVal">1.0x</span></div>
      </div>
    </div>

    <script>
    (function() {{
      const peaks = {peaks_json};
      const segments = {segs_json};
      const duration = Math.max(0.1, {duration:.3f});
      const focusStart = {focus_s};
      const focusEnd = {focus_e};
      const autoplayFocus = {auto_flag};

      const audio = document.getElementById("gtAudio");
      const canvas = document.getElementById("waveCanvas");
      const ctx = canvas.getContext("2d");
      const btnPlayPause = document.getElementById("btnPlayPause");
      const btnReplay = document.getElementById("btnReplay");
      const btnStop = document.getElementById("btnStop");
      const btnBack = document.getElementById("btnBack");
      const btnFwd = document.getElementById("btnFwd");
      const selSpeed = document.getElementById("selSpeed");
      const inpJump = document.getElementById("inpJump");
      const btnJump = document.getElementById("btnJump");
      const timeLabel = document.getElementById("timeLabel");
      const hoverInfo = document.getElementById("hoverInfo");
      const zoomRange = document.getElementById("zoomRange");
      const zoomVal = document.getElementById("zoomVal");

      let currentTime = focusStart !== null ? focusStart : 0;
      let stopAtTime = focusEnd !== null ? focusEnd : null;
      let lastClipStart = focusStart !== null ? focusStart : 0;
      let lastClipEnd = focusEnd !== null ? focusEnd : null;
      let zoom = 1.0;

      function fmt(sec) {{
        sec = Math.max(0, sec);
        const m = Math.floor(sec / 60);
        const s = (sec % 60).toFixed(2).padStart(5, "0");
        return String(m).padStart(2, "0") + ":" + s;
      }}

      function draw() {{
        const wrapWidth = canvas.parentElement.clientWidth || 820;
        const width = Math.max(wrapWidth, Math.floor(wrapWidth * zoom));
        canvas.width = width;
        const h = canvas.height;
        const rulerH = 22;
        const lane1Y = 26;
        const lane2Y = 50;
        const laneH = 20;
        const waveTop = 78;
        const waveH = h - waveTop - 8;

        ctx.clearRect(0, 0, width, h);
        ctx.fillStyle = "#020617";
        ctx.fillRect(0, 0, width, h);

        // Time ruler
        ctx.fillStyle = "#0F172A";
        ctx.fillRect(0, 0, width, rulerH);
        ctx.strokeStyle = "#334155";
        ctx.fillStyle = "#94A3B8";
        ctx.font = "11px monospace";
        const tickStep = duration / (10 * zoom) > 15 ? 15 : (duration / (10 * zoom) > 5 ? 5 : 1);
        for (let t = 0; t <= duration; t += tickStep) {{
          const x = (t / duration) * width;
          ctx.beginPath();
          ctx.moveTo(x, 0);
          ctx.lineTo(x, rulerH);
          ctx.stroke();
          ctx.fillText(fmt(t), x + 3, 15);
        }}

        // Speaker lanes (Speaker 1 top lane, Speaker 2 bottom lane so overlaps are clearly visible)
        for (const seg of segments) {{
          const x1 = (seg.start / duration) * width;
          const x2 = Math.max(x1 + 3, (seg.end / duration) * width);
          const y = seg.speaker === "{SPEAKER_2}" ? lane2Y : lane1Y;

          // Subtle background tint over waveform
          ctx.fillStyle = seg.is_overlap ? "rgba(124,58,237,0.16)" : (seg.color + "18");
          ctx.fillRect(x1, waveTop, x2 - x1, waveH);

          // Lane pill
          ctx.fillStyle = seg.is_overlap ? "#7C3AED" : seg.color;
          ctx.fillRect(x1, y, x2 - x1, laneH);
          ctx.strokeStyle = "#0F172A";
          ctx.strokeRect(x1, y, x2 - x1, laneH);

          if (x2 - x1 > 42) {{
            ctx.fillStyle = "#FFFFFF";
            ctx.font = "10px sans-serif";
            const label = seg.speaker === "{SPEAKER_1}" ? "S1" : (seg.speaker === "{SPEAKER_2}" ? "S2" : "?");
            ctx.fillText(label + ": " + seg.text.slice(0, 20), x1 + 4, y + 13);
          }}
        }}

        // Active focus window highlight
        if (focusStart !== null && focusEnd !== null && focusEnd > focusStart) {{
          const fx1 = (focusStart / duration) * width;
          const fx2 = (focusEnd / duration) * width;
          ctx.strokeStyle = "#FACC15";
          ctx.lineWidth = 2;
          ctx.strokeRect(fx1, rulerH, Math.max(2, fx2 - fx1), h - rulerH - 2);
          ctx.lineWidth = 1;
        }}

        // Waveform
        const midY = waveTop + waveH / 2;
        ctx.strokeStyle = "#38BDF8";
        ctx.beginPath();
        for (let i = 0; i < peaks.length; i++) {{
          const x = (i / peaks.length) * width;
          const amp = peaks[i] * (waveH * 0.45);
          ctx.moveTo(x, midY - amp);
          ctx.lineTo(x, midY + amp);
        }}
        ctx.stroke();

        // Playhead
        const px = (currentTime / duration) * width;
        ctx.strokeStyle = "#EF4444";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(px, 0);
        ctx.lineTo(px, h);
        ctx.stroke();
        ctx.lineWidth = 1;

        timeLabel.textContent = fmt(currentTime) + " / {duration_fmt}";
      }}

      function seekTo(sec, playNow, endAt) {{
        currentTime = Math.max(0, Math.min(duration, sec));
        stopAtTime = endAt || null;
        if (endAt !== undefined && endAt !== null) {{
          lastClipStart = currentTime;
          lastClipEnd = endAt;
        }}
        if (audio) {{
          audio.currentTime = currentTime;
          if (playNow) {{
            audio.play().catch(() => {{}});
          }}
        }}
        draw();
      }}

      canvas.addEventListener("click", (ev) => {{
        const rect = canvas.getBoundingClientRect();
        const x = ev.clientX - rect.left;
        const y = ev.clientY - rect.top;
        const clickedTime = (x / canvas.width) * duration;

        // Check if user clicked inside a speaker segment lane
        if (y >= 24 && y <= 72) {{
          const hit = segments.find(s => {{
            const laneOk = (s.speaker === "{SPEAKER_2}" && y >= 50) || (s.speaker !== "{SPEAKER_2}" && y < 50);
            return laneOk && clickedTime >= s.start && clickedTime <= s.end;
          }});
          if (hit) {{
            hoverInfo.textContent = `Playing ${{hit.speaker}} [${{fmt(hit.start)}} - ${{fmt(hit.end)}}]: ${{hit.text}}`;
            seekTo(hit.start, true, hit.end);
            return;
          }}
        }}
        seekTo(clickedTime, true, null);
      }});

      canvas.addEventListener("mousemove", (ev) => {{
        const rect = canvas.getBoundingClientRect();
        const x = ev.clientX - rect.left;
        const t = (x / canvas.width) * duration;
        const hit = segments.find(s => t >= s.start && t <= s.end);
        if (hit) {{
          hoverInfo.textContent = `${{fmt(t)}} — ${{hit.speaker}}: "${{hit.text}}"`;
        }} else {{
          hoverInfo.textContent = `Cursor: ${{fmt(t)}}`;
        }}
      }});

      btnPlayPause.addEventListener("click", () => {{
        if (!audio) return;
        stopAtTime = null;
        if (audio.paused) {{
          audio.play().catch(() => {{}});
        }} else {{
          audio.pause();
        }}
      }});

      btnReplay.addEventListener("click", () => {{
        if (!audio) return;
        const rStart = lastClipStart !== null ? lastClipStart : 0;
        const rEnd = lastClipEnd !== null ? lastClipEnd : null;
        hoverInfo.textContent = rEnd !== null
          ? `Replaying clip [${{fmt(rStart)}} - ${{fmt(rEnd)}}]`
          : `Replaying from ${{fmt(rStart)}}`;
        seekTo(rStart, true, rEnd);
      }});

      btnStop.addEventListener("click", () => {{
        if (audio) audio.pause();
        seekTo(0, false, null);
      }});

      btnBack.addEventListener("click", () => seekTo(currentTime - 2, false, null));
      btnFwd.addEventListener("click", () => seekTo(currentTime + 2, false, null));
      btnJump.addEventListener("click", () => {{
        const val = parseFloat(inpJump.value);
        if (!isNaN(val)) {{
          lastClipStart = Math.max(0, Math.min(duration, val));
          lastClipEnd = null;
          seekTo(val, true, null);
        }}
      }});
      selSpeed.addEventListener("change", () => {{
        if (audio) audio.playbackRate = parseFloat(selSpeed.value) || 1.0;
      }});
      zoomRange.addEventListener("input", () => {{
        zoom = parseFloat(zoomRange.value) || 1.0;
        zoomVal.textContent = zoom.toFixed(1) + "x";
        draw();
      }});

      if (audio) {{
        audio.addEventListener("timeupdate", () => {{
          currentTime = audio.currentTime;
          if (stopAtTime !== null && currentTime >= stopAtTime) {{
            audio.pause();
            stopAtTime = null;
          }}
          draw();
        }});
        if (focusStart !== null) {{
          audio.addEventListener("loadedmetadata", () => {{
            seekTo(focusStart, autoplayFocus, focusEnd);
          }}, {{ once: true }});
        }}
      }}

      window.addEventListener("resize", draw);
      draw();
    }})();
    </script>
    """
    components.html(html, height=height, scrolling=False)
