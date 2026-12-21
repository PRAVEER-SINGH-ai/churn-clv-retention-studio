import io
import os
from datetime import datetime
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="Churn & CLV Retention Studio",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PAGES = [
    "Single Customer",
    "Batch Predictor",
    "Model Comparison",
    "Health Check",
]

if "active_page" not in st.session_state:
    st.session_state.active_page = "Home"

if "theme_mode" not in st.session_state:
    st.session_state.theme_mode = "Dark"


def navigate_to(page_name: str) -> None:
    st.session_state.active_page = page_name


def set_theme_mode(mode: str) -> None:
    st.session_state.theme_mode = mode


def render_3d_interactive_background(is_dark: bool) -> None:
    """Renders an animated cyber-grid, code rain, and connected 3D nodes."""
    bg_start = "#010805" if is_dark else "#edf5f2"
    bg_end = "#03120b" if is_dark else "#f8faf8"
    grid_color = "rgba(34, 197, 94, 0.16)" if is_dark else "rgba(22, 111, 95, 0.10)"
    code_color = "rgba(34, 197, 94, 0.54)" if is_dark else "rgba(22, 111, 95, 0.20)"
    node_color = "rgba(34, 211, 110, 0.72)" if is_dark else "rgba(22, 163, 74, 0.52)"
    accent_color = "rgba(34, 239, 123, 0.92)" if is_dark else "rgba(22, 163, 74, 0.64)"
    line_color = "rgba(34, 197, 94, 0.28)" if is_dark else "rgba(22, 111, 95, 0.15)"
    mesh_blue = "rgba(56, 189, 248, 0.38)" if is_dark else "rgba(2, 132, 199, 0.28)"
    vertex_blue = "rgba(56, 189, 248, 0.96)" if is_dark else "rgba(2, 132, 199, 0.90)"

    html_code = f"""
    <div id="bg-3d-wrap" style="position:fixed;inset:0;width:100vw;height:100vh;z-index:-1;pointer-events:none;overflow:hidden;background:linear-gradient(160deg,{bg_start} 0%,{bg_end} 100%);">
      <canvas id="bg-3d-canvas" style="display:block;width:100%;height:100%;"></canvas>
    </div>
    <script>
    (function() {{
      const parentWin = window.parent || window;
      const doc = parentWin.document;
      let wrap = doc.getElementById("bg-3d-wrap");
      if (!wrap) {{
        wrap = doc.createElement("div");
        wrap.id = "bg-3d-wrap";
        wrap.style.cssText = "position:fixed;inset:0;width:100vw;height:100vh;z-index:0;pointer-events:none;overflow:hidden;";
        const canvas = doc.createElement("canvas");
        canvas.id = "bg-3d-canvas";
        canvas.style.cssText = "display:block;width:100%;height:100%;pointer-events:none;";
        wrap.appendChild(canvas);
        doc.body.prepend(wrap);
      }}
      wrap.style.background = "linear-gradient(160deg,{bg_start} 0%,{bg_end} 100%)";

      const canvas = doc.getElementById("bg-3d-canvas");
      const ctx = canvas.getContext("2d");
      let width = canvas.width = parentWin.innerWidth;
      let height = canvas.height = parentWin.innerHeight;

      const pointer = {{ x: width * 0.5, y: height * 0.5, active: false, pulse: 0 }};
      const NUM_POINTS = 84;
      const FOV = 420;
      const points = [];
      const cubeVertices = [
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]
      ];
      const cubeEdges = [
        [0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7], [0, 2], [4, 6], [1, 3], [5, 7]
      ];
      const polyhedra = Array.from({{ length: 12 }}, (_, i) => ({{
        x: Math.random(),
        y: Math.random(),
        size: 28 + Math.random() * 54,
        phase: Math.random() * Math.PI * 2,
        blue: i % 4 === 0
      }}));
      let matrixColumns = [];

      for (let i = 0; i < NUM_POINTS; i++) {{
        points.push({{
          x: (Math.random() - 0.5) * 950,
          y: (Math.random() - 0.5) * 650,
          z: Math.random() * 750 + 60,
          vx: (Math.random() - 0.5) * 0.45,
          vy: (Math.random() - 0.5) * 0.45,
          vz: (Math.random() - 0.5) * 0.65,
          r: Math.random() * 2.4 + 1.4,
          alt: i % 3 === 0
        }});
      }}

      function onResize() {{
        width = canvas.width = parentWin.innerWidth;
        height = canvas.height = parentWin.innerHeight;
        matrixColumns = Array.from({{ length: Math.ceil(width / 42) }}, () => ({{
          x: Math.random() * width,
          speed: 0.6 + Math.random() * 0.4,
          offset: Math.random() * height,
          length: 8 + Math.floor(Math.random() * 18)
        }}));
      }}

      onResize();

      function onMove(e) {{
        pointer.x = e.clientX;
        pointer.y = e.clientY;
        pointer.active = true;
      }}

      function onTouch(e) {{
        if (e.touches && e.touches.length > 0) {{
          pointer.x = e.touches[0].clientX;
          pointer.y = e.touches[0].clientY;
          pointer.active = true;
          pointer.pulse = 1.0;
        }}
      }}

      function onDown(e) {{
        pointer.x = e.clientX;
        pointer.y = e.clientY;
        pointer.active = true;
        pointer.pulse = 1.0;
      }}

      parentWin.removeEventListener("resize", parentWin.__bg3dResize);
      parentWin.removeEventListener("pointermove", parentWin.__bg3dMove);
      parentWin.removeEventListener("pointerdown", parentWin.__bg3dDown);
      parentWin.removeEventListener("touchstart", parentWin.__bg3dTouch);
      parentWin.removeEventListener("touchmove", parentWin.__bg3dTouch);

      parentWin.__bg3dResize = onResize;
      parentWin.__bg3dMove = onMove;
      parentWin.__bg3dDown = onDown;
      parentWin.__bg3dTouch = onTouch;

      parentWin.addEventListener("resize", onResize);
      parentWin.addEventListener("pointermove", onMove, {{ passive: true }});
      parentWin.addEventListener("pointerdown", onDown, {{ passive: true }});
      parentWin.addEventListener("touchstart", onTouch, {{ passive: true }});
      parentWin.addEventListener("touchmove", onTouch, {{ passive: true }});

      if (parentWin.__bg3dAnimId) {{
        parentWin.cancelAnimationFrame(parentWin.__bg3dAnimId);
      }}

      let angleY = 0;
      function draw(time = 0) {{
        ctx.clearRect(0, 0, width, height);
        const horizon = height * 0.48;
        ctx.strokeStyle = "{grid_color}";
        ctx.lineWidth = 1;
        for (let i = -10; i <= 10; i++) {{
          ctx.beginPath();
          ctx.moveTo(width * 0.5, horizon);
          ctx.lineTo(width * 0.5 + i * width * 0.11, height);
          ctx.stroke();
        }}
        for (let i = 1; i <= 18; i++) {{
          const progress = i / 18;
          const y = horizon + Math.pow(progress, 1.75) * (height - horizon);
          ctx.beginPath();
          ctx.moveTo(0, y);
          ctx.lineTo(width, y);
          ctx.stroke();
        }}

        const glyphs = "01ABCDEF{{}}[]<>/\\\\*#$%";
        ctx.font = "14px monospace";
        for (const column of matrixColumns) {{
          const streamHeight = column.length * 20;
          const startY = ((column.offset + time * column.speed * 0.1) % (height + streamHeight)) - streamHeight;
          for (let i = 0; i < column.length; i++) {{
            const y = startY + i * 20;
            if (y < 0 || y > height) continue;
            ctx.globalAlpha = i === column.length - 1 ? 0.88 : 0.30 + (i / column.length) * 0.30;
            ctx.fillStyle = i === column.length - 1 ? "{accent_color}" : "{code_color}";
            const glyph = glyphs[Math.floor((column.offset / 20 + i + Math.floor(time / 180)) % glyphs.length)];
            ctx.fillText(glyph, column.x, y);
          }}
        }}
        ctx.globalAlpha = 1;

        for (const shape of polyhedra) {{
          const rotation = time * 0.00022 + shape.phase;
          const verts = cubeVertices.map(([x, y, z]) => {{
            const rotatedX = x * Math.cos(rotation) - z * Math.sin(rotation);
            const rotatedZ = x * Math.sin(rotation) + z * Math.cos(rotation);
            const rotatedY = y * Math.cos(rotation * 0.72) - rotatedZ * Math.sin(rotation * 0.72);
            const depth = y * Math.sin(rotation * 0.72) + rotatedZ * Math.cos(rotation * 0.72);
            const scale = shape.size / (1.7 + depth * 0.16);
            return {{
              x: shape.x * width + rotatedX * scale,
              y: shape.y * height + rotatedY * scale,
              depth
            }};
          }});
          ctx.strokeStyle = shape.blue ? "{mesh_blue}" : "{line_color}";
          ctx.lineWidth = 1.5;
          for (const [from, to] of cubeEdges) {{
            ctx.globalAlpha = 0.30 + Math.max(verts[from].depth, verts[to].depth) * 0.16;
            ctx.beginPath();
            ctx.moveTo(verts[from].x, verts[from].y);
            ctx.lineTo(verts[to].x, verts[to].y);
            ctx.stroke();
          }}
          for (const vertex of verts) {{
            ctx.globalAlpha = 0.75;
            ctx.fillStyle = "{vertex_blue}";
            ctx.beginPath();
            ctx.arc(vertex.x, vertex.y, 1.6, 0, Math.PI * 2);
            ctx.fill();
          }}
        }}

        const tiltX = ((pointer.y - height * 0.5) / Math.max(height, 1)) * 0.35;
        const driftY = ((pointer.x - width * 0.5) / Math.max(width, 1)) * 0.35;
        angleY += 0.0022;
        pointer.pulse *= 0.94;

        const projected = [];
        for (let i = 0; i < points.length; i++) {{
          const p = points[i];
          p.x += p.vx;
          p.y += p.vy;
          p.z += p.vz;

          if (p.x > 520) p.x = -520;
          if (p.x < -520) p.x = 520;
          if (p.y > 380) p.y = -380;
          if (p.y < -380) p.y = 380;
          if (p.z > 820) p.z = 80;
          if (p.z < 60) p.z = 800;

          const rotAngle = angleY + driftY;
          const cosA = Math.cos(rotAngle);
          const sinA = Math.sin(rotAngle);
          const rx = p.x * cosA - (p.z - 420) * sinA;
          const rz = p.x * sinA + (p.z - 420) * cosA + 420;
          const ry = p.y + tiltX * (rz - 420) * 0.35;

          const scale = FOV / Math.max(rz, 40);
          const sx = width * 0.5 + rx * scale;
          const sy = height * 0.5 + ry * scale;

          // Interactive pull/repulsion near cursor or touch
          const dx = sx - pointer.x;
          const dy = sy - pointer.y;
          const dist = Math.hypot(dx, dy);
          const radius = 175 + pointer.pulse * 85;
          let ox = sx;
          let oy = sy;
          if (dist < radius && dist > 1) {{
            const force = ((radius - dist) / radius) * (16 + pointer.pulse * 22);
            ox += (dx / dist) * force;
            oy += (dy / dist) * force;
          }}

          projected.push({{ x: ox, y: oy, scale: scale, r: p.r, alt: p.alt }});
        }}

        // Connect nearby projected nodes in 3D space
        ctx.strokeStyle = "{line_color}";
        ctx.lineWidth = 1;
        for (let i = 0; i < projected.length; i++) {{
          for (let j = i + 1; j < projected.length; j++) {{
            const d = Math.hypot(projected[i].x - projected[j].x, projected[i].y - projected[j].y);
            if (d < 115) {{
              ctx.globalAlpha = Math.max(0, 1 - d / 115) * 0.75;
              ctx.beginPath();
              ctx.moveTo(projected[i].x, projected[i].y);
              ctx.lineTo(projected[j].x, projected[j].y);
              ctx.stroke();
            }}
          }}
        }}

        // Draw 3D nodes
        for (let i = 0; i < projected.length; i++) {{
          const pt = projected[i];
          ctx.globalAlpha = Math.min(1, Math.max(0.25, pt.scale * 0.85));
          ctx.fillStyle = pt.alt ? "{accent_color}" : "{node_color}";
          ctx.beginPath();
          ctx.arc(pt.x, pt.y, Math.min(1.8, Math.max(0.9, pt.r * pt.scale * 0.34)), 0, Math.PI * 2);
          ctx.fill();
        }}

        if (pointer.active && pointer.pulse > 0.03) {{
          ctx.globalAlpha = pointer.pulse * 0.45;
          ctx.strokeStyle = "{accent_color}";
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.arc(pointer.x, pointer.y, (1 - pointer.pulse) * 90 + 14, 0, Math.PI * 2);
          ctx.stroke();
        }}

        ctx.globalAlpha = 1;
        parentWin.__bg3dAnimId = parentWin.requestAnimationFrame(draw);
      }}

      draw();
    }})();
    </script>
    """
    st.iframe(html_code, width="stretch", height=1)




def render_home_moving_logo(is_dark: bool) -> None:
    """Renders a 3D shield that crosses the Home header and briefly pauses at center."""
    widget_html = f"""
    <style>
      html, body {{
        margin: 0 !important;
        padding: 0 !important;
        overflow: hidden !important;
        background: transparent !important;
      }}
    </style>
    <div style="width:100%;height:188px;margin:0;padding:0;overflow:hidden;">
      <canvas id="logo-3d-emblem" style="display:block;width:100%;height:188px;"></canvas>
    </div>
    <script>
    (function() {{
      const canvas = document.getElementById("logo-3d-emblem");
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      const h = 188;
      let w = 0;
      let cx = 0;
      const cy = 78;
      let pixelRatio = 1;

      function resize() {{
        const bounds = canvas.getBoundingClientRect();
        w = bounds.width || window.innerWidth;
        pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
        canvas.width = Math.floor(w * pixelRatio);
        canvas.height = Math.floor(h * pixelRatio);
        ctx.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
      }}

      window.addEventListener("resize", resize);
      resize();

      function shieldPath(scaleX, scaleY, offsetY) {{
        ctx.beginPath();
        ctx.moveTo(cx, cy - 64 * scaleY + offsetY);
        ctx.lineTo(cx + 51 * scaleX, cy - 41 * scaleY + offsetY);
        ctx.lineTo(cx + 47 * scaleX, cy + 11 * scaleY + offsetY);
        ctx.quadraticCurveTo(cx + 39 * scaleX, cy + 51 * scaleY + offsetY, cx, cy + 68 * scaleY + offsetY);
        ctx.quadraticCurveTo(cx - 39 * scaleX, cy + 51 * scaleY + offsetY, cx - 47 * scaleX, cy + 11 * scaleY + offsetY);
        ctx.lineTo(cx - 51 * scaleX, cy - 41 * scaleY + offsetY);
        ctx.closePath();
      }}

      let t = 0;
      function frame(timestamp) {{
        t += 0.025;
        ctx.clearRect(0, 0, w, h);

        const travelDuration = 6200;
        const centerPause = 360;
        const cycleTime = timestamp % (travelDuration + centerPause);
        let progress;
        let centerOscillation = 0;
        if (cycleTime < travelDuration / 2) {{
          progress = cycleTime / travelDuration;
        }} else if (cycleTime < travelDuration / 2 + centerPause) {{
          progress = 0.5;
          centerOscillation = Math.sin(
            ((cycleTime - travelDuration / 2) / centerPause) * Math.PI * 2
          );
        }} else {{
          progress = (cycleTime - centerPause) / travelDuration;
        }}
        cx = -116 + progress * (w + 232);

        const centerEnvelope = Math.exp(-Math.pow((progress - 0.5) / 0.14, 2));
        const depthScale =
          0.78 + 0.22 * Math.sin(progress * Math.PI) + centerEnvelope * 0.16 * centerOscillation;
        const floatY = Math.sin(t * 1.4) * 3.5 + centerEnvelope * centerOscillation * 9;
        const rotScaleX = Math.cos(t * 0.9) * 0.14 + 0.92 + centerEnvelope * centerOscillation * 0.06;

        ctx.save();
        ctx.translate(cx, cy + floatY);
        ctx.scale(depthScale, depthScale);
        ctx.translate(-cx, -(cy + floatY));

        const halo = ctx.createRadialGradient(cx, cy, 8, cx, cy, 118);
        halo.addColorStop(0, "{'rgba(34, 197, 94, 0.25)' if is_dark else 'rgba(34, 197, 94, 0.14)'}");
        halo.addColorStop(1, "rgba(34, 197, 94, 0)");
        ctx.fillStyle = halo;
        ctx.fillRect(cx - 118, cy - 118, 236, 236);

        ctx.save();
        ctx.translate(cx, cy + floatY);
        ctx.rotate(-0.34);
        ctx.strokeStyle = "rgba(34, 197, 94, 0.58)";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.ellipse(0, 0, 90, 32, 0, 0, Math.PI * 2);
        ctx.stroke();

        const a1 = t * 1.6;
        const d1x = Math.cos(a1) * 90;
        const d1y = Math.sin(a1) * 32;
        ctx.fillStyle = "#38bdf8";
        ctx.shadowColor = "#0ea5e9";
        ctx.shadowBlur = 12;
        ctx.beginPath();
        ctx.arc(d1x, d1y, 4.8, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();

        ctx.save();
        const metalGrad = ctx.createLinearGradient(cx - 52, cy - 64, cx + 52, cy + 68);
        metalGrad.addColorStop(0, "#bbf7d0");
        metalGrad.addColorStop(0.5, "#166534");
        metalGrad.addColorStop(1, "#052e16");
        shieldPath(rotScaleX, 1, floatY);
        ctx.fillStyle = metalGrad;
        ctx.shadowColor = "rgba(34, 197, 94, 0.48)";
        ctx.shadowBlur = 16;
        ctx.fill();
        ctx.lineWidth = 2.2;
        ctx.strokeStyle = "#4ade80";
        ctx.stroke();
        ctx.restore();

        ctx.save();
        const glassGrad = ctx.createLinearGradient(cx - 38, cy - 48, cx + 38, cy + 52);
        glassGrad.addColorStop(0, "rgba(74, 222, 128, 0.45)");
        glassGrad.addColorStop(0.6, "rgba(34, 197, 94, 0.38)");
        glassGrad.addColorStop(1, "rgba(56, 189, 248, 0.42)");
        shieldPath(rotScaleX * 0.78, 0.78, floatY + 2);
        ctx.fillStyle = glassGrad;
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#86efac";
        ctx.stroke();
        ctx.restore();

        ctx.save();
        const arrowGrad = ctx.createLinearGradient(cx - 54, cy + 34, cx + 58, cy - 45);
        arrowGrad.addColorStop(0, "#22c55e");
        arrowGrad.addColorStop(0.6, "#38bdf8");
        arrowGrad.addColorStop(1, "#dcfce7");
        ctx.strokeStyle = arrowGrad;
        ctx.lineWidth = 6;
        ctx.lineCap = "round";
        ctx.shadowColor = "#22c55e";
        ctx.shadowBlur = 14;

        ctx.beginPath();
        ctx.moveTo(cx - 52, cy + 32 + floatY);
        ctx.quadraticCurveTo(cx + 4, cy + 20 + floatY, cx + 48, cy - 39 + floatY);
        ctx.stroke();

        ctx.fillStyle = arrowGrad;
        ctx.beginPath();
        ctx.moveTo(cx + 60, cy - 50 + floatY);
        ctx.lineTo(cx + 32, cy - 42 + floatY);
        ctx.lineTo(cx + 49, cy - 24 + floatY);
        ctx.closePath();
        ctx.fill();
        ctx.restore();

        ctx.save();
        ctx.translate(cx, cy + floatY);
        ctx.rotate(0.38);
        ctx.strokeStyle = "rgba(34, 197, 94, 0.48)";
        ctx.lineWidth = 1.6;
        ctx.setLineDash([5, 5]);
        ctx.beginPath();
        ctx.ellipse(0, 0, 82, 26, 0, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);

        const a2 = -t * 1.3 + 1.4;
        const d2x = Math.cos(a2) * 82;
        const d2y = Math.sin(a2) * 26;
        ctx.fillStyle = "#38bdf8";
        ctx.shadowColor = "#0ea5e9";
        ctx.shadowBlur = 12;
        ctx.beginPath();
        ctx.arc(d2x, d2y, 4.3, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();

        ctx.restore();
        requestAnimationFrame(frame);
      }}
      frame(0);
    }})();
    </script>
    """
    st.iframe(
        widget_html,
        height=188,
        alt="Retention Studio moving 3D shield and retention arrow emblem",
    )


    




is_dark = st.session_state.theme_mode == "Dark"
render_3d_interactive_background(is_dark)

text_primary = "#f8fafc" if is_dark else "#0f172a"
text_muted = "#86a994" if is_dark else "#475569"
hero_title_color = "#4ade80" if is_dark else "#0f172a"
card_bg = "rgba(2, 18, 10, 0.82)" if is_dark else "rgba(255, 255, 255, 0.82)"
card_border = "rgba(34, 197, 94, 0.30)" if is_dark else "rgba(15, 23, 42, 0.14)"

st.markdown(
    f"""
    <style>
        [data-testid="stDeployButton"],
        [data-testid="stToolbarActionButton"],
        [data-testid="stAppDeployButton"],
        .stDeployButton,
        .stAppDeployButton,
        [data-testid="stMainMenu"],
        [data-testid="stToolbar"],
        #MainMenu {{
            display: none !important;
            visibility: hidden !important;
        }}
        .stApp {{
            background: transparent !important;
            color: {text_primary};
        }}
        [data-testid="stHeader"] {{
            background: transparent !important;
        }}
        [data-testid="stSidebar"] {{
            background: {card_bg};
            backdrop-filter: blur(12px);
            border-right: 1px solid {card_border};
        }}
        .hero-card {{
            background: {card_bg};
            backdrop-filter: blur(12px);
            border: 1px solid {card_border};
            border-radius: 18px;
            padding: 26px 30px;
            margin-bottom: 18px;
            box-shadow: 0 0 28px rgba(34, 197, 94, 0.10), 0 14px 36px rgba(0, 0, 0, 0.24);
        }}
        .hero-title {{
            font-size: 2.05rem;
            font-weight: 800;
            line-height: 1.15;
            margin: 0 0 8px 0;
            color: {hero_title_color};
        }}
        .hero-sub {{
            color: {text_muted};
            font-size: 1.0rem;
            margin: 0;
        }}
        .st-key-single_customer_form_shell {{
            background: {card_bg};
            border: 1px solid {card_border};
            border-radius: 14px;
            padding: 16px 18px 8px;
            box-shadow: inset 0 0 24px rgba(34, 197, 94, 0.05), 0 0 22px rgba(34, 197, 94, 0.07);
        }}
        .st-key-single_customer_form_shell h4 {{
            color: {hero_title_color};
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
            letter-spacing: 0.025em;
            border-bottom: 1px solid rgba(34, 197, 94, 0.22);
            padding-bottom: 0.4rem;
        }}
        .form-system-tag {{
            display: flex;
            align-items: center;
            gap: 0.55rem;
            margin-bottom: 0.4rem;
            color: #86efac;
            font: 600 0.72rem ui-monospace, SFMono-Regular, Menlo, monospace;
            letter-spacing: 0.09em;
            text-transform: uppercase;
        }}
        .form-system-tag::before {{
            content: "";
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #4ade80;
            box-shadow: 0 0 10px rgba(74, 222, 128, 0.75);
        }}
        .highlight-box {{
            background: {card_bg};
            backdrop-filter: blur(10px);
            border: 1px solid {card_border};
            border-left: 4px solid #22c55e;
            border-radius: 14px;
            padding: 16px 18px;
            height: 100%;
        }}
        .highlight-box.alert {{
            border-left-color: #f43f5e;
        }}
        .highlight-box.success {{
            border-left-color: #10b981;
        }}
        .highlight-label {{
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {text_muted};
            margin-bottom: 6px;
        }}
        .highlight-value {{
            font-size: 1.4rem;
            font-weight: 800;
            color: {text_primary};
            margin-bottom: 6px;
        }}
        .highlight-meta {{
            font-size: 0.88rem;
            color: {text_primary};
        }}
        div.stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #047857 0%, #16a34a 100%);
            color: #ffffff;
            border: none;
            border-radius: 10px;
            font-weight: 600;
            box-shadow: 0 0 16px rgba(34, 197, 94, 0.22);
        }}
        div.stButton > button {{
            border-radius: 10px;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


def api_get(path: str, timeout: int = 15) -> tuple[bool, int | None, Any]:
    try:
        resp = requests.get(f"{API_BASE_URL}{path}", timeout=timeout)
        try:
            payload = resp.json()
        except ValueError:
            payload = {"detail": resp.text}
        return resp.ok, resp.status_code, payload
    except requests.RequestException as exc:
        return False, None, {"message": f"Cannot reach backend API at {API_BASE_URL}: {exc}"}


def api_post_json(path: str, data: Dict[str, Any], timeout: int = 30) -> tuple[bool, int | None, Any]:
    try:
        resp = requests.post(f"{API_BASE_URL}{path}", json=data, timeout=timeout)
        try:
            payload = resp.json()
        except ValueError:
            payload = {"detail": resp.text}
        return resp.ok, resp.status_code, payload
    except requests.RequestException as exc:
        return False, None, {"message": f"Cannot reach backend API at {API_BASE_URL}: {exc}"}


def api_post_csv(
    path: str, filename: str, file_bytes: bytes, model_tier: str, timeout: int = 60
) -> tuple[bool, int | None, Any]:
    try:
        files = {"file": (filename, io.BytesIO(file_bytes), "text/csv")}
        params = {"model_tier": model_tier}
        resp = requests.post(f"{API_BASE_URL}{path}", files=files, params=params, timeout=timeout)
        try:
            payload = resp.json()
        except ValueError:
            payload = {"detail": resp.text}
        return resp.ok, resp.status_code, payload
    except requests.RequestException as exc:
        return False, None, {"message": f"Cannot reach backend API at {API_BASE_URL}: {exc}"}


def render_error_box(status_code: int | None, payload: Any) -> None:
    prefix = f"Error ({status_code})" if status_code else "Connection Error"
    if isinstance(payload, dict):
        detail = payload.get("detail", payload)
        if isinstance(detail, dict):
            msg = detail.get("message") or str(detail)
            missing = detail.get("missing_fields")
            st.error(f"**{prefix}:** {msg}")
            if missing:
                st.warning("Missing required columns: " + ", ".join(f"`{c}`" for c in missing))
            return
        st.error(f"**{prefix}:** {detail}")
    else:
        st.error(f"**{prefix}:** {payload}")


def style_plotly(fig: go.Figure, height: int = 310, title: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        title=title,
        paper_bgcolor="rgba(15, 23, 42, 0.55)" if is_dark else "rgba(255, 255, 255, 0.78)",
        plot_bgcolor="rgba(15, 23, 42, 0.35)" if is_dark else "rgba(248, 250, 252, 0.75)",
        font=dict(color="#e2e8f0" if is_dark else "#0f172a"),
        margin=dict(l=24, r=24, t=46 if title else 24, b=24),
    )
    return fig


def build_batch_pdf_bytes(batch_data: Dict[str, Any], model_tier: str) -> bytes | None:
    """Generates a structured PDF report of the batch prediction response using reportlab."""
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    except ImportError:
        return None

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Batch Churn & CLV Retention Report", styles["Title"]))
    story.append(
        Paragraph(
            f"Model Tier: <b>{model_tier}</b> &nbsp;|&nbsp; Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            styles["Normal"],
        )
    )
    story.append(Spacer(1, 14))

    summary = batch_data.get("portfolio_summary", {})
    story.append(Paragraph("Portfolio Summary", styles["Heading2"]))
    summary_rows = [
        ["Metric", "Value"],
        ["Total Customers Evaluated", str(summary.get("total_customers_evaluated", 0))],
        ["Predicted Churners", str(summary.get("predicted_churners_count", 0))],
        ["Overall Churn Rate (%)", f"{summary.get('overall_churn_rate_pct', 0)}%"],
        ["Total Portfolio CLV ($)", f"{float(summary.get('total_portfolio_clv', 0)):,.2f}"],
        ["Total CLV at Risk ($)", f"{float(summary.get('total_clv_at_risk', 0)):,.2f}"],
        ["Customers Justified for Outreach", str(summary.get("customers_justified_for_outreach", 0))],
        ["Total Intervention Cost ($)", f"{float(summary.get('total_intervention_cost', 0)):,.2f}"],
        ["Total Expected Retained Value ($)", f"{float(summary.get('total_expected_retained_value', 0)):,.2f}"],
        ["Total Expected Net Benefit ($)", f"{float(summary.get('total_expected_net_benefit', 0)):,.2f}"],
    ]
    t_summary = Table(summary_rows, colWidths=[280, 200])
    t_summary.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(t_summary)
    story.append(Spacer(1, 16))

    quads = batch_data.get("quadrant_breakdown", [])
    story.append(Paragraph("Quadrant Breakdown", styles["Heading2"]))
    quad_rows = [["Quadrant", "Customers", "Avg Churn", "Total CLV ($)", "Cost ($)", "Net Benefit ($)"]]
    for q in quads:
        quad_rows.append(
            [
                str(q.get("segment_quadrant", "")),
                str(q.get("customer_count", 0)),
                f"{float(q.get('avg_churn_probability', 0)):.3f}",
                f"{float(q.get('total_clv', 0)):,.2f}",
                f"{float(q.get('total_intervention_cost', 0)):,.2f}",
                f"{float(q.get('expected_net_benefit', 0)):,.2f}",
            ]
        )
    t_quad = Table(quad_rows, colWidths=[150, 58, 62, 72, 62, 76])
    t_quad.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F766E")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(t_quad)
    story.append(Spacer(1, 16))

    customers = batch_data.get("customers", [])
    story.append(Paragraph(f"Customer Predictions ({len(customers)} rows)", styles["Heading2"]))
    cust_rows = [["Customer ID", "Churn Prob", "Will Churn", "Est. CLV ($)", "Quadrant", "Net Benefit ($)"]]
    for c in customers:
        cust_rows.append(
            [
                str(c.get("customer_id", "")),
                f"{float(c.get('churn_probability', 0)):.3f}",
                str(c.get("will_churn", "")),
                f"{float(c.get('estimated_clv', 0)):,.2f}",
                str(c.get("segment_quadrant", "")),
                f"{float(c.get('expected_net_benefit', 0)):,.2f}",
            ]
        )
    t_cust = Table(cust_rows, colWidths=[85, 62, 58, 72, 130, 75], repeatRows=1)
    t_cust.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.lightgrey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(t_cust)

    doc.build(story)
    return buf.getvalue()


def render_on_page_feature_selector() -> None:
    """Renders the 4 feature selection buttons directly on the page."""
    st.markdown("### Select a Feature")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.button(
            "👤 Single Customer",
            key="feat_btn_single",
            type="primary" if st.session_state.active_page == "Single Customer" else "secondary",
            use_container_width=True,
            on_click=navigate_to,
            args=("Single Customer",),
        )
    with c2:
        st.button(
            "📂 Batch Predictor",
            key="feat_btn_batch",
            type="primary" if st.session_state.active_page == "Batch Predictor" else "secondary",
            use_container_width=True,
            on_click=navigate_to,
            args=("Batch Predictor",),
        )
    with c3:
        st.button(
            "⚖️ Model Comparison",
            key="feat_btn_compare",
            type="primary" if st.session_state.active_page == "Model Comparison" else "secondary",
            use_container_width=True,
            on_click=navigate_to,
            args=("Model Comparison",),
        )
    with c4:
        st.button(
            "🩺 Health Check",
            key="feat_btn_health",
            type="primary" if st.session_state.active_page == "Health Check" else "secondary",
            use_container_width=True,
            on_click=navigate_to,
            args=("Health Check",),
        )


page = st.session_state.active_page


# ---------------- 1. HOME PAGE ----------------
if page == "Home":
    # Top-right Light / Dark toggle on Home only
    top_spacer, theme_col_dark, theme_col_light = st.columns([8, 1, 1])
    with theme_col_dark:
        st.button(
            "🌙 Dark",
            key="top_right_dark",
            type="primary" if is_dark else "secondary",
            use_container_width=True,
            on_click=set_theme_mode,
            args=("Dark",),
        )
    with theme_col_light:
        st.button(
            "☀️ Light",
            key="top_right_light",
            type="primary" if not is_dark else "secondary",
            use_container_width=True,
            on_click=set_theme_mode,
            args=("Light",),
        )

      # Call it right here so it appears big & centered at the top of Home
    render_home_moving_logo(is_dark)

    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">Customer Churn &amp; CLV Retention Intelligence</div>
            <p class="hero-sub">
                Interactive 3D retention studio — move or touch anywhere on the screen to shift the background,
                and pick one of the four workflows below.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_on_page_feature_selector()

    st.divider()
    s1, s2 = st.columns(2)
    with s1:
        with st.container(border=True):
            st.subheader("1. Single Customer")
            st.write("Score a single customer profile with `baseline` or `advanced` and view churn, CLV, and action ROI.")
        with st.container(border=True):
            st.subheader("3. Model Comparison")
            st.write("Compare `baseline` and `advanced` parameters, shared values, and metrics with an interactive bar chart.")
    with s2:
        with st.container(border=True):
            st.subheader("2. Batch Predictor")
            st.write("Upload a CSV with the 19 required columns, explore portfolio charts & customer rows, and export as PDF.")
        with st.container(border=True):
            st.subheader("4. Health Check")
            st.write("Verify live API readiness, loaded pipelines, and default model configuration.")


# ---------------- 2. SINGLE CUSTOMER PAGE ----------------
elif page == "Single Customer":
    st.button("← Back to Home", key="back_home_single", on_click=navigate_to, args=("Home",))
    render_on_page_feature_selector()
    st.divider()

    st.title("👤 Single Customer Churn & Retention Analysis")
    st.caption("Complete the customer profile and model tier to inspect churn risk, CLV, and retention economics.")

    single_customer_form_shell = st.container(key="single_customer_form_shell")
    single_customer_form_shell.markdown(
        '<div class="form-system-tag">CUSTOMER PROFILE / INPUT TERMINAL</div>',
        unsafe_allow_html=True,
    )
    with single_customer_form_shell.form("single_customer_form"):
        top_a, top_b = st.columns(2)
        with top_a:
            customer_id = st.text_input("Customer ID", value="CUST-1042")
        with top_b:
            model_tier = st.selectbox("Model Tier", options=["advanced", "baseline"], index=0)

        st.markdown("#### Demographics & Household")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            gender = st.selectbox("Gender", ["Male", "Female"])
        with c2:
            senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
        with c3:
            partner = st.selectbox("Partner", ["Yes", "No"])
        with c4:
            dependents = st.selectbox("Dependents", ["No", "Yes"])

        st.markdown("#### Contract, Tenure & Billing")
        b1, b2, b3, b4, b5 = st.columns(5)
        with b1:
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=12, step=1)
        with b2:
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        with b3:
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        with b4:
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
        with b5:
            monthly_charges = st.number_input("Monthly Charges ($)", min_value=0.0, value=85.0, step=0.5)

        total_charges_col1, total_charges_col2 = st.columns([1, 2])
        with total_charges_col1:
            leave_total_blank = st.checkbox("Leave TotalCharges blank / None (new customer)", value=False)
        with total_charges_col2:
            total_charges_val = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                value=float(tenure * monthly_charges),
                step=1.0,
                disabled=leave_total_blank,
            )

        st.markdown("#### Phone & Internet Services")
        s1, s2, s3 = st.columns(3)
        with s1:
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        with s2:
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        with s3:
            internet_service = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])

        st.markdown("#### Internet Add-on Services")
        a1, a2, a3 = st.columns(3)
        with a1:
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        with a2:
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        with a3:
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

        submitted = st.form_submit_button("Predict Customer Churn & CLV", type="primary", use_container_width=True)

    if submitted:
        payload = {
            "customerID": customer_id.strip() or "CUST-1042",
            "model_tier": model_tier,
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": int(tenure),
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": float(monthly_charges),
            "TotalCharges": None if leave_total_blank else float(total_charges_val),
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
        }

        with st.spinner("Scoring customer profile..."):
            ok, status_code, res = api_post_json("/predict", payload)

        if not ok:
            render_error_box(status_code, res)
        else:
            st.session_state["last_single_prediction"] = res

    if "last_single_prediction" in st.session_state:
        res = st.session_state["last_single_prediction"]
        churn = res.get("churn_assessment", {})
        value = res.get("value_assessment", {})
        seg = res.get("segmentation_and_action", {})

        churn_prob = float(churn.get("churn_probability", 0.0))
        threshold = float(churn.get("decision_threshold", 0.5))
        will_churn = str(churn.get("will_churn", "No"))
        risk_tier = str(churn.get("risk_tier", "Low-Risk"))

        monthly_rev = float(value.get("monthly_revenue", 0.0))
        monthly_contrib = float(value.get("monthly_contribution", 0.0))
        horizon_m = int(value.get("clv_horizon_months", 24))
        est_clv = float(value.get("estimated_clv", 0.0))
        value_tier = str(value.get("value_tier", "Low-Value"))

        quadrant = str(seg.get("segment_quadrant", "N/A"))
        action = str(seg.get("recommended_action", "N/A"))
        cost = float(seg.get("intervention_cost", 0.0))
        save_rate = float(seg.get("assumed_save_rate", 0.0))
        retained_val = float(seg.get("expected_retained_value", 0.0))
        net_benefit = float(seg.get("expected_net_benefit", 0.0))
        justified = str(seg.get("is_economically_justified", "No"))

        st.divider()
        st.subheader(f"Decision Output — `{res.get('customer_id', 'CUST')}` · Model: `{res.get('model_used', '')}`")

        h1, h2, h3 = st.columns(3)
        with h1:
            box_cls = "alert" if will_churn == "Yes" else "success"
            st.markdown(
                f"""
                <div class="highlight-box {box_cls}">
                    <div class="highlight-label">Segment Quadrant &amp; Churn Call</div>
                    <div class="highlight-value">{quadrant}</div>
                    <div class="highlight-meta">
                        Will Churn: <b>{will_churn}</b> ({churn_prob * 100:.1f}% vs. {threshold * 100:.1f}% threshold) · <b>{risk_tier}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with h2:
            st.markdown(
                f"""
                <div class="highlight-box">
                    <div class="highlight-label">Recommended Retention Action</div>
                    <div class="highlight-value">{action}</div>
                    <div class="highlight-meta">
                        Economically Justified: <b>{justified}</b> · Assumed Save Rate: <b>{save_rate * 100:.1f}%</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with h3:
            net_cls = "success" if net_benefit > 0 else "alert"
            st.markdown(
                f"""
                <div class="highlight-box {net_cls}">
                    <div class="highlight-label">Expected Net Benefit</div>
                    <div class="highlight-value">${net_benefit:,.2f}</div>
                    <div class="highlight-meta">
                        Retained Value: <b>${retained_val:,.2f}</b> · Cost: <b>${cost:,.2f}</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(" ")
        s_col1, s_col2, s_col3 = st.columns(3)
        with s_col1:
            with st.container(border=True):
                st.markdown("#### 🎯 Churn Assessment")
                st.metric("Churn Probability", f"{churn_prob * 100:.2f}%", delta=f"Threshold: {threshold * 100:.1f}%")
                st.markdown(f"- **Will Churn:** `{will_churn}`")
                st.markdown(f"- **Risk Tier:** `{risk_tier}`")
                st.markdown(f"- **Decision Threshold:** `{threshold:.4f}`")

        with s_col2:
            with st.container(border=True):
                st.markdown("#### 💎 Value Assessment")
                st.metric("Estimated CLV", f"${est_clv:,.2f}", delta=f"{value_tier}")
                st.metric("Monthly Contribution", f"${monthly_contrib:,.2f}")
                st.markdown(f"- **Monthly Revenue:** `${monthly_rev:,.2f}`")
                st.markdown(f"- **CLV Horizon:** `{horizon_m} months`")
                st.markdown(f"- **Value Tier:** `{value_tier}`")

        with s_col3:
            with st.container(border=True):
                st.markdown("#### 🚀 Segmentation & Action")
                st.metric("Expected Net Benefit", f"${net_benefit:,.2f}", delta=f"Justified: {justified}")
                st.metric("Expected Retained Value", f"${retained_val:,.2f}")
                st.markdown(f"- **Segment Quadrant:** `{quadrant}`")
                st.markdown(f"- **Recommended Action:** `{action}`")
                st.markdown(f"- **Intervention Cost:** `${cost:,.2f}`")
                st.markdown(f"- **Assumed Save Rate:** `{save_rate * 100:.1f}%`")

        st.markdown("#### Interactive Visual Breakdown")
        v_left, v_right = st.columns(2)
        with v_left:
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=round(churn_prob * 100, 2),
                    number={"suffix": "%"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#f43f5e" if will_churn == "Yes" else "#10b981"},
                        "threshold": {
                            "line": {"color": "#38bdf8", "width": 3},
                            "thickness": 0.85,
                            "value": threshold * 100,
                        },
                    },
                )
            )
            st.plotly_chart(style_plotly(gauge, height=300, title="Churn Probability vs. Threshold"), use_container_width=True)

        with v_right:
            econ_df = pd.DataFrame(
                {
                    "Metric": ["Estimated CLV", "Expected Retained Value", "Intervention Cost", "Expected Net Benefit"],
                    "USD ($)": [est_clv, retained_val, cost, net_benefit],
                }
            )
            bar_econ = px.bar(
                econ_df,
                x="Metric",
                y="USD ($)",
                color="Metric",
                text_auto=".2f",
            )
            bar_econ.update_layout(showlegend=False, xaxis_title="")
            st.plotly_chart(style_plotly(bar_econ, height=300, title="CLV & Retention ROI Economics ($)"), use_container_width=True)


# ---------------- 3. BATCH PREDICTOR PAGE ----------------
elif page == "Batch Predictor":
    st.button("← Back to Home", key="back_home_batch", on_click=navigate_to, args=("Home",))
    render_on_page_feature_selector()
    st.divider()

    st.title("📂 Batch Customer Churn & CLV Predictor")
    st.caption("Upload a `.csv` file with the 19 required raw Telco columns, choose a model tier, and submit.")

    with st.form("batch_predict_form"):
        f_col, m_col = st.columns([2, 1])
        with f_col:
            uploaded_file = st.file_uploader("Upload Customer CSV (.csv)", type=["csv"])
        with m_col:
            batch_model_tier = st.selectbox("Select Model", options=["advanced", "baseline"], index=0)

        submit_batch = st.form_submit_button("Run Batch Prediction", type="primary", use_container_width=True)

    if submit_batch:
        if uploaded_file is None:
            st.warning("Please choose a `.csv` file before submitting.")
        else:
            with st.spinner("Running batch predictions..."):
                ok, status_code, res = api_post_csv(
                    "/batch-predict",
                    filename=uploaded_file.name,
                    file_bytes=uploaded_file.getvalue(),
                    model_tier=batch_model_tier,
                )
            if not ok:
                render_error_box(status_code, res)
            else:
                st.session_state["last_batch_result"] = res
                st.session_state["last_batch_model"] = batch_model_tier

    if "last_batch_result" in st.session_state:
        batch_res = st.session_state["last_batch_result"]
        used_model = st.session_state.get("last_batch_model", "advanced")
        summary = batch_res.get("portfolio_summary", {})
        quadrants = batch_res.get("quadrant_breakdown", [])
        customers = batch_res.get("customers", [])

        st.divider()

        pdf_bytes = build_batch_pdf_bytes(batch_res, used_model)
        dl_col1, dl_col2 = st.columns([1, 3])
        with dl_col1:
            if pdf_bytes is not None:
                st.download_button(
                    label="📄 Download Response as PDF",
                    data=pdf_bytes,
                    file_name=f"batch_prediction_{used_model}.pdf",
                    mime="application/pdf",
                    type="primary",
                    use_container_width=True,
                )
            else:
                st.warning("Install `reportlab` (`pip install reportlab`) to enable PDF export.")

        st.subheader("Interactive Batch Analytics")

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Customers Evaluated", f"{summary.get('total_customers_evaluated', 0):,}")
        k2.metric("Predicted Churners", f"{summary.get('predicted_churners_count', 0):,}")
        k3.metric("Churn Rate", f"{float(summary.get('overall_churn_rate_pct', 0)):.2f}%")
        k4.metric("Total Portfolio CLV", f"${float(summary.get('total_portfolio_clv', 0)):,.2f}")
        k5.metric("Expected Net Benefit", f"${float(summary.get('total_expected_net_benefit', 0)):,.2f}")

        k6, k7, k8, k9 = st.columns(4)
        k6.metric("CLV at Risk", f"${float(summary.get('total_clv_at_risk', 0)):,.2f}")
        k7.metric("Justified Outreach", f"{summary.get('customers_justified_for_outreach', 0):,}")
        k8.metric("Intervention Cost", f"${float(summary.get('total_intervention_cost', 0)):,.2f}")
        k9.metric("Expected Retained Value", f"${float(summary.get('total_expected_retained_value', 0)):,.2f}")

        if quadrants:
            q_df = pd.DataFrame(quadrants)
            ch_left, ch_right = st.columns(2)
            with ch_left:
                fig_count = px.bar(
                    q_df,
                    x="segment_quadrant",
                    y="customer_count",
                    color="segment_quadrant",
                    text_auto=True,
                )
                fig_count.update_layout(showlegend=False, xaxis_title="")
                st.plotly_chart(style_plotly(fig_count, height=320, title="Customers by Segment Quadrant"), use_container_width=True)

            with ch_right:
                fig_benefit = px.bar(
                    q_df,
                    x="segment_quadrant",
                    y="expected_net_benefit",
                    color="segment_quadrant",
                    text_auto=".2f",
                )
                fig_benefit.update_layout(showlegend=False, xaxis_title="")
                st.plotly_chart(style_plotly(fig_benefit, height=320, title="Expected Net Benefit by Quadrant ($)"), use_container_width=True)

            st.markdown("##### Quadrant Breakdown Summary")
            st.table(q_df)

        st.subheader(f"All Customers ({len(customers)})")
        if customers:
            cust_df = pd.DataFrame(customers)
            st.table(cust_df)
        else:
            st.info("No customer rows returned.")


# ---------------- 4. MODEL COMPARISON PAGE ----------------
elif page == "Model Comparison":
    st.button("← Back to Home", key="back_home_compare", on_click=navigate_to, args=("Home",))
    render_on_page_feature_selector()
    st.divider()

    st.title("⚖️ MODEL COMPARISON")
    st.caption("Showing only data from /model-comparison for BASELINE and ADVANCED.")

    if st.button("Refresh Model Comparison", type="primary"):
        st.session_state.pop("model_comparison_data", None)

    if "model_comparison_data" not in st.session_state:
        with st.spinner("Loading model comparison..."):
            ok, status_code, data = api_get("/model-comparison")
            if not ok:
                render_error_box(status_code, data)
                st.stop()
            st.session_state["model_comparison_data"] = data

    comp_data = st.session_state["model_comparison_data"]

    if isinstance(comp_data, dict):
        available_models = (
            comp_data.get("available_models", {})
            if isinstance(comp_data.get("available_models"), dict)
            else {}
        )
        # Strictly keep only 'baseline' and 'advanced' if present
        ordered_targets = [m for m in ["baseline", "advanced"] if m in available_models]
        if not ordered_targets:
            ordered_targets = list(available_models.keys())[:2]

        if ordered_targets:
            per_model_fields: Dict[str, Dict[str, Any]] = {}
            all_param_keys: List[str] = []

            for m_key in ordered_targets:
                m_val = available_models.get(m_key, {})
                flat_map: Dict[str, Any] = {}
                if isinstance(m_val, dict):
                    for k, v in m_val.items():
                        if not isinstance(v, (dict, list)):
                            flat_map[k] = v
                            if k not in all_param_keys:
                                all_param_keys.append(k)
                per_model_fields[m_key] = flat_map

            # Separate parameters that are identical across both models
            same_params: Dict[str, Any] = {}
            diff_param_keys: List[str] = []

            for k in all_param_keys:
                vals = [per_model_fields[m].get(k) for m in ordered_targets]
                if len(ordered_targets) == 2 and vals[0] == vals[1] and vals[0] is not None:
                    same_params[k] = vals[0]
                else:
                    diff_param_keys.append(k)

            if same_params:
                st.markdown("#### SAME PARAMETERS ACROSS BOTH MODELS")
                same_badges = " &nbsp;|&nbsp; ".join(
                    f"**{k.replace('_', ' ').upper()}:** `{v}`" for k, v in same_params.items()
                )
                st.markdown(
                    f"""
                    <div class="highlight-box">
                        <div class="highlight-label">SHARED PARAMETERS</div>
                        <div class="highlight-meta">{same_badges}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(" ")

            # Build table with only baseline and advanced rows and CAPITALIZED column headers
            table_rows: List[Dict[str, Any]] = []
            chart_rows: List[Dict[str, Any]] = []

            for m_key in ordered_targets:
                row: Dict[str, Any] = {"MODEL": m_key.upper()}
                for k in all_param_keys:
                    cap_col = k.replace("_", " ").upper()
                    val = per_model_fields[m_key].get(k)
                    row[cap_col] = val
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        chart_rows.append(
                            {
                                "MODEL": m_key.upper(),
                                "PARAMETER": cap_col,
                                "VALUE": float(val),
                            }
                        )
                table_rows.append(row)

            st.markdown("#### MODEL COMPARISON TABLE (BASELINE & ADVANCED)")
            st.table(pd.DataFrame(table_rows))

            if chart_rows:
                c_df = pd.DataFrame(chart_rows)
                st.markdown("#### INTERACTIVE BAR GRAPH")
                param_options = sorted(c_df["PARAMETER"].unique().tolist())
                selected_params = st.multiselect(
                    "SELECT PARAMETERS FOR BAR GRAPH",
                    options=param_options,
                    default=param_options,
                )
                plot_df = c_df[c_df["PARAMETER"].isin(selected_params)] if selected_params else c_df
                fig_bar = px.bar(
                    plot_df,
                    x="PARAMETER",
                    y="VALUE",
                    color="MODEL",
                    barmode="group",
                    text_auto=".4f",
                )
                fig_bar.update_layout(xaxis_title="")
                st.plotly_chart(
                    style_plotly(fig_bar, height=340, title="BASELINE VS ADVANCED NUMERIC PARAMETERS"),
                    use_container_width=True,
                )
        else:
            st.info("No `baseline` or `advanced` model entries found in `/model-comparison`.")
    else:
        st.write(comp_data)


# ---------------- 5. HEALTH CHECK PAGE ----------------
elif page == "Health Check":
    st.button("← Back to Home", key="back_home_health", on_click=navigate_to, args=("Home",))
    render_on_page_feature_selector()
    st.divider()

    st.title("🩺 BACKEND HEALTH CHECK")
    st.caption("Live service readiness and loaded models from `/health`.")

    if st.button("Run Health Check", type="primary"):
        st.session_state.pop("health_check_data", None)

    if "health_check_data" not in st.session_state:
        with st.spinner("Checking API health..."):
            ok, status_code, data = api_get("/health")
            st.session_state["health_check_data"] = (ok, status_code, data)

    ok, status_code, data = st.session_state["health_check_data"]
    if not ok:
        render_error_box(status_code, data)
    else:
        st.success(f"Backend service is online and healthy (HTTP {status_code}).")

        if isinstance(data, dict):
            status_str = str(data.get("status", "ok")).upper()
            loaded_models = data.get("loaded_models") or []
            default_model = str(data.get("default_model", "advanced"))

            h1, h2, h3 = st.columns(3)
            with h1:
                st.markdown(
                    f"""
                    <div class="highlight-box success">
                        <div class="highlight-label">API STATUS</div>
                        <div class="highlight-value">{status_str}</div>
                        <div class="highlight-meta">HTTP Status: <b>{status_code}</b></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with h2:
                models_display = ", ".join(f"`{m}`" for m in loaded_models) if loaded_models else "None"
                st.markdown(
                    f"""
                    <div class="highlight-box">
                        <div class="highlight-label">LOADED MODELS</div>
                        <div class="highlight-value">{len(loaded_models)} READY</div>
                        <div class="highlight-meta">{models_display}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with h3:
                st.markdown(
                    f"""
                    <div class="highlight-box">
                        <div class="highlight-label">DEFAULT MODEL</div>
                        <div class="highlight-value">{default_model.upper()}</div>
                        <div class="highlight-meta">Endpoint: <b>{API_BASE_URL}/health</b></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown(" ")
            detail_rows = [
                {
                    "FIELD": k.replace("_", " ").upper(),
                    "VALUE": ", ".join(str(x) for x in v) if isinstance(v, list) else str(v),
                }
                for k, v in data.items()
            ]
            st.markdown("#### SERVICE STATUS TABLE")
            st.table(pd.DataFrame(detail_rows))

            if loaded_models:
                selected_m = st.selectbox("SELECT LOADED MODEL TO INSPECT", options=loaded_models)
                st.info(f"Model **`{selected_m}`** is loaded and ready for predictions.")
        else:
            st.write(data)
