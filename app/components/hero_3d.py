"""Original light-theme 3D-perspective animated UI components for all RouteRanker pages."""

from __future__ import annotations

import json
from html import escape
from typing import Any

import numpy as np
import pandas as pd
import streamlit.components.v1 as components
from sklearn.decomposition import PCA

from src.config import CLUSTER_METADATA


def _hero_shell(
    eyebrow: str,
    title: str,
    subtitle: str,
    pills: list[tuple[str, str]],
    hint: str,
    payload_json: str,
    canvas_script: str,
    height: int = 248,
    toolbar_html: str = "",
) -> None:
    """Shared classy light-theme 3D hero card shell with drag-orbit, zoom, and hover."""
    pills_html = "".join(
        f'<div class="pill"><span>{escape(str(val))}</span> {escape(str(lbl))}</div>'
        for val, lbl in pills
    )

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="utf-8" />
    <style>
      * {{ box-sizing: border-box; margin: 0; padding: 0; }}
      body {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        background: transparent;
        overflow: hidden;
        user-select: none;
      }}
      .hero-wrap {{
        position: relative;
        width: 100%;
        height: {height}px;
        border-radius: 14px;
        border: 1px solid #DCE6F5;
        background: linear-gradient(125deg, #FFFFFF 0%, #F4F8FE 55%, #EAF1FC 100%);
        box-shadow: 0 6px 22px rgba(15, 23, 42, 0.05), 0 1px 3px rgba(15, 23, 42, 0.04);
        overflow: hidden;
        display: flex;
        align-items: stretch;
        justify-content: space-between;
      }}
      .hero-left {{
        position: relative;
        z-index: 3;
        width: 38%;
        padding: 20px 24px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        background: linear-gradient(90deg, rgba(255,255,255,0.98) 80%, rgba(255,255,255,0) 100%);
      }}
      .eyebrow {{
        display: inline-flex;
        align-items: center;
        gap: 7px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #1D4ED8;
      }}
      .pulse-dot {{
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #0F766E;
        box-shadow: 0 0 0 0 rgba(15, 118, 110, 0.55);
        animation: ping 2.2s infinite;
      }}
      @keyframes ping {{
        0% {{ box-shadow: 0 0 0 0 rgba(15, 118, 110, 0.5); }}
        70% {{ box-shadow: 0 0 0 8px rgba(15, 118, 110, 0); }}
        100% {{ box-shadow: 0 0 0 0 rgba(15, 118, 110, 0); }}
      }}
      .hero-title {{
        font-size: 21px;
        font-weight: 750;
        color: #0F172A;
        letter-spacing: -0.025em;
        line-height: 1.18;
        margin-top: 7px;
      }}
      .hero-sub {{
        font-size: 12.5px;
        color: #475569;
        line-height: 1.45;
        margin-top: 6px;
        max-width: 400px;
      }}
      .pill-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-top: 10px;
      }}
      .pill {{
        background: #FFFFFF;
        border: 1px solid #DCE6F5;
        border-radius: 999px;
        padding: 4px 10px;
        font-size: 11px;
        font-weight: 600;
        color: #1E293B;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
      }}
      .pill span {{ color: #2563EB; font-weight: 700; }}
      .hero-right {{
        position: relative;
        width: 62%;
        height: 100%;
        cursor: grab;
      }}
      .hero-right.dragging {{ cursor: grabbing; }}
      canvas {{
        width: 100%;
        height: 100%;
        display: block;
      }}
      .stage-toolbar {{
        position: absolute;
        top: 10px;
        right: 12px;
        z-index: 6;
        display: flex;
        flex-wrap: wrap;
        gap: 5px;
        align-items: center;
      }}
      .tb-btn {{
        background: rgba(255, 255, 255, 0.92);
        border: 1px solid #CBD5E1;
        border-radius: 999px;
        padding: 3px 9px;
        font-size: 10.8px;
        font-weight: 600;
        color: #334155;
        cursor: pointer;
        transition: all 0.14s ease;
        backdrop-filter: blur(4px);
      }}
      .tb-btn:hover {{
        border-color: #2563EB;
        color: #1D4ED8;
      }}
      .tb-btn.active {{
        background: #2563EB;
        border-color: #2563EB;
        color: #FFFFFF;
      }}
      .hint {{
        position: absolute;
        right: 12px;
        bottom: 9px;
        font-size: 10.3px;
        color: #64748B;
        background: rgba(255,255,255,0.88);
        border: 1px solid #E2E8F0;
        padding: 2px 9px;
        border-radius: 999px;
        pointer-events: none;
      }}
      .pinned-info {{
        position: absolute;
        left: 10px;
        bottom: 9px;
        font-size: 10.8px;
        font-weight: 600;
        color: #0F172A;
        background: rgba(255,255,255,0.94);
        border: 1px solid #BFDBFE;
        padding: 3px 10px;
        border-radius: 8px;
        display: none;
        z-index: 6;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06);
      }}
      .tooltip {{
        position: absolute;
        pointer-events: none;
        display: none;
        background: rgba(15, 23, 42, 0.94);
        color: #FFFFFF;
        font-size: 11px;
        line-height: 1.35;
        padding: 5px 10px;
        border-radius: 7px;
        white-space: nowrap;
        z-index: 10;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.18);
      }}
    </style>
    </head>
    <body>
      <div class="hero-wrap" id="heroWrap">
        <div class="hero-left">
          <div>
            <div class="eyebrow"><span class="pulse-dot"></span> {escape(eyebrow)}</div>
            <div class="hero-title">{escape(title)}</div>
            <div class="hero-sub">{escape(subtitle)}</div>
          </div>
          <div class="pill-row">{pills_html}</div>
        </div>
        <div class="hero-right" id="stageBox">
          <div class="stage-toolbar" id="stageToolbar">
            {toolbar_html}
            <button class="tb-btn" id="btnAuto" type="button">Pause</button>
            <button class="tb-btn" id="btnReset" type="button">Reset</button>
          </div>
          <canvas id="netCanvas"></canvas>
          <div class="pinned-info" id="pinnedInfo"></div>
          <div class="tooltip" id="hubTip"></div>
          <div class="hint">{escape(hint)}</div>
        </div>
      </div>

      <script>
        const DATA = {payload_json};
        const canvas = document.getElementById('netCanvas');
        const ctx = canvas.getContext('2d');
        const wrap = document.getElementById('heroWrap');
        const stage = document.getElementById('stageBox');
        const tip = document.getElementById('hubTip');
        const pinnedInfo = document.getElementById('pinnedInfo');
        const btnAuto = document.getElementById('btnAuto');
        const btnReset = document.getElementById('btnReset');

        let W = 0, H = 0, dpr = Math.min(window.devicePixelRatio || 1, 2);
        function resize() {{
          const rect = canvas.getBoundingClientRect();
          W = rect.width;
          H = rect.height;
          canvas.width = W * dpr;
          canvas.height = H * dpr;
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        }}
        resize();
        window.addEventListener('resize', resize);

        const DEF_YAW = -0.32, DEF_PITCH = 0.60, DEF_ZOOM = 1.0;
        let targetYaw = DEF_YAW, targetPitch = DEF_PITCH, targetZoom = DEF_ZOOM;
        let yaw = DEF_YAW, pitch = DEF_PITCH, zoom = DEF_ZOOM;
        let mouseX = -999, mouseY = -999;
        let isDragging = false, dragMoved = false, lastX = 0, lastY = 0;
        let autoRotate = true;
        let orbitPhase = 0, lastFrameTime = performance.now();

        btnAuto.addEventListener('click', (e) => {{
          e.stopPropagation();
          autoRotate = !autoRotate;
          btnAuto.textContent = autoRotate ? 'Pause' : 'Orbit';
          btnAuto.classList.toggle('active', !autoRotate);
        }});

        btnReset.addEventListener('click', (e) => {{
          e.stopPropagation();
          targetYaw = DEF_YAW;
          targetPitch = DEF_PITCH;
          targetZoom = DEF_ZOOM;
          pinnedInfo.style.display = 'none';
          if (window.onResetHook) window.onResetHook();
        }});

        stage.addEventListener('mousedown', (e) => {{
          if (e.target.closest('.stage-toolbar')) return;
          isDragging = true;
          dragMoved = false;
          lastX = e.clientX;
          lastY = e.clientY;
          stage.classList.add('dragging');
        }});

        window.addEventListener('mousemove', (e) => {{
          const cr = canvas.getBoundingClientRect();
          mouseX = e.clientX - cr.left;
          mouseY = e.clientY - cr.top;
          if (isDragging) {{
            const dx = e.clientX - lastX;
            const dy = e.clientY - lastY;
            if (Math.abs(dx) + Math.abs(dy) > 3) dragMoved = true;
            targetYaw += dx * 0.0085;
            targetPitch = Math.max(0.18, Math.min(1.28, targetPitch + dy * 0.0065));
            lastX = e.clientX;
            lastY = e.clientY;
          }}
        }});

        window.addEventListener('mouseup', () => {{
          isDragging = false;
          stage.classList.remove('dragging');
        }});

        stage.addEventListener('mouseleave', () => {{
          mouseX = -999;
          mouseY = -999;
          tip.style.display = 'none';
        }});

        stage.addEventListener('wheel', (e) => {{
          e.preventDefault();
          const delta = e.deltaY > 0 ? -0.09 : 0.09;
          targetZoom = Math.max(0.72, Math.min(1.85, targetZoom + delta));
        }}, {{ passive: false }});

        function project(nx, ny, nz, t, driftSpeed = 0.22, driftAmp = 0.05) {{
          const x = nx - 0.5;
          const y = ny - 0.5;
          const z = nz;
          const curYaw = yaw + (autoRotate ? orbitPhase * driftSpeed : 0) + (driftAmp > 0 ? Math.sin(t * 0.35) * driftAmp : 0);
          const cy = Math.cos(curYaw), sy = Math.sin(curYaw);
          const cp = Math.cos(pitch), sp = Math.sin(pitch);
          const rx = x * cy - y * sy;
          const ry = x * sy + y * cy;
          const ty = ry * cp - z * sp;
          const dist = 2.35;
          const scale = (dist / (dist + ty * 0.85)) * zoom;
          return {{
            x: W * 0.50 + rx * W * 0.68 * scale,
            y: H * 0.58 + (ty * H * 0.54 - z * H * 0.48) * scale,
            s: scale,
            depth: ty,
          }};
        }}

        function stepCamera(now) {{
          const dt = Math.min(0.05, (now - lastFrameTime) / 1000);
          lastFrameTime = now;
          if (autoRotate && !isDragging) orbitPhase += dt;
          yaw += (targetYaw - yaw) * 0.09;
          pitch += (targetPitch - pitch) * 0.09;
          zoom += (targetZoom - zoom) * 0.10;
        }}

        function drawBaseGrid(t, steps = 8, driftSpeed = 0.0, driftAmp = 0.05) {{
          ctx.lineWidth = 0.75;
          ctx.strokeStyle = 'rgba(148, 163, 184, 0.25)';
          for (let i = 0; i <= steps; i++) {{
            const v = i / steps;
            const a = project(v, 0, 0, t, driftSpeed, driftAmp);
            const b = project(v, 1, 0, t, driftSpeed, driftAmp);
            ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
            const c = project(0, v, 0, t, driftSpeed, driftAmp);
            const d = project(1, v, 0, t, driftSpeed, driftAmp);
            ctx.beginPath(); ctx.moveTo(c.x, c.y); ctx.lineTo(d.x, d.y); ctx.stroke();
          }}
        }}

        {canvas_script}
      </script>
    </body>
    </html>
    """
    components.html(html, height=height + 10, scrolling=False)


# =====================================================================
# PAGE 1: NETWORK OVERVIEW 3D CORRIDOR HERO
# =====================================================================
def _prepare_network_geometry(df: pd.DataFrame, rep_seq: pd.DataFrame, max_routes: int = 24) -> dict[str, Any]:
    if df.empty or rep_seq.empty:
        return {"routes": [], "hubs": []}
    top_rids = df.sort_values(["trip_count", "unique_stops"], ascending=False).head(max_routes)["route_id"].astype(str).tolist()
    sub = rep_seq[rep_seq["route_id"].astype(str).isin(top_rids)].copy()
    if sub.empty:
        return {"routes": [], "hubs": []}

    lat_min, lat_max = np.percentile(sub["stop_lat"], [2, 98])
    lon_min, lon_max = np.percentile(sub["stop_lon"], [2, 98])
    lat_span, lon_span = max(1e-4, float(lat_max - lat_min)), max(1e-4, float(lon_max - lon_min))
    cluster_lookup = df.set_index("route_id")["cluster_id"].to_dict()
    trips_lookup = df.set_index("route_id")["trip_count"].to_dict()

    routes_payload = []
    for rid, grp in sub.groupby("route_id"):
        grp = grp.sort_values("stop_sequence_num")
        if len(grp) > 18:
            grp = grp.iloc[np.linspace(0, len(grp) - 1, 18, dtype=int)]
        pts = [
            [
                round(float(np.clip((lon - lon_min) / lon_span, 0.02, 0.98)), 4),
                round(float(np.clip(1.0 - (lat - lat_min) / lat_span, 0.04, 0.96)), 4),
            ]
            for lat, lon in zip(grp["stop_lat"], grp["stop_lon"])
        ]
        if len(pts) < 2:
            continue
        cid = int(cluster_lookup.get(rid, 1)) if pd.notna(cluster_lookup.get(rid)) else 1
        trips = int(trips_lookup.get(rid, 10))
        routes_payload.append(
            {
                "pts": pts,
                "color": CLUSTER_METADATA.get(cid, {}).get("color", "#2563EB"),
                "speed": round(0.18 + min(0.32, trips / 350.0), 3),
                "pulses": 2 if trips >= 60 else 1,
            }
        )

    stop_counts = (
        sub.groupby(["stop_id", "stop_name", "stop_lat", "stop_lon"])["route_id"]
        .nunique().reset_index(name="degree").sort_values("degree", ascending=False).head(36)
    )
    max_deg = max(1, int(stop_counts["degree"].max())) if not stop_counts.empty else 1
    hubs_payload = [
        {
            "x": round(float(np.clip((r["stop_lon"] - lon_min) / lon_span, 0.02, 0.98)), 4),
            "y": round(float(np.clip(1.0 - (r["stop_lat"] - lat_min) / lat_span, 0.04, 0.96)), 4),
            "h": round(float(r["degree"] / max_deg), 3),
            "name": str(r["stop_name"]),
            "deg": int(r["degree"]),
        }
        for _, r in stop_counts.iterrows()
    ]
    return {"routes": routes_payload, "hubs": hubs_payload}


def render_3d_transit_hero(
    df: pd.DataFrame,
    rep_seq: pd.DataFrame,
    total_routes: int,
    total_trips: int,
    total_stops: int,
) -> None:
    geom = _prepare_network_geometry(df, rep_seq)
    script = """
        function interpRoute(pts, frac) {
          const n = pts.length - 1;
          if (n <= 0) return pts[0];
          const pos = ((frac % 1) + 1) % 1 * n;
          const i = Math.min(n - 1, Math.floor(pos));
          const f = pos - i;
          return [pts[i][0] + (pts[i+1][0] - pts[i][0]) * f, pts[i][1] + (pts[i+1][1] - pts[i][1]) * f];
        }
        let start = performance.now();
        function frame(now) {
          stepCamera(now);
          const t = (now - start) / 1000;
          ctx.clearRect(0, 0, W, H);
          drawBaseGrid(t, 8, 0.04, 0.05);

          for (let rIdx = 0; rIdx < DATA.routes.length; rIdx++) {
            const rt = DATA.routes[rIdx], pts = rt.pts;
            ctx.beginPath();
            for (let i = 0; i < pts.length; i++) {
              const p = project(pts[i][0], pts[i][1], 0, t, 0.04, 0.05);
              if (i === 0) ctx.moveTo(p.x, p.y); else ctx.lineTo(p.x, p.y);
            }
            ctx.strokeStyle = 'rgba(20,45,99,0.06)'; ctx.lineWidth = 2; ctx.stroke();

            ctx.beginPath();
            for (let i = 0; i < pts.length; i++) {
              const p = project(pts[i][0], pts[i][1], 0.035, t, 0.04, 0.05);
              if (i === 0) ctx.moveTo(p.x, p.y); else ctx.lineTo(p.x, p.y);
            }
            ctx.strokeStyle = rt.color + 'AA'; ctx.lineWidth = 1.65; ctx.stroke();

            for (let k = 0; k < rt.pulses; k++) {
              const pos = interpRoute(pts, (t * rt.speed + rIdx * 0.17 + k * 0.5) % 1);
              const pp = project(pos[0], pos[1], 0.042, t, 0.04, 0.05);
              ctx.beginPath(); ctx.arc(pp.x, pp.y, 4.8 * pp.s, 0, Math.PI * 2);
              ctx.fillStyle = rt.color + '33'; ctx.fill();
              ctx.beginPath(); ctx.arc(pp.x, pp.y, 2.5 * pp.s, 0, Math.PI * 2);
              ctx.fillStyle = rt.color; ctx.fill();
            }
          }

          const hubs = DATA.hubs.map(h => ({
            h, base: project(h.x, h.y, 0.02, t, 0.04, 0.05), top: project(h.x, h.y, 0.05 + h.h * 0.22, t, 0.04, 0.05)
          })).sort((a, b) => b.base.depth - a.base.depth);

          let hovered = null;
          for (const item of hubs) {
            const grad = ctx.createLinearGradient(item.base.x, item.base.y, item.top.x, item.top.y);
            grad.addColorStop(0, 'rgba(37,99,235,0.20)'); grad.addColorStop(1, 'rgba(15,118,110,0.92)');
            ctx.beginPath(); ctx.moveTo(item.base.x, item.base.y); ctx.lineTo(item.top.x, item.top.y);
            ctx.strokeStyle = grad; ctx.lineWidth = 2.4 * item.top.s; ctx.stroke();
            ctx.beginPath(); ctx.arc(item.top.x, item.top.y, 2.7 * item.top.s, 0, Math.PI * 2);
            ctx.fillStyle = '#0F766E'; ctx.fill(); ctx.lineWidth = 1; ctx.strokeStyle = '#FFF'; ctx.stroke();
            const dx = mouseX - item.top.x, dy = mouseY - item.top.y;
            if (dx * dx + dy * dy < 120) hovered = item;
          }
          if (hovered) {
            tip.style.display = 'block';
            tip.style.left = Math.min(W - 180, Math.max(8, hovered.top.x + 10)) + 'px';
            tip.style.top = Math.max(8, hovered.top.y - 28) + 'px';
            tip.textContent = `${hovered.h.name} (${hovered.h.deg} trunk routes)`;
          } else { tip.style.display = 'none'; }
          requestAnimationFrame(frame);
        }
        requestAnimationFrame(frame);
    """
    _hero_shell(
        eyebrow="Live GTFS Spatial Topology",
        title="MTC Transit Network Intelligence",
        subtitle="Interactive 3D corridor topology powered by live GTFS schedules & ML route profiles.",
        pills=[(f"{total_routes:,}", "Modeled Routes"), (f"{total_trips:,}", "Trips"), (f"{total_stops:,}", "Stops")],
        hint="Drag to orbit · Scroll to zoom · Hover hubs",
        payload_json=json.dumps(geom),
        canvas_script=script,
        height=238,
    )


# =====================================================================
# PAGE 2: ROUTE INTELLIGENCE — 3D ELEVATED CORRIDOR WITH LIVE MOVING BUSES
# =====================================================================
def render_3d_route_corridor_hero(
    route_row: pd.Series,
    route_seq: pd.DataFrame,
    pred_label: str,
) -> None:
    rid = str(route_row["route_id"])
    short = str(route_row.get("route_short_name", "") or rid)
    long_name = str(route_row.get("route_long_name", "") or "")

    stops_payload = []
    if not route_seq.empty:
        seq = route_seq.sort_values("stop_sequence_num").copy()
        lat_min, lat_max = float(seq["stop_lat"].min()), float(seq["stop_lat"].max())
        lon_min, lon_max = float(seq["stop_lon"].min()), float(seq["stop_lon"].max())
        lat_span = max(1e-4, lat_max - lat_min)
        lon_span = max(1e-4, lon_max - lon_min)
        for _, r in seq.iterrows():
            stops_payload.append(
                {
                    "x": round(float(np.clip((r["stop_lon"] - lon_min) / lon_span * 0.74 + 0.13, 0.08, 0.92)), 4),
                    "y": round(float(np.clip((1.0 - (r["stop_lat"] - lat_min) / lat_span) * 0.74 + 0.13, 0.08, 0.92)), 4),
                    "seq": int(r["stop_sequence_num"]),
                    "name": str(r.get("stop_name", r["stop_id"])),
                }
            )
    if len(stops_payload) < 2:
        stops_payload = [{"x": 0.15, "y": 0.5, "seq": 1, "name": "Origin"}, {"x": 0.85, "y": 0.5, "seq": 2, "name": "Terminus"}]

    toolbar = """
        <button class="tb-btn active" data-rmode="arch" type="button">3D Arch</button>
        <button class="tb-btn" data-rmode="flat" type="button">Planar</button>
    """
    script = """
        let rMode = 'arch';
        document.querySelectorAll('[data-rmode]').forEach(btn => {
          btn.addEventListener('click', (e) => {
            e.stopPropagation();
            rMode = btn.getAttribute('data-rmode');
            document.querySelectorAll('[data-rmode]').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
          });
        });

        function stopZ(idx, total) {
          if (rMode === 'flat') return 0.025;
          return 0.05 + Math.sin((idx / Math.max(1, total - 1)) * Math.PI) * 0.16;
        }

        function samplePath(pts, frac) {
          const n = pts.length - 1;
          const pos = ((frac % 1) + 1) % 1 * n;
          const i = Math.min(n - 1, Math.floor(pos));
          const f = pos - i;
          return {
            x: pts[i].x + (pts[i + 1].x - pts[i].x) * f,
            y: pts[i].y + (pts[i + 1].y - pts[i].y) * f,
            z: rMode === 'flat' ? 0.032 : (0.055 + Math.sin(frac * Math.PI) * 0.16),
            idx: i,
          };
        }

        let start = performance.now();
        function frame(now) {
          stepCamera(now);
          const t = (now - start) / 1000;
          ctx.clearRect(0, 0, W, H);
          drawBaseGrid(t, 7, 0.08, 0.04);

          const pts = DATA.stops;
          // Ground shadow path
          ctx.beginPath();
          for (let i = 0; i < pts.length; i++) {
            const p = project(pts[i].x, pts[i].y, 0.0, t, 0.08, 0.04);
            if (i === 0) ctx.moveTo(p.x, p.y); else ctx.lineTo(p.x, p.y);
          }
          ctx.strokeStyle = 'rgba(15, 23, 42, 0.10)'; ctx.lineWidth = 3.2; ctx.stroke();

          // Elevated route spline
          ctx.beginPath();
          for (let i = 0; i < pts.length; i++) {
            const p = project(pts[i].x, pts[i].y, stopZ(i, pts.length), t, 0.08, 0.04);
            if (i === 0) ctx.moveTo(p.x, p.y); else ctx.lineTo(p.x, p.y);
          }
          ctx.strokeStyle = '#2563EB'; ctx.lineWidth = 2.8; ctx.stroke();

          // Stop pins
          let hovered = null;
          for (let i = 0; i < pts.length; i++) {
            const base = project(pts[i].x, pts[i].y, 0.0, t, 0.08, 0.04);
            const top = project(pts[i].x, pts[i].y, stopZ(i, pts.length), t, 0.08, 0.04);
            ctx.beginPath(); ctx.moveTo(base.x, base.y); ctx.lineTo(top.x, top.y);
            ctx.strokeStyle = 'rgba(37, 99, 235, 0.25)'; ctx.lineWidth = 1.2; ctx.stroke();

            const isStart = i === 0, isEnd = i === pts.length - 1;
            ctx.beginPath();
            ctx.arc(top.x, top.y, (isStart || isEnd ? 5.0 : 2.6) * top.s, 0, Math.PI * 2);
            ctx.fillStyle = isStart ? '#0F766E' : isEnd ? '#B91C1C' : '#FFFFFF';
            ctx.fill();
            ctx.lineWidth = 1.6;
            ctx.strokeStyle = isStart ? '#0F766E' : isEnd ? '#B91C1C' : '#2563EB';
            ctx.stroke();

            const dx = mouseX - top.x, dy = mouseY - top.y;
            if (dx * dx + dy * dy < 130) hovered = { s: pts[i], top };
          }

          // 3 unmistakable animated transit pulses with glowing comet tails
          const vehicleCount = 3;
          let leadIdx = 0;
          for (let v = 0; v < vehicleCount; v++) {
            const headFrac = (t * 0.24 + v / vehicleCount) % 1;
            // Comet trail (7 trailing points)
            for (let tr = 7; tr >= 1; tr--) {
              const tf = (headFrac - tr * 0.014 + 1) % 1;
              const tp = samplePath(pts, tf);
              const q = project(tp.x, tp.y, tp.z, t, 0.08, 0.04);
              ctx.beginPath();
              ctx.arc(q.x, q.y, (4.2 - tr * 0.4) * q.s, 0, Math.PI * 2);
              ctx.fillStyle = `rgba(15, 118, 110, ${0.42 - tr * 0.045})`;
              ctx.fill();
            }
            const cur = samplePath(pts, headFrac);
            if (v === 0) leadIdx = cur.idx;
            const bp = project(cur.x, cur.y, cur.z, t, 0.08, 0.04);

            ctx.beginPath(); ctx.arc(bp.x, bp.y, 12.0 * bp.s, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(15, 118, 110, 0.24)'; ctx.fill();
            ctx.beginPath(); ctx.arc(bp.x, bp.y, 5.6 * bp.s, 0, Math.PI * 2);
            ctx.fillStyle = '#0F766E'; ctx.fill();
            ctx.lineWidth = 1.8; ctx.strokeStyle = '#FFFFFF'; ctx.stroke();
          }

          // Live moving stop progress badge
          pinnedInfo.style.display = 'block';
          const sCur = pts[leadIdx];
          const sNext = pts[Math.min(pts.length - 1, leadIdx + 1)];
          pinnedInfo.textContent = `Active Pulse: #${sCur.seq} ${sCur.name} → #${sNext.seq} ${sNext.name}`;

          if (hovered) {
            tip.style.display = 'block';
            tip.style.left = Math.min(W - 190, Math.max(8, hovered.top.x + 10)) + 'px';
            tip.style.top = Math.max(36, hovered.top.y - 30) + 'px';
            tip.textContent = `#${hovered.s.seq} ${hovered.s.name}`;
          } else { tip.style.display = 'none'; }

          requestAnimationFrame(frame);
        }
        requestAnimationFrame(frame);
    """
    _hero_shell(
        eyebrow=f"Selected Corridor · {rid}",
        title=f"Route {short} — 3D Stop Flow",
        subtitle=long_name or f"Ordered representative stop sequence ({len(stops_payload)} stops).",
        pills=[
            (f"{route_row['routeranker_score']:.1f}", "Score / 100"),
            (f"{int(route_row['trip_count'])}", "Trips"),
            (pred_label.split()[0], "Profile"),
        ],
        hint="Drag to orbit · Scroll to zoom · Hover stops",
        payload_json=json.dumps({"stops": stops_payload}),
        canvas_script=script,
        height=248,
        toolbar_html=toolbar,
    )


# =====================================================================
# PAGE 3: ML INTELLIGENCE — INTERACTIVE 3D PCA MANIFOLD
# =====================================================================
def render_3d_ml_latent_hero(
    clust_data: pd.DataFrame,
    Xs: np.ndarray,
    xgb_acc: float,
    noise_count: int,
) -> None:
    pca3 = PCA(n_components=3, random_state=42)
    coords = pca3.fit_transform(Xs)

    rng = np.random.default_rng(42)
    noise_idx = np.where(clust_data["dbscan_cluster"].values == -1)[0]
    norm_idx = np.where(clust_data["dbscan_cluster"].values != -1)[0]
    picked_norm = rng.choice(norm_idx, size=min(360, len(norm_idx)), replace=False)
    sample_idx = np.unique(np.concatenate([noise_idx, picked_norm]))

    mins = np.percentile(coords, 2, axis=0)
    maxs = np.percentile(coords, 98, axis=0)
    spans = np.maximum(1e-5, maxs - mins)
    norm_pts = np.clip((coords - mins) / spans, 0.05, 0.95)

    pts_payload = []
    labels = clust_data["kmeans_cluster"].values
    db_labels = clust_data["dbscan_cluster"].values
    rids = clust_data["route_id"].astype(str).values
    shorts = clust_data["route_short_name"].fillna("").astype(str).values
    trips = clust_data["trip_count"].values
    hws = clust_data["median_headway_min"].values

    for idx in sample_idx:
        cid = int(labels[idx])
        pts_payload.append(
            {
                "x": round(float(norm_pts[idx, 0]), 4),
                "y": round(float(norm_pts[idx, 1]), 4),
                "z": round(float(norm_pts[idx, 2] - 0.5) * 0.58, 4),
                "c": CLUSTER_METADATA.get(cid, {}).get("color", "#64748B"),
                "cid": cid,
                "cname": CLUSTER_METADATA.get(cid, {}).get("short", f"C{cid}"),
                "outlier": bool(int(db_labels[idx]) == -1),
                "rid": rids[idx],
                "code": shorts[idx] or rids[idx],
                "trips": int(trips[idx]),
                "hw": round(float(hws[idx]), 1),
            }
        )

    centroids_payload = []
    for cid in sorted(CLUSTER_METADATA.keys()):
        mask = labels == cid
        if mask.any():
            c_xyz = norm_pts[mask].mean(axis=0)
            centroids_payload.append(
                {
                    "x": round(float(c_xyz[0]), 4),
                    "y": round(float(c_xyz[1]), 4),
                    "z": round(float(c_xyz[2] - 0.5) * 0.58, 4),
                    "c": CLUSTER_METADATA[cid]["color"],
                    "cid": cid,
                    "name": CLUSTER_METADATA[cid]["name"],
                    "count": int(mask.sum()),
                }
            )

    var_pct = float(pca3.explained_variance_ratio_.sum() * 100.0)
    toolbar = """
        <button class="tb-btn active" data-mlf="all" type="button">All</button>
        <button class="tb-btn" data-mlf="2" type="button">Trunk</button>
        <button class="tb-btn" data-mlf="0" type="button">Long-Haul</button>
        <button class="tb-btn" data-mlf="1" type="button">Short-Hop</button>
        <button class="tb-btn" data-mlf="outliers" type="button">Outliers</button>
    """
    script = """
        let activeFilter = 'all';
        let selectedRid = null;
        document.querySelectorAll('[data-mlf]').forEach(btn => {
          btn.addEventListener('click', (e) => {
            e.stopPropagation();
            activeFilter = btn.getAttribute('data-mlf');
            document.querySelectorAll('[data-mlf]').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
          });
        });

        window.onResetHook = () => {
          activeFilter = 'all';
          selectedRid = null;
          document.querySelectorAll('[data-mlf]').forEach(b => b.classList.toggle('active', b.getAttribute('data-mlf') === 'all'));
        };

        let lastProjected = [];
        stage.addEventListener('click', (e) => {
          if (dragMoved || e.target.closest('.stage-toolbar')) return;
          let best = null, bestD = 144;
          for (const item of lastProjected) {
            const dx = mouseX - item.q.x, dy = mouseY - item.q.y;
            const d = dx * dx + dy * dy;
            if (d < bestD) { bestD = d; best = item; }
          }
          if (best) {
            if (best.isCent) {
              selectedRid = null;
              pinnedInfo.style.display = 'block';
              pinnedInfo.textContent = `Centroid: ${best.obj.name} (${best.obj.count.toLocaleString()} routes)`;
            } else {
              selectedRid = best.obj.rid;
              pinnedInfo.style.display = 'block';
              pinnedInfo.textContent = `${best.obj.code} (${best.obj.rid}) · ${best.obj.cname} · ${best.obj.trips} trips · ${best.obj.hw}m hw`;
            }
          }
        });

        function matchesFilter(p) {
          if (activeFilter === 'all') return true;
          if (activeFilter === 'outliers') return p.outlier;
          return String(p.cid) === activeFilter;
        }

        let start = performance.now();
        function frame(now) {
          stepCamera(now);
          const t = (now - start) / 1000;
          ctx.clearRect(0, 0, W, H);
          drawBaseGrid(t, 6, 0.25, 0.0);

          const o = project(0.5, 0.5, 0.16, t, 0.25, 0.0);
          const ax = [
            { p: project(0.95, 0.5, 0.16, t, 0.25, 0.0), lbl: 'PC1' },
            { p: project(0.5, 0.95, 0.16, t, 0.25, 0.0), lbl: 'PC2' },
            { p: project(0.5, 0.5, 0.44, t, 0.25, 0.0), lbl: 'PC3' },
          ];
          ctx.font = '600 9.5px Inter, sans-serif';
          for (const a of ax) {
            ctx.beginPath(); ctx.moveTo(o.x, o.y); ctx.lineTo(a.p.x, a.p.y);
            ctx.strokeStyle = 'rgba(100, 116, 139, 0.35)'; ctx.lineWidth = 1; ctx.stroke();
            ctx.fillStyle = '#64748B'; ctx.fillText(a.lbl, a.p.x + 3, a.p.y - 2);
          }

          const centMap = {};
          for (const cent of DATA.centroids) {
            centMap[cent.cid] = project(cent.x, cent.y, cent.z + 0.16, t, 0.25, 0.0);
          }

          const items = [];
          for (const p of DATA.pts) {
            const q = project(p.x, p.y, p.z + 0.16, t, 0.25, 0.0);
            items.push({ isCent: false, obj: p, q, active: matchesFilter(p) });
          }
          for (const c of DATA.centroids) {
            items.push({ isCent: true, obj: c, q: centMap[c.cid], active: activeFilter === 'all' || String(c.cid) === activeFilter });
          }
          items.sort((a, b) => b.q.depth - a.q.depth);
          lastProjected = items.filter(it => it.active);

          let hovered = null;
          for (const it of items) {
            if (it.isCent) {
              ctx.globalAlpha = it.active ? 1.0 : 0.22;
              ctx.beginPath(); ctx.arc(it.q.x, it.q.y, 10.5 * it.q.s, 0, Math.PI * 2);
              ctx.fillStyle = it.obj.c + '2E'; ctx.fill();
              ctx.beginPath(); ctx.arc(it.q.x, it.q.y, 5.0 * it.q.s, 0, Math.PI * 2);
              ctx.fillStyle = it.obj.c; ctx.fill();
              ctx.lineWidth = 1.6; ctx.strokeStyle = '#FFFFFF'; ctx.stroke();
              ctx.globalAlpha = 1.0;
            } else {
              const p = it.obj;
              const isSel = selectedRid === p.rid;
              ctx.globalAlpha = it.active ? 0.86 : 0.10;
              if (it.active && p.outlier) {
                ctx.beginPath(); ctx.arc(it.q.x, it.q.y, 5.2 * it.q.s, 0, Math.PI * 2);
                ctx.strokeStyle = '#B45309'; ctx.lineWidth = 1.3; ctx.stroke();
              }
              if (isSel) {
                const cPos = centMap[p.cid];
                if (cPos) {
                  ctx.beginPath(); ctx.moveTo(it.q.x, it.q.y); ctx.lineTo(cPos.x, cPos.y);
                  ctx.strokeStyle = '#0F172A'; ctx.lineWidth = 1.2; ctx.setLineDash([3, 3]); ctx.stroke(); ctx.setLineDash([]);
                }
                ctx.beginPath(); ctx.arc(it.q.x, it.q.y, 7.5 * it.q.s, 0, Math.PI * 2);
                ctx.strokeStyle = '#0F172A'; ctx.lineWidth = 1.6; ctx.stroke();
              }
              ctx.beginPath();
              ctx.arc(it.q.x, it.q.y, (isSel ? 4.2 : 2.8) * it.q.s, 0, Math.PI * 2);
              ctx.fillStyle = p.outlier && activeFilter === 'outliers' ? '#B45309' : p.c;
              ctx.fill();
              ctx.globalAlpha = 1.0;
            }

            if (it.active) {
              const dx = mouseX - it.q.x, dy = mouseY - it.q.y;
              if (dx * dx + dy * dy < 100) hovered = it;
            }
          }

          if (hovered) {
            tip.style.display = 'block';
            tip.style.left = Math.min(W - 215, Math.max(8, hovered.q.x + 12)) + 'px';
            tip.style.top = Math.max(36, hovered.q.y - 34) + 'px';
            if (hovered.isCent) {
              tip.innerHTML = `<strong>${hovered.obj.name}</strong><br/>Centroid · ${hovered.obj.count.toLocaleString()} routes`;
            } else {
              const o = hovered.obj;
              tip.innerHTML = `<strong>${o.code}</strong> (${o.rid})${o.outlier ? ' · DBSCAN Outlier' : ''}<br/>${o.cname} · ${o.trips} trips · ${o.hw}m hw`;
            }
          } else { tip.style.display = 'none'; }

          requestAnimationFrame(frame);
        }
        requestAnimationFrame(frame);
    """
    _hero_shell(
        eyebrow="Interactive 3D PCA Manifold",
        title="ML Clustering & SHAP Intelligence",
        subtitle=f"Rotate, zoom, filter clusters, and click points in 3D PCA space ({var_pct:.1f}% variance).",
        pills=[("3", "K-Means Clusters"), (f"{xgb_acc*100:.1f}%", "XGBoost Acc."), (str(noise_count), "DBSCAN Outliers")],
        hint="Drag to rotate 360° · Scroll to zoom · Click point to inspect",
        payload_json=json.dumps({"pts": pts_payload, "centroids": centroids_payload}),
        canvas_script=script,
        height=262,
        toolbar_html=toolbar,
    )


# =====================================================================
# PAGE 4: GEOSPATIAL — 3D TRANSIT RADAR & PARABOLIC CORRIDOR ARCS
# =====================================================================
def render_3d_coverage_mesh_hero(
    stops_df: pd.DataFrame,
    coverage_result: dict[str, Any],
    overlap_pairs: pd.DataFrame | None = None,
    rep_seq: pd.DataFrame | None = None,
) -> None:
    df_s = stops_df.dropna(subset=["stop_lat", "stop_lon"]).copy()
    lat_min, lat_max = np.percentile(df_s["stop_lat"], [2, 98])
    lon_min, lon_max = np.percentile(df_s["stop_lon"], [2, 98])
    lat_span, lon_span = max(1e-4, float(lat_max - lat_min)), max(1e-4, float(lon_max - lon_min))

    def _norm(lat: float, lon: float) -> tuple[float, float]:
        nx = float(np.clip((lon - lon_min) / lon_span * 0.78 + 0.11, 0.06, 0.94))
        ny = float(np.clip((1.0 - (lat - lat_min) / lat_span) * 0.78 + 0.11, 0.06, 0.94))
        return round(nx, 4), round(ny, 4)

    # Sample 180 real stops across city for clean glowing base map points
    samp_stops = df_s.sample(n=min(180, len(df_s)), random_state=42)
    stop_pts = [list(_norm(float(r["stop_lat"]), float(r["stop_lon"]))) for _, r in samp_stops.iterrows()]

    # Top transit hubs from coverage_result
    hubs = []
    hd = coverage_result.get("high_density_stops", pd.DataFrame())
    if not hd.empty:
        for _, r in hd.head(14).iterrows():
            nx, ny = _norm(float(r["stop_lat"]), float(r["stop_lon"]))
            hubs.append(
                {
                    "x": nx,
                    "y": ny,
                    "name": str(r.get("stop_name", r["stop_id"])),
                    "deg": int(r.get("stops_within_1km", 10)),
                }
            )

    # Build 3D parabolic bezier arcs between real route origin-terminus terminals (or hubs)
    arcs = []
    if rep_seq is not None and not rep_seq.empty:
        target_rids = []
        if overlap_pairs is not None and not overlap_pairs.empty:
            target_rids = overlap_pairs["route_a"].astype(str).head(18).tolist()
        if not target_rids:
            target_rids = rep_seq["route_id"].astype(str).drop_duplicates().head(18).tolist()

        sub_rep = rep_seq[rep_seq["route_id"].astype(str).isin(target_rids)]
        for idx, (rid, grp) in enumerate(sub_rep.groupby("route_id")):
            grp = grp.sort_values("stop_sequence_num")
            if len(grp) < 2:
                continue
            r0, r1 = grp.iloc[0], grp.iloc[-1]
            x0, y0 = _norm(float(r0["stop_lat"]), float(r0["stop_lon"]))
            x1, y1 = _norm(float(r1["stop_lat"]), float(r1["stop_lon"]))
            dist = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
            if dist < 0.06:
                continue
            arcs.append(
                {
                    "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                    "h": round(min(0.28, 0.09 + dist * 0.32), 3),
                    "speed": round(0.22 + (idx % 5) * 0.045, 3),
                    "col": "#2563EB" if idx % 2 == 0 else "#0F766E",
                    "lbl": f"{r0.get('route_short_name', rid)}: {r0.get('stop_name', '')} ↔ {r1.get('stop_name', '')}",
                }
            )

    # Low-coverage gap beacons
    gaps = []
    grid_df = coverage_result.get("grid_df", pd.DataFrame())
    if not grid_df.empty:
        for _, gr in grid_df[~grid_df["is_covered"]].nlargest(16, "nearest_stop_km").iterrows():
            nx, ny = _norm(float(gr["lat"]), float(gr["lon"]))
            gaps.append({"x": nx, "y": ny, "dist_km": round(float(gr["nearest_stop_km"]), 2)})

    cov_pct = float(coverage_result.get("coverage_pct", 0.0))
    toolbar = """
        <button class="tb-btn active" data-gview="both" type="button">Arcs + Radar</button>
        <button class="tb-btn" data-gview="arcs" type="button">Corridor Arcs</button>
        <button class="tb-btn" data-gview="radar" type="button">Coverage Radar</button>
    """
    script = """
        let gView = 'both';
        document.querySelectorAll('[data-gview]').forEach(btn => {
          btn.addEventListener('click', (e) => {
            e.stopPropagation();
            gView = btn.getAttribute('data-gview');
            document.querySelectorAll('[data-gview]').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
          });
        });

        window.onResetHook = () => {
          gView = 'both';
          document.querySelectorAll('[data-gview]').forEach(b => b.classList.toggle('active', b.getAttribute('data-gview') === 'both'));
        };

        let lastHubs = [];
        stage.addEventListener('click', (e) => {
          if (dragMoved || e.target.closest('.stage-toolbar')) return;
          for (const h of lastHubs) {
            const dx = mouseX - h.q.x, dy = mouseY - h.q.y;
            if (dx * dx + dy * dy < 150) {
              pinnedInfo.style.display = 'block';
              pinnedInfo.textContent = `Hub: ${h.obj.name} · ${h.obj.deg} neighbor stops within 1 km`;
              return;
            }
          }
        });

        function bezier3D(a, frac) {
          const u = 1 - frac;
          const x = a.x0 * u + a.x1 * frac;
          const y = a.y0 * u + a.y1 * frac;
          const z = 4 * a.h * frac * u;
          return { x, y, z };
        }

        let start = performance.now();
        function frame(now) {
          stepCamera(now);
          const t = (now - start) / 1000;
          ctx.clearRect(0, 0, W, H);

          // Concentric 3D Radar Rings on z=0
          const radii = [0.14, 0.28, 0.42, 0.54];
          for (let rIdx = 0; rIdx < radii.length; rIdx++) {
            const rad = radii[rIdx];
            ctx.beginPath();
            for (let a = 0; a <= 48; a++) {
              const ang = (a / 48) * Math.PI * 2;
              const p = project(0.5 + Math.cos(ang) * rad, 0.5 + Math.sin(ang) * rad, 0, t, 0.14, 0.0);
              if (a === 0) ctx.moveTo(p.x, p.y); else ctx.lineTo(p.x, p.y);
            }
            ctx.strokeStyle = rIdx === 3 ? 'rgba(37, 99, 235, 0.22)' : 'rgba(148, 163, 184, 0.28)';
            ctx.lineWidth = rIdx === 3 ? 1.2 : 0.85;
            ctx.stroke();
          }

          // Rotating Radar Sweep Sector (when radar visible)
          if (gView === 'both' || gView === 'radar') {
            const sweepAng = t * 0.9;
            const c0 = project(0.5, 0.5, 0, t, 0.14, 0.0);
            ctx.beginPath();
            ctx.moveTo(c0.x, c0.y);
            for (let s = 0; s <= 12; s++) {
              const ang = sweepAng - (s / 12) * 0.55;
              const p = project(0.5 + Math.cos(ang) * 0.54, 0.5 + Math.sin(ang) * 0.54, 0, t, 0.14, 0.0);
              ctx.lineTo(p.x, p.y);
            }
            ctx.closePath();
            const rGrad = ctx.createRadialGradient(c0.x, c0.y, 4, c0.x, c0.y, 160 * c0.s);
            rGrad.addColorStop(0, 'rgba(37, 99, 235, 0.18)');
            rGrad.addColorStop(1, 'rgba(15, 118, 110, 0.04)');
            ctx.fillStyle = rGrad;
            ctx.fill();
          }

          // Sampled Chennai Stops glowing on map plane
          for (const sp of DATA.stops) {
            const q = project(sp[0], sp[1], 0.005, t, 0.14, 0.0);
            ctx.beginPath(); ctx.arc(q.x, q.y, 1.5 * q.s, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(100, 116, 139, 0.36)'; ctx.fill();
          }

          // Underserved Coverage Gap Ripples
          let hoveredGap = null;
          if (gView === 'both' || gView === 'radar') {
            for (const g of DATA.gaps) {
              const q = project(g.x, g.y, 0.01, t, 0.14, 0.0);
              const pulse = 3.5 + ((t * 4 + g.x * 15) % 4.5);
              ctx.beginPath(); ctx.arc(q.x, q.y, pulse * q.s, 0, Math.PI * 2);
              ctx.strokeStyle = 'rgba(180, 83, 9, 0.30)'; ctx.lineWidth = 1; ctx.stroke();
              ctx.beginPath(); ctx.arc(q.x, q.y, 2.7 * q.s, 0, Math.PI * 2);
              ctx.fillStyle = '#B45309'; ctx.fill();
              const dx = mouseX - q.x, dy = mouseY - q.y;
              if (dx * dx + dy * dy < 90) hoveredGap = { g, q };
            }
          }

          // 3D Parabolic Bezier Corridor Arcs + Flying Transit Packets
          if (gView === 'both' || gView === 'arcs') {
            for (let i = 0; i < DATA.arcs.length; i++) {
              const a = DATA.arcs[i];
              ctx.beginPath();
              for (let s = 0; s <= 18; s++) {
                const pt = bezier3D(a, s / 18);
                const q = project(pt.x, pt.y, pt.z, t, 0.14, 0.0);
                if (s === 0) ctx.moveTo(q.x, q.y); else ctx.lineTo(q.x, q.y);
              }
              ctx.strokeStyle = a.col + '52';
              ctx.lineWidth = 1.45;
              ctx.stroke();

              // Animated glowing packet gliding along the 3D arc
              const f = (t * a.speed + i * 0.19) % 1;
              const pk = bezier3D(a, f);
              const pq = project(pk.x, pk.y, pk.z, t, 0.14, 0.0);
              ctx.beginPath(); ctx.arc(pq.x, pq.y, 5.2 * pq.s, 0, Math.PI * 2);
              ctx.fillStyle = a.col + '33'; ctx.fill();
              ctx.beginPath(); ctx.arc(pq.x, pq.y, 2.4 * pq.s, 0, Math.PI * 2);
              ctx.fillStyle = a.col; ctx.fill();
            }
          }

          // Major Transit Hubs on radar plane
          lastHubs = [];
          let hoveredHub = null;
          for (const h of DATA.hubs) {
            const q = project(h.x, h.y, 0.015, t, 0.14, 0.0);
            lastHubs.push({ obj: h, q });
            ctx.beginPath(); ctx.arc(q.x, q.y, 6.8 * q.s, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(37, 99, 235, 0.18)'; ctx.fill();
            ctx.beginPath(); ctx.arc(q.x, q.y, 3.4 * q.s, 0, Math.PI * 2);
            ctx.fillStyle = '#2563EB'; ctx.fill();
            ctx.lineWidth = 1.3; ctx.strokeStyle = '#FFFFFF'; ctx.stroke();
            const dx = mouseX - q.x, dy = mouseY - q.y;
            if (dx * dx + dy * dy < 110) hoveredHub = { h, q };
          }

          if (hoveredHub) {
            tip.style.display = 'block';
            tip.style.left = Math.min(W - 210, Math.max(8, hoveredHub.q.x + 10)) + 'px';
            tip.style.top = Math.max(36, hoveredHub.q.y - 34) + 'px';
            tip.innerHTML = `<strong>${hoveredHub.h.name}</strong><br/>${hoveredHub.h.deg} stops within 1 km`;
          } else if (hoveredGap) {
            tip.style.display = 'block';
            tip.style.left = Math.min(W - 180, Math.max(8, hoveredGap.q.x + 10)) + 'px';
            tip.style.top = Math.max(36, hoveredGap.q.y - 34) + 'px';
            tip.innerHTML = `<strong>Low-Coverage Gap</strong><br/>Nearest stop: ${hoveredGap.g.dist_km} km`;
          } else { tip.style.display = 'none'; }

          requestAnimationFrame(frame);
        }
        requestAnimationFrame(frame);
    """
    _hero_shell(
        eyebrow="3D Geodesic Transit Radar",
        title="Geospatial Overlap & Coverage",
        subtitle="Rotating 3D city radar with live corridor arcs connecting Chennai hubs & gap ripples.",
        pills=[(f"{len(df_s):,}", "Stops"), (f"{cov_pct:.1f}%", "500m Coverage"), (f"{len(arcs)}", "Corridor Arcs")],
        hint="Drag to orbit · Scroll to zoom · Click hubs",
        payload_json=json.dumps({"stops": stop_pts, "hubs": hubs, "arcs": arcs, "gaps": gaps}),
        canvas_script=script,
        height=262,
        toolbar_html=toolbar,
    )


# =====================================================================
# PAGE 5: OPTIMIZATION — 3D SHADED FACET TERRAIN & TRAJECTORY SPLINE
# =====================================================================
def render_3d_optimization_hero(
    route_id: str,
    route_short: str,
    scen_df: pd.DataFrame,
    user_trips: int,
    user_hw: float,
    feasible: bool,
) -> None:
    if scen_df.empty:
        return

    base_row = scen_df[scen_df["scenario"] == "Baseline"].iloc[0]
    user_row = scen_df[scen_df["scenario"] == "User-Defined"].iloc[0]
    best_row = scen_df[scen_df["scenario"] == "Optimal Feasible"].iloc[0]

    max_t = max(1.0, float(scen_df["trips"].max()) * 1.15)
    min_t = max(0.0, float(scen_df["trips"].min()) * 0.8)
    max_h = max(10.0, float(scen_df["headway_min"].max()) * 1.1)
    min_h = max(1.0, float(scen_df["headway_min"].min()) * 0.8)

    color_map = {
        "Baseline": "#64748B",
        "Conservative": "#3B82F6",
        "Increased-Frequency": "#1D4ED8",
        "Reduced-Frequency": "#94A3B8",
        "User-Defined": "#2563EB" if feasible else "#B45309",
        "Optimal Feasible": "#0F766E",
    }

    markers = []
    for _, r in scen_df.iterrows():
        u = float(np.clip((float(r["trips"]) - min_t) / max(1e-4, max_t - min_t) * 0.72 + 0.14, 0.10, 0.90))
        v = float(np.clip((float(r["headway_min"]) - min_h) / max(1e-4, max_h - min_h) * 0.72 + 0.14, 0.10, 0.90))
        markers.append(
            {
                "name": str(r["scenario"]),
                "u": round(u, 4),
                "v": round(v, 4),
                "score": round(float(r["objective_score"]), 1),
                "delta": round(float(r["score_delta"]), 1),
                "trips": int(r["trips"]),
                "hw": round(float(r["headway_min"]), 1),
                "fleet": int(r["est_vehicles"]),
                "feasible": bool(r["feasible"]),
                "col": color_map.get(str(r["scenario"]), "#2563EB"),
            }
        )

    toolbar = """
        <button class="tb-btn active" data-sc="All" type="button">All Scenarios</button>
        <button class="tb-btn" data-sc="User-Defined" type="button">Focus User</button>
        <button class="tb-btn" data-sc="Optimal Feasible" type="button">Focus Optimal</button>
    """
    script = """
        let focusedScenario = 'All';
        document.querySelectorAll('[data-sc]').forEach(btn => {
          btn.addEventListener('click', (e) => {
            e.stopPropagation();
            focusedScenario = btn.getAttribute('data-sc');
            document.querySelectorAll('[data-sc]').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            const m = DATA.markers.find(x => x.name === focusedScenario);
            if (m) {
              pinnedInfo.style.display = 'block';
              pinnedInfo.textContent = `${m.name}: ${m.score}/100 (${m.delta >= 0 ? '+' : ''}${m.delta}) · ${m.trips} trips · ${m.hw}m hw · ${m.fleet} buses`;
            } else {
              pinnedInfo.style.display = 'none';
            }
          });
        });

        window.onResetHook = () => {
          focusedScenario = 'All';
          document.querySelectorAll('[data-sc]').forEach(b => b.classList.toggle('active', b.getAttribute('data-sc') === 'All'));
        };

        let lastMarkers = [];
        stage.addEventListener('click', (e) => {
          if (dragMoved || e.target.closest('.stage-toolbar')) return;
          let best = null, bestD = 180;
          for (const it of lastMarkers) {
            const dx = mouseX - it.q.x, dy = mouseY - it.q.y;
            const d = dx * dx + dy * dy;
            if (d < bestD) { bestD = d; best = it; }
          }
          if (best) {
            focusedScenario = best.m.name;
            pinnedInfo.style.display = 'block';
            pinnedInfo.textContent = `${best.m.name}: ${best.m.score}/100 (${best.m.delta >= 0 ? '+' : ''}${best.m.delta}) · ${best.m.trips} trips · ${best.m.hw}m hw`;
          }
        });

        function surfaceZ(u, v, t) {
          const baseH = 0.02 + 0.22 * Math.pow(u, 0.72) * (1.0 - 0.56 * v);
          const wave = Math.sin(u * 4.5 + t * 1.4) * Math.cos(v * 3.5) * 0.006;
          return baseH + wave;
        }

        function facetColor(h) {
          // Smooth scientific colormap: soft slate -> sky blue -> royal blue -> emerald teal
          const k = Math.max(0, Math.min(1, (h - 0.02) / 0.21));
          if (k < 0.5) {
            const f = k * 2;
            const r = Math.round(226 + (147 - 226) * f);
            const g = Math.round(232 + (197 - 232) * f);
            const b = Math.round(240 + (253 - 240) * f);
            return `rgba(${r},${g},${b},0.78)`;
          } else {
            const f = (k - 0.5) * 2;
            const r = Math.round(147 + (15 - 147) * f);
            const g = Math.round(197 + (118 - 197) * f);
            const b = Math.round(253 + (110 - 253) * f);
            return `rgba(${r},${g},${b},0.78)`;
          }
        }

        let start = performance.now();
        function frame(now) {
          stepCamera(now);
          const t = (now - start) / 1000;
          ctx.clearRect(0, 0, W, H);

          // 1. Filled depth-sorted 3D Quad Terrain Mesh
          const N = 11;
          const quads = [];
          for (let i = 0; i < N; i++) {
            for (let j = 0; j < N; j++) {
              const u0 = i / N, u1 = (i + 1) / N, v0 = j / N, v1 = (j + 1) / N;
              const z00 = surfaceZ(u0, v0, t), z10 = surfaceZ(u1, v0, t);
              const z11 = surfaceZ(u1, v1, t), z01 = surfaceZ(u0, v1, t);
              const p00 = project(u0, v0, z00, t, 0.10, 0.03);
              const p10 = project(u1, v0, z10, t, 0.10, 0.03);
              const p11 = project(u1, v1, z11, t, 0.10, 0.03);
              const p01 = project(u0, v1, z01, t, 0.10, 0.03);
              const avgDepth = (p00.depth + p10.depth + p11.depth + p01.depth) * 0.25;
              const avgH = (z00 + z10 + z11 + z01) * 0.25;
              quads.push({ pts: [p00, p10, p11, p01], depth: avgDepth, h: avgH });
            }
          }
          quads.sort((a, b) => b.depth - a.depth);

          for (const q of quads) {
            ctx.beginPath();
            ctx.moveTo(q.pts[0].x, q.pts[0].y);
            ctx.lineTo(q.pts[1].x, q.pts[1].y);
            ctx.lineTo(q.pts[2].x, q.pts[2].y);
            ctx.lineTo(q.pts[3].x, q.pts[3].y);
            ctx.closePath();
            ctx.fillStyle = facetColor(q.h);
            ctx.fill();
            ctx.strokeStyle = 'rgba(255, 255, 255, 0.55)';
            ctx.lineWidth = 0.75;
            ctx.stroke();
          }

          // 2. Glowing Optimization Trajectory Path: Baseline -> Conservative -> User -> Optimal
          const order = ['Baseline', 'Conservative', 'User-Defined', 'Optimal Feasible'];
          const trajPts = order.map(name => DATA.markers.find(m => m.name === name)).filter(Boolean);
          if (trajPts.length >= 2) {
            const trajProj = trajPts.map(m => {
              const zSurf = surfaceZ(m.u, m.v, t) + 0.025;
              return { m, q: project(m.u, m.v, zSurf, t, 0.10, 0.03), u: m.u, v: m.v, z: zSurf };
            });

            ctx.beginPath();
            for (let i = 0; i < trajProj.length; i++) {
              if (i === 0) ctx.moveTo(trajProj[i].q.x, trajProj[i].q.y);
              else ctx.lineTo(trajProj[i].q.x, trajProj[i].q.y);
            }
            ctx.strokeStyle = '#0F172A';
            ctx.lineWidth = 2.2;
            ctx.stroke();

            // Animated optimization particle traveling along improvement path
            const frac = (t * 0.32) % 1;
            const segTotal = trajProj.length - 1;
            const pos = frac * segTotal;
            const idx = Math.min(segTotal - 1, Math.floor(pos));
            const f = pos - idx;
            const ax = trajProj[idx].u + (trajProj[idx+1].u - trajProj[idx].u) * f;
            const ay = trajProj[idx].v + (trajProj[idx+1].v - trajProj[idx].v) * f;
            const az = trajProj[idx].z + (trajProj[idx+1].z - trajProj[idx].z) * f;
            const pq = project(ax, ay, az, t, 0.10, 0.03);
            ctx.beginPath(); ctx.arc(pq.x, pq.y, 7.5 * pq.s, 0, Math.PI * 2);
            ctx.fillStyle = 'rgba(15, 118, 110, 0.28)'; ctx.fill();
            ctx.beginPath(); ctx.arc(pq.x, pq.y, 3.6 * pq.s, 0, Math.PI * 2);
            ctx.fillStyle = '#0F766E'; ctx.fill();
          }

          // 3. Scenario Diamond Beacons floating on terrain surface
          const projected = DATA.markers.map(m => {
            const zSurf = surfaceZ(m.u, m.v, t) + 0.025;
            return { m, q: project(m.u, m.v, zSurf, t, 0.10, 0.03) };
          }).sort((a, b) => b.q.depth - a.q.depth);
          lastMarkers = projected;

          let hovered = null;
          for (const it of projected) {
            const { m, q } = it;
            const isFocus = focusedScenario === 'All' || focusedScenario === m.name;
            ctx.globalAlpha = isFocus ? 1.0 : 0.28;

            const sz = (focusedScenario === m.name ? 7.2 : 5.4) * q.s;
            ctx.beginPath();
            ctx.moveTo(q.x, q.y - sz);
            ctx.lineTo(q.x + sz, q.y);
            ctx.lineTo(q.x, q.y + sz);
            ctx.lineTo(q.x - sz, q.y);
            ctx.closePath();
            ctx.fillStyle = m.col;
            ctx.fill();
            ctx.lineWidth = 1.6;
            ctx.strokeStyle = '#FFFFFF';
            ctx.stroke();
            ctx.globalAlpha = 1.0;

            const dx = mouseX - q.x, dy = mouseY - q.y;
            if (dx * dx + dy * dy < 150) hovered = it;
          }

          if (hovered) {
            const m = hovered.m;
            tip.style.display = 'block';
            tip.style.left = Math.min(W - 220, Math.max(8, hovered.q.x + 10)) + 'px';
            tip.style.top = Math.max(36, hovered.q.y - 36) + 'px';
            tip.innerHTML = `<strong>${m.name}</strong> (${m.feasible ? 'Feasible' : 'Flagged'})<br/>Score: ${m.score}/100 (${m.delta >= 0 ? '+' : ''}${m.delta}) · ${m.trips} trips · ${m.hw}m hw`;
          } else { tip.style.display = 'none'; }

          requestAnimationFrame(frame);
        }
        requestAnimationFrame(frame);
    """
    status = "Feasible" if feasible else "Constraint Flag"
    _hero_shell(
        eyebrow=f"3D Shaded Objective Surface · {route_id}",
        title=f"Schedule Trade-Offs (Route {route_short})",
        subtitle="3D shaded Trips × Headway terrain with animated Baseline → Optimal optimization path.",
        pills=[
            (f"{base_row['objective_score']:.1f}", "Baseline"),
            (f"{user_row['objective_score']:.1f}", "User Score"),
            (f"{best_row['objective_score']:.1f}", "Optimal"),
            (f"{user_trips}t / {user_hw:.0f}m", status),
        ],
        hint="Drag to orbit 360° · Scroll to zoom · Click diamonds",
        payload_json=json.dumps({"markers": markers}),
        canvas_script=script,
        height=262,
        toolbar_html=toolbar,
    )
