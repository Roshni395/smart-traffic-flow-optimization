"""Render a real simulator snapshot as an SVG top-down intersection."""
from __future__ import annotations

_COL = {"green": "#22c55e", "yellow": "#facc15", "red": "#ef4444"}
_LIGHT_POS = {"N": (-11, 11), "E": (11, 11), "S": (11, -11), "W": (-11, -11)}
_CAR_COLORS = ["#38bdf8", "#a78bfa", "#fb923c", "#f472b6", "#34d399", "#e2e8f0"]


def snapshot_svg(snap: dict, size: int = 520, view: float = 110.0) -> str:
    """Draw roads, signal heads and every vehicle from a TrafficEnv.snapshot()."""
    w = 2 * view
    parts = [
        f'<svg viewBox="{-view} {-view} {w} {w}" width="{size}" height="{size}" '
        'xmlns="http://www.w3.org/2000/svg" style="background:#0b1220;border-radius:12px">',
        # roads
        f'<rect x="-8" y="{-view}" width="16" height="{w}" fill="#1f2937"/>',
        f'<rect x="{-view}" y="-8" width="{w}" height="16" fill="#1f2937"/>',
        f'<line x1="0" y1="{-view}" x2="0" y2="-8" stroke="#475569" stroke-width="0.4" stroke-dasharray="3 3"/>',
        f'<line x1="0" y1="8" x2="0" y2="{view}" stroke="#475569" stroke-width="0.4" stroke-dasharray="3 3"/>',
        f'<line x1="{-view}" y1="0" x2="-8" y2="0" stroke="#475569" stroke-width="0.4" stroke-dasharray="3 3"/>',
        f'<line x1="8" y1="0" x2="{view}" y2="0" stroke="#475569" stroke-width="0.4" stroke-dasharray="3 3"/>',
    ]
    for d, (x, y) in _LIGHT_POS.items():
        col = _COL[snap["signals"][d]]
        parts.append(f'<circle cx="{x}" cy="{-y}" r="2.6" fill="{col}" stroke="#0b1220" stroke-width="0.6"/>')
        parts.append(f'<text x="{x * 1.55}" y="{-y * 1.55}" fill="#94a3b8" font-size="5" '
                     f'text-anchor="middle" dominant-baseline="middle">{d}</text>')
    for i, v in enumerate(snap["vehicles"]):
        if abs(v["x"]) > view or abs(v["y"]) > view:
            continue
        color = "#ef4444" if v["speed"] < 0.1 else _CAR_COLORS[hash(v["id"]) % len(_CAR_COLORS)]
        parts.append(
            f'<g transform="translate({v["x"]:.1f},{-v["y"]:.1f}) rotate({v["angle"]:.0f})">'
            f'<rect x="-1" y="-2.5" width="2" height="5" rx="0.5" fill="{color}"/></g>'
        )
    parts.append("</svg>")
    return "".join(parts)
