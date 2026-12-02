"""Builds the SUMO four-way intersection network and per-scenario route files."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from . import config as C


def sumo_home() -> Path:
    """Locate SUMO installed through the `eclipse-sumo` pip package."""
    env = os.environ.get("SUMO_HOME")
    if env and Path(env).exists():
        return Path(env)
    import sumo  # type: ignore

    return Path(sumo.SUMO_HOME)


def sumo_binary(name: str = "sumo") -> str:
    exe = sumo_home() / "bin" / (name + (".exe" if sys.platform == "win32" else ""))
    return str(exe)


_POS = {
    "N": (0.0, C.ARM_LENGTH),
    "E": (C.ARM_LENGTH, 0.0),
    "S": (0.0, -C.ARM_LENGTH),
    "W": (-C.ARM_LENGTH, 0.0),
}

# destination arm for (origin, movement) as seen by a driver arriving from `origin`
_DEST = {
    "N": {"straight": "S", "right": "W", "left": "E"},
    "E": {"straight": "W", "right": "N", "left": "S"},
    "S": {"straight": "N", "right": "E", "left": "W"},
    "W": {"straight": "E", "right": "S", "left": "N"},
}


def build_network(force: bool = False) -> Path:
    """Generate nodes/edges and run netconvert once. Returns the .net.xml path."""
    if C.NET_FILE.exists() and not force:
        return C.NET_FILE
    C.SUMO_DIR.mkdir(parents=True, exist_ok=True)
    nodes = C.SUMO_DIR / "intersection.nod.xml"
    edges = C.SUMO_DIR / "intersection.edg.xml"

    lines = ['<nodes>', '  <node id="C" x="0" y="0" type="traffic_light"/>']
    for d, (x, y) in _POS.items():
        lines.append(f'  <node id="{d}" x="{x}" y="{y}" type="priority"/>')
    lines.append("</nodes>")
    nodes.write_text("\n".join(lines), encoding="utf-8")

    lines = ["<edges>"]
    for d in C.DIRECTIONS:
        lines.append(
            f'  <edge id="{d}_in" from="{d}" to="C" numLanes="{C.LANES_PER_ARM}" '
            f'speed="{C.SPEED_LIMIT}"/>'
        )
        lines.append(
            f'  <edge id="{d}_out" from="C" to="{d}" numLanes="{C.LANES_PER_ARM}" '
            f'speed="{C.SPEED_LIMIT}"/>'
        )
    lines.append("</edges>")
    edges.write_text("\n".join(lines), encoding="utf-8")

    cmd = [
        sumo_binary("netconvert"),
        "--node-files", str(nodes),
        "--edge-files", str(edges),
        "--output-file", str(C.NET_FILE),
        "--no-turnarounds", "true",
        "--tls.default-type", "static",
        "--junctions.corner-detail", "5",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not C.NET_FILE.exists():
        raise RuntimeError(f"netconvert failed:\n{res.stdout}\n{res.stderr}")
    return C.NET_FILE


def build_routes(scenario: str, seed: int, out_dir: Path | None = None) -> Path:
    """Write a SUMO route file with Poisson arrivals for the chosen scenario."""
    if scenario not in C.SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {list(C.SCENARIOS)}")
    out_dir = out_dir or (C.SUMO_DIR / "routes")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{scenario}_{seed}.rou.xml"

    lines = [
        "<routes>",
        '  <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5" minGap="2.5" '
        f'maxSpeed="{C.SPEED_LIMIT}" color="0,180,255"/>',
    ]
    for origin, vph in C.SCENARIOS[scenario].items():
        for move, frac in C.TURN_SPLIT.items():
            dest = _DEST[origin][move]
            rate = vph * frac
            if rate <= 0:
                continue
            lines.append(
                f'  <flow id="f_{origin}_{move}" type="car" begin="0" end="{C.EPISODE_SECONDS}" '
                f'from="{origin}_in" to="{dest}_out" departLane="best" departSpeed="max" '
                f'period="exp({rate / 3600:.6f})"/>'
            )
    lines.append("</routes>")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
