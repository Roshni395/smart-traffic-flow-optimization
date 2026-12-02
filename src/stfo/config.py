"""Central configuration: paths, signal timing and scenario definitions."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUMO_DIR = ROOT / "sumo"
NET_FILE = SUMO_DIR / "intersection.net.xml"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
MODEL_PATH = MODELS_DIR / "dqn_traffic.pt"

# ---- Geometry -------------------------------------------------------------
ARM_LENGTH = 200.0          # metres from centre to each arm end
LANES_PER_ARM = 2           # lane 0 = right/straight, lane 1 = left turn lane
SPEED_LIMIT = 13.89         # 50 km/h in m/s
DIRECTIONS = ("N", "E", "S", "W")

# ---- Signal timing (seconds) ----------------------------------------------
MIN_GREEN = 10              # a green phase cannot be cut short before this
YELLOW = 3                  # amber clearance
ALL_RED = 2                 # all-red clearance
MAX_GREEN = 60              # safety cap so no approach starves
DECISION_INTERVAL = 5       # agent acts every 5 simulated seconds
FIXED_GREEN = 30            # fixed-time controller green per phase

# ---- Episode ----------------------------------------------------------------
EPISODE_SECONDS = 900       # 15 simulated minutes per episode

# ---- Scenarios: vehicles per hour on each approach --------------------------
# Each approach splits 60% straight, 20% right, 20% left.
SCENARIOS: dict[str, dict[str, int]] = {
    "low":     {"N": 300,  "E": 300,  "S": 300,  "W": 300},
    "medium":  {"N": 600,  "E": 600,  "S": 600,  "W": 600},
    "high":    {"N": 900,  "E": 900,  "S": 900,  "W": 900},
    "unequal": {"N": 1000, "E": 250,  "S": 900,  "W": 200},
}
TURN_SPLIT = {"straight": 0.6, "right": 0.2, "left": 0.2}
