"""SUMO/TraCI traffic-signal environment with a safe signal state machine.

The environment owns the signal logic, so *every* controller (fixed-time or DQN)
is subject to the same safety rules:

* a green phase cannot end before ``MIN_GREEN`` seconds,
* every change goes green -> yellow -> all-red -> green,
* a green phase is forced to end after ``MAX_GREEN`` seconds.

Actions: 0 = give green to North-South, 1 = give green to East-West.
"""
from __future__ import annotations

import itertools
import os
import tempfile
from dataclasses import dataclass, field

import numpy as np

from . import config as C
from .network import _DEST, build_network, build_routes, sumo_binary

import traci  # noqa: E402

NS, EW = 0, 1
AXIS = {"N": NS, "S": NS, "E": EW, "W": EW}
STATE_DIM = 4 * 3 + 2 + 2  # per-approach (queue, count, max wait) + phase one-hot + timers
N_ACTIONS = 2
_label_counter = itertools.count()


@dataclass
class Metrics:
    """Episode metrics collected from real simulator observations."""

    wait_vehicle_seconds: float = 0.0   # sum over seconds of #halting vehicles
    queue_samples: list[float] = field(default_factory=list)
    departed: int = 0
    arrived: int = 0
    travel_times: list[float] = field(default_factory=list)

    def summary(self) -> dict[str, float]:
        tt = self.travel_times
        return {
            "avg_wait_time_s": self.wait_vehicle_seconds / max(self.departed, 1),
            "avg_queue_length": float(np.mean(self.queue_samples)) if self.queue_samples else 0.0,
            "max_queue_length": float(np.max(self.queue_samples)) if self.queue_samples else 0.0,
            "throughput": float(self.arrived),
            "avg_travel_time_s": float(np.mean(tt)) if tt else 0.0,
            "vehicles_departed": float(self.departed),
        }


class TrafficEnv:
    def __init__(self, scenario: str = "medium", seed: int = 0, episode_seconds: int | None = None):
        self.scenario = scenario
        self.seed = seed
        self.episode_seconds = episode_seconds or C.EPISODE_SECONDS
        self.label = f"stfo{os.getpid()}_{next(_label_counter)}"
        self.conn = None
        self._links: list[tuple[str, bool]] = []  # per signal index: (axis dir, is_left)
        self.metrics = Metrics()
        self.n_switches = 0

    # ------------------------------------------------------------------ setup
    def reset(self, scenario: str | None = None, seed: int | None = None) -> np.ndarray:
        self.close()
        if scenario is not None:
            self.scenario = scenario
        if seed is not None:
            self.seed = seed
        net = build_network()
        routes = build_routes(self.scenario, self.seed)
        cmd = [
            sumo_binary("sumo"), "-n", str(net), "-r", str(routes),
            "--seed", str(self.seed), "--step-length", "1",
            "--no-step-log", "true", "--no-warnings", "true",
            "--waiting-time-memory", "300", "--time-to-teleport", "-1",
            "--collision.action", "none",
        ]
        traci.start(cmd, label=self.label)
        self.conn = traci.getConnection(self.label)
        self._index_links()
        self.metrics = Metrics()
        self._depart_time: dict[str, float] = {}
        self.n_switches = 0
        self.sim_time = 0
        # signal machine
        self.green = NS
        self.stage = "green"          # green | yellow | allred
        self.stage_timer = 0
        self.green_timer = 0
        self.target = NS
        self._apply_signal()
        # warm the first observation
        self._advance(1)
        return self.observe()

    def _index_links(self) -> None:
        self._links = []
        for group in self.conn.trafficlight.getControlledLinks("C"):
            in_lane, out_lane, _ = group[0]
            origin = in_lane.split("_")[0]
            dest = out_lane.split("_")[0]
            is_left = _DEST[origin]["left"] == dest
            self._links.append((origin, is_left))

    def close(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None

    # --------------------------------------------------------------- signals
    def _signal_string(self) -> str:
        out = []
        for origin, is_left in self._links:
            axis = AXIS[origin]
            if self.stage == "allred":
                out.append("r")
            elif axis == self.green:
                out.append("y" if self.stage == "yellow" else ("g" if is_left else "G"))
            else:
                out.append("r")
        return "".join(out)

    def _apply_signal(self) -> None:
        self.conn.trafficlight.setRedYellowGreenState("C", self._signal_string())

    def signal_by_direction(self) -> dict[str, str]:
        """Colour shown to each approach: 'green' | 'yellow' | 'red'."""
        res = {}
        for d in C.DIRECTIONS:
            if self.stage == "allred" or AXIS[d] != self.green:
                res[d] = "red"
            else:
                res[d] = "yellow" if self.stage == "yellow" else "green"
        return res

    def _tick_signal(self) -> None:
        """Advance the safety state machine by one second."""
        if self.stage == "green":
            self.green_timer += 1
            want_switch = self.target != self.green and self.green_timer >= C.MIN_GREEN
            if self.green_timer >= C.MAX_GREEN:
                want_switch = True
                self.target = 1 - self.green
            if want_switch:
                self.stage, self.stage_timer = "yellow", 0
        elif self.stage == "yellow":
            self.stage_timer += 1
            if self.stage_timer >= C.YELLOW:
                self.stage, self.stage_timer = "allred", 0
        elif self.stage == "allred":
            self.stage_timer += 1
            if self.stage_timer >= C.ALL_RED:
                self.green = 1 - self.green
                self.target = self.green
                self.stage, self.green_timer = "green", 0
                self.n_switches += 1
        self._apply_signal()

    # ------------------------------------------------------------ observation
    def _approach_stats(self) -> dict[str, tuple[int, int, float]]:
        res = {}
        for d in C.DIRECTIONS:
            e = f"{d}_in"
            res[d] = (
                self.conn.edge.getLastStepHaltingNumber(e),
                self.conn.edge.getLastStepVehicleNumber(e),
                self.conn.edge.getWaitingTime(e),
            )
        return res

    def observe(self) -> np.ndarray:
        stats = self._approach_stats()
        v = []
        for d in C.DIRECTIONS:
            halt, count, wait = stats[d]
            v += [min(halt / 20.0, 1.0), min(count / 30.0, 1.0), min(wait / 600.0, 1.0)]
        v += [1.0 if self.green == NS else 0.0, 1.0 if self.green == EW else 0.0]
        v += [min(self.green_timer / C.MAX_GREEN, 1.0), 1.0 if self.stage != "green" else 0.0]
        return np.asarray(v, dtype=np.float32)

    # ------------------------------------------------------------------ step
    def _advance(self, seconds: int) -> float:
        reward_acc = 0.0
        for _ in range(seconds):
            self._tick_signal()
            self.conn.simulationStep()
            self.sim_time += 1
            for vid in self.conn.simulation.getDepartedIDList():
                self._depart_time[vid] = self.sim_time
                self.metrics.departed += 1
            for vid in self.conn.simulation.getArrivedIDList():
                self.metrics.arrived += 1
                t0 = self._depart_time.pop(vid, None)
                if t0 is not None:
                    self.metrics.travel_times.append(self.sim_time - t0)
            stats = self._approach_stats()
            halting = sum(s[0] for s in stats.values())
            waiting = sum(s[2] for s in stats.values())
            self.metrics.wait_vehicle_seconds += halting
            self.metrics.queue_samples.append(float(halting))
            reward_acc += -(halting + 0.02 * waiting) / 20.0
        return reward_acc / max(seconds, 1)

    def advance(self, seconds: int = 1) -> float:
        """Advance the real simulation (used by the dashboard for smooth animation)."""
        return self._advance(seconds)

    def step(self, action: int):
        """Apply an action, simulate DECISION_INTERVAL seconds, return transition."""
        self.target = int(action)
        reward = self._advance(C.DECISION_INTERVAL)
        reward = float(np.clip(reward, -10.0, 0.0))
        done = self.sim_time >= self.episode_seconds
        return self.observe(), reward, done, {"time": self.sim_time}

    # ------------------------------------------------------- dashboard hooks
    def snapshot(self) -> dict:
        """Real vehicle positions, signals and queues for the live dashboard."""
        vehicles = []
        cx, cy = self.conn.junction.getPosition("C")  # SUMO offsets the network origin
        for vid in self.conn.vehicle.getIDList():
            x, y = self.conn.vehicle.getPosition(vid)
            vehicles.append({
                "id": vid, "x": x - cx, "y": y - cy,
                "angle": self.conn.vehicle.getAngle(vid),
                "speed": self.conn.vehicle.getSpeed(vid),
            })
        stats = self._approach_stats()
        return {
            "time": self.sim_time,
            "vehicles": vehicles,
            "signals": self.signal_by_direction(),
            "stage": self.stage,
            "green": "NS" if self.green == NS else "EW",
            "green_timer": self.green_timer,
            "queues": {d: stats[d][0] for d in C.DIRECTIONS},
            "metrics": self.metrics.summary(),
        }


def tmp_dir() -> str:
    return tempfile.gettempdir()
