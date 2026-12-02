"""Tests run against the real SUMO simulator (no mocks)."""
import pytest

from stfo import config as C
from stfo.controllers import FixedTimeController
from stfo.env import STATE_DIM, TrafficEnv
from stfo.network import build_routes


@pytest.fixture()
def env():
    e = TrafficEnv(episode_seconds=120)
    yield e
    e.close()


def test_reset_returns_valid_state(env):
    obs = env.reset("medium", seed=1)
    assert obs.shape == (STATE_DIM,)
    assert ((obs >= 0) & (obs <= 1)).all()


def test_all_scenarios_have_routes():
    for sc in C.SCENARIOS:
        assert build_routes(sc, 0).exists()
    with pytest.raises(ValueError):
        build_routes("nonexistent", 0)


def test_min_green_is_respected(env):
    env.reset("medium", seed=2)
    env.target = 1  # ask for a switch immediately
    for _ in range(C.MIN_GREEN - 3):
        env.advance(1)
    assert env.green == 0 and env.stage == "green"


def test_switch_goes_through_yellow_and_all_red(env):
    env.reset("low", seed=3)
    env.target = 1
    stages = []
    for _ in range(C.MIN_GREEN + C.YELLOW + C.ALL_RED + 2):
        env.advance(1)
        stages.append(env.stage)
    assert "yellow" in stages and "allred" in stages
    assert stages.index("yellow") < stages.index("allred")
    assert env.green == 1


def test_no_conflicting_greens(env):
    env.reset("high", seed=4)
    for _ in range(60):
        sig = env.signal_by_direction()
        ns = {sig["N"], sig["S"]}
        ew = {sig["E"], sig["W"]}
        assert not ("green" in ns and "green" in ew)
        env.advance(1)


def test_max_green_forces_switch(env):
    env.reset("low", seed=5)
    env.target = 0  # never ask to switch
    env.advance(C.MAX_GREEN + C.YELLOW + C.ALL_RED + 2)
    assert env.green == 1


def test_episode_terminates_and_metrics_real(env):
    obs = env.reset("medium", seed=6)
    ctrl = FixedTimeController()
    done = False
    while not done:
        obs, r, done, _ = env.step(ctrl.act(obs, env))
        assert r <= 0
    m = env.metrics.summary()
    assert m["vehicles_departed"] > 0
    assert m["avg_wait_time_s"] >= 0


def test_same_seed_is_reproducible():
    results = []
    for _ in range(2):
        e = TrafficEnv(episode_seconds=100)
        obs = e.reset("medium", seed=11)
        c, done = FixedTimeController(), False
        while not done:
            obs, _, done, _ = e.step(c.act(obs, e))
        results.append(e.metrics.summary()["throughput"])
        e.close()
    assert results[0] == results[1]
