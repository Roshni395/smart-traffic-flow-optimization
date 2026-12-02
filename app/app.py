"""Streamlit dashboard. Every number and vehicle shown comes from the SUMO simulator."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from stfo import config as C  # noqa: E402
from stfo.controllers import DQNController, FixedTimeController  # noqa: E402
from stfo.env import TrafficEnv  # noqa: E402
from stfo.render import snapshot_svg  # noqa: E402

st.set_page_config(page_title="Smart Traffic Flow Optimization", page_icon="🚦", layout="wide")
st.markdown(
    """<style>
    .block-container {padding-top: 1.5rem;}
    .card {background:#111a2e;border:1px solid #1e2b47;border-radius:12px;padding:14px 18px;}
    .big {font-size:2rem;font-weight:700;color:#38bdf8;}
    h1,h2,h3 {color:#e2e8f0;}
    </style>""",
    unsafe_allow_html=True,
)

MODEL_OK = C.MODEL_PATH.exists()
SPEED = {"Slow": 0.15, "Normal": 0.05, "Fast": 0.0}


@st.cache_resource
def load_agent():
    from stfo.dqn import DQNAgent
    return DQNAgent.load(C.MODEL_PATH)


def make_controller(name: str):
    if name == "DQN":
        return DQNController(load_agent())
    return FixedTimeController()


def metric_cards(m: dict, snap: dict) -> None:
    c = st.columns(5)
    c[0].metric("Sim time", f"{snap['time']} s")
    c[1].metric("Avg wait", f"{m['avg_wait_time_s']:.1f} s")
    c[2].metric("Avg queue", f"{m['avg_queue_length']:.1f}")
    c[3].metric("Throughput", f"{m['throughput']:.0f}")
    c[4].metric("Avg travel", f"{m['avg_travel_time_s']:.1f} s")


def sim_tick(env: TrafficEnv, ctrl, obs):
    """Advance one simulated second; controller decides every DECISION_INTERVAL seconds."""
    if env.sim_time % C.DECISION_INTERVAL == 0:
        obs = env.observe()
        env.target = ctrl.act(obs, env)
    env.advance(1)
    return obs


# ------------------------------------------------------------------ pages
def page_home():
    st.title("🚦 Smart Traffic Flow Optimization Using Reinforcement Learning")
    st.caption("BTech Data Science project · Deep Q-Network vs fixed-time signals in SUMO")
    st.markdown(
        "A **DQN agent** learns to control the traffic lights of a four-way intersection "
        "by observing queues and waiting times in the **SUMO** traffic simulator, and is "
        "compared with a conventional **fixed-time** controller under identical traffic."
    )
    a, b = st.columns(2)
    with a:
        st.subheader("Objectives")
        st.markdown(
            "- Reduce vehicle waiting time and queue length\n"
            "- Increase throughput and cut travel time\n"
            "- Keep signalling safe: minimum green, yellow and all-red clearance\n"
            "- Test fairly on low, medium, high and unequal traffic"
        )
    with b:
        st.subheader("System architecture")
        st.graphviz_chart(
            """digraph G { rankdir=LR; node [shape=box, style=filled, fillcolor="#111a2e",
            fontcolor="#e2e8f0", color="#38bdf8"]; edge [color="#94a3b8"];
            SUMO [label="SUMO simulator\\n(vehicles, lights)"];
            ENV [label="TrafficEnv (TraCI)\\nstate · reward · safe signals"];
            AG [label="DQN agent\\nQ-net · target · replay"];
            UI [label="Streamlit dashboard"];
            SUMO -> ENV [label="observations"]; ENV -> AG [label="state, reward"];
            AG -> ENV [label="action"]; ENV -> SUMO [label="signal states"];
            ENV -> UI; AG -> UI; }"""
        )
    st.subheader("Traffic scenarios (vehicles per hour per approach)")
    st.dataframe(pd.DataFrame(C.SCENARIOS).T, use_container_width=True)
    if not MODEL_OK:
        st.warning("No trained model found yet. Run `python -m stfo.train` first.")


def page_live():
    st.title("Live Simulation")
    left, right = st.columns([1, 2])
    with left:
        scenario = st.selectbox("Traffic density", list(C.SCENARIOS), index=1)
        options = ["Fixed-time"] + (["DQN"] if MODEL_OK else [])
        ctrl_name = st.selectbox("Controller", options)
        speed = st.select_slider("Speed", list(SPEED), value="Normal")
        seed = st.number_input("Random seed", 0, 9999, 0)
        c1, c2, c3 = st.columns(3)
        start = c1.button("▶ Start", use_container_width=True)
        pause = c2.button("⏸ Pause", use_container_width=True)
        reset = c3.button("⟲ Reset", use_container_width=True)

    ss = st.session_state
    if reset or "live_env" not in ss or ss.get("live_cfg") != (scenario, ctrl_name, seed):
        if ss.get("live_env"):
            ss.live_env.close()
        env = TrafficEnv()
        env.reset(scenario=scenario, seed=int(seed))
        ss.live_env, ss.live_ctrl = env, make_controller(ctrl_name)
        ss.live_cfg, ss.running = (scenario, ctrl_name, seed), False
    if start:
        ss.running = True
    if pause:
        ss.running = False

    env: TrafficEnv = ss.live_env
    with right:
        view, cards = st.empty(), st.empty()

    def draw():
        snap = env.snapshot()
        view.markdown(snapshot_svg(snap), unsafe_allow_html=True)
        with cards.container():
            metric_cards(snap["metrics"], snap)
            st.caption(f"Green: **{snap['green']}** ({snap['stage']}, {snap['green_timer']} s) · "
                       f"queues {snap['queues']} · red cars = stopped")

    draw()
    if ss.running:
        steps = 0
        while ss.running and env.sim_time < env.episode_seconds and steps < 300:
            sim_tick(env, ss.live_ctrl, None)
            draw()
            time.sleep(SPEED[speed])
            steps += 1
        if env.sim_time >= env.episode_seconds:
            ss.running = False
            st.success("Episode finished.")
        else:
            st.rerun()


def page_agent():
    st.title("RL Agent")
    if not MODEL_OK:
        st.warning("Train the model first: `python -m stfo.train`.")
        return
    log_path = C.RESULTS_DIR / "training_log.csv"
    if log_path.exists():
        log = pd.read_csv(log_path)
        a, b = st.columns(2)
        a.plotly_chart(px.line(log, x="episode", y="total_reward", color="scenario",
                               title="Training reward per episode (by scenario)",
                               template="plotly_dark"), use_container_width=True)
        b.plotly_chart(px.line(log, x="episode", y="avg_wait_time_s", color="scenario",
                               title="Average wait time during training", template="plotly_dark"),
                       use_container_width=True)
    st.subheader("Live agent decisions")
    scenario = st.selectbox("Scenario", list(C.SCENARIOS), index=2, key="rl_sc")
    n = st.slider("Decisions to run (each = 5 simulated s)", 10, 120, 40)
    if st.button("Run agent"):
        agent = load_agent()
        env = TrafficEnv()
        obs = env.reset(scenario=scenario, seed=7)
        names = ["N queue", "N cars", "N wait", "E queue", "E cars", "E wait",
                 "S queue", "S cars", "S wait", "W queue", "W cars", "W wait",
                 "NS green", "EW green", "green timer", "in transition"]
        ph_state, ph_q, ph_r = st.columns(3)
        s_box, q_box, r_box, info = ph_state.empty(), ph_q.empty(), ph_r.empty(), st.empty()
        rewards = []
        for i in range(n):
            q = agent.q_values(obs)
            action = int(q.argmax())
            obs_next, r, done, _ = env.step(action)
            rewards.append(r)
            s_box.dataframe(pd.DataFrame({"feature": names, "value": obs.round(2)}), height=420)
            q_box.plotly_chart(go.Figure(go.Bar(x=["NS green", "EW green"], y=q, marker_color=["#38bdf8", "#a78bfa"]))
                               .update_layout(template="plotly_dark", title="Q-values", height=300),
                               use_container_width=True, key=f"q{i}")
            r_box.plotly_chart(px.line(y=rewards, title="Reward", template="plotly_dark")
                               .update_layout(height=300), use_container_width=True, key=f"r{i}")
            info.info(f"Step {i + 1}: chose **{'NS' if action == 0 else 'EW'} green** "
                      f"(reward {r:.2f}, sim time {env.sim_time}s)")
            obs = obs_next
            if done:
                break
        env.close()


def page_compare():
    st.title("Performance Comparison")
    raw_path = C.RESULTS_DIR / "comparison_raw.csv"
    if not raw_path.exists():
        st.warning("No results yet. Run `python -m stfo.evaluate`.")
        return
    raw = pd.read_csv(raw_path)
    cols = {"avg_wait_time_s": "Avg wait time (s)", "avg_queue_length": "Avg queue length (vehicles)",
            "throughput": "Throughput (vehicles)", "avg_travel_time_s": "Avg travel time (s)"}
    summary = raw.groupby(["scenario", "controller"])[list(cols)].mean().reset_index()
    cs = st.columns(2)
    for i, (k, label) in enumerate(cols.items()):
        fig = px.bar(summary, x="scenario", y=k, color="controller", barmode="group",
                     title=label, template="plotly_dark",
                     color_discrete_map={"Fixed-time": "#94a3b8", "DQN": "#38bdf8"})
        cs[i % 2].plotly_chart(fig, use_container_width=True)
    st.subheader("Measured results (mean over evaluation seeds)")
    st.dataframe(summary.round(2), use_container_width=True)
    st.caption(f"Averaged over {raw['seed'].nunique()} seeds per scenario; evaluation seeds are "
               "separate from training seeds. Results are reported as measured, whichever way they go.")

    st.subheader("Side-by-side simulation (identical traffic, same seed)")
    sc = st.selectbox("Scenario", list(C.SCENARIOS), index=2, key="cmp_sc")
    if st.button("Run side-by-side") and MODEL_OK:
        envs = [TrafficEnv(), TrafficEnv()]
        ctrls = [FixedTimeController(), DQNController(load_agent())]
        for e in envs:
            e.reset(scenario=sc, seed=3)
        cols2 = st.columns(2)
        views = [c.empty() for c in cols2]
        stats = [c.empty() for c in cols2]
        for c, name in zip(cols2, ["Fixed-time", "DQN"]):
            c.subheader(name)
        for t in range(300):
            for i in range(2):
                sim_tick(envs[i], ctrls[i], None)
            if t % 2 == 0:
                for i in range(2):
                    snap = envs[i].snapshot()
                    views[i].markdown(snapshot_svg(snap, size=400), unsafe_allow_html=True)
                    m = snap["metrics"]
                    stats[i].caption(f"t={snap['time']}s · avg wait {m['avg_wait_time_s']:.1f}s · "
                                     f"queue {snap['queues']} · throughput {m['throughput']:.0f}")
        for e in envs:
            e.close()


def page_about():
    st.title("About")
    st.subheader("Methodology")
    st.markdown(
        f"""
- **Simulator:** SUMO driven through TraCI (CityFlow has no Windows build).
- **State (16 values):** per approach the halting vehicles, vehicle count and waiting time,
  plus the current phase, time in green and a transition flag.
- **Actions:** give green to North-South or to East-West. Decision every {C.DECISION_INTERVAL} s.
- **Reward:** negative of queued vehicles and accumulated waiting time (scaled).
- **Safety:** min green {C.MIN_GREEN}s, yellow {C.YELLOW}s, all-red {C.ALL_RED}s, max green {C.MAX_GREEN}s.
  The environment enforces these for every controller, so the agent cannot break them.
- **DQN:** 2 hidden layers of 64, Adam, Huber loss, replay buffer, target network, epsilon-greedy,
  Bellman target `r + γ·max Q_target(s',a')`.
- **Fair comparison:** both controllers run on the same scenario and the same random seeds,
  and evaluation seeds are different from training seeds.
        """
    )
    st.subheader("Research foundation")
    st.markdown(
        "- Mnih et al. (2015), *Human-level control through deep reinforcement learning*, Nature.\n"
        "- Wei et al. (2019), *A Survey on Traffic Signal Control Methods*.\n"
        "- Lopez et al. (2018), *Microscopic Traffic Simulation using SUMO*, IEEE ITSC."
    )
    st.subheader("Limitations")
    st.markdown(
        "- One isolated intersection, two signal phases, permissive left turns.\n"
        "- Synthetic Poisson traffic, not real-world counts. No pedestrians or emergency vehicles.\n"
        "- Single trained model, limited training budget on CPU.\n"
        "- Results depend on reward design and seeds; they are not claims about real roads."
    )
    st.subheader("Future scope")
    st.markdown("Multi-intersection coordination, protected left-turn phases, real traffic data, "
                "Double/Dueling DQN or PPO, pedestrian and emergency-vehicle priority.")


PAGES = {"Home": page_home, "Live Simulation": page_live, "RL Agent": page_agent,
         "Performance Comparison": page_compare, "About": page_about}
_names = list(PAGES)
_q = st.query_params.get("page")
choice = st.sidebar.radio("Navigate", _names, index=_names.index(_q) if _q in _names else 0)
st.sidebar.caption("Smart Traffic Flow Optimization")
PAGES[choice]()
