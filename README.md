# Smart Traffic Flow Optimization Using Reinforcement Learning

BTech Data Science project. A **Deep Q-Network (DQN)** agent, built with PyTorch, learns to control
the traffic lights of a four-way intersection in the **SUMO** traffic simulator. It is compared with a
conventional **fixed-time** controller under identical traffic, and everything is shown in a
dark-themed **Streamlit** dashboard.

All vehicles, signals and metrics shown anywhere in this project come from the real SUMO simulator.
There is no mock data.

![Live simulation](docs/screenshots/02_Live_Simulation.png)

**Demo video:** [`docs/demo.webm`](docs/demo.webm), a screen recording of the real dashboard: live simulation with fixed-time then DQN, the RL agent page, and the side-by-side comparison.

## Results (measured, not claimed)

Both controllers were evaluated on 4 scenarios x 5 random seeds (15-minute simulated episodes).
The evaluation seeds (0-4) were never used in training (seeds 1000+). Raw numbers:
[`results/comparison_raw.csv`](results/comparison_raw.csv), means:
[`results/comparison_summary.csv`](results/comparison_summary.csv).

| Scenario | Controller | Avg wait (s) | Avg queue (veh) | Throughput (veh) | Avg travel (s) |
|---|---|---|---|---|---|
| low | Fixed-time | 11.22 | 3.76 | 286.8 | 48.07 |
| low | **DQN** | **4.93** | **1.65** | 289.6 | **41.06** |
| medium | Fixed-time | 16.13 | 10.60 | 551.8 | 56.33 |
| medium | **DQN** | **9.60** | **6.33** | 559.2 | **49.29** |
| high | Fixed-time | 55.29 | 53.41 | **719.2** | **91.98** |
| high | DQN | **45.75** | **43.61** | 689.4 | 116.23 |
| unequal | Fixed-time | 52.61 | 32.69 | 471.0 | 86.66 |
| unequal | **DQN** | **9.11** | **5.87** | **545.4** | **48.77** |

**Honest reading of the results**

- The DQN clearly reduces waiting time and queue length in all four scenarios, and most strongly
  for **unequal** traffic (about 83% lower wait), where a fixed cycle wastes green time on the quiet roads.
- In **high** traffic the DQN has shorter waits and queues but **lower throughput (-4%) and a longer
  average travel time (+26%)** than fixed-time. It is not better on every metric there.
- The DQN changes phase much more often (about 53 switches per episode against 22 for fixed-time in
  low/medium traffic). Each switch costs 5 s of yellow and all-red, so this is a trade-off.
- Limits of this evidence: one trained model (one training seed), 60 training episodes, an untuned
  30 s fixed-time cycle, and synthetic traffic. "Wait time" counts stopped vehicles on the four
  approach roads. These are results for this simulation, not claims about real roads.

![Comparison](results/comparison.png)
![Training](results/training_curves.png)

## How it works

```mermaid
flowchart LR
    S[SUMO simulator<br/>vehicles + lights] -- observations --> E[TrafficEnv via TraCI<br/>state, reward, safe signals]
    E -- state, reward --> A[DQN agent<br/>Q-net, target net, replay]
    A -- action: NS or EW green --> E
    E -- signal states --> S
    E --> D[Streamlit dashboard]
    A --> D
```

| Part | Detail |
|---|---|
| Intersection | Four-way, 2 lanes per arm, 200 m arms, 50 km/h (`src/stfo/network.py`) |
| Scenarios | low 300, medium 600, high 900 veh/h per approach, unequal (1000/250/900/200) |
| State (16) | per approach: halting vehicles, vehicle count, waiting time; current phase; time in green; transition flag |
| Actions (2) | green to North-South or East-West, decision every 5 s |
| Reward | negative of queued vehicles plus accumulated waiting time (scaled, clipped) |
| Safety | min green 10 s, yellow 3 s, all-red 2 s, max green 60 s, enforced in the environment for **every** controller |
| DQN | 2x64 ReLU network, Adam, Huber loss, replay buffer 50k, target network synced every 200 updates, epsilon-greedy 1.0 to 0.05, gamma 0.95, Bellman target |

## Installation (Windows, Python 3.10+)

```powershell
git clone https://github.com/Roshni395/smart-traffic-flow-optimization.git
cd smart-traffic-flow-optimization
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build
```

SUMO is installed through the `eclipse-sumo` pip package, so no separate SUMO install is needed.

## Usage

```powershell
$env:PYTHONPATH = "src"
python -m stfo.train --episodes 60      # trains and saves models/dqn_traffic.pt (about 7 min on CPU)
python -m stfo.evaluate --seeds 5       # writes results/comparison_*.csv
python scripts/make_charts.py           # writes results/*.png
streamlit run app/app.py                # dashboard at http://localhost:8501
python -m pytest                        # 13 tests against the real simulator
```

The trained model and CSV results are already committed, so you can run the dashboard straight away.

## Dashboard pages

1. **Home** overview, objectives, architecture
2. **Live Simulation** animated intersection, scenario and controller selection, start/pause/reset
3. **RL Agent** training curves, live state, Q-values, chosen action and reward
4. **Performance Comparison** charts, measured table and a side-by-side simulation
5. **About** methodology, references, limitations, future scope

More screenshots are in [`docs/screenshots/`](docs/screenshots/). Demo and viva notes:
[`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md), [`docs/VIVA.md`](docs/VIVA.md).

## Project structure

```
src/stfo/   config, network, env (SUMO/TraCI), controllers, dqn, train, evaluate, render
app/app.py  Streamlit dashboard
tests/      environment and DQN tests
scripts/    chart generation
models/     trained DQN weights
results/    training log, comparison CSVs, charts
```

## Licences and attribution

Project code: MIT (see `LICENSE`). SUMO is developed by the Eclipse SUMO project and is licensed under
EPL-2.0; it is installed from PyPI and not redistributed here. PyTorch (BSD-style), Streamlit (Apache-2.0)
and Plotly (MIT) are used as installed dependencies.

## References

- Mnih et al., *Human-level control through deep reinforcement learning*, Nature, 2015.
- Lopez et al., *Microscopic Traffic Simulation using SUMO*, IEEE ITSC, 2018.
- Wei et al., *A Survey on Traffic Signal Control Methods*, 2019.
