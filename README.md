# Smart Traffic Flow Optimization Using Reinforcement Learning

BTech Data Science project: a Deep Q-Network (DQN) agent that controls the traffic
lights of a four-way intersection, compared against a fixed-time controller in the
SUMO traffic simulator, with a Streamlit dashboard.

> **Status: work in progress.** The project is being built module by module and this
> README will be expanded as each part is completed and verified. No results are
> reported here until they have actually been measured.

## Planned stack

- Python, PyTorch (DQN)
- SUMO + TraCI (traffic simulator; CityFlow has no Windows build)
- Streamlit (dashboard)

## Planned features

- Four-way intersection with moving vehicles, traffic lights and queues
- Four traffic scenarios: low, medium, high and unequal density
- Fixed-time baseline controller
- DQN agent with target network, experience replay and epsilon-greedy exploration
- Safe signal switching: minimum green, yellow and all-red clearance
- Comparison of waiting time, queue length, throughput and travel time
- Five-page dashboard: Home, Live Simulation, RL Agent, Performance Comparison, About

## Progress

See [DEVELOPMENT_STATUS.md](DEVELOPMENT_STATUS.md) for the current state.
