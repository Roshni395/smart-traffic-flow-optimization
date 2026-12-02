# Development Status

Last updated: 2026-12-02. All planned work is complete.

## Done
- [x] SUMO four-way intersection, four scenarios, route generation
- [x] TrafficEnv with safe signal state machine (min green, yellow, all-red, max green)
- [x] Fixed-time baseline and DQN agent (Q-net, target net, replay, epsilon-greedy, Bellman)
- [x] Trained 60 episodes -> `models/dqn_traffic.pt`; log in `results/training_log.csv`
- [x] Evaluated 4 scenarios x 5 seeds -> `results/comparison_*.csv`, charts in `results/*.png`
- [x] Streamlit dashboard, five pages, tested in a real browser
- [x] 13 automated tests passing
- [x] README, demo guide, viva notes, screenshots

## How to resume
`pip install -r requirements.txt`, CPU torch, `$env:PYTHONPATH="src"`, then see README "Usage".

## Known issues / honest notes
- In high traffic the DQN has lower waits but lower throughput and longer travel time than fixed-time.
- Single trained model, short training; no switching penalty in the reward.
- Screenshots were taken with Playwright driving Chrome against the running dashboard.
