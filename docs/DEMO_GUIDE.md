# Demonstration Guide (about 5 minutes)

1. `streamlit run app/app.py` and open http://localhost:8501.
2. **Home:** state the problem (fixed-time lights waste green time) and show the architecture diagram.
3. **Live Simulation:** choose *unequal*, controller *Fixed-time*, press Start. Point out queues on the
   busy N/S roads while E/W get equal green. Press Reset, switch to *DQN*, Start again, and compare
   the queue and average wait shown under the intersection. Red cars are stopped; lights obey
   green, yellow, all-red.
4. **RL Agent:** show the training curves, then press *Run agent* to show state values, Q-values for
   NS/EW and the reward for each decision.
5. **Performance Comparison:** show the charts and the measured table. State clearly that in *high*
   traffic the DQN has lower waits but lower throughput and longer travel time. Then run
   *side-by-side* on the same seed.
6. **About:** methodology, limitations, future scope.

Terminal demo: `python -m pytest` (13 passing tests) and `python -m stfo.evaluate --seeds 1`.
