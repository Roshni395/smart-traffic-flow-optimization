# Viva Preparation

**Why reinforcement learning?** Signal control is sequential decision making: an action now changes
queues later, and the reward is delayed. RL learns a policy from interaction without labelled data.

**Why DQN?** The state is continuous (queues, waits), so a table of Q-values is impossible. A neural
network approximates Q(s, a). The action set is small and discrete (NS or EW green), which suits DQN.

**What do the target network and replay buffer do?** Replay breaks the correlation between consecutive
samples. The slowly updated target network keeps the Bellman target `r + gamma * max Q_target(s', a')`
stable.

**Epsilon-greedy?** With probability epsilon the agent explores randomly. Epsilon decays from 1.0 to
0.05, so it explores first and exploits later.

**Why SUMO and not CityFlow?** CityFlow has no Windows build. SUMO installs through pip and is controlled
with TraCI.

**How is safety guaranteed?** The environment, not the agent, owns the signal state machine. Whatever
the agent asks, the light waits for the 10 s minimum green, then goes yellow (3 s), all-red (2 s), then
green, and a green is forced to end after 60 s. Tests check this and that conflicting greens never occur.

**How is the comparison fair?** Same scenarios, same random seeds, same safety rules. Evaluation seeds
(0-4) differ from training seeds (1000+).

**What is the reward?** Negative of queued vehicles plus accumulated waiting time, scaled and clipped.

**Where is the DQN not better?** In high traffic its throughput is 4% lower and average travel time 26%
higher, and it switches phases more often, which costs clearance time. Waits and queues are still lower.

**Limitations?** One intersection, two phases, permissive left turns, synthetic Poisson traffic, one
trained model, 60 episodes, untuned fixed-time baseline.

**Future work?** Multi-intersection coordination, protected left-turn phases, a switching penalty in the
reward, Double/Dueling DQN or PPO, real traffic counts, pedestrians and emergency vehicles.
