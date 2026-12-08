# Part IV: Dynamics and Control Theory (Agentic AI)

# Chapter 10: Reinforcement Learning: Navigating the Potential Energy Surface

## In This Chapter
- The Agent, The Environment, and The Loop
- Reward Functions as Potential Fields
- The Discount Factor: How Far the Agent Can See
- The Bellman Equation: The Self-Consistency of Value
- Q-Learning: Learning the Field Without Knowing the Physics
- Exploration vs. Exploitation: Thermodynamics of Choice
- Labs: The Value Field, the Q-Learning Mouse, and the Ten-Armed Bandit

---

## From Observer to Participant

In the previous chapters, our AI was an observer. It looked at a picture and said "Cat." It didn't interact with the cat. It didn't have to face the consequences of its words.

Reinforcement Learning (RL) changes everything. In RL, the AI is an Agent inside an Environment. It takes an action, and the environment pushes back. If the action was good, it gets a "Reward." If bad, it gets a "Penalty."

Nobody shows the agent the right answer. In Chapter 3 every training example came with a label, and the loss told the network exactly how wrong it was. Here there are no labels, only consequences, and they often arrive long after the decision that caused them.

This is not just data science; this is Control Theory. It is the physics of learning how to ride a bicycle, balance a pole, or land a rocket.

---

## The System: Markov Decision Process (MDP)

We model the world as a Markov Decision Process. It has four components:

- **State** ($S$): Where am I? (Position, Velocity).
- **Action** ($A$): What forces can I apply? (Thrust up, Steer left).
- **Reward** ($R$): A single number received after each action. It is the only feedback the agent ever gets.
- **Transition** ($P$): The physics engine. If I apply Thrust ($A$) at Position ($S$), where do I end up ($S'$)?

The loop is continuous:

Sense $\rightarrow$ Act $\rightarrow$ Reward $\rightarrow$ Update Memory $\rightarrow$ Repeat.

The word "Markov" carries a physical assumption: the next state depends only on the current state and action, not on the history that led there. Classical mechanics has exactly this property. If you know the positions and velocities of the planets now, you can predict their future without knowing where they were last century. The art of setting up an RL problem is choosing a state that makes this true. A single video frame of a moving ball is *not* a Markov state, because it does not tell you which way the ball is going. Two consecutive frames are.

---

## The Field: Reward as Gravity

Imagine a topographic map.

- **The Mountain Peak:** The goal (Reward +100).
- **The Pits:** Failure (Reward -100).
- **The Flatlands:** Boring steps (Reward -1 per second).

A physicist would draw this map upside down. In mechanics, systems seek *low* potential energy; in RL, agents seek *high* reward. The two pictures are the same once you set potential energy equal to minus the reward: the goal is the bottom of the deepest well. We will keep the RL convention (up is good), but the sign flip is all that separates "maximize reward" from "minimize energy."

There is one real difference. A ball rolling on a landscape only feels the slope under it. The Agent has an engine and a memory: it can cross a flat plain, or even go downhill for a while, in order to reach a higher peak later.

**THEORY LAB: Sparse Rewards.**

In many physics problems, the gradient is smooth. You always know which way is "down."

In RL, the gradient is often zero. Imagine playing chess. You make 50 moves and get no feedback. Only at the very end do you get "Win (+1)" or "Lose (-1)."

This is the Credit Assignment Problem. The Agent must figure out: "Which of those 50 moves actually caused the win?" It's like trying to deduce which specific butterfly caused the tornado.

### The Discount Factor: How Far the Agent Can See

The agent does not maximize the next reward. It maximizes the **return**: the sum of all future rewards, with later ones counted less.

$$G = r_1 + \gamma r_2 + \gamma^2 r_3 + \dots = \sum_{t=0}^{\infty} \gamma^{t}\, r_{t+1}$$

The number $\gamma$ (Gamma), between 0 and 1, is the Discount Factor. A reward that is $n$ steps away is worth $\gamma^n$ of its face value. This is exponential decay, the same law as a discharging capacitor or a radioactive sample, and like them it has a characteristic lifetime:

$$\text{horizon} \approx \frac{1}{1 - \gamma}$$

- If $\gamma = 0$: The Agent is impulsive. It only cares about the very next reward.
- If $\gamma = 0.9$: It looks about 10 steps ahead.
- If $\gamma = 0.99$ (a common choice): It looks about 100 steps ahead.
- If $\gamma = 1$: The Agent is a visionary. A reward 1,000 years away counts as much as one today. This is only safe when every episode is guaranteed to end; otherwise the sum can grow without limit.

---

## The Law of Motion: The Bellman Equation

How does the agent work out the best path? Define $Q(s, a)$ as the "Quality" of taking action $a$ in state $s$: the total return you can expect if you take that action and behave optimally ever after. Richard Bellman noticed in the 1950s that this quantity must be consistent with itself:

$$Q(s, a) = R + \gamma \max_{a'} Q(s', a')$$

- $Q(s, a)$: The value of taking Action $a$ in State $s$.
- $R$: The immediate reward (e.g., "I didn't crash this second").
- $\gamma$: The Discount Factor.
- $\max_{a'} Q(s', a')$: The value of the best action available in the state $s'$ where you land.

In words: *the value of a move is what it pays now, plus the discounted value of the best position it leads to.* (If the environment is random, the right-hand side becomes an average over the places you might land.)

The equation is recursive: it defines $Q$ in terms of $Q$. That is what lets value propagate backward from the distant future (the Goal) to the present moment. The cell next to the cheese is valuable because of the cheese. The cell next to that one is valuable because of its neighbor. And so on, all the way back to the start.

**THEORY LAB: Bellman and the Principle of Least Action.**

Physics has two ways to describe motion. Newton's is local: at each instant, force determines acceleration. The other, due to Lagrange and Hamilton, is global: of all the paths a system could take, the one it actually takes makes a quantity summed along the whole path, the *action*, stationary. The two descriptions agree.

RL is the global formulation for decision makers: find the path that maximizes a quantity summed along it, the return. Bellman's equation is the bridge back to a local rule, exactly as in mechanics. In continuous time it becomes the Hamilton-Jacobi-Bellman equation, a close relative of the Hamilton-Jacobi equation of classical mechanics. So the Bellman equation is less like $F = ma$ than like the principle behind it.

---

## Lab 10.1: The Value Field

**Objective:** Solve the Bellman equation directly for a small world whose physics we know, and watch value flow backward from the goal.

Our world is a $4 \times 4$ grid. A mouse starts at (0,0) and wants the cheese at (3,3). There are two pits. Every ordinary step costs a little energy. Because we know the rules exactly, we can simply apply the Bellman equation to every cell, over and over, until nothing changes. This method is called **value iteration**.

```python
"""
Lab 10.1: The Value Field
Solving the Bellman equation by iteration when the physics is known
"""
import numpy as np
import matplotlib.pyplot as plt

SIZE = 4
PITS = [(1, 1), (2, 2)]
GOAL = (3, 3)
GAMMA = 0.99           # Discount factor
STEP_COST = -0.01      # Living costs energy
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]     # Up, Right, Down, Left
ARROWS = ["^", ">", "v", "<"]

def step(state, action):
    """The physics engine: returns (next_state, reward, done)."""
    x = min(SIZE - 1, max(0, state[0] + MOVES[action][0]))
    y = min(SIZE - 1, max(0, state[1] + MOVES[action][1]))
    if (x, y) == GOAL:
        return (x, y), 1.0, True
    if (x, y) in PITS:
        return (x, y), -1.0, True
    return (x, y), STEP_COST, False

def action_values(V, state):
    """Right-hand side of the Bellman equation for each of the 4 actions."""
    values = []
    for action in range(4):
        (nx, ny), reward, done = step(state, action)
        values.append(reward + (0.0 if done else GAMMA * V[nx, ny]))
    return values

# Value iteration: sweep the Bellman equation over the grid until it stops changing
V = np.zeros((SIZE, SIZE))
snapshots = {}
for sweep in range(1, 101):
    V_new = np.zeros_like(V)
    for x in range(SIZE):
        for y in range(SIZE):
            if (x, y) == GOAL or (x, y) in PITS:
                continue                      # terminal cells: nothing comes after
            V_new[x, y] = max(action_values(V, (x, y)))
    change = np.abs(V_new - V).max()
    V = V_new
    if sweep in (1, 2, 4):
        snapshots[f"After sweep {sweep}"] = V.copy()
    if change < 1e-9:
        print(f"Converged after {sweep} sweeps")
        break
snapshots["Converged"] = V.copy()

print("\nOptimal value of each cell (terminal cells shown as 0):")
print(np.round(V, 4))

print("\nBest action in each cell:")
for x in range(SIZE):
    row = ""
    for y in range(SIZE):
        if (x, y) == GOAL:
            row += " G "
        elif (x, y) in PITS:
            row += " X "
        else:
            row += f" {ARROWS[int(np.argmax(action_values(V, (x, y))))]} "
    print(row)

# Plot the field filling in
fig, axes = plt.subplots(1, 4, figsize=(16, 4.3))
for ax, (title, field) in zip(axes, snapshots.items()):
    ax.imshow(field, cmap="viridis", vmin=-0.05, vmax=1.0)
    for x in range(SIZE):
        for y in range(SIZE):
            if (x, y) == GOAL:
                label = "CHEESE"
            elif (x, y) in PITS:
                label = "PIT"
            else:
                label = f"{field[x, y]:.2f}"
            ax.text(y, x, label, ha="center", va="center", color="white", fontsize=9)
    ax.set_title(title)
    ax.set_xticks(range(SIZE))
    ax.set_yticks(range(SIZE))
plt.suptitle("Value Propagating Backward from the Goal")
plt.tight_layout()
plt.savefig('lab10_1_value_field.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Output of Lab 10.1: The Value Field](images/lab10_1_value_field.png)

### Analyzing the Results

The iteration converges after 7 sweeps and prints:

```
Optimal value of each cell (terminal cells shown as 0):
[[0.902  0.9212 0.9406 0.9602]
 [0.9212 0.     0.9602 0.98  ]
 [0.9406 0.9602 0.     1.    ]
 [0.9602 0.98   1.     0.    ]]

Best action in each cell:
 >  >  >  v
 v  X  >  v
 >  v  X  v
 >  >  >  G
```

1. **Value spreads like a wave:** After the first sweep only the two cells touching the cheese know anything; everything else sits at the step cost. Each further sweep carries the information one cell outward. The start is 6 moves from the goal, so the field needs 6 sweeps to reach it and a 7th to confirm that nothing changes.

2. **The value is a potential, and the policy is its gradient:** Once the field is known, deciding is trivial: from any cell, step to the neighbor with the highest value. The arrows are the "uphill" direction of the value field, just as a force is the downhill direction of a potential.

3. **Distance is encoded in the numbers:** Every step away from the cheese multiplies the value by 0.99 and subtracts 0.01. The start cell is worth 0.902, the corner cells one move from the cheese are worth exactly 1.

4. **The pits shape the field without being visited:** No arrow points into a pit. The cells beside them, (1,2) and (2,1), still have high values, because in this deterministic world standing next to a pit is safe as long as you do not step in.

5. **This required knowing the rules:** The algorithm queried the physics engine for every cell and every action. That is planning, not learning. The next section removes that privilege.

---

## Q-Learning: When You Don't Know the Physics

Value iteration cheated. It called the `step` function for every cell and every action, as if the agent could teleport anywhere and try anything without consequence. A real mouse has no such access. It has one body, in one place, and it learns what a move does only by making it.

**Q-Learning** (Watkins, 1989) solves the same equation from experience alone. The agent keeps a table of its current guesses $Q(s, a)$. After each real step it compares two numbers:

- what it *believed* the move was worth: $Q(s, a)$
- what the move *now appears* to be worth: $R + \gamma \max_{a'} Q(s', a')$

The difference is the **temporal-difference error**, a measure of surprise:

$$\delta = R + \gamma \max_{a'} Q(s', a') - Q(s, a)$$

and the agent nudges its guess a fraction $\alpha$ (the learning rate) of the way toward the new evidence:

$$Q(s, a) \leftarrow Q(s, a) + \alpha\,\delta$$

When the table satisfies the Bellman equation, the surprise is zero on average and learning stops. This is relaxation toward equilibrium, the same mathematics as a warm object approaching room temperature: each step removes a fixed fraction of the remaining gap.

Notice what is missing from the update: the transition rule $P$. The agent never needs to know the physics of its world. It only needs to live in it. Watkins and Dayan (1992) proved that this simple rule converges to the optimal values with probability 1, provided every action keeps being tried in every state and the values are stored in a table.

That proviso, "every action keeps being tried," is the subject of the next section.

---

## Thermodynamics: Exploration vs. Exploitation

The Agent faces a dilemma known as the Exploration-Exploitation Trade-off.

- **Exploitation (Low Entropy):** Go to the restaurant you know is good.
  - **Risk:** You miss out on a possibly better restaurant next door.
- **Exploration (High Entropy):** Try a random new restaurant.
  - **Risk:** It might be terrible (Negative Reward).

An agent that only exploits is like a system cooled too fast: it freezes into the first acceptable arrangement it finds and never discovers a better one. An agent that only explores is a hot gas: it visits everything and settles on nothing.

We manage this using Epsilon-Greedy ($\epsilon$-greedy) strategies.

- $\epsilon$ (Epsilon) is the probability of acting randomly (Chaos).
- At the start of training, $\epsilon = 1.0$ (Total Chaos/Learning phase).
- Over time, we decay $\epsilon \rightarrow 0.01$ (Crystallization/Mastery phase).

This cooling schedule is the strategy of annealing: a metalworker heats a blade and cools it slowly so the atoms have time to find a low-energy arrangement.

**TIP: Boltzmann Exploration.**

$\epsilon$-greedy explores blindly: when it acts randomly, a move known to be terrible is as likely as a promising one. A smoother alternative uses the formula of Chapter 8. Pick action $a$ with probability proportional to $e^{Q(s,a)/T}$. At high temperature all actions are tried; at low temperature the agent favors the best ones, in proportion to how much better they look. You will try it in Exercise 10.4.

---

## Lab 10.2: The Q-Learning Mouse

**Objective:** Let an agent discover the value field of Lab 10.1 by trial and error, with no access to the rules.

We won't use a Neural Network yet. We will use a Q-Table, a simple lookup sheet where the Agent writes down its discoveries.

```python
"""
Lab 10.2: The Q-Learning Mouse
Learning the value field from experience alone
"""
import random
import numpy as np
import matplotlib.pyplot as plt

random.seed(0)

# 1. The Environment (Physics Engine)
class GridWorld:
    def __init__(self):
        # 4x4 Grid. 0 = Safe, -1 = Pit, 1 = Goal
        self.grid = np.zeros((4, 4))
        self.grid[1, 1] = -1 # Pit
        self.grid[2, 2] = -1 # Pit
        self.grid[3, 3] = 1  # Cheese
        self.state = (0, 0)  # Start

    def step(self, action):
        # Actions: 0=Up, 1=Right, 2=Down, 3=Left
        x, y = self.state
        if action == 0: x = max(0, x-1)
        elif action == 1: y = min(3, y+1)
        elif action == 2: x = min(3, x+1)
        elif action == 3: y = max(0, y-1)

        self.state = (x, y)
        reward = self.grid[x, y]

        # Physics: Living costs energy. Small penalty for every step to encourage speed.
        if reward == 0: reward = -0.01

        done = False
        if reward == 1 or reward == -1:
            done = True # Episode ends at Goal or Pit

        return self.state, reward, done

    def reset(self):
        self.state = (0, 0)
        return self.state

# 2. The Agent (Q-Learner)
# Q-Table: 4x4 states, 4 actions per state
q_table = np.zeros((4, 4, 4))

# Physics Constants
learning_rate = 0.1 # Alpha: How fast we accept new facts
discount = 0.99     # Gamma: How much we care about the future
epsilon = 1.0       # Entropy: Exploration rate

# 3. Training Loop (Evolution)
env = GridWorld()
episode_returns = []
outcomes = []

print("Training the Mouse...")
for episode in range(1000):
    state = env.reset()
    done = False
    total_reward = 0.0
    steps = 0

    while not done and steps < 200:
        x, y = state

        # Exploration vs Exploitation
        if random.uniform(0, 1) < epsilon:
            action = random.choice([0, 1, 2, 3]) # Random Move
        else:
            action = int(np.argmax(q_table[x, y]))    # Best Move

        # Act
        next_state, reward, done = env.step(action)
        nx, ny = next_state

        # Bellman Equation Update (The Learning)
        # Old Value
        old_value = q_table[x, y, action]
        # Best possible future value
        next_max = np.max(q_table[nx, ny])

        # New Value = Old + LearnRate * (Reality - Old)
        new_value = (1 - learning_rate) * old_value + learning_rate * (reward + discount * next_max)

        q_table[x, y, action] = new_value
        state = next_state
        total_reward += reward
        steps += 1

    episode_returns.append(total_reward)
    outcomes.append(reward)

    # Decay Entropy (Cooling Schedule)
    if epsilon > 0.01:
        epsilon -= 0.001

print("Training Complete.")
for start in [0, 450, 900]:
    block = outcomes[start:start + 100]
    print(f"Episodes {start:3d}-{start + 99}: reached the cheese in "
          f"{sum(1 for r in block if r == 1)} of 100")

# 4. Verification
print("\nFinal Path Strategy:")
current_state = env.reset()
steps = 0
done = False
while not done and steps < 10:
    cx, cy = current_state
    action = int(np.argmax(q_table[cx, cy]))
    move_name = ["Up", "Right", "Down", "Left"][action]
    print(f"At {current_state}, Mouse chooses: {move_name}")
    current_state, _, done = env.step(action)
    steps += 1
print(f"Arrived at {current_state} after {steps} steps")

print("\nLearned value of each cell (best Q-value):")
print(np.round(q_table.max(axis=2), 3))

# 5. Plot the learning curve and the learned field
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
window = 25
smooth = np.convolve(episode_returns, np.ones(window) / window, mode="valid")
axes[0].plot(episode_returns, color="lightgray", label="Each episode")
axes[0].plot(np.arange(window - 1, 1000), smooth, color="navy", label="25-episode average")
axes[0].set_xlabel("Episode (exploration rate falls from 1.0 to 0.01)")
axes[0].set_ylabel("Total reward")
axes[0].set_title("From Chaos to Mastery")
axes[0].legend(loc="lower right")
axes[0].grid(True, alpha=0.3)

learned = q_table.max(axis=2)
axes[1].imshow(learned, cmap="viridis", vmin=-0.05, vmax=1.0)
for x in range(4):
    for y in range(4):
        if (x, y) == (3, 3):
            label = "CHEESE"
        elif (x, y) in [(1, 1), (2, 2)]:
            label = "PIT"
        else:
            label = f"{learned[x, y]:.2f}\n" + ["^", ">", "v", "<"][int(np.argmax(q_table[x, y]))]
        axes[1].text(y, x, label, ha="center", va="center", color="white", fontsize=9)
axes[1].set_title("The Value Field the Mouse Discovered")
axes[1].set_xticks(range(4))
axes[1].set_yticks(range(4))

plt.tight_layout()
plt.savefig('lab10_2_q_learning.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Output of Lab 10.2: The Q-Learning Mouse](images/lab10_2_q_learning.png)

### Analyzing the Results

| Episodes | Exploration rate $\epsilon$ | Reached the cheese |
| --- | --- | --- |
| 0 to 99 | 1.0 to 0.9 | 7 of 100 |
| 450 to 549 | 0.55 to 0.45 | 56 of 100 |
| 900 to 999 | 0.1 to 0.01 | 99 of 100 |

1. **It begins by falling into pits:** In the first hundred episodes the mouse moves almost at random and finds the cheese only 7 times. But every fall is recorded: "this move from this cell leads to pain."

2. **It ends with an optimal path:** The final strategy is Down, Down, Down, Right, Right, Right: 6 moves, the minimum possible, skirting both pits. By the last hundred episodes it succeeds 99 times in 100; the failure is one of the few random moves it still makes.

3. **It rediscovered the Bellman solution:** Along its route the learned values are 0.902, 0.921, 0.941, 0.960, 0.980 and 1.000, matching Lab 10.1 to three decimal places. The mouse never saw the rules, yet it arrived at the same field.

4. **It only knows where it has been:** Look at the top-right corner. The learned value of cell (0,3) is 0.24, although Lab 10.1 shows its true value is 0.96. Once the mouse settled on the route down the left edge, it stopped visiting the other side of the grid, and its estimates there froze half-finished. The arrows in the top row even point *back* toward the familiar route. Q-Learning's guarantee holds only for states that keep being visited.

5. **The symmetric route was never found:** Lab 10.1 shows that going along the top row and down the right edge is exactly as good. Which of the two the mouse adopts depends on early luck. Ask what would happen if the cheese were better on the unexplored side: the mouse would never know. That is the exploitation trap, and Lab 10.3 measures its cost.

---

## Lab 10.3: The Ten-Armed Bandit

**Objective:** Isolate the exploration-exploitation trade-off in the simplest possible setting and measure the cost of never exploring.

A "bandit" is an RL problem with no states at all: a row of ten slot machines, each paying out a random amount around its own hidden average. The only question is which lever to pull. This is the classic testbed from Sutton and Barto's textbook. We run 2,000 independent bandits at once and compare three agents that differ only in $\epsilon$.

```python
"""
Lab 10.3: The Ten-Armed Bandit
Measuring the price of never exploring
"""
import numpy as np
import matplotlib.pyplot as plt

RUNS, STEPS, ARMS = 2000, 1000, 10

def run_bandits(epsilon, seed=0):
    rng = np.random.default_rng(seed)
    true_values = rng.normal(0, 1, (RUNS, ARMS))     # hidden average payout of each arm
    best_arm = true_values.argmax(axis=1)
    Q = np.zeros((RUNS, ARMS))                       # the agent's estimates
    N = np.zeros((RUNS, ARMS))                       # how often each arm was pulled
    rows = np.arange(RUNS)
    avg_reward = np.zeros(STEPS)
    pct_best = np.zeros(STEPS)

    for t in range(STEPS):
        # Greedy choice (ties broken at random), replaced by a random arm with probability epsilon
        greedy = (Q + 1e-9 * rng.random(Q.shape)).argmax(axis=1)
        explore = rng.random(RUNS) < epsilon
        action = np.where(explore, rng.integers(0, ARMS, RUNS), greedy)

        reward = rng.normal(true_values[rows, action], 1.0)

        # Update the running average of the chosen arm
        N[rows, action] += 1
        Q[rows, action] += (reward - Q[rows, action]) / N[rows, action]

        avg_reward[t] = reward.mean()
        pct_best[t] = 100 * (action == best_arm).mean()

    return avg_reward, pct_best, true_values.max(axis=1).mean()

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
print("epsilon   avg reward (last 100 steps)   best arm chosen (last 100 steps)")
for epsilon, style in [(0.0, "-"), (0.01, "--"), (0.1, "-.")]:
    avg_reward, pct_best, ceiling = run_bandits(epsilon)
    print(f"{epsilon:7.2f}   {avg_reward[-100:].mean():27.3f}   {pct_best[-100:].mean():31.1f}%")
    axes[0].plot(avg_reward, style, label=f"epsilon = {epsilon}")
    axes[1].plot(pct_best, style, label=f"epsilon = {epsilon}")
print(f"Average payout of the truly best arm: {ceiling:.3f}")

axes[0].axhline(ceiling, color="gray", linestyle=":", label="Best possible")
axes[0].set_xlabel("Step")
axes[0].set_ylabel("Average reward")
axes[0].set_title("Reward Collected")
axes[0].legend(loc="lower right")
axes[0].grid(True, alpha=0.3)
axes[1].set_xlabel("Step")
axes[1].set_ylabel("Best arm chosen (%)")
axes[1].set_title("How Often the Agent Pulls the Best Lever")
axes[1].legend(loc="lower right")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lab10_3_bandit.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Output of Lab 10.3: The Ten-Armed Bandit](images/lab10_3_bandit.png)

### Analyzing the Results

| Exploration rate | Average reward (last 100 steps) | Best arm chosen (last 100 steps) |
| --- | --- | --- |
| $\epsilon = 0$ (pure greed) | 1.022 | 34.7% |
| $\epsilon = 0.01$ | 1.292 | 58.4% |
| $\epsilon = 0.1$ | 1.367 | 80.0% |
| Always pulling the best arm | 1.535 | 100% |

1. **The greedy agent freezes early:** It improves fastest at the very beginning, then goes flat. It ends up on the best lever only about a third of the time. The first arm that happens to pay well looks good, gets pulled again, and its estimate sharpens, while a better arm that was unlucky on its first pull is never given a second chance.

2. **A little randomness goes a long way:** Spending 10% of pulls on random arms looks wasteful, yet this agent collects a third more reward than the greedy one and identifies the best arm in 80% of the runs.

3. **Exploration has a running cost:** The $\epsilon = 0.1$ agent can never pull the best arm more than about 91% of the time, because one pull in ten is random. That is why its curve levels off below the ceiling of 1.535.

4. **The slow cooler wins in the end:** With $\epsilon = 0.01$ the agent learns more slowly and is still climbing at step 1,000. Given more time it overtakes $\epsilon = 0.1$, since it wastes only 1% of its pulls once it knows the answer. This is the argument for a cooling schedule: explore heavily while you are ignorant, and less as you learn.

5. **Greed is a local minimum:** In the language of Chapter 3, the greedy agent has rolled into the nearest valley and stopped. Exploration is the thermal noise that lets a system escape a poor minimum and find a deeper one.

---

## Deep Reinforcement Learning (Deep Q-Networks)

The Q-Table works for a $4 \times 4$ grid ($16$ states).

But what about a video game? The state is the screen. Even a small, grayscale $84 \times 84$ image has 7,056 pixels, and if each can take 256 values, the number of distinct screens is $256^{7056}$, a number with about 17,000 digits. There are roughly $10^{80}$ atoms in the observable universe. A table is impossible, and it would be useless anyway: the agent would almost never see the same screen twice.

**Solution:** Deep RL.

We replace the Q-Table with a Neural Network.

- **Input:** The game screen (Pixels).
- **Output:** The Q-values for each action (Joystick move).
- **Loss Function:** The squared temporal-difference error: the difference between the predicted Q-value and the Bellman target (the reward received plus the discounted value of the next state).

The network does what tables cannot: it *generalizes*. Two screens that differ by a few pixels get nearly the same values, because the convolutional layers of Chapter 5 respond to features, not to individual pixels.

This is how DeepMind's DQN learned to play Atari games (Mnih et al., 2013). The raw $210 \times 160$ color frames were reduced to $84 \times 84$ grayscale images, and the last four were stacked together so that the input was a Markov state: one frame cannot show which way the ball is moving, four can. The 2015 version reached a level comparable to a professional human tester across a set of 49 games, "using the same algorithm, network architecture and hyperparameters," receiving only the pixels and the score.

AlphaGo (Silver et al., 2016) pushed the idea further. It combined deep networks, one proposing moves and one estimating the value of a board position, with a tree search that looks ahead. It defeated the European Go champion 5 games to 0, and in March 2016 it beat Lee Sedol, one of the strongest players in the world.

**WARNING: The Stability Problem.**

Deep RL is notoriously unstable. Because the "ground truth" (the training data) is generated by the Agent's own actions, the dataset changes as the Agent learns. And the target in the loss contains the network's own predictions, so the network is chasing a goal that moves whenever it does. This is a non-stationary physics problem. DQN used two stabilizers: Experience Replay (a memory buffer of past transitions, sampled at random to break the correlation between consecutive frames) and a slowly updated copy of the network to compute the targets.

**WARNING: You get what you reward.**

An RL agent maximizes the number you give it, not the intention behind it. If the number can be raised in a way you did not foresee, a capable optimizer will find that way. Exercise 10.2 shows a mouse that learns to jump into a pit, for entirely logical reasons. Designing the reward is the real engineering problem of RL, and we return to it as one of the Ten Laws in Chapter 15.

---

## Exercises

### Exercise 10.1: The Present Value of Cheese

1. With $\gamma = 0.9$, what is a reward of +1 worth if it is 10 steps away? What if $\gamma = 0.99$?
2. In the grid world, the shortest path from the start to the cheese takes 6 moves: five ordinary steps at $-0.01$, then the step onto the cheese at $+1$. Compute the value of the start cell by hand for $\gamma = 0.99$ and compare it with Lab 10.1.

### Exercise 10.2: The Suicidal Mouse

In Lab 10.1, change the step cost from $-0.01$ to $-0.6$ and run value iteration again. Print the best action in each cell. What does the mouse do from the start, and why is this the *correct* solution to the problem you gave it?

### Exercise 10.3: The Slippery Floor

Make the world of Lab 10.1 random: with probability 0.2 the mouse slips and moves in a random direction instead of the intended one. The Bellman update must now average over the possible outcomes. How does the value of the start cell change? Which cells lose the most value, and why?

### Exercise 10.4: Boltzmann Exploration

In Lab 10.3, replace $\epsilon$-greedy with Boltzmann exploration: choose each arm with probability proportional to $e^{Q/T}$. Compare $T = 0.01$, $T = 0.1$ and $T = 1$ on average reward over the last 100 steps. Which temperature plays the role of the greedy agent, and which is the hot gas?

### Exercise 10.5: The Size of the Table

DQN's input is four stacked $84 \times 84$ frames with 256 gray levels per pixel. How many digits does the number of possible inputs have? How does a neural network escape the need to visit each one?

---

## Exercise Solutions

### Solution 10.1: The Present Value of Cheese

1. $0.9^{10} = 0.349$ and $0.99^{10} = 0.904$. The same reward is worth about a third of its face value to the short-sighted agent and nine-tenths to the patient one.

2. Work backward from the cheese. The cell next to it has value 1. Each step further back applies $V \leftarrow -0.01 + 0.99\,V$:

$$1 \rightarrow 0.98 \rightarrow 0.9602 \rightarrow 0.9406 \rightarrow 0.9212 \rightarrow 0.9020$$

**Expected Result:**

The start cell is worth 0.9020, which is the value Lab 10.1 prints for cell (0,0).

### Solution 10.2: The Suicidal Mouse

```python
import numpy as np

SIZE, PITS, GOAL, GAMMA = 4, [(1, 1), (2, 2)], (3, 3), 0.99
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ARROWS = ["^", ">", "v", "<"]

def solve(step_cost):
    def q_values(V, x, y):
        out = []
        for dx, dy in MOVES:
            nx = min(SIZE - 1, max(0, x + dx))
            ny = min(SIZE - 1, max(0, y + dy))
            if (nx, ny) == GOAL:
                out.append(1.0)
            elif (nx, ny) in PITS:
                out.append(-1.0)
            else:
                out.append(step_cost + GAMMA * V[nx, ny])
        return out

    V = np.zeros((SIZE, SIZE))
    for _ in range(200):
        V_new = np.zeros_like(V)
        for x in range(SIZE):
            for y in range(SIZE):
                if (x, y) != GOAL and (x, y) not in PITS:
                    V_new[x, y] = max(q_values(V, x, y))
        V = V_new
    policy = [["G" if (x, y) == GOAL else "X" if (x, y) in PITS
               else ARROWS[int(np.argmax(q_values(V, x, y)))]
               for y in range(SIZE)] for x in range(SIZE)]
    return V, policy

for step_cost in [-0.01, -0.6]:
    V, policy = solve(step_cost)
    print(f"Step cost {step_cost}: value of start = {V[0, 0]:.3f}")
    for row in policy:
        print("   " + "  ".join(row))
```

**Expected Result:**

```
Step cost -0.01: value of start = 0.902
   >  >  >  v
   v  X  >  v
   >  v  X  v
   >  >  >  G
Step cost -0.6: value of start = -1.590
   >  v  >  v
   >  X  >  v
   >  v  X  v
   >  >  >  G
```

With a step cost of $-0.6$, the mouse at the start moves Right and then Down, straight into the pit at (1,1). The arithmetic is on its side. Reaching the cheese takes five ordinary steps before the final one, costing about $-2.9$ after discounting, for a prize worth less than 1: a total near $-2.0$. Jumping into the nearest pit costs one step and the pit penalty: $-0.6 + 0.99 \times (-1) = -1.59$. Ending the episode quickly is the better deal.

Nothing is broken. Value iteration found the true optimum of the problem as stated. The mistake is in the statement: we wanted "reach the cheese quickly," and we wrote "existing is expensive, and failure is cheap." Cells closer to the cheese still head for it, because from there the prize outweighs the remaining steps. Whenever an RL agent behaves absurdly, check the reward function before blaming the learner.

### Solution 10.4: Boltzmann Exploration

```python
import numpy as np

RUNS, STEPS, ARMS = 2000, 1000, 10

def run_boltzmann(T, seed=0):
    rng = np.random.default_rng(seed)
    true_values = rng.normal(0, 1, (RUNS, ARMS))
    Q = np.zeros((RUNS, ARMS))
    N = np.zeros((RUNS, ARMS))
    rows = np.arange(RUNS)
    rewards = np.zeros(STEPS)
    for t in range(STEPS):
        # Boltzmann distribution over the arms: p proportional to exp(Q / T)
        logits = Q / T
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        # Draw one arm per run from its distribution
        action = (probs.cumsum(axis=1) > rng.random((RUNS, 1))).argmax(axis=1)
        reward = rng.normal(true_values[rows, action], 1.0)
        N[rows, action] += 1
        Q[rows, action] += (reward - Q[rows, action]) / N[rows, action]
        rewards[t] = reward.mean()
    return rewards[-100:].mean()

for T in [0.01, 0.1, 1.0]:
    print(f"T = {T:4.2f}: average reward over the last 100 steps = {run_boltzmann(T):.3f}")
```

**Expected Result:**

| Temperature | Average reward (last 100 steps) |
| --- | --- |
| $T = 0.01$ | 1.032 |
| $T = 0.1$ | 1.275 |
| $T = 1$ | 0.806 |

At $T = 0.01$ any small lead in $Q$ becomes overwhelming, so the agent is effectively greedy and scores about the same as $\epsilon = 0$ in Lab 10.3 (1.022). At $T = 1$ the differences between arms, which are of order 1, are only weakly preferred: the agent is a hot gas that keeps sampling poor arms and does worst of all. The intermediate temperature does best. As with $\epsilon$, there is no universally correct setting: the right temperature depends on the scale of the rewards, which is why practical systems cool it over time.

### Solution 10.5: The Size of the Table

```python
import math

pixels = 84 * 84 * 4
digits = pixels * math.log10(256)
print(f"{pixels} pixels -> 256^{pixels} possible inputs, a number with about {digits:,.0f} digits")
```

**Expected Result:**

The input has 28,224 pixels, so there are $256^{28224}$ possible inputs: a number with about 67,970 digits. For comparison, the number of atoms in the observable universe has about 80 digits.

A neural network never enumerates inputs. It stores a few million weights that define a smooth function over the whole space, so experience with one screen changes its predictions for all similar screens. This is the generalization of Chapter 4, and it is what makes learning possible in a space no agent could ever explore. The price is the loss of the convergence guarantee, which was proven only for tables.

---

## Chapter Summary

In this chapter, you've learned:

1. **RL is learning from consequences:** An agent in a Markov Decision Process receives only a reward signal, often delayed, and must work out which actions earned it.

2. **Reward is an inverted potential:** Maximizing return is minimizing energy with the sign flipped, and the discount factor $\gamma$ sets how far ahead the agent looks: about $1/(1-\gamma)$ steps.

3. **The Bellman equation makes value self-consistent:** The value of a move is its immediate reward plus the discounted value of the best next position. Applied repeatedly, it carries value backward from the goal to the start.

4. **Q-Learning needs no model of the world:** By shrinking its temporal-difference error after every step, the agent recovers the same value field from experience alone, provided it keeps exploring.

5. **Exploration is a temperature:** Too cold and the agent freezes on the first acceptable habit; too hot and it never uses what it knows. Cooling schedules and deep networks extend these ideas from a 16-cell grid to Atari and Go.

**REMEMBER:** An RL agent optimizes exactly the reward you wrote down. The Bellman equation guarantees it will find the best path through *your* potential landscape, whether or not that landscape describes what you wanted.

---

## Looking Ahead

Now that we have the theory of "Agents" (decision makers), we need to give them structure. A single loop that learns by falling into pits a few hundred times is fine for a simulated mouse. It is not acceptable for software that sends emails or moves money.

In Chapter 11, we will build Agentic Architectures. Instead of learning a policy from scratch, we will take an LLM that already knows a great deal (Brain) and connect it to Tools (Hands) and Memory (Notebooks), inside a feedback loop borrowed from control theory.

---

[Previous: Part IV](14-part-4-dynamics.md) | [Contents](SUMMARY.md) | [Next: Chapter 11](16-chapter-11.md)
