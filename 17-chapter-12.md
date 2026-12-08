# Chapter 12: Swarm Dynamics: Multi-Agent Orchestration

## In This Chapter
- The Limits of the Single Mind
- Coupling Constants: How Agents Talk to Agents
- Synchronization: When a Crowd Becomes a Collective
- Architectures: Relay, Hierarchical, and Joint Debate
- Voting, Correlated Errors, and Cascade Failure
- Labs: The Synchronizing Swarm, the Autonomous Newsroom, and the Wisdom (and Folly) of Crowds

---

## More Than One Mind

In Chapter 11, we built a "General Purpose" agent. It could calculate math and check the weather. But generalists have limits. A Swiss Army Knife is bad at cutting down trees.

To solve complex problems, like writing software or conducting research, one massive brain holding everything in a single context is often the wrong design. We can instead build a system of specialized agents, each with its own instructions, tools and memory, working together. These are Multi-Agent Systems (MAS).

Physics has a long tradition of studying what happens when many simple units interact. A single water molecule is not wet. A single bird does not flock: Craig Reynolds showed in 1987 that realistic flocking appears on a computer screen when each simulated bird follows three local rules about its neighbors, with no leader and no global plan. Properties of the group that no member has are called **emergent**, and they depend less on the individuals than on how strongly, and in what pattern, the individuals are coupled.

That is the question of this chapter. The agents are given. What matters is the wiring.

---

## The Physics of Specialization

Why do we split work? It comes down to Entropy and Context.

- **Context Window Saturation:** If you ask one agent to "Research the history of AI, write a book about it, and edit the grammar," its context window (working memory) fills with search results, drafts and corrections. Important instructions get buried in the middle (Chapter 8), and mistakes become more likely.
- **System Prompt Dilution:** A prompt that says "You are a Coder, a Poet, and a Lawyer" creates a confused potential energy surface. The agent doesn't know which "physics" to obey.

By splitting the task, we create distinct thermodynamic systems:

- **Agent A (Researcher):** operates in a high-temperature "Search" state (High exploration).
- **Agent B (Editor):** operates in a low-temperature "Critique" state (High precision).

Each agent gets a short, unambiguous system prompt, only the tools its role needs, and a context containing only what is relevant to its job. Separation also gives something a single agent cannot have: a second opinion that did not see the first one being formed.

### Coupling Constants

In physics, a **coupling constant** measures how strongly two parts of a system influence each other. Uncoupled pendulums swing independently. Hang them from a shared beam and each feels the motion of the others.

For agents, the coupling is information: how much of one agent's output enters another agent's context. With zero coupling you have several separate chatbots. With total coupling (every agent reads everything) you have recreated the single overloaded context you were trying to escape, at several times the cost. Multi-agent design is the choice of a coupling pattern between those extremes. The most famous model of coupled units shows why the strength of the coupling matters so much.

---

## Lab 12.1: The Synchronizing Swarm

**Objective:** Simulate a population of coupled oscillators and find the critical coupling at which collective order appears.

In 1975 Yoshiki Kuramoto proposed a model for systems such as flashing fireflies, pacemaker cells, and applauding audiences. Each of $N$ oscillators has a phase $\theta_i$ and its own natural frequency $\omega_i$, and is pulled toward the phases of all the others with strength $K$:

$$\frac{d\theta_i}{dt} = \omega_i + \frac{K}{N}\sum_{j=1}^{N} \sin(\theta_j - \theta_i)$$

The state of the whole swarm is summarized by one number, the **order parameter** $r$, defined by $r\,e^{i\psi} = \frac{1}{N}\sum_j e^{i\theta_j}$. If the phases are scattered around the circle, $r \approx 0$. If all oscillators move together, $r = 1$.

Kuramoto's analysis predicts a sharp threshold. For natural frequencies drawn from a distribution $g(\omega)$, synchronization begins at

$$K_c = \frac{2}{\pi\, g(0)}$$

For a standard normal distribution, $g(0) = 1/\sqrt{2\pi}$, so $K_c = 1.596$. Let us test it.

```python
"""
Lab 12.1: The Synchronizing Swarm
The Kuramoto model and the critical coupling
"""
import numpy as np
import matplotlib.pyplot as plt

N = 1000            # number of oscillators
DT = 0.05           # time step
STEPS = 1000        # total simulated time = 50

def simulate(K, seed=0):
    """Returns the order parameter r at every time step."""
    rng = np.random.default_rng(seed)
    omega = rng.normal(0.0, 1.0, N)             # natural frequencies
    theta = rng.uniform(0.0, 2 * np.pi, N)      # random starting phases
    r_history = np.zeros(STEPS)
    for step in range(STEPS):
        z = np.exp(1j * theta).mean()           # r * exp(i * psi)
        r, psi = np.abs(z), np.angle(z)
        r_history[step] = r
        # Mean-field form of the model: every oscillator is pulled toward
        # the average phase psi with strength K * r
        theta += DT * (omega + K * r * np.sin(psi - theta))
    return r_history

K_CRITICAL = 2.0 / (np.pi * (1.0 / np.sqrt(2 * np.pi)))
print(f"Predicted critical coupling: K_c = {K_CRITICAL:.3f}\n")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

# 1. Three swarms: weak, moderate and strong coupling
time = np.arange(STEPS) * DT
for K, style in [(1.0, ":"), (2.0, "--"), (4.0, "-")]:
    history = simulate(K)
    print(f"K = {K}: order parameter at the end = {history[-200:].mean():.3f}")
    axes[0].plot(time, history, style, linewidth=2, label=f"K = {K}")
axes[0].set_xlabel("Time")
axes[0].set_ylabel("Order parameter r")
axes[0].set_title("Does the Swarm Synchronize?")
axes[0].set_ylim(0, 1)
axes[0].legend(loc="center right")
axes[0].grid(True, alpha=0.3)

# 2. Sweep the coupling strength
couplings = np.arange(0.0, 4.01, 0.25)
final_r = [simulate(K)[-200:].mean() for K in couplings]
print("\n   K     r")
for K, r in zip(couplings, final_r):
    print(f"{K:5.2f}  {r:.3f}")

axes[1].plot(couplings, final_r, "o-", linewidth=2)
axes[1].axvline(K_CRITICAL, color="firebrick", linestyle="--",
                label=f"Theory: K_c = {K_CRITICAL:.2f}")
axes[1].set_xlabel("Coupling strength K")
axes[1].set_ylabel("Order parameter r (long-time average)")
axes[1].set_title("A Phase Transition in Cooperation")
axes[1].set_ylim(0, 1)
axes[1].legend(loc="upper left")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lab12_1_kuramoto.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Output of Lab 12.1: The Synchronizing Swarm](images/lab12_1_kuramoto.png)

### Analyzing the Results

| Coupling $K$ | 0.5 | 1.0 | 1.25 | 1.5 | 1.75 | 2.0 | 3.0 | 4.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Order parameter $r$ | 0.026 | 0.043 | 0.073 | 0.176 | 0.550 | 0.756 | 0.930 | 0.966 |

1. **Weak coupling changes nothing:** For $K$ up to about 1, the order parameter stays near 0.03, which is the value expected from pure chance for 1,000 randomly placed phases ($1/\sqrt{1000} \approx 0.03$). The oscillators are connected, but each still runs at its own frequency. Connection alone does not produce coordination.

2. **Order appears suddenly:** Between $K = 1.5$ and $K = 1.75$ the order parameter jumps from 0.18 to 0.55. The predicted threshold, $K_c = 1.596$, lies exactly in that interval. This is a genuine phase transition, like water freezing: a small change in one dial produces a qualitative change in the collective state.

3. **Nobody is in charge:** There is no conductor in the equations. Each oscillator responds only to the average of the others. The synchronized group forms on its own once the pull toward the crowd outweighs the spread of individual frequencies.

4. **Synchronization is never total:** Even at $K = 4$ the order parameter is 0.966, not 1. Oscillators with extreme natural frequencies keep drifting. Strong coupling recruits the moderates first.

5. **What the analogy does and does not say about agents:** LLM agents are not phase oscillators, and nobody should compute a $K_c$ for a team of them. The lesson that transfers is structural. How much agents see of each other's work is a design dial with a non-linear effect: too little shared context and they do not act as a team at all; enough, and they converge. But notice what convergence means here. The oscillators agree on a common rhythm, and nothing in the model says that the rhythm is the *right* one. We will return to this point under Cascade Failure.

---

## Architectural Patterns

How do we connect these atoms to form a molecule? Three wiring diagrams cover most practical systems.

### 1. The Relay (Sequential)

Agent A does work, passes the output to Agent B.

- **Analogy:** An assembly line.
- **Use Case:** Translation pipeline. (English $\rightarrow$ Spanish $\rightarrow$ French).
- **Physics:** A series circuit. Simple and easy to debug, but any failure breaks the chain, and each stage sees only what the previous stage chose to pass on.

### 2. The Hierarchy (Boss-Worker)

A "Manager" agent (a Router) breaks down a complex user goal and assigns sub-tasks to "Worker" agents.

- **Analogy:** A construction site. The Architect doesn't lay bricks; they tell the Mason where to put them.
- **Physics:** The Manager reduces the entropy of the task by organizing it into ordered sub-steps. Workers never talk to each other, only to the hub, which keeps the number of communication channels small.

### 3. The Joint Debate (Adversarial Coupling)

Two or more agents with different System Prompts argue toward an answer.

- **Agent A:** "Propose a risky investment."
- **Agent B:** "Find flaws in that investment."
- **Physics:** Think of it as an annealing process. Each round of criticism shakes the proposal out of a comfortable but flawed state. Du and colleagues (2023) had several model instances propose answers and debate them over multiple rounds, and reported better mathematical and strategic reasoning and fewer fallacious answers and hallucinations than a single instance produced.

**WARNING: Count the channels.**

Among $n$ agents that can all talk to each other there are $n(n-1)/2$ possible conversations: 3 for three agents, 45 for ten. Every message is tokens that someone must read, and every agent that reads a message can be misled by it. A hierarchy needs only $n - 1$ channels. Fully connected swarms are expensive and hard to debug; reach for them last.

---

## Lab 12.2: The Autonomous Newsroom

**Objective:** Build a hierarchical multi-agent workflow with a feedback loop between a Writer and an Editor.

- **Manager:** Receives the headline. Delegates tasks and controls the flow.
- **Researcher:** Digs up facts (Simulated).
- **Writer:** Compiles facts into a story.
- **Editor:** Checks every sentence of the story against the research and sends it back if something is unsupported.

As in Chapter 11, the agents' "thinking" is simulated so the lab runs anywhere. The orchestration logic is real.

```python
"""
Lab 12.2: The Autonomous Newsroom
A hierarchical multi-agent workflow with an editor in the loop
"""
import time

# 1. Define the Particles (The Agents)
class Agent:
    def __init__(self, name, role, temperature=0.7):
        self.name = name
        self.role = role
        self.temp = temperature # In a real system, this is passed to the model

    def process(self, input_data, feedback=None):
        # In reality, this sends a prompt (role + input) to a language model.
        # Here, we simulate the 'work' with scripted behavior and a short delay.
        print(f"\n[{self.role.upper()}: {self.name}] receiving input...")
        time.sleep(0.2) # Simulating compute time
        return self.simulate_response(input_data, feedback)

    def simulate_response(self, input_data, feedback):
        # Mocking specific behaviors based on role
        if self.role == "Researcher":
            return ["The sky is blue", "Water is wet", "AI is built on mathematics"]

        elif self.role == "Writer":
            sentences = [f"Our sources confirm: {fact.lower()}." for fact in input_data]
            if feedback is None:
                # A creative first draft: the Writer embellishes
                sentences.append("Experts predict the sky will turn green by 2030.")
            return sentences

        elif self.role == "Editor":
            story, facts = input_data
            # A sentence is supported only if it contains one of the researched facts
            return [s for s in story
                    if not any(fact.lower() in s.lower() for fact in facts)]

        return "I don't know what to do."

# 2. The Orchestrator (The Manager)
class NewsroomManager:
    def __init__(self, max_revisions=3):
        # Initialize the workforce: each role gets its own "temperature"
        self.researcher = Agent("Alice", "Researcher", temperature=1.0)
        self.writer = Agent("Bob", "Writer", temperature=0.8)
        self.editor = Agent("Carol", "Editor", temperature=0.0)
        self.max_revisions = max_revisions

    def execute_workflow(self, topic):
        print(f"--- MANAGER: Starting workflow for '{topic}' ---")

        # Step 1: Research
        print("--- MANAGER: Delegating to Researcher ---")
        facts = self.researcher.process(topic)
        print(f"Output: {facts}")

        # Step 2: Write and review until the Editor approves (a feedback loop)
        feedback = None
        for revision in range(1, self.max_revisions + 1):
            # Handover (Coupling): the Manager feeds the output of A to B
            print(f"--- MANAGER: Delegating to Writer (draft {revision}) ---")
            story = self.writer.process(facts, feedback)
            for sentence in story:
                print(f"   {sentence}")

            print("--- MANAGER: Delegating to Editor ---")
            unsupported = self.editor.process((story, facts))
            if not unsupported:
                print("Editor: approved. Every sentence is backed by the research.")
                break
            feedback = unsupported
            print(f"Editor: rejected. Unsupported: {unsupported}")
        else:
            print("--- MANAGER: Revision limit reached. Escalating to a human. ---")
            return None

        # Step 3: Final Output
        print(f"--- MANAGER: Workflow Complete after {revision} draft(s). Final Output: ---")
        final = f"BREAKING NEWS: {topic}. " + " ".join(story)
        print(final)
        return final

# 3. Run the Simulation
newsroom = NewsroomManager()
newsroom.execute_workflow("The Physics of AI")
```

### Analyzing the Results

The run prints the full exchange. Its key lines are:

```plaintext
--- MANAGER: Delegating to Writer (draft 1) ---
   Our sources confirm: the sky is blue.
   Our sources confirm: water is wet.
   Our sources confirm: ai is built on mathematics.
   Experts predict the sky will turn green by 2030.
--- MANAGER: Delegating to Editor ---
Editor: rejected. Unsupported: ['Experts predict the sky will turn green by 2030.']
--- MANAGER: Delegating to Writer (draft 2) ---
   ...
Editor: approved. Every sentence is backed by the research.
--- MANAGER: Workflow Complete after 2 draft(s). Final Output: ---
```

1. **The Manager is the control logic:** No agent knows the others exist. The `NewsroomManager` decides who works when, and carries each output to the next agent's input. Without it, the Researcher would not know where to send the facts.

2. **Handoffs are explicit:** The Writer receives the list of facts and nothing else: not the Researcher's search history, not its reasoning. Each agent's context contains only what its job requires. This is the coupling pattern of a hierarchy, made concrete in a few lines of code.

3. **The Editor closes a loop:** The first draft contains an invented prediction. A relay would have published it. Here the Editor compares every sentence with the research, rejects the draft, and names the offending sentence, and that feedback becomes part of the Writer's next input. The second draft passes.

4. **Different roles, different temperatures:** The Researcher explores at a high temperature, the Editor judges at zero. In this simulation the number is only stored, but in a real system it is passed to the model, and Chapter 8 tells you what it does.

5. **The loop has a fuse:** After `max_revisions` rejected drafts the Manager stops and escalates to a human. Two agents that keep rejecting each other's work are the oscillating thermostat of Lab 11.1, and they need the same remedy.

---

## Swarm Intelligence: "ChatDev"

One of the best-known experiments in this field is ChatDev (Qian et al., 2023).

The researchers created a virtual software company staffed by LLM agents in roles such as CEO, CTO, Programmer, and Tester.

- User says: "Make a Snake game."
- CEO talks to CTO: "What language?"
- CTO talks to Programmer: "Use Python."
- Programmer writes code.
- Tester runs code, finds bugs, and reports them to the Programmer.
- Programmer fixes bugs.

The agents work through design, coding and testing phases, and a "chat chain" decides who talks to whom at each stage: a deliberately restricted coupling pattern, not a free-for-all. The idea behind the design is the one you just built in miniature. Inter-agent feedback loops act like an error-correcting code: a Tester whose only job is to find faults will look for problems that the Programmer, who just wrote the code and believes in it, will not.

**THEORY LAB: The Consensus Protocol.**

When multiple agents disagree, how do they decide? One answer is Voting.

We can spawn 3 agents to solve a math problem.

- **Agent A:** "42"
- **Agent B:** "42"
- **Agent C:** "45"

The Manager sees a majority vote (2 vs 1) and accepts "42". This is Ensemble Learning, a powerful technique to reduce variance (noise). You met it in Lab 9.3, where one model was sampled several times.

But recall what that lab also showed: voting removes *independent* errors. Three copies of the same model, given the same prompt, are about as independent as three thermometers dipped in the same cup of coffee. Whether an ensemble of agents is wiser than its members depends on how correlated their mistakes are, and that can be measured.

---

## Lab 12.3: The Wisdom (and Folly) of Crowds

**Objective:** Measure how shared blind spots limit what voting can achieve, and how errors accumulate along a relay of agents.

Each agent answers a yes/no question correctly 70% of the time. In the first experiment, a fraction of the questions hit a *shared* blind spot: on those, all agents give the same answer, right or wrong together. In the second, we chain agents in a relay and ask how often the final output is still correct.

```python
"""
Lab 12.3: The Wisdom (and Folly) of Crowds
Correlated errors in voting, and error accumulation in a relay
"""
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
P = 0.70                     # accuracy of one agent
TRIALS = 40_000

def crowd_accuracy(n_agents, shared):
    """Majority vote of n agents. With probability `shared`, a question hits a
    common blind spot and every agent gives the same (right or wrong) answer."""
    common = rng.random(TRIALS) < shared
    common_answer_right = rng.random(TRIALS) < P
    independent_votes = rng.random((TRIALS, n_agents)) < P
    majority_right = independent_votes.sum(axis=1) > n_agents / 2
    return np.where(common, common_answer_right, majority_right).mean()

sizes = [1, 3, 5, 9, 15, 25, 51]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

print("Majority-vote accuracy (single agent: 70%)")
print(f"{'Agents':>24}" + "".join(f"{n:>7}" for n in sizes) + "   ceiling")
for shared, style in [(0.0, "o-"), (0.3, "s--"), (0.6, "x:")]:
    accuracies = [crowd_accuracy(n, shared) for n in sizes]
    ceiling = 1 - shared * (1 - P)
    print(f"{'shared errors ' + format(shared, '.0%'):>24}"
          + "".join(f"{100 * a:6.1f}%" for a in accuracies) + f"   {100 * ceiling:5.1f}%")
    axes[0].plot(sizes, [100 * a for a in accuracies], style, linewidth=2,
                 label=f"{shared:.0%} of questions hit a shared blind spot")
axes[0].set_xscale("log")
axes[0].set_xticks(sizes)
axes[0].set_xticklabels(sizes)
axes[0].set_xlabel("Number of agents voting")
axes[0].set_ylabel("Majority is correct (%)")
axes[0].set_title("Voting: Diversity Sets the Ceiling")
axes[0].set_ylim(60, 101)
axes[0].legend(loc="lower right")
axes[0].grid(True, alpha=0.3)

# A relay: each handoff preserves correctness with probability Q
Q = 0.90
CATCH = 0.80                 # a checker catches this fraction of bad handoffs and triggers one retry
stages = np.arange(1, 11)
plain = Q ** stages
q_checked = Q + (1 - Q) * CATCH * Q
checked = q_checked ** stages

print(f"\nRelay with {Q:.0%} reliable handoffs")
print("Stages   no checks   checker at every handoff")
for n in [1, 3, 5, 10]:
    print(f"{n:6d}   {100 * plain[n - 1]:8.1f}%   {100 * checked[n - 1]:23.1f}%")

axes[1].plot(stages, 100 * plain, "o-", linewidth=2, label="No checks")
axes[1].plot(stages, 100 * checked, "s--", linewidth=2, label="Checker at every handoff")
axes[1].set_xlabel("Number of agents in the relay")
axes[1].set_ylabel("Final output is correct (%)")
axes[1].set_title("Relay: Errors Multiply")
axes[1].set_ylim(0, 101)
axes[1].legend(loc="lower left")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lab12_3_crowds.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Output of Lab 12.3: The Wisdom (and Folly) of Crowds](images/lab12_3_crowds.png)

### Analyzing the Results

| Agents voting | 1 | 3 | 5 | 9 | 15 | 25 | 51 | Ceiling |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Independent errors | 69.9% | 78.5% | 83.5% | 90.1% | 95.1% | 98.2% | 99.9% | 100% |
| 30% shared blind spots | 70.1% | 76.4% | 79.5% | 84.2% | 87.5% | 89.9% | 91.0% | 91% |
| 60% shared blind spots | 69.9% | 73.3% | 75.4% | 77.7% | 80.0% | 81.2% | 82.0% | 82% |

| Agents in the relay | 1 | 3 | 5 | 10 |
| --- | --- | --- | --- | --- |
| No checks | 90.0% | 72.9% | 59.0% | 34.9% |
| Checker at every handoff | 97.2% | 91.8% | 86.8% | 75.3% |

1. **Independent agents become collectively excellent:** Fifty-one mediocre agents, each right 70% of the time, are right 99.9% of the time as a group. This is the promise of ensembles.

2. **Shared blind spots put a ceiling on the crowd:** If 30% of questions trip all the agents in the same way, no number of agents can exceed 91%. With 60% shared, the ceiling is 82%, and 51 agents are barely better than 15. Those extra agents cost money and buy nothing.

3. **The ceiling is set by correlation, not quality:** All three crowds are made of equally capable agents. The only difference is how often they fail together. Agents built on the same model, with the same prompt and the same documents, share most of their blind spots. A second opinion is worth something only if it is formed differently.

4. **In a relay, errors multiply:** With 90% reliable handoffs, a 5-agent relay delivers a correct result 59% of the time and a 10-agent relay only 34.9%. Each agent was "pretty good." The chain is not.

5. **Checks at the handoffs change the arithmetic:** A checker that catches 80% of bad handoffs and triggers one retry lifts each stage from 90% to 97.2%, and the 10-agent relay from 34.9% to 75.3%. The checker does not need to be perfect to be worth far more than an eleventh worker.

---

## The Hazard: Cascade Failure

Multi-Agent systems are prone to Positive Feedback Loops (Explosions).

In Chapter 11, negative feedback corrected errors. Positive feedback amplifies them: the output of one stage becomes the trusted input of the next. If Agent A hallucinates a "fact," and Agent B believes it and expands on it, and Agent C writes a press release about it, the entire swarm diverges from reality. Worse, each restatement makes the claim look better supported. By the third agent it has a source, a paragraph of context and a confident tone.

Lab 12.1 gives the physical picture. Strong coupling produces agreement, and agreement is not the same as correctness. A synchronized swarm is perfectly capable of being synchronized around a mistake.

**Solution:** You need a "Human in the Loop" or a "Critic Agent" with access to Ground Truth (for example a search tool, a database, or a test suite) to verify facts at every handover. The critic must check against something outside the conversation. An editor who only compares the story with the researcher's notes, as ours did, will faithfully approve a story built on a wrong note. Exercise 12.3 lets you prove this to yourself.

**TIP: Start with one agent.**

A multi-agent system multiplies cost, latency and the number of places where things can go wrong. Add a second agent when you can name what it buys you: a context that must be kept separate, work that can run in parallel, or a check that must be independent of the thing being checked. If you cannot name it, a single agent with a good prompt and good tools is the better design.

---

## Exercises

### Exercise 12.1: Predict, Then Measure

The critical coupling of the Kuramoto model is $K_c = 2 / (\pi g(0))$. If the natural frequencies are drawn from a normal distribution with standard deviation $\sigma = 0.5$ instead of 1, what is the new $K_c$? Modify Lab 12.1 and check your prediction. What is the interpretation for a team: is it easier or harder to coordinate members who are more alike?

### Exercise 12.2: The Cost of Conversation

Compute the number of communication channels for teams of 3, 5, 10 and 50 agents in (a) a fully connected swarm and (b) a hierarchy with one manager. If every channel carries 2,000 tokens per task, what does each design cost in tokens for a team of 10?

### Exercise 12.3: Poison the Well

In Lab 12.2, change the Researcher so that its third "fact" is false ("The moon is made of cheese"). Run the newsroom. Does the Editor catch it? Explain what the Editor would need in order to catch it.

### Exercise 12.4: The Ceiling of a Crowd

In Lab 12.3, a fraction $s$ of questions hit a shared blind spot, and each agent alone is right with probability $p$.

1. Show that the accuracy of an infinitely large crowd is $1 - s(1 - p)$.
2. You run five agents that all use the same underlying model, and you estimate $s = 0.5$ and $p = 0.8$. What is the best accuracy voting can reach? What would you change to raise it?

### Exercise 12.5: Where to Put the Inspector

A relay has 5 handoffs, each 90% reliable. You can afford exactly one checker, which catches 80% of the errors present in whatever it inspects and sends the work back for one more attempt at the stages before it. Without calculating, argue whether it is better to inspect after the first handoff or after the last. Then discuss what changes if errors found late are more expensive to fix.

---

## Exercise Solutions

### Solution 12.1: Predict, Then Measure

For a normal distribution, $g(0) = 1/(\sigma\sqrt{2\pi})$, so $K_c = 2\sigma\sqrt{2\pi}/\pi = 1.596\,\sigma$. With $\sigma = 0.5$ the prediction is $K_c = 0.798$.

```python
import numpy as np

N, DT, STEPS = 1000, 0.05, 1000

def final_order(K, sigma, seed=0):
    rng = np.random.default_rng(seed)
    omega = rng.normal(0.0, sigma, N)
    theta = rng.uniform(0.0, 2 * np.pi, N)
    history = []
    for _ in range(STEPS):
        z = np.exp(1j * theta).mean()
        history.append(np.abs(z))
        theta += DT * (omega + K * np.abs(z) * np.sin(np.angle(z) - theta))
    return np.mean(history[-200:])

sigma = 0.5
print(f"Predicted K_c = {2 * sigma * np.sqrt(2 * np.pi) / np.pi:.3f}")
for K in [0.4, 0.6, 0.8, 1.0, 1.2, 1.6]:
    print(f"K = {K:.1f}: r = {final_order(K, sigma):.3f}")
```

**Expected Result:**

| Coupling $K$ | 0.4 | 0.6 | 0.8 | 1.0 | 1.2 | 1.6 |
| --- | --- | --- | --- | --- | --- | --- |
| Order parameter $r$ | 0.038 | 0.057 | 0.252 | 0.762 | 0.868 | 0.941 |

Order begins to appear at $K = 0.8$, where the prediction says it should, and is well established by $K = 1.0$. Halving the spread of natural frequencies halved the coupling needed. A population whose members are more alike synchronizes with less communication. For a team, that is both the appeal and the danger of similar agents: they coordinate cheaply, and, as Lab 12.3 showed, they also share their mistakes.

### Solution 12.2: The Cost of Conversation

| Agents | Fully connected: $n(n-1)/2$ | Hierarchy: $n - 1$ |
| --- | --- | --- |
| 3 | 3 | 2 |
| 5 | 10 | 4 |
| 10 | 45 | 9 |
| 50 | 1,225 | 49 |

**Expected Result:**

For 10 agents at 2,000 tokens per channel, the swarm costs 90,000 tokens per task and the hierarchy 18,000: five times less. The gap grows linearly with team size, because one design scales as $n^2$ and the other as $n$. This is the same scaling argument that made attention expensive in Chapter 6.

### Solution 12.3: Poison the Well

The story is approved on the second draft, exactly as before, and it now announces that the moon is made of cheese.

The Editor's rule is "every sentence must be supported by the research." The false sentence *is* supported by the research. The Editor checks consistency between two documents inside the system, and consistency is not truth. To catch the error it needs a source outside the conversation: a search tool, a reference database, a second independent Researcher whose notes can be compared, or a human. This is cascade failure in its simplest form, and it is why the position of a checker matters less than what it checks against.

### Solution 12.4: The Ceiling of a Crowd

1. With probability $1 - s$ the question is one on which the agents err independently. If $p > 0.5$, the majority of a very large crowd is then right with certainty. With probability $s$ the agents all give the same answer, which is right with probability $p$. So the accuracy is $(1 - s) \times 1 + s \times p = 1 - s(1 - p)$.

2. $1 - 0.5 \times 0.2 = 0.90$.

**Expected Result:**

No number of identical agents can push the accuracy above 90%, although independent agents of the same individual quality would approach 100%. More voters do not help; less correlation does. Use different models, different prompts, different tools or different source documents for each agent, so that their blind spots do not coincide. Diversity, not headcount, is what an ensemble runs on.

---

## Chapter Summary

In this chapter, you've learned:

1. **Collective behavior depends on coupling:** A multi-agent system is defined less by its agents than by who reads whose output. Below a critical coupling a population stays incoherent; above it, order emerges spontaneously.

2. **Specialization protects context:** Separate agents get short prompts, few tools, and clean working memory, and they can check one another's work.

3. **Three wiring patterns cover most designs:** The relay (series), the hierarchy (hub and spoke), and the debate (adversarial), each with its own cost in channels and its own failure modes.

4. **Voting needs independence:** An ensemble's accuracy is capped by the errors its members share. Copies of one model have correlated blind spots.

5. **Errors cascade through handoffs:** Reliability multiplies along a chain, and agreement amplifies mistakes as easily as truths, unless a checker with access to ground truth stands at the handovers.

**REMEMBER:** Synchronization is not correctness. A swarm that agrees with itself has told you that its members are strongly coupled. Only a comparison with the outside world tells you whether they are right.

---

## Looking Ahead

We have created minds (LLMs), given them hands (Tools), and organized them into societies (Swarms).

We have effectively built a digital workforce.

But how do we plug this into the real world? How do we make it process emails, update spreadsheets, and run businesses automatically?

In Part V, we leave the theoretical lab and enter the factory floor. We will discuss Workflow Automation: the APIs, triggers and pipelines that carry data between systems.

---

[Previous: Chapter 11](16-chapter-11.md) | [Contents](SUMMARY.md) | [Next: Part V](18-part-5-circuitry.md)
