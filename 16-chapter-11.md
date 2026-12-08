# Chapter 11: Agentic Architectures: Loops, Memory, and Tools

## In This Chapter
- Open Loops and Closed Loops: The Control Theory of Agents
- The Anatomy of an Autonomous Agent
- The ReAct Loop: Reason, Act, Observe
- Extending the Action Space: Giving AI Hands (Tools)
- The Hippocampus: Short-term vs. Long-term Memory
- Labs: The Thermostat, the Proto-Agent, and the Notebook

---

## From Learning to Acting

In Chapter 10, we discussed Reinforcement Learning agents that learn by trial and error. That is great for video games, but it is too slow for the real world. You cannot train a stock-trading bot by letting it bankrupt you a million times.

Instead, we use LLM-based Agents. We take a pre-trained Large Language Model (which has already absorbed a great deal about language, code, and the world) and wrap it in a control loop. We treat the LLM not as a database of facts, but as a Reasoning Engine (CPU).

The important word is *loop*. Everything that makes an agent different from a chatbot comes from one idea that engineers have used since James Watt put a governor on his steam engine: feedback.

---

## Open Loops and Closed Loops

A toaster is an **open-loop** system. You set a timer, it heats for that long, and it never checks the bread. If the bread was frozen, you get warm bread. If it was already toasted, you get charcoal.

A thermostat is a **closed-loop** system. It has four parts:

- **A setpoint:** the temperature you asked for.
- **A sensor:** measures the temperature the room actually has.
- **A controller:** compares the two and computes the **error**, $e = \text{setpoint} - \text{measurement}$.
- **An actuator:** the heater, driven by the controller's decision.

The output is fed back to the input, so disturbances the designer never anticipated (an open window, a cold night) are corrected automatically. This is **negative feedback**: the response opposes the error.

A plain LLM call is a toaster. The prompt goes in, the text comes out, and nothing checks whether the answer was right. An agent is a thermostat:

| Control system | LLM agent |
| --- | --- |
| Setpoint | The user's goal |
| Sensor | The observation returned by a tool |
| Controller | The LLM, deciding the next step |
| Actuator | The tool that acts on the world |
| Error signal | The gap between what was wanted and what was observed |

Feedback is powerful, but it is not automatically safe. A controller that reacts too strongly, or reacts to stale measurements, makes things worse: it overshoots, then overcorrects in the other direction. Lab 11.1 shows both the benefit and the danger, and both carry over to agents.

---

## Lab 11.1: The Thermostat

**Objective:** Compare open-loop and closed-loop control of a simple physical system under an unexpected disturbance, and see how feedback can become unstable.

The room follows Newton's law of cooling: it loses heat in proportion to the difference between inside and outside, and gains heat from a heater of power $u$:

$$\frac{dT}{dt} = -k\,(T - T_\text{out}) + u$$

We want 21 degrees. Two hours into the experiment, the outside temperature drops from 10 to 0. We test four controllers.

```python
"""
Lab 11.1: The Thermostat
Open-loop control, closed-loop control, and instability
"""
import numpy as np
import matplotlib.pyplot as plt

K = 0.1              # heat loss rate of the room (per minute)
SETPOINT = 21.0      # desired temperature
DT = 0.5             # simulation time step (minutes)
MINUTES = 240
U_MAX = 5.0          # the heater has a maximum power

def outside(t):
    """The disturbance: a cold front arrives after two hours."""
    return 10.0 if t < 120 else 0.0

def simulate(controller, sensor_delay=0.0):
    steps = int(MINUTES / DT)
    delay_steps = int(sensor_delay / DT)
    T = np.zeros(steps + 1)
    T[0] = 15.0
    integral = 0.0
    for i in range(steps):
        # The controller sees a measurement that may be out of date
        measured = T[max(0, i - delay_steps)]
        error = SETPOINT - measured
        integral += error * DT
        u = float(np.clip(controller(error, integral), 0.0, U_MAX))
        # Newton's law of cooling plus the heater
        T[i + 1] = T[i] + DT * (-K * (T[i] - outside(i * DT)) + u)
    return T

controllers = {
    "Open loop (fixed power)":          (lambda e, i: K * (SETPOINT - 10.0), 0.0),
    "Feedback, proportional":           (lambda e, i: 0.5 * e, 0.0),
    "Feedback, proportional+integral":  (lambda e, i: 0.5 * e + 0.05 * i, 0.0),
    "High gain + 3 min sensor delay":   (lambda e, i: 2.0 * e, 3.0),
}

time = np.arange(0, MINUTES + DT, DT)
before, after = int(119 / DT), int(240 / DT)
plt.figure(figsize=(11, 5))
print(f"{'Controller':34s}  before front   at the end   swing in last hour")
for (name, (controller, delay)), style in zip(controllers.items(), ["--", "-", "-", ":"]):
    T = simulate(controller, delay)
    last_hour = T[int(180 / DT):]
    print(f"{name:34s}  {T[before]:10.2f}   {T[after]:10.2f}   {last_hour.max() - last_hour.min():14.2f}")
    plt.plot(time, T, style, linewidth=2, label=name)

plt.axhline(SETPOINT, color="gray", linewidth=1)
plt.axvline(120, color="gray", linestyle=":", linewidth=1)
plt.ylim(9, 34)
plt.text(122, 32.3, "cold front arrives")
plt.xlabel("Time (minutes)")
plt.ylabel("Room temperature")
plt.title("Open Loop vs. Closed Loop Under a Disturbance")
plt.legend(loc="lower left")
plt.grid(True, alpha=0.3)
plt.savefig('lab11_1_thermostat.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Output of Lab 11.1: The Thermostat](images/lab11_1_thermostat.png)

### Analyzing the Results

| Controller | Just before the cold front | At the end | Swing in the last hour |
| --- | --- | --- | --- |
| Open loop (fixed power) | 21.00 | 11.00 | 0.02 |
| Feedback, proportional | 19.17 | 17.50 | 0.00 |
| Feedback, proportional + integral | 21.00 | 21.00 | 0.01 |
| High gain + 3 min sensor delay | 27.58 | 22.53 | 13.31 |

1. **Open loop is perfect until the world changes:** The fixed heater power was calculated for an outside temperature of 10, and it holds the room at exactly 21. When the cold front arrives it has no way of noticing. The room drifts down to 11 and stays there. A plan made in advance is only as good as its assumptions.

2. **Feedback absorbs the surprise:** The proportional controller was never told about the cold front. It only watches the error, and the room falls by less than 2 degrees where the open-loop room fell by 10.

3. **Simple feedback leaves a residual error:** The proportional controller settles at 19.17, not 21. This is not a bug in the code. A controller that pushes in proportion to the error needs *some* error in order to push at all. It corrects most of the problem and then stalls.

4. **Memory of past error removes the offset:** The integral term adds up the error over time. As long as any error remains, the sum keeps growing and the heater keeps rising, so the only resting point is zero error. This controller returns to exactly 21 after the front, with a brief dip to about 19.6. A controller with memory outperforms one that only sees the present.

5. **Too much gain on stale data is worse than no feedback:** The last controller reacts four times more strongly, to measurements that are three minutes old. By the time it sees that the room is warm, the room is already too hot; by the time it sees the room cooling, it is already too cold. The temperature swings over a range of 13 degrees and never settles.

The translation to agents is direct. An agent that never looks at the result of its actions is the open-loop heater. An agent that reads its observations can recover from surprises (point 2), and one that keeps a record of what it has already tried does better still (point 4). And an agent that reacts strongly to a misleading or outdated observation, rewriting everything because of one error message, is the oscillating heater of point 5.

---

## The Architecture of Agency

An Agent is a system composed of three distinct modules wired into that loop. Think of it as a robot:

- **The Brain (LLM):** The controller. It plans, decides, and reflects.
- **The Hands (Tools):** The actuators and sensors. Python scripts, API calls, Web Browsers.
- **The Notebook (Memory):** The state storage. The running transcript, plus Vector Databases or SQL logs.

The goal of Agentic AI is to connect these components so the system can solve multi-step problems with little or no human intervention.

---

## The ReAct Loop: The Physics of Thought

The most widely used agent design is the ReAct pattern (Reason + Act), introduced by Yao and colleagues in 2022. The model is prompted to produce reasoning and actions in an interleaved sequence.

It transforms the linear flow of a Chatbot into a circular Feedback Loop.

1. **Thought:** The Agent analyzes the user's request. ("User wants the weather in Tokyo. I should check if I have a weather tool.")
2. **Action:** The Agent selects a tool and generates the inputs. (get_weather('Tokyo'))
3. **Observation:** The Agent stops and waits. The code runs. The output ("15°C and Rainy") is fed back into the Agent.
4. **Synthesis:** The Agent reads the observation and either takes another action or generates the final answer. ("It is currently raining in Tokyo.")

Each piece has a job you have met before. The **Thought** is the chain of thought of Chapter 9: reasoning written on the page so later steps can use it. The **Observation** is the sensor reading that closes the loop. Without it, the model would have to guess the weather, and it would guess fluently.

This loop allows the Agent to correct its own errors. If the tool fails ("Error: City not found"), the Agent sees that observation and thinks: "Oops, maybe I spelled it Tokoyo. Let me try again."

---

## The Action Space: Defining Tools

An LLM is trapped in a text box. It cannot touch the internet. To give it power, we must define an Interface.

We describe tools to the LLM using JSON schemas or Python function signatures.

**System:** "You have a tool called calculate_velocity. It takes distance and time as inputs."

When the LLM wants to use this tool, it doesn't run code itself. It outputs a specific piece of text, like:

```text
Action: calculate_velocity(100, 9.8)
```

We (the runtime system) parse that text, execute the actual Python function, and paste the result back into the context for the LLM to see.

Two consequences are worth stating plainly.

- **A tool description is a prompt.** The model chooses tools by reading their names and descriptions. A vague description produces wrong tool calls, the same way a vague prompt produces a vague answer.
- **Use tools for what the model is bad at.** An LLM samples plausible digits; a calculator computes. Arithmetic, date math, lookups of current facts, and anything that must be exact belong in tools.

**WARNING: A tool is where words become consequences.**

Text cannot delete a database. A tool can. The runtime, not the model, is responsible for safety: give each agent only the tools its task needs, validate every argument before executing it, and require human confirmation for anything that cannot be undone (sending, paying, deleting). Remember the prompt injection of Chapter 9: an observation is untrusted text that enters the model's context, and it may contain instructions.

---

## Lab 11.2: The Proto-Agent

**Objective:** Build a minimal ReAct loop in Python and trace how it uses tools, recovers from an error, and stops.

We simulate the LLM with a small scripted function, so the lab runs without an API key and you can see exactly how the logic flows. Everything else (the tools, the parser, the loop, the memory) is real and would work unchanged with a real model behind it.

```python
"""
Lab 11.2: The Proto-Agent
A ReAct loop with tools, error recovery, and a step limit
"""
import ast
import operator
import re

# 1. The Hands (Tools)
def get_weather(location):
    # In a real agent, this would call an API
    if "Tokyo" in location:
        return "15°C and Rainy"
    elif "New York" in location:
        return "22°C and Sunny"
    else:
        return "Unknown location"

SAFE_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.USub: operator.neg,
}

def calculator(expression):
    # Never pass model output to eval(): it would run any Python it is given.
    # Instead we parse the expression and allow only numbers and arithmetic.
    def evaluate(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in SAFE_OPERATORS:
            return SAFE_OPERATORS[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_OPERATORS:
            return SAFE_OPERATORS[type(node.op)](evaluate(node.operand))
        raise ValueError("unsupported expression")
    try:
        return str(evaluate(ast.parse(expression, mode="eval").body))
    except Exception:
        return "Error in calculation"

# Registry of available tools
tools = {
    "get_weather": get_weather,
    "calculator": calculator
}

# 2. The Brain (Simulated LLM)
# This mimics what a capable model would output given the context so far.
def simulated_llm(context):
    observations = re.findall(r"Observation: (.*)", context)
    if len(observations) == 0:
        return ("Thought: I need the temperature in both cities. Tokyo first.\n"
                "Action: get_weather('Tokoyo')")
    if len(observations) == 1 and "Unknown" in observations[0]:
        return ("Thought: The tool did not recognize 'Tokoyo'. I misspelled it.\n"
                "Action: get_weather('Tokyo')")
    if len(observations) == 2:
        return ("Thought: Tokyo is done. Now New York.\n"
                "Action: get_weather('New York')")
    if len(observations) == 3:
        temps = re.findall(r"Observation: (\d+)°C", context)
        return ("Thought: I have both readings. I should not do arithmetic in my head.\n"
                f"Action: calculator('{temps[1]} - {temps[0]}')")
    if len(observations) == 4:
        return ("Thought: The calculator gives the difference.\n"
                f"Final Answer: New York is {observations[3]} degrees warmer than Tokyo.")
    return "Final Answer: I am confused."

def stuck_llm(context):
    # A brain that never learns from its observations
    return "Thought: Let me try that again.\nAction: get_weather('Atlantis')"

# 3. The Control Loop (The Agent)
class Agent:
    def __init__(self, llm_func, tools, max_steps=6):
        self.llm = llm_func
        self.tools = tools
        self.max_steps = max_steps
        self.memory = [] # The Context Window

    def run(self, user_query):
        self.memory.append(f"User: {user_query}")
        print(f"User: {user_query}")

        # Limit the loop so the Agent cannot run forever
        for step in range(self.max_steps):
            # Construct the current state of the universe
            context = "\n".join(self.memory)

            # 1. Reason (Call LLM)
            response = self.llm(context)
            self.memory.append(response)
            print(f"Agent: {response}")

            # Check if finished
            if "Final Answer:" in response:
                return response.split("Final Answer:")[1].strip()

            # 2. Act (Parse Action)
            # Regex to find "Action: tool_name('input')"
            action_match = re.search(r"Action: (\w+)\((.*)\)", response)
            if action_match:
                tool_name = action_match.group(1)
                tool_input = action_match.group(2).replace("'", "").replace('"', "")

                # Execute Physics
                if tool_name in self.tools:
                    print(f"--- Executing Tool: {tool_name} ---")
                    result = self.tools[tool_name](tool_input)
                else:
                    result = "Tool not found."

                # 3. Observe
                observation = f"Observation: {result}"
                self.memory.append(observation)
                print(f"System: {observation}")

        return "Stopped: step limit reached without an answer."

# Run the Experiment
bot = Agent(simulated_llm, tools)
answer = bot.run("How much warmer is New York than Tokyo right now?")
print(f"\nReturned to the user: {answer}")

print("\n=== The same loop with a brain that cannot learn ===")
stuck_bot = Agent(stuck_llm, tools, max_steps=3)
print(f"\nReturned to the user: {stuck_bot.run('What is the weather in Atlantis?')}")
```

### Analyzing the Trace

The first run prints this trace (shortened):

```plaintext
User: How much warmer is New York than Tokyo right now?
Agent: Thought: I need the temperature in both cities. Tokyo first.
Action: get_weather('Tokoyo')
System: Observation: Unknown location
Agent: Thought: The tool did not recognize 'Tokoyo'. I misspelled it.
Action: get_weather('Tokyo')
System: Observation: 15°C and Rainy
Agent: Thought: Tokyo is done. Now New York.
Action: get_weather('New York')
System: Observation: 22°C and Sunny
Agent: Thought: I have both readings. I should not do arithmetic in my head.
Action: calculator('22 - 15')
System: Observation: 7
Agent: Thought: The calculator gives the difference.
Final Answer: New York is 7 degrees warmer than Tokyo.
```

1. **The model never touched the world:** Every "Agent:" line is only text. The runtime found the pattern `Action: name(input)`, looked the name up in the registry, ran the Python function, and wrote the result back as an Observation.

2. **The error was corrected because it was observed:** The first call failed with "Unknown location." In an open-loop system that would be the end. Here the failure became part of the context, and the next Thought could respond to it. This is negative feedback at work.

3. **Memory is the growing transcript:** The brain is stateless. On every turn it receives the whole conversation so far and decides from that alone. The calculation step works only because the two earlier observations are still in the context.

4. **Arithmetic was delegated:** The answer 7 came from the calculator tool, which parses the expression and permits only numbers and arithmetic operators. The original temptation, `eval()`, would execute any Python the model produced.

5. **The step limit is the fuse:** The second run uses a brain that repeats the same failing action. Without a limit it would loop forever. With `max_steps=3` it stops and reports "Stopped: step limit reached without an answer." An honest failure message is far more useful to the caller than a process that never returns.

Remember that the brain here is a script: it shows the *mechanics* of the loop, not the judgment of a model. Replace `simulated_llm` with a function that sends the context to a real LLM and returns its reply, and the rest of the code stays as it is.

---

## Memory Systems: The Hippocampus

Our `self.memory` list above is Short-Term Memory. It is the context window of Chapter 8, and it has two limits: it lives only as long as the Python script runs, and it cannot grow forever.

For an agent that works across days or over thousands of documents, we need Long-Term Memory: a store outside the model from which the *relevant* items can be fetched when needed.

The standard tool is a Vector Database (such as Pinecone or ChromaDB), and it rests on the geometry of Chapter 6.

1. **Embed.** When the Agent learns a fact ("The user loves sushi"), we turn the text into a vector with an embedding model and store it.
2. **Compare.** Weeks later, the user asks for a restaurant recommendation. We embed the question the same way and look for the stored vectors that point in the most similar direction. The usual measure is **cosine similarity**, the cosine of the angle between two vectors:

$$\text{similarity}(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert}$$

It is 1 when the vectors are parallel, 0 when they are perpendicular (unrelated), and it ignores their lengths, so a long document and a short question can still match.

3. **Inject.** The best matches are pasted into the Short-Term context before the model answers.

**THEORY LAB: Retrieval Augmented Generation (RAG).**

This process is analogous to a computer accessing its Hard Drive (Vector DB) to load data into RAM (Context Window) for the CPU (LLM) to process. The disk is large, slow and permanent; RAM is small, fast and wiped between runs. Retrieval decides what deserves the scarce space in RAM.

---

## Lab 11.3: The Notebook

**Objective:** Build a working vector memory with cosine-similarity retrieval, use it to assemble a prompt, and find where a simple embedding breaks down.

Real systems embed text with a trained neural network. To keep this lab self-contained we use the simplest embedding there is: count the words. Each memory becomes a vector with one dimension per vocabulary word, weighted so that rare words count more than common ones.

```python
"""
Lab 11.3: The Notebook
A vector memory with cosine-similarity retrieval
"""
import re
import numpy as np

memories = [
    "The user loves sushi and ramen.",
    "The user is allergic to peanuts.",
    "The dog of the user is named Pixel.",
    "The quarterly report is due on Friday.",
    "The user prefers meetings after 10 in the morning.",
    "Backups of the server run every night at 2.",
]

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

# 1. Build the vocabulary: one dimension per word
vocabulary = sorted({word for m in memories for word in tokenize(m)})
position = {word: i for i, word in enumerate(vocabulary)}

# Rare words carry more information than common ones (inverse document frequency)
doc_count = np.zeros(len(vocabulary))
for m in memories:
    for word in set(tokenize(m)):
        doc_count[position[word]] += 1
idf = np.log(len(memories) / doc_count) + 1.0

def embed(text):
    """Turn text into a unit vector in vocabulary space."""
    vector = np.zeros(len(vocabulary))
    for word in tokenize(text):
        if word in position:
            vector[position[word]] += idf[position[word]]
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector

# 2. Store every memory as a vector (the "database")
memory_vectors = np.stack([embed(m) for m in memories])
print(f"Stored {len(memories)} memories as vectors in {len(vocabulary)} dimensions\n")

def retrieve(query, k=2):
    """Return the k memories whose direction is closest to the query."""
    scores = memory_vectors @ embed(query)        # cosine similarity (unit vectors)
    best = np.argsort(-scores)[:k]
    return [(memories[i], float(scores[i])) for i in best]

# 3. Query the notebook
queries = [
    "When is the report due?",
    "What is the name of the dog?",
    "Which restaurant should I book for dinner tonight?",
]
for query in queries:
    print(f"Query: {query}")
    for text, score in retrieve(query):
        print(f"   {score:.3f}  {text}")
    print()

# 4. Retrieval-Augmented Generation: load the best memories into the prompt
def build_prompt(query, k=2, threshold=0.1):
    relevant = [text for text, score in retrieve(query, k) if score >= threshold]
    notes = "\n".join(f"- {text}" for text in relevant) or "- (nothing relevant found)"
    return (f"Use the notes to answer. If they do not contain the answer, say so.\n"
            f"Notes:\n{notes}\n\nQuestion: {query}\nAnswer:")

print("--- Prompt sent to the LLM ---")
print(build_prompt("When is the report due?"))
```

### Analyzing the Results

The six memories become vectors in a 32-dimensional space, one dimension per distinct word.

| Query | Best match | Similarity | Second match | Similarity |
| --- | --- | --- | --- | --- |
| When is the report due? | The quarterly report is due on Friday. | 0.674 | The dog of the user is named Pixel. | 0.182 |
| What is the name of the dog? | The dog of the user is named Pixel. | 0.721 | The user is allergic to peanuts. | 0.206 |
| Which restaurant should I book for dinner tonight? | The user loves sushi and ramen. | 0.000 | The user is allergic to peanuts. | 0.000 |

1. **Retrieval works by direction, not by keyword lookup:** The first two queries land on the right memory with a clear margin (0.67 against 0.18, and 0.72 against 0.21). No rule mentions reports or dogs; the match falls out of the geometry.

2. **The runner-up is noise:** The second-best matches score about 0.2 only because they share small words such as "the" and "is" with the query. Weighting rare words more heavily keeps this background low, but not at zero.

3. **Word counting has no idea what words mean:** The third query is exactly the situation long-term memory exists for, and it fails completely. "Restaurant" and "dinner" share no letters with "sushi," so every similarity is 0.000 and the two memories returned are simply the first two in the list. The right memory came first by accident.

4. **This is why embeddings are learned:** A trained embedding model places "restaurant," "dinner" and "sushi" near each other, the way the vectors of Chapter 6 placed related tokens close together. Then the food memory, and the allergy memory too, would score highly for a dinner question with no words in common. The retrieval code stays the same; only the `embed` function improves.

5. **Retrieval output is a prompt, and needs a guard:** `build_prompt` drops matches below a similarity threshold and tells the model what to do when the notes do not contain the answer. Without those two lines the agent would be handed irrelevant notes and, as we saw in Chapter 8, would fluently make something of them.

---

## Orchestration Frameworks: LangChain & LangGraph

Writing raw loops (like our Lab above) is the best way to understand agents, and it gets messy as they grow. In production, many teams use frameworks.

- **LangChain:** A library of standard components for connecting LLMs to tools, prompts, and data sources.
- **LangGraph:** An approach that models agents as State Machines (Nodes and Edges). This allows for explicit workflows:
  - If tool fails $\rightarrow$ Go to Node B (Error Handler).
  - If tool succeeds $\rightarrow$ Go to Node C (Summarizer).

A state machine is a physicist's kind of object: a finite set of states and explicit rules for moving between them. Its advantage over a free-running loop is that you can read the diagram and know every path the system is able to take. Frameworks change quickly. The loop underneath them, which you have just built, does not.

**WARNING: Infinite Loops.**

A common failure mode in Agentic AI is the loop where the Agent tries to fix an error, causes the same error, and tries again forever. Each attempt costs tokens and, if the tool has side effects, may do damage. You must always implement a `max_iterations` counter to kill the process if it gets stuck, as Lab 11.2 does. A budget on total tokens or total cost is a sensible second fuse.

**WARNING: Reliability multiplies.**

If each step of an agent's plan succeeds 95% of the time, a 10-step task succeeds only about 60% of the time ($0.95^{10}$). Feedback helps, because errors that are *observed* can be corrected. Errors that produce a plausible-looking observation pass through silently. Long autonomous chains need checkpoints, and Exercise 11.5 asks you to do the arithmetic.

---

## Exercises

### Exercise 11.1: Finding the Edge of Stability

In Lab 11.1, keep the 3-minute sensor delay and run the proportional controller with gains of 0.1, 0.3, 0.5, 1.0 and 2.0. For each, measure the swing in temperature during the last hour. At roughly what gain does the loop begin to oscillate? Then repeat with no delay. What does this tell you about agents that act on slow or outdated observations?

### Exercise 11.2: A New Pair of Hands

Add a tool `convert_c_to_f(celsius)` to the Proto-Agent and register it. Write a scripted brain that answers "What is the temperature in Tokyo in Fahrenheit?" by calling `get_weather`, then your new tool. Check the result: 15 degrees Celsius is 59 degrees Fahrenheit.

### Exercise 11.3: Attack Your Own Calculator

Explain what would happen if the calculator tool used `eval()` and the model, misled by an injected instruction, produced the action `calculator("__import__('os').getcwd()")`. Then confirm that the calculator in Lab 11.2 refuses this input and still computes `(22 - 15) * 2` and `2 ** 10`.

### Exercise 11.4: Knowing What You Don't Know

In Lab 11.3, the third query retrieved memories with a similarity of zero. Print the prompt that `build_prompt` produces for that query with the default threshold, and then with `threshold=0`. Why is the first prompt safer than the second?

### Exercise 11.5: The Reliability Budget

An agent needs 10 steps to finish a task.

1. If each step succeeds with probability 0.95, how often does the whole task succeed? What about 20 steps?
2. What per-step reliability is needed for a 10-step task to succeed 90% of the time?
3. Suppose a checker after every step catches 80% of failures and triggers one retry. What is the new per-step reliability, and the new 10-step success rate?

---

## Exercise Solutions

### Solution 11.1: Finding the Edge of Stability

```python
import numpy as np

K, SETPOINT, DT, U_MAX = 0.1, 21.0, 0.5, 5.0

def swing(gain, sensor_delay):
    steps, delay_steps = int(240 / DT), int(sensor_delay / DT)
    T = np.zeros(steps + 1)
    T[0] = 15.0
    for i in range(steps):
        error = SETPOINT - T[max(0, i - delay_steps)]
        u = float(np.clip(gain * error, 0.0, U_MAX))
        T[i + 1] = T[i] + DT * (-K * (T[i] - 10.0) + u)
    last_hour = T[int(180 / DT):]
    return last_hour.max() - last_hour.min()

print("gain   swing with 3 min delay   swing with no delay")
for gain in [0.1, 0.3, 0.5, 1.0, 2.0]:
    print(f"{gain:4.1f}   {swing(gain, 3.0):22.3f}   {swing(gain, 0.0):19.3f}")
```

**Expected Result:**

| Gain | Swing with 3-minute delay | Swing with no delay |
| --- | --- | --- |
| 0.1 | 0.000 | 0.000 |
| 0.3 | 0.000 | 0.000 |
| 0.5 | 0.266 | 0.000 |
| 1.0 | 7.357 | 0.000 |
| 2.0 | 12.458 | 0.000 |

With the delay, the loop is calm at low gain, shows a slowly dying ripple at 0.5, and oscillates permanently at 1.0 and above. The edge lies between 0.5 and 1.0 (a stability analysis of this equation puts it near 0.6). Without the delay, no gain in this range causes any oscillation at all.

Neither high gain nor delay is harmful alone; the combination is. The rule of thumb for any feedback system, including an agent: the slower or less trustworthy your observations, the more cautiously you should act on them. An agent whose tools return results late, partially, or from a cache should make smaller corrections and verify before making the next one.

### Solution 11.3: Attack Your Own Calculator

With `eval()`, the string is executed as Python. `__import__('os')` loads the operating system module, and from there the expression can read files, list directories, or run shell commands with the full permissions of the agent's process. Printing the working directory is harmless; replacing `getcwd()` with a delete command is not. The attacker never touches your code. They only need to get text in front of the model.

```python
import ast
import operator

SAFE_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub,
    ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Pow: operator.pow, ast.USub: operator.neg,
}

def calculator(expression):
    def evaluate(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in SAFE_OPERATORS:
            return SAFE_OPERATORS[type(node.op)](evaluate(node.left), evaluate(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_OPERATORS:
            return SAFE_OPERATORS[type(node.op)](evaluate(node.operand))
        raise ValueError("unsupported expression")
    try:
        return str(evaluate(ast.parse(expression, mode="eval").body))
    except Exception:
        return "Error in calculation"

for attempt in ["(22 - 15) * 2", "2 ** 10", "__import__('os').getcwd()", "open('secrets.txt').read()"]:
    print(f"{attempt:30s} -> {calculator(attempt)}")
```

**Expected Result:**

```
(22 - 15) * 2                  -> 14
2 ** 10                        -> 1024
__import__('os').getcwd()      -> Error in calculation
open('secrets.txt').read()     -> Error in calculation
```

The parser builds a tree of the expression, and the evaluator walks it accepting only two kinds of node: numbers and arithmetic operators. A function call is a different kind of node, so it is rejected before anything runs. This is an allow-list: we state what is permitted and refuse everything else, which is much safer than trying to list everything dangerous.

### Solution 11.5: The Reliability Budget

```python
p = 0.95
print(f"10 steps at {p}: {p**10:.3f}")
print(f"20 steps at {p}: {p**20:.3f}")

needed = 0.90 ** (1 / 10)
print(f"Per-step reliability for 90% over 10 steps: {needed:.4f}")

# A checker catches 80% of failures and triggers one retry
p_checked = p + (1 - p) * 0.80 * p
print(f"With a checker and one retry: per step {p_checked:.4f}, 10 steps {p_checked**10:.3f}")
```

**Expected Result:**

1. $0.95^{10} = 0.599$ and $0.95^{20} = 0.358$. A step that fails once in twenty tries sinks two long tasks out of three.
2. $0.90^{1/10} = 0.9895$. Each step may fail only about once in a hundred tries.
3. A failed step (probability 0.05) is caught 80% of the time and retried, and the retry succeeds 95% of the time, so the per-step reliability becomes $0.95 + 0.05 \times 0.8 \times 0.95 = 0.988$, and the 10-step success rate rises from 0.599 to 0.886.

A modest checker moved the task from "fails four times in ten" to "fails about once in ten." This is the quantitative case for feedback: the cheapest way to make a long chain reliable is usually not a better model at every step, but a way to notice failures and try again.

---

## Chapter Summary

In this chapter, you've learned:

1. **An agent is a closed-loop control system:** The LLM is the controller, tools are the actuators and sensors, and observations feed back so that errors can be corrected. Feedback gives robustness, and with too much gain or too much delay it gives oscillation.

2. **ReAct interleaves reasoning and action:** Thought, Action, Observation, repeated until a final answer, lets a model use information it did not have when the conversation began.

3. **Tools are where text meets the world:** The model only writes a request; the runtime executes it and is responsible for validating it. Exact work such as arithmetic belongs in tools.

4. **Memory is retrieval:** Short-term memory is the context window. Long-term memory is an external store searched by vector similarity, with the best matches loaded into the context when needed.

5. **Every loop needs a fuse:** Step limits, budgets and checkpoints are not optional extras, because reliability multiplies across steps and a stuck agent will repeat itself indefinitely.

**REMEMBER:** The intelligence of an agent is in the model. The reliability of an agent is in the loop around it: what it can observe, what it is allowed to do, and what stops it.

---

## Looking Ahead

One agent is powerful. But what about a team of agents?

In Chapter 12, we will explore Swarm Dynamics. We will build Multi-Agent Systems where a "Researcher" agent hands off work to a "Writer" agent, overseen by a "Manager" agent, and we will ask the physicist's question: when is the whole more than the sum of its parts, and when is it less?

---

[Previous: Chapter 10](15-chapter-10.md) | [Contents](SUMMARY.md) | [Next: Chapter 12](17-chapter-12.md)
