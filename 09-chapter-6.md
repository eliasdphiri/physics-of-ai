# Chapter 6: Relativity and Time: Recurrent Networks and Transformers

## In This Chapter
- The limitation of "Snapshot" Intelligence
- Recurrent Neural Networks (RNNs): The Flywheel of AI
- The Vanishing Gradient Problem (Time Decay), measured
- LSTMs: memory with valves, and why the valves must start open
- The Transformer Revolution: Bending Time with Attention
- Why attention is a Boltzmann distribution, and why it is divided by $\sqrt{d_k}$
- Positional Encoding: giving a timeless machine a clock
- Lab: Coding the Mechanism Behind ChatGPT

---

## Snapshot Intelligence

In the previous chapters, our AI was static. We showed it a picture of a cat, and it said "Cat." It didn't matter if we showed the picture yesterday or today. The network had no memory of the past.

But language, music, and the stock market are defined by Time. You cannot understand the word "bank" unless you know if the previous word was "river" or "piggy."

To handle this, we need architectures that possess Inertia. We need systems that remember the state of the universe from $t-1$ to calculate the state at $t$.

---

## The Arrow of Time: Recurrent Neural Networks (RNNs)

A standard Feed-Forward network (like our MLP or CNN) is a one-way street. Input $\rightarrow$ Output.

A Recurrent Neural Network (RNN) adds a loop. It feeds its own output back into itself as input for the next step.

### The Physics of the Hidden State ($h$)

Think of the hidden state as the momentum of the conversation.

- **Input ($x_t$):** The new word you just heard.
- **Previous Hidden State ($h_{t-1}$):** The context or "vibe" of the sentence so far.
- **New Hidden State ($h_t$):** The updated context.

$$h_t = \tanh(W \cdot [h_{t-1}, x_t] + b)$$

This loop allows the network to "read." It processes the first word, updates its mental state, then processes the second word carrying that state forward.

In physics, this is a **dynamical system**: a rule that takes the state of the world now and produces the state one tick later. A pendulum is one. A planet in orbit is one. The same weights $W$ are applied at every tick, just as the same laws of motion apply at every instant. This is weight sharing again, the idea that powered the CNN in Chapter 5, applied along the time axis instead of across space.

### Time Decay: The Fading Echo

**WARNING:** The Exploding/Vanishing Gradient Problem.

When you unroll an RNN over a long sentence (say, 100 words), you are effectively creating a 100-layer deep network.

As we learned in Chapter 3, gradients decay over distance. In an RNN, gradients decay over Time. To learn that word 1 matters for the prediction at word 100, the error signal must travel backward through 99 applications of the same update. Each step multiplies it by the same kind of factor:

$$\frac{\partial h_T}{\partial h_t} = \prod_{k=t+1}^{T} \text{diag}\left(1 - h_k^2\right) W_h$$

Here $W_h$ is the part of $W$ that acts on the previous hidden state, and $1 - h_k^2$ is the derivative of tanh. Call the typical size of one factor the **gain** $g$. After $n$ steps the signal has been scaled by roughly $g^n$.

- **If $g < 1$:** The signal dies exponentially. This is an echo in a canyon: each reflection is quieter than the last, and soon there is nothing to hear. The network forgets the beginning of the sentence by the time it reaches the end.
- **If $g > 1$:** The signal grows exponentially. This is a microphone held too close to its own speaker. The standard remedy is **gradient clipping**: if the gradient's length exceeds a threshold, scale it back down.

Exponential decay has a natural clock, the **time constant** $\tau$: the number of steps after which the signal has fallen to $1/e$ (about 37%) of its starting value.

$$g^n = e^{-n/\tau} \quad \Rightarrow \quad \tau = \frac{-1}{\ln g}$$

A gain of 0.5 gives $\tau \approx 1.4$ steps. That is a network with a memory shorter than two words.

---

## The Valve System: LSTMs

To fix the memory loss, Sepp Hochreiter and Jürgen Schmidhuber introduced the Long Short-Term Memory (LSTM) unit in 1997.

If a standard RNN is a leaky bucket, an LSTM is a pressurized tank with valves. In its modern form it carries a second state alongside $h_t$, the **cell state** $c_t$, and controls it with three gates. Each gate is a sigmoid neuron, so its output is a number between 0 (closed) and 1 (open).

- **Forget Gate ($f_t$):** Should I dump the old information?
- **Input Gate ($i_t$):** Is this new information worth saving?
- **Output Gate ($o_t$):** How much of this internal state should I reveal to the world right now?

The update of the tank is one line:

$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$$

$$h_t = o_t \odot \tanh(c_t)$$

where $\tilde{c}_t$ is the candidate new content and $\odot$ means element-by-element multiplication. Read the first equation as plumbing: keep a fraction $f_t$ of what was in the tank, and add a fraction $i_t$ of what is arriving.

These "gates" are learnable. The network learns when to forget and when to remember.

**THEORY LAB:** Look at how $c_{t-1}$ enters the update: it is multiplied by $f_t$ and nothing else. There is no weight matrix and no tanh squeezing it. Along this path the gain per step is simply the forget gate, so the memory after $n$ steps is $f^n$ and the time constant is $\tau = -1/\ln f$.

| Forget gate $f$ | Time constant $\tau$ | Signal left after 80 steps |
| --- | --- | --- |
| 0.50 | 1.4 steps | $8 \times 10^{-25}$ |
| 0.95 | 19.5 steps | 1.7% |
| 0.99 | 99.5 steps | 45% |

An electrical engineer will recognize this at once. A capacitor discharging through a resistor follows $V(t) = V_0 e^{-t/RC}$, and $RC$ is its time constant. The LSTM cell is a capacitor whose leak resistance is set by a learned valve. Hold the valve near 1 and the charge stays for hundreds of steps.

---

## Lab 6.1: The Fading Echo

**Objective:** Measure how strongly the final state of a recurrent network depends on each earlier input, for a plain RNN and for an LSTM.

We feed a random sequence of 50 steps into each network and ask autograd one question: "If I nudge the input at step $t$, how much does the final hidden state move?" That sensitivity is exactly the quantity that must survive for learning to connect the past to the present. The networks are untrained; we are testing the plumbing, not the knowledge.

```python
"""
Lab 6.1: The Fading Echo
How much does the final state of a recurrent network remember of each past input?
"""
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

HIDDEN, STEPS, BATCH = 32, 50, 64

def sensitivity(network):
    """Average |d(final hidden state) / d(input at step t)| for every step t."""
    torch.manual_seed(1)
    x = torch.randn(BATCH, STEPS, 1, requires_grad=True)
    outputs, _ = network(x)
    outputs[:, -1].sum().backward()          # Final hidden state of every sequence
    return x.grad.abs().mean(dim=(0, 2))     # One number per time step

# 1. A plain RNN, as PyTorch creates it
torch.manual_seed(0)
rnn = nn.RNN(1, HIDDEN, batch_first=True)

# 2. An LSTM, as PyTorch creates it (forget gate bias = 0, so f is about 0.5)
torch.manual_seed(0)
lstm_default = nn.LSTM(1, HIDDEN, batch_first=True)

# 3. An LSTM with the forget valve opened (bias = 3, so f is about 0.95)
torch.manual_seed(0)
lstm_open = nn.LSTM(1, HIDDEN, batch_first=True)
with torch.no_grad():
    # PyTorch stores the four gate biases in one vector, ordered: input, forget, cell, output
    lstm_open.bias_ih_l0[HIDDEN:2 * HIDDEN].fill_(3.0)
    lstm_open.bias_hh_l0[HIDDEN:2 * HIDDEN].zero_()

curves = {
    'Plain RNN': sensitivity(rnn),
    'LSTM (default, f = 0.5)': sensitivity(lstm_default),
    'LSTM (valve open, f = 0.95)': sensitivity(lstm_open),
}

print(f"{'Network':<30} {'Step 0':<12} {'Step 25':<12} {'Step 49 (last)':<12}")
print("-" * 68)
for name, curve in curves.items():
    print(f"{name:<30} {curve[0].item():<12.1e} {curve[25].item():<12.1e} {curve[49].item():<12.1e}")

# Visualization
plt.figure(figsize=(11, 5.5))
for (name, curve), color in zip(curves.items(), ['red', 'orange', 'green']):
    plt.semilogy(range(STEPS), curve.numpy(), linewidth=2.5, label=name, color=color)
plt.xlabel('Time step of the input', fontsize=12)
plt.ylabel('Influence on the final state (log scale)', fontsize=12)
plt.title('The Fading Echo: What the Final State Still Remembers', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.savefig('lab6_1_fading_echo.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Output of Lab 6.1: The Fading Echo](images/lab6_1_fading_echo.png)

### Analyzing the Results

| Network | Step 0 | Step 25 | Step 49 (last) |
| --- | --- | --- | --- |
| Plain RNN | $9.7 \times 10^{-12}$ | $3.5 \times 10^{-6}$ | 0.26 |
| LSTM (default, $f = 0.5$) | $7.9 \times 10^{-12}$ | $5.9 \times 10^{-7}$ | 0.11 |
| LSTM (valve open, $f = 0.95$) | 0.071 | 0.035 | 0.12 |

1. **A Straight Line on a Log Plot:** The plain RNN's curve is a straight line on a logarithmic axis, which is the signature of exponential decay. The influence of an input falls by more than ten orders of magnitude over 49 steps. That is a gain of about 0.61 per step and a time constant of about two steps. An input from 50 steps ago moves the final state by one part in a hundred billion: it is beyond the reach of any learning signal.

2. **Valves Alone Do Not Help:** The LSTM as PyTorch creates it is no better. Its gate biases start at zero, so every valve starts half open ($f \approx 0.5$), and half of the tank drains away at every step.

3. **Open the Valve and the Memory Stays:** With the forget gate biased toward 1, the curve is almost flat. The very first input influences the final state nearly as much as the most recent one, and about ten billion times more than in the plain RNN.

**TIP:** Starting the forget-gate bias at a positive value is a common practice for exactly this reason. Training can adjust the gates later, but only if a gradient signal can get through at the start.

---

## The Revolution: Transformers and Relativity

RNNs and LSTMs have a second flaw that no valve can fix: They are sequential. To understand word #100, you must process words #1 through #99 first. The work cannot be spread across the thousands of parallel processors in a GPU, and information between distant words still has to survive a long chain of steps.

In 2017, the paper "Attention Is All You Need" changed the world. It introduced the Transformer.

### The Physics of Attention

Imagine a sentence not as a line of dominoes, but as a solar system. Every word is a planet.

In a Transformer, every word looks at every other word simultaneously, regardless of how far apart they are.

- **RNN:** "The... (wait)... cat... (wait)... sat." (Sequential/Linear).
- **Transformer:** The words "Cat" and "Sat" exert a gravitational pull on each other instantly. The distance in the sentence doesn't matter. The network "bends time" to connect related concepts.

**THEORY LAB:** Why "relativity"? In an RNN, time is absolute. Step 37 comes after step 36, and a signal from step 1 must pass through every step in between. In a Transformer there is no built-in clock at all. The number of steps between any two words is exactly one, whether they are neighbors or 1,000 words apart. Position becomes just another property that each word carries, like a coordinate label, and what matters is the relationship between words. The analogy is a loose one (nothing here moves at the speed of light), but the shift in viewpoint is real: from an absolute sequence to a web of relations.

### The Mechanism: Query, Key, and Value

How does a word "attend" to another? It uses a retrieval mechanism analogous to a filing system.

- **Query ($Q$):** What am I looking for? (e.g., The word "Bank" asks: "Are there any words nearby about water?")
- **Key ($K$):** What describes me? (e.g., The word "River" shouts: "I am related to water!")
- **Value ($V$):** The actual content. (The meaning vector of "River").

Each of the three is produced from the word's embedding by its own learned weight matrix.

**The Attention Formula:**

$$Attention(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

This formula calculates the Resonance between words. Read it from the inside out.

1. **$QK^T$: the scores.** Every query is compared with every key by a dot product, the matched filter of Chapter 5. For a sentence of $n$ words this produces an $n \times n$ table. If the Query matches the Key, the score is high.
2. **Softmax: the budget.** Each row of scores is converted into positive weights that sum to 1. A word has a fixed budget of attention and must decide how to spend it.
3. **Multiply by $V$: the mixing.** Each word's new representation is the weighted average of all the Values, using its row of weights.

### Why Softmax? Why $\sqrt{d_k}$?

The softmax weight that word $i$ gives to word $j$ is:

$$\alpha_{ij} = \frac{e^{s_{ij}/T}}{\sum_{m} e^{s_{im}/T}}$$

A physicist has seen this before. It is the **Boltzmann distribution**, which gives the probability of finding a system in each of its states when the scores play the role of (negative) energies and $T$ is the temperature. At low temperature the system freezes into its best state: all attention goes to the top-scoring word. At high temperature every state is equally likely: attention spreads evenly. We will spend all of Chapter 8 on this formula.

In the attention formula the temperature is $T = \sqrt{d_k}$, where $d_k$ is the length of the query and key vectors. The reason is statistical. If the components of a query and a key are independent with mean 0 and variance 1, their dot product is a sum of $d_k$ such terms and has variance $d_k$, so typical scores grow like $\sqrt{d_k}$. Without the correction, large models would have huge scores, the softmax would freeze onto a single word, and its gradient would vanish (the saturation problem of the sigmoid in Chapter 2, in a new place). Dividing by $\sqrt{d_k}$ keeps the scores at a temperature where learning can happen.

---

## Lab 6.2: The Self-Attention Engine

**Objective:** Build the core engine of ChatGPT, the Self-Attention mechanism, from scratch in PyTorch, and see how words calculate affinity for each other.

```python
"""
Lab 6.2: The Self-Attention Engine
Scaled dot-product attention, one line at a time
"""
import torch
import torch.nn.functional as F
import math

# 1. The Inputs (Embeddings)
# Imagine 3 words: "The", "Cat", "Sat"
# We represent each word as a vector of size 4 (d_model=4)
# Shape: [Batch=1, Sequence_Length=3, Embedding_Dim=4]
inputs = torch.tensor([
    [[1.0, 0.0, 1.0, 0.0],  # "The"
     [0.0, 1.0, 0.0, 1.0],  # "Cat"
     [1.0, 1.0, 1.0, 1.0]]  # "Sat"
])

# 2. Define Linear Layers for Q, K, V
# In a real model, these are learned weights. Here they start out random.
# The seed fixes them so every run prints the same numbers.
torch.manual_seed(42)
d_model = 4
query_layer = torch.nn.Linear(d_model, d_model, bias=False)
key_layer   = torch.nn.Linear(d_model, d_model, bias=False)
value_layer = torch.nn.Linear(d_model, d_model, bias=False)

# Generate Q, K, V matrices
Q = query_layer(inputs)
K = key_layer(inputs)
V = value_layer(inputs)

# 3. Calculate Energy Scores (Dot Product)
# We want to multiply Q by K_transpose to find similarities.
# If Q and K align, the dot product is high (High Attention).
scores = torch.matmul(Q, K.transpose(-2, -1))

# Normalize by square root of dimension (Temperature Scaling)
# This keeps the softmax from saturating, which would make its gradients vanish.
scores = scores / math.sqrt(d_model)

print("Raw Affinity Scores (Pre-Softmax):")
print(scores)

# 4. Apply Softmax (the Boltzmann distribution)
# This converts each row of raw scores into weights that sum to 1.
attention_weights = F.softmax(scores, dim=-1)

print("\nAttention Map (Who is looking at whom?):")
# Rows = Current Word, Cols = Word being looked at
print(attention_weights)
print("Row sums:", attention_weights.sum(dim=-1))

# 5. Aggregate Values
# Multiply weights by Values to get the final context vector.
context = torch.matmul(attention_weights, V)

print("\nFinal Context Vectors:")
print(context)
```

### Analyzing the Results

The `attention_weights` matrix is the most important part. With the seed fixed, it reads:

| | looks at "The" | looks at "Cat" | looks at "Sat" |
| --- | --- | --- | --- |
| **"The"** | 0.462 | 0.267 | 0.271 |
| **"Cat"** | 0.293 | 0.344 | 0.363 |
| **"Sat"** | 0.416 | 0.282 | 0.302 |

1. **Each Row Is a Budget:** Every row sums to 1. A word cannot pay more attention to one neighbor without paying less to another.

2. **Reading a Row:** The first row says "The" spends 46% of its attention on itself and about 27% on each of the other two words. If Row 1, Col 2 were high ($0.9$), it would mean Word 1 ("The") is paying 90% of its attention to Word 2 ("Cat"). It would have realized that "The" is modifying "Cat."

3. **Untrained Means Undecided:** Our layers are random, so the numbers sit close to an even split of one third each, and the three context vectors come out looking similar. Training is what sharpens the map.

This mechanism allows the model to dynamically route information between words. The routing is not fixed in the wiring, as it is in a CNN. It is computed fresh from the content of every sentence.

---

## Lab 6.3: The Memory Test

**Objective:** Give the same long-range memory task to a plain RNN, an LSTM, and an attention layer, and find where each one breaks.

The task is the simplest possible test of long-term memory. The first step of the sequence carries a signal: +1 or -1. Every step after it is random noise. At the very end, the network must say which sign it saw at the start. We increase the sequence length and watch.

The attention model here is a single attention layer with one learned query vector that asks "which step should I read?" Each step gets a positional encoding (explained in the next section) so that the query can tell the steps apart.

```python
"""
Lab 6.3: The Memory Test
Remember the first symbol of a sequence: RNN vs LSTM vs Attention
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

def make_batch(steps, n=128):
    """Step 0 carries +1 or -1 in channel 0. Every later step is noise in channel 1."""
    sign = torch.randint(0, 2, (n,)) * 2 - 1
    x = torch.zeros(n, steps, 2)
    x[:, 0, 0] = sign.float()
    x[:, 1:, 1] = torch.randn(n, steps - 1)
    return x, (sign > 0).long()

class RecurrentReader(nn.Module):
    def __init__(self, kind, hidden=32):
        super().__init__()
        if kind == 'RNN':
            self.core = nn.RNN(2, hidden, batch_first=True)
        else:
            self.core = nn.LSTM(2, hidden, batch_first=True)
            with torch.no_grad():   # Open the forget valve, as in Lab 6.1
                self.core.bias_ih_l0[hidden:2 * hidden].fill_(3.0)
                self.core.bias_hh_l0[hidden:2 * hidden].zero_()
        self.out = nn.Linear(hidden, 2)

    def forward(self, x):
        states, _ = self.core(x)
        return self.out(states[:, -1])       # Decide from the final state only

class AttentionReader(nn.Module):
    def __init__(self, steps, d=32):
        super().__init__()
        self.d = d
        self.embed = nn.Linear(2, d)
        # Sinusoidal positional encoding: a unique "timestamp" vector for every step
        position = torch.arange(steps).unsqueeze(1)
        frequency = 1.0 / 10000 ** (torch.arange(0, d, 2) / d)
        encoding = torch.zeros(steps, d)
        encoding[:, 0::2] = torch.sin(position * frequency)
        encoding[:, 1::2] = torch.cos(position * frequency)
        self.register_buffer('encoding', encoding)
        self.query = nn.Parameter(torch.randn(d) * 0.1)   # One learned question
        self.key = nn.Linear(d, d, bias=False)
        self.value = nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, 2)

    def forward(self, x, return_weights=False):
        h = self.embed(x) + self.encoding
        scores = self.key(h) @ self.query / math.sqrt(self.d)    # One score per step
        weights = F.softmax(scores, dim=-1)
        context = (weights.unsqueeze(-1) * self.value(h)).sum(dim=1)
        logits = self.out(context)
        return (logits, weights) if return_weights else logits

def train_and_test(model, steps, iterations=600):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    for _ in range(iterations):
        x, y = make_batch(steps)
        optimizer.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # Guard against exploding gradients
        optimizer.step()
    x, y = make_batch(steps, n=2000)
    with torch.no_grad():
        return (model(x).argmax(dim=1) == y).float().mean().item()

lengths = [10, 20, 40, 80]
results = {'RNN': [], 'LSTM': [], 'Attention': []}

print(f"{'Sequence length':<18} {'RNN':<8} {'LSTM':<8} {'Attention':<8}")
print("-" * 44)
for steps in lengths:
    for kind in results:
        torch.manual_seed(0)
        model = AttentionReader(steps) if kind == 'Attention' else RecurrentReader(kind)
        results[kind].append(train_and_test(model, steps))
    print(f"{steps:<18} {results['RNN'][-1]:<8.3f} {results['LSTM'][-1]:<8.3f} "
          f"{results['Attention'][-1]:<8.3f}")

# Where does the trained attention model look? (the last model trained has 80 steps)
x, _ = make_batch(lengths[-1], n=200)
with torch.no_grad():
    _, weights = model(x, return_weights=True)
average_weights = weights.mean(dim=0)
print(f"\nAttention paid to step 0 (of {lengths[-1]}): {average_weights[0].item():.3f}")

# Visualization
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
styles = {'RNN': ('red', 'o-', 8), 'LSTM': ('orange', 's--', 13), 'Attention': ('green', 'o-', 7)}
for kind, accs in results.items():
    color, style, size = styles[kind]
    ax1.plot(lengths, accs, style, linewidth=2.5, markersize=size, label=kind, color=color)
ax1.axhline(y=0.5, color='black', linestyle='--', alpha=0.6, label='Coin flip')
ax1.set_xscale('log', base=2)
ax1.set_xticks(lengths)
ax1.set_xticklabels(lengths)
ax1.set_xlabel('Sequence length (steps between signal and answer)', fontsize=11)
ax1.set_ylabel('Accuracy', fontsize=11)
ax1.set_title('Who Remembers the First Symbol?', fontsize=12, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.bar(range(lengths[-1]), average_weights.numpy(), color='green')
ax2.set_xlabel('Time step', fontsize=11)
ax2.set_ylabel('Attention weight', fontsize=11)
ax2.set_title('Where the Attention Model Looks (80 steps)', fontsize=12, fontweight='bold')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lab6_3_memory_test.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Output of Lab 6.3: The Memory Test](images/lab6_3_memory_test.png)

### Analyzing the Results

| Sequence length | RNN | LSTM | Attention |
| --- | --- | --- | --- |
| 10 | 100% | 100% | 100% |
| 20 | 100% | 100% | 100% |
| 40 | 49.3% | 100% | 100% |
| 80 | 49.6% | 100% | 100% |

(The script trains twelve small networks and takes a minute or two on a laptop CPU.)

1. **The RNN Hits a Wall:** Between 20 and 40 steps its accuracy drops from perfect to a coin flip. The failure is not gradual. Once the gradient from the answer can no longer reach step 0, there is nothing to learn from, and training never finds the signal.

2. **The LSTM Holds:** With its forget valve open, the LSTM carries the sign across 80 steps of noise without loss. Exercise 6.2 shows what happens when the valve starts half open.

3. **Attention Does Not Care About Distance:** The attention model is perfect at every length. The right-hand plot shows why: after training, it puts 49% of its attention on step 0, about forty times the even share of 1/80, and spreads the rest thinly over the noise, where it averages out. The path from the first symbol to the answer is one step long, whether the sequence has 10 steps or 80.

---

## Positional Encoding: A Clock for a Timeless Machine

Look again at the attention formula. There is no reference to the order of the words ($1, 2, 3$). Each score depends only on the two vectors being compared, not on where they sit. If we shuffled the words, every word would receive exactly the same context vector as before, just in a shuffled order. The technical term is **permutation equivariance**.

For language this is a disaster. "Dog bites man" and "Man bites dog" contain the same three words. A pure attention layer sees a bag of words and cannot tell who bit whom.

To fix this, we inject a "Positional Encoding" signal into the input vectors so the model knows that "Cat" came before "Sat." The original Transformer uses sine and cosine waves of different frequencies. For position $pos$ and dimension pair $i$ of a $d$-dimensional embedding:

$$PE(pos, 2i) = \sin\left(\frac{pos}{10000^{2i/d}}\right) \qquad PE(pos, 2i+1) = \cos\left(\frac{pos}{10000^{2i/d}}\right)$$

Think of a clock with many hands. The first pair of dimensions is a fast hand that completes a turn every $2\pi \approx 6$ positions. Each later pair turns more slowly, and the slowest takes tens of thousands of positions per turn. Reading all the hands together gives every position a unique timestamp, in the same way that the second, minute, and hour hands together identify a moment in the day. The timestamp is simply added to the word's embedding.

---

## Lab 6.4: Who Bit Whom?

**Objective:** Show that self-attention without positional encoding cannot tell two word orders apart, and that adding the encoding fixes it.

```python
"""
Lab 6.4: Who Bit Whom?
Self-attention is blind to word order until we add a positional encoding
"""
import math
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

torch.manual_seed(0)
d_model = 16

# A tiny vocabulary with random embeddings
vocabulary = {word: torch.randn(d_model) for word in ['dog', 'bites', 'man']}

# Fixed random Q, K, V matrices (an untrained attention layer)
W_q, W_k, W_v = (torch.randn(d_model, d_model) / math.sqrt(d_model) for _ in range(3))

def self_attention(x):
    Q, K, V = x @ W_q, x @ W_k, x @ W_v
    weights = F.softmax(Q @ K.T / math.sqrt(d_model), dim=-1)
    return weights @ V

def positional_encoding(length, d):
    position = torch.arange(length).unsqueeze(1)
    frequency = 1.0 / 10000 ** (torch.arange(0, d, 2) / d)
    encoding = torch.zeros(length, d)
    encoding[:, 0::2] = torch.sin(position * frequency)
    encoding[:, 1::2] = torch.cos(position * frequency)
    return encoding

sentence_a = ['dog', 'bites', 'man']
sentence_b = ['man', 'bites', 'dog']
x_a = torch.stack([vocabulary[w] for w in sentence_a])
x_b = torch.stack([vocabulary[w] for w in sentence_b])

# "bites" is the middle word of both sentences. Does its context vector differ?
without = (self_attention(x_a)[1] - self_attention(x_b)[1]).abs().max().item()

pe = positional_encoding(3, d_model)
with_pe = (self_attention(x_a + pe)[1] - self_attention(x_b + pe)[1]).abs().max().item()

print("Largest difference in the context vector of 'bites' between the two sentences:")
print(f"  Without positional encoding: {without:.6f}")
print(f"  With positional encoding:    {with_pe:.6f}")

# Visualization: the timestamps for 50 positions of a 32-dimensional model
plt.figure(figsize=(11, 5))
plt.imshow(positional_encoding(50, 32).T.numpy(), cmap='RdBu', aspect='auto')
plt.xlabel('Position in the sequence', fontsize=12)
plt.ylabel('Embedding dimension', fontsize=12)
plt.title('Positional Encoding: Fast Hands at the Top, Slow Hands at the Bottom',
          fontsize=13, fontweight='bold')
plt.colorbar(label='Value')
plt.savefig('lab6_4_positional_encoding.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Output of Lab 6.4: Who Bit Whom?](images/lab6_4_positional_encoding.png)

### Analyzing the Results

The script prints two numbers:

```text
Largest difference in the context vector of 'bites' between the two sentences:
  Without positional encoding: 0.000000
  With positional encoding:    0.839720
```

1. **Without a Clock:** The context vector of "bites" is identical in "dog bites man" and "man bites dog," to six decimal places. The layer has no way to know who is doing the biting.

2. **With a Clock:** Adding the positional encoding makes the two sentences produce different vectors. "Dog at position 0" and "dog at position 2" are now different inputs.

3. **The Clock Face:** In the heatmap, each column is the timestamp of one position. The top rows flip sign every few positions (the fast hands), and the bottom rows barely change across all 50 positions (the slow hands). No two columns are the same.

---

## From One Layer to an LLM

A full Transformer wraps the attention mechanism in a few more components, all of which you have already met.

- **Multi-Head Attention:** Several attention mechanisms run in parallel, each with its own $Q$, $K$, and $V$ matrices. One head might track grammar while another tracks which noun a pronoun refers to.
- **Feed-Forward Layer:** After attention has mixed information between words, an MLP (Chapter 4) processes each word on its own.
- **Residual Connections and Normalization:** The shortcut paths from Chapter 3 that keep gradients alive through many layers.
- **The Causal Mask:** A text generator must not look at words it has not written yet. A mask sets the scores for all future positions to $-\infty$ before the softmax, so their attention weights are exactly zero. Physics has the same rule: effects cannot precede their causes. You will build the mask in Exercise 6.3.

**The Price:** Every word attends to every other word, so a sequence of $n$ tokens needs $n^2$ scores in every head of every layer. Doubling the length of the text quadruples the work. This quadratic cost is the reason language models have a limited context window, which we return to in Chapter 8.

By stacking these blocks 96 layers high and training them on a large slice of the public internet, OpenAI built GPT-3: 175 billion parameters, 96 attention heads per layer, and embeddings 12,288 dimensions wide. But fundamentally, it is just this simple mechanism: calculating the pull between words to predict the next token.

---

## Exercises

### Exercise 6.1: Time Constants
A signal passes through a recurrent network with a gain of $g$ per step. For $g$ = 0.5, 0.9, and 0.99, calculate (a) the time constant $\tau$ and (b) the number of steps until the signal has fallen to 1% of its starting value.

### Exercise 6.2: Close the Valve
In Lab 6.3, delete the three lines that open the forget valve, so the LSTM uses PyTorch's default initialization. Rerun the experiment. At which sequence length does the LSTM now fail? Explain the result using the table in the LSTM section.

### Exercise 6.3: The Arrow of Time
Modify Lab 6.2 so that each word can attend only to itself and to earlier words. (Hint: build a lower-triangular matrix with `torch.tril(torch.ones(3, 3))` and use `scores.masked_fill(mask == 0, float('-inf'))` before the softmax.)

### Exercise 6.4: Remove the Thermostat
Create 10 random query vectors and 10 random key vectors with $d_k = 512$. Compute the attention weights with and without the division by $\sqrt{d_k}$. For each case, print the largest weight in the first row. What has happened to the distribution?

### Exercise 6.5: The Quadratic Bill
How many attention scores does a single head compute for a text of 10 tokens? 1,000 tokens? 100,000 tokens? Compare with the number of sequential steps an RNN needs for the same texts. What does each architecture trade away?

---

## Exercise Solutions

### Solution 6.1: Time Constants

Use $\tau = -1/\ln g$ for the time constant and $n = \ln(0.01)/\ln g$ for the number of steps to reach 1%.

| Gain $g$ | Time constant $\tau$ | Steps to reach 1% |
| --- | --- | --- |
| 0.5 | 1.4 | 6.6 |
| 0.9 | 9.5 | 43.7 |
| 0.99 | 99.5 | 458.2 |

Moving the gain from 0.9 to 0.99 looks like a small change and multiplies the length of the memory by ten. Memory length is extremely sensitive to the gain when the gain is close to 1.

### Solution 6.3: The Arrow of Time

```python
import math
import torch
import torch.nn.functional as F

inputs = torch.tensor([
    [[1.0, 0.0, 1.0, 0.0],  # "The"
     [0.0, 1.0, 0.0, 1.0],  # "Cat"
     [1.0, 1.0, 1.0, 1.0]]  # "Sat"
])

torch.manual_seed(42)
d_model = 4
query_layer = torch.nn.Linear(d_model, d_model, bias=False)
key_layer = torch.nn.Linear(d_model, d_model, bias=False)

Q = query_layer(inputs)
K = key_layer(inputs)
scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_model)

# The causal mask: 1 where looking is allowed (self and the past), 0 for the future
mask = torch.tril(torch.ones(3, 3))
scores = scores.masked_fill(mask == 0, float('-inf'))

attention_weights = F.softmax(scores, dim=-1)
print(attention_weights)
```

**Expected Result:**

```text
tensor([[[1.0000, 0.0000, 0.0000],
         [0.4595, 0.5405, 0.0000],
         [0.4155, 0.2823, 0.3021]]])
```

The upper triangle is exactly zero. "The" can see only itself. "Cat" divides its attention between "The" and itself. "Sat," the last word, was already allowed to see everything, so its row is unchanged from Lab 6.2.

### Solution 6.4: Remove the Thermostat

```python
import math
import torch
import torch.nn.functional as F

torch.manual_seed(0)
d_k = 512
Q = torch.randn(10, d_k)
K = torch.randn(10, d_k)

scores = Q @ K.T
print(f"Standard deviation of raw scores: {scores.std().item():.1f} "
      f"(theory: sqrt(512) = {math.sqrt(d_k):.1f})")

for name, s in [("Without scaling", scores), ("With scaling", scores / math.sqrt(d_k))]:
    weights = F.softmax(s, dim=-1)
    print(f"{name:<16} largest weight in row 0: {weights[0].max().item():.4f}")
```

**Expected Result:**

```text
Standard deviation of raw scores: 25.0 (theory: sqrt(512) = 22.6)
Without scaling  largest weight in row 0: 1.0000
With scaling     largest weight in row 0: 0.2951
```

The raw scores have a spread of about $\sqrt{512}$, as the variance argument predicts. Fed directly into the softmax, they freeze it: one key receives all of the attention and the other nine receive none. That is the zero-temperature limit, and a frozen softmax passes almost no gradient. With the scaling, the largest weight is 0.30 (an even share would be 0.10), a distribution that can still be shaped by training.

### Solution 6.5: The Quadratic Bill

| Tokens $n$ | Attention scores $n^2$ | RNN steps $n$ |
| --- | --- | --- |
| 10 | 100 | 10 |
| 1,000 | 1,000,000 | 1,000 |
| 100,000 | 10,000,000,000 | 100,000 |

The RNN does little work but must do it in strict order, and distant words are connected only through a long chain. Attention connects every pair of words directly and can compute all the scores in parallel, and it pays for this with a cost that grows as the square of the length.

---

## Chapter Summary

In this chapter, you've learned:

1. **Sequences Need State:** An RNN is a dynamical system that carries a hidden state from one step to the next, applying the same weights at every tick.

2. **Memory Decays Exponentially:** A signal that passes through $n$ steps is scaled by $g^n$. We measured an untrained RNN losing more than ten orders of magnitude in 50 steps.

3. **Gates Set the Time Constant:** The LSTM cell is a leaky tank whose leak is controlled by the forget gate. Its memory lasts about $-1/\ln f$ steps, so the gate must sit close to 1 to remember for long.

4. **Attention Removes the Distance:** In a Transformer, any two words are one step apart. The attention weights are a Boltzmann distribution over the other words, held at a workable temperature by the $\sqrt{d_k}$ factor.

5. **Order Must Be Added Back:** Attention alone treats a sentence as a bag of words. Positional encodings stamp each word with a timestamp.

**REMEMBER:** The Transformer did not win by being a better model of time. It won by removing time from the architecture, so that every relationship is one step long and all of them can be computed at once. The cost is quadratic, and that cost shapes everything about how large language models are used.

---

## Looking Ahead

This concludes Part II. We have built the brain (MLP), the eyes (CNN), and the language center (Transformer).

Everything so far has been about recognizing patterns that already exist. In **Part III**, physics gets weird. We are going to study Chaos, Entropy, and Creation: how a network can start from pure noise and produce an image that never existed, and how the Boltzmann distribution we met in this chapter becomes the dial that controls a language model's creativity.

---

[Previous: Chapter 5](08-chapter-5.md) | [Contents](SUMMARY.md) | [Next: Part III](10-part-3-statistical-mechanics.md)
