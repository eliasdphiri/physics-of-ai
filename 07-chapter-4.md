# Part II: The Thermodynamics of Deep Learning

# Chapter 4: Building Molecules: Multi-Layer Architectures

## In This Chapter
- Solving the "Impossible" XOR Problem
- The Hidden Layer: Warping Space
- Opening the black box and reading the hidden coordinates
- The Universal Approximation Theorem, and what it does not promise
- Counting degrees of freedom: parameters, width, and depth
- Overfitting: when a model fits the thermal noise
- Regularization as a restoring force: weight decay and dropout

---

## From Atoms to Molecules

In Chapter 2, we discovered a depressing limit of physics: a single neuron (atom) can only draw straight lines. It can separate "Hot" from "Cold," but it cannot separate "Lukewarm" (which is in the middle) from "Hot" and "Cold" (which are on the extremes).

To model the real world, which is full of curves, paradoxes, and nuances, we need to bond these atoms together. We need Molecules. In AI, we call these Multi-Layer Perceptrons (MLPs).

Chemistry gives us the right expectation. A hydrogen atom and an oxygen atom are both simple. Bond two of one to one of the other and you get water, which has properties (surface tension, a boiling point, the ability to dissolve salt) that neither atom has alone. Nothing new was added except the bonds. In a neural network the bonds are the weights that connect one layer of neurons to the next, and the new property that emerges is the ability to draw curves.

---

## The Hidden Layer: Bending Space

An MLP has three distinct zones:

- **Input Layer:** The sensors (retina, microphone, data entry).
- **Output Layer:** The actuator (decision, classification, prediction).
- **Hidden Layers:** Everything in between.

For one hidden layer, the whole molecule is two lines of mathematics:

$$h = f(W_1 x + b_1)$$

$$\hat{y} = g(W_2 h + b_2)$$

Here $x$ is the input vector, $W_1$ is a matrix with one row per hidden neuron, $f$ is the hidden activation function, and $h$ is the vector of hidden activations. The output layer then treats $h$ exactly as the single neuron of Chapter 2 treated its raw inputs.

### Why "Hidden"?

The training data tells the network what goes in and what must come out. It says nothing about what the middle values should be. The network is free to choose them, and that freedom is the entire trick. The name does not mean we cannot look: in Lab 4.2 we will open the box and read the hidden values directly.

### The Physics of the Hidden Layer

Think of the input data as points plotted on a rubber sheet. A single neuron tries to draw a straight line on that sheet to separate the points.

A hidden layer grabs the edges of the rubber sheet and twists it. It warps the coordinate space itself. Each row of $W_1$ is one of the straight lines from Chapter 2, and each hidden neuron reports how far a point sits on the positive side of its line. Those reports become the point's new coordinates. Once the space is warped, the output layer can easily draw a straight line to separate the data.

**THEORY LAB:** Mathematically, a hidden layer performs a change of coordinates. Physicists do this constantly. A planet on a circular orbit is awkward to describe in Cartesian coordinates, where both $x$ and $y$ oscillate, and trivial in polar coordinates, where the radius is simply constant. A problem that is hard in one coordinate system can be easy in another. The difference in deep learning is that nobody hands the network the good coordinates. It learns them, by gradient descent, because good coordinates lower the loss.

**REMEMBER:** The activation function is what makes the warp possible. Without it, $W_2(W_1 x)$ collapses into a single matrix, as we showed in Chapter 2. A matrix can rotate, stretch, and shear the rubber sheet, but it can never fold it. Folding needs the nonlinearity.

---

## Lab 4.1: Solving the "Impossible" XOR

**Objective:** Build a network class with one hidden layer and train it on the problem that defeated the single neuron.

Let's return to the problem that broke our model in Chapter 2: the Exclusive OR (XOR).

| $x_1$ | $x_2$ | $y$ |
|----|----|----|
| 0  | 0  | 0  |
| 0  | 1  | 1  |
| 1  | 0  | 1  |
| 1  | 1  | 0  |

We are graduating from writing raw scripts to using Object-Oriented Programming (classes). This is how professional AI engineers work: the `__init__` method lists the parts, and the `forward` method describes how a signal flows through them. We will use Adam (Chapter 3) instead of basic SGD, because it converges much faster on this problem.

```python
"""
Lab 4.1: Solving XOR with a Molecule
A network with one hidden layer learns what a single neuron cannot
"""
import torch
import torch.nn as nn
import torch.optim as optim

torch.manual_seed(42)  # Same starting weights on every run

# 1. The Data (XOR Truth Table)
X = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
Y = torch.tensor([[0.0], [1.0], [1.0], [0.0]])

# 2. The Blueprint (The Molecule)
class XOR_Network(nn.Module):
    def __init__(self):
        super(XOR_Network, self).__init__()
        # Input Layer (2) -> Hidden Layer (4 neurons)
        self.layer1 = nn.Linear(2, 4)

        # Hidden Layer (4) -> Output Layer (1 neuron)
        self.layer2 = nn.Linear(4, 1)

        # The Activation Function (The "Spark")
        self.activation = nn.Sigmoid()
        # Note: Modern nets usually use ReLU for hidden layers,
        # but Sigmoid works fine for this simple logic.

    def forward(self, x):
        # 1. Pass through first layer
        x = self.layer1(x)
        # 2. Apply non-linearity (Warp the space)
        x = self.activation(x)
        # 3. Pass through second layer
        x = self.layer2(x)
        # 4. Final activation for probability
        x = self.activation(x)
        return x

# Initialize the model and count its degrees of freedom
model = XOR_Network()
print(model)
n_params = sum(p.numel() for p in model.parameters())
print(f"Trainable parameters: {n_params}")

# 3. The Setup
optimizer = optim.Adam(model.parameters(), lr=0.1)  # High learning rate for a simple problem
loss_fn = nn.BCELoss()

print("\nIgnition...")

# 4. The Time Loop
for epoch in range(1000):
    # Reset forces
    optimizer.zero_grad()

    # Forward Pass
    y_pred = model(X)

    # Calculate Energy (Loss)
    loss = loss_fn(y_pred, Y)

    # Backward Pass (Force transmission)
    loss.backward()

    # Update Weights
    optimizer.step()

    if epoch % 100 == 0:
        print(f"Epoch {epoch:4d}: Error Energy = {loss.item():.4f} J")

# 5. Verification
print("\nFinal Logic State:")
with torch.no_grad():
    predictions = model(X)
for inputs, p in zip(X, predictions):
    print(f"  {inputs.tolist()} -> {p.item():.4f} -> {p.round().item():.0f}")
```

### Analyzing the Results

The loss starts near 0.69, the "random guessing" value we met in Lab 2.3, and this time it does not stay there. By epoch 900 it has fallen below 0.001, and the four rounded outputs read 0, 1, 1, 0. The hidden layer has learned how to combine the inputs to solve the paradox.

The script also reports the number of trainable parameters: 17. The first layer has $2 \times 4$ weights and 4 biases, the second has $4 \times 1$ weights and 1 bias. Seventeen numbers are enough to do what no single neuron can.

---

## Lab 4.2: Opening the Black Box

**Objective:** Shrink the hidden layer to two neurons so that the hidden space is a flat plane we can plot, then look at where the four XOR points land in it.

If the rubber-sheet story is true, the four points should be impossible to separate with one line in the input space and easy to separate with one line in the hidden space. Let's measure it.

```python
"""
Lab 4.2: Opening the Black Box
Plotting the hidden coordinates that make XOR linearly separable
"""
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

torch.manual_seed(0)

X = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
Y = torch.tensor([[0.0], [1.0], [1.0], [0.0]])

# A smaller molecule: 2 inputs -> 2 hidden neurons -> 1 output
hidden_layer = nn.Sequential(nn.Linear(2, 2), nn.Tanh())
output_layer = nn.Sequential(nn.Linear(2, 1), nn.Sigmoid())
model = nn.Sequential(hidden_layer, output_layer)

optimizer = optim.Adam(model.parameters(), lr=0.1)
loss_fn = nn.BCELoss()

for epoch in range(1000):
    optimizer.zero_grad()
    loss = loss_fn(model(X), Y)
    loss.backward()
    optimizer.step()

# Read the hidden coordinates of the four points
with torch.no_grad():
    H = hidden_layer(X)
    out = model(X)

print(f"Final loss: {loss.item():.4f}\n")
print(f"{'Input':<12} {'Hidden (h1, h2)':<22} {'Output':<8} Target")
print("-" * 52)
for x, h, o, y in zip(X, H, out, Y):
    print(f"{str(x.tolist()):<12} ({h[0].item():+.3f}, {h[1].item():+.3f})"
          f"{'':<6} {o.item():.3f}    {y.item():.0f}")

# The output neuron's straight line, drawn in hidden space: w1*h1 + w2*h2 + b = 0
w = output_layer[0].weight[0].detach().numpy()
b = output_layer[0].bias[0].item()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
colors = ['red' if y == 0 else 'blue' for y in Y.flatten().tolist()]

# Plot 1: input space, with the two lines drawn by the hidden neurons
ax1.scatter(X[:, 0], X[:, 1], c=colors, s=250, edgecolors='black', linewidths=2, zorder=5)
W1 = hidden_layer[0].weight.detach().numpy()
b1 = hidden_layer[0].bias.detach().numpy()
xs = np.linspace(-0.5, 1.5, 100)
for i, style in enumerate(['g--', 'm--']):
    # w_a*x1 + w_b*x2 + b = 0  ->  x2 = -(w_a*x1 + b) / w_b
    ax1.plot(xs, -(W1[i, 0] * xs + b1[i]) / W1[i, 1], style, linewidth=2,
             label=f'Hidden neuron {i+1}')
ax1.set_xlim(-0.5, 1.5)
ax1.set_ylim(-0.5, 1.5)
ax1.set_xlabel('x₁', fontsize=12)
ax1.set_ylabel('x₂', fontsize=12)
ax1.set_title('Input Space: no single line works', fontsize=13, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: hidden space, with the single line drawn by the output neuron
ax2.scatter(H[:, 0], H[:, 1], c=colors, s=250, edgecolors='black', linewidths=2, zorder=5)
offsets = [(14, 10), (14, 10), (14, 10), (14, -22)]  # Keep overlapping labels readable
for x, h, offset in zip(X, H, offsets):
    ax2.annotate(f"({int(x[0])},{int(x[1])})", (h[0].item(), h[1].item()),
                 textcoords="offset points", xytext=offset, fontsize=11)
hs = np.linspace(-1.2, 1.2, 100)
ax2.plot(hs, -(w[0] * hs + b) / w[1], 'k-', linewidth=2.5, label='Output neuron boundary')
ax2.set_xlim(-1.2, 1.2)
ax2.set_ylim(-1.2, 1.2)
ax2.set_xlabel('h₁', fontsize=12)
ax2.set_ylabel('h₂', fontsize=12)
ax2.set_title('Hidden Space: one line is enough', fontsize=13, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lab4_2_hidden_space.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Output of Lab 4.2: Opening the Black Box](images/lab4_2_hidden_space.png)

### Analyzing the Results

The script prints the hidden coordinates of the four points:

| Input | Hidden ($h_1, h_2$) | Output | Target |
| --- | --- | --- | --- |
| (0, 0) | (-0.99, -0.97) | 0.000 | 0 |
| (0, 1) | (+0.99, -1.00) | 1.000 | 1 |
| (1, 0) | (-1.00, +0.98) | 1.000 | 1 |
| (1, 1) | (-0.99, -0.98) | 0.000 | 0 |

1. **Two Lines, Three Bands:** In the left plot, the two hidden neurons have drawn two nearly parallel lines that cut the input plane into three bands. Neuron 1 switches on only above its line, where (0, 1) lives. Neuron 2 switches on only below its line, where (1, 0) lives. The two red points sit together in the middle band, where both neurons are off.

2. **The Fold:** Look at the first and last rows of the table. The points (0, 0) and (1, 1) are at opposite corners of the input square, and they have landed on almost exactly the same spot in hidden space. The rubber sheet has been folded so that the two red corners lie on top of each other.

3. **One Line Is Enough:** In the right plot there are now only three locations: one red corner and two blue corners. The output neuron separates them with a single straight line. The "impossible" problem has become the kind of problem Chapter 2 already solved.

**WARNING:** Two hidden neurons are the bare minimum for XOR, and a molecule with no spare atoms is fragile. Rerun this lab with seeds 0 to 19 and only 7 of the 20 runs find the fold. The others stall at a loss of 0.3466, which is half of ln 2: the network gets two points right and can only shrug (output 0.5) at the other two. These are the stuck states of Chapters 1 and 3, and the gradient offers no way out of them. With four hidden neurons, as in Lab 4.1, 18 of 20 runs succeed. Spare capacity is not waste. It gives gradient descent more routes to the bottom.

---

## The Universal Approximation Theorem

XOR is one function. How many others can a hidden layer handle? The answer is the closest thing neural networks have to a fundamental theorem.

**Theorem:** Take any continuous function on a closed, bounded region of input space, and any error tolerance you like. There exists a network with a single hidden layer, a finite number of neurons, and a non-polynomial activation function whose output stays within that tolerance of the function everywhere on the region.

George Cybenko proved this for sigmoid activations in 1989. Hornik, Stinchcombe, and White proved a general version the same year, and later work extended it to essentially any activation that is not a polynomial, which covers tanh and ReLU.

### Why It Is True: Superposition

The idea behind the proof is one every physicist knows from Fourier analysis: a complicated waveform can be built by adding up simple ones. Fourier used sines and cosines. A neural network uses its own activation function as the building block.

Take two sigmoid neurons that look at the same input $x$. Make both very steep, switch one on at $x = a$ and the other at $x = b$, and subtract the second from the first:

$$\text{bump}(x) = \sigma(k(x - a)) - \sigma(k(x - b))$$

For large $k$ this is a flat-topped bump: zero to the left of $a$, one between $a$ and $b$, zero to the right of $b$. Two hidden neurons make one bump. The output layer can scale each bump by any height it likes, so a row of narrow bumps side by side forms a staircase that follows any continuous curve. Use more neurons, and the steps get narrower and the staircase gets closer. If you have enough atoms, you can build a cat, a star, or a symphony.

### What It Does Not Promise

**WARNING:** The theorem is quoted far more often than it is read. It has three limits that matter in practice.

1. **Existence, not discovery.** It says a good set of weights exists. It does not say gradient descent will find them from a random start.
2. **No size limit.** "Enough neurons" can be an astronomically large number. The theorem says nothing about efficiency.
3. **Only inside the region.** The guarantee covers the region the function was fitted on. Outside it, the network is free to do anything, and usually does.

So the theorem does not say a network can learn any pattern in the universe. It says the hypothesis space is not the bottleneck. The hard parts are the search (Chapter 3) and the data.

---

## Lab 4.3: Building a Wave from Bumps

**Objective:** Test the theorem by fitting one period of a sine wave with hidden layers of increasing width, then check what happens outside the training region.

```python
"""
Lab 4.3: Universal Approximation in Practice
Fitting sin(x) with one hidden layer of increasing width
"""
import math
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# Training region: one period of the wave
x_train = torch.linspace(-math.pi, math.pi, 200).unsqueeze(1)
y_train = torch.sin(x_train)

# A wider region, to see what happens outside the training data
x_wide = torch.linspace(-2 * math.pi, 2 * math.pi, 400).unsqueeze(1)

widths = [1, 2, 3, 10, 50]
fits = {}

print(f"{'Hidden neurons':<16} {'Parameters':<12} {'Final MSE':<12}")
print("-" * 40)

for width in widths:
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(1, width),   # Each hidden neuron is one building block
        nn.Tanh(),
        nn.Linear(width, 1)    # The output adds the blocks together (no activation)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for step in range(3000):
        optimizer.zero_grad()
        loss = ((model(x_train) - y_train) ** 2).mean()
        loss.backward()
        optimizer.step()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"{width:<16} {n_params:<12} {loss.item():<12.6f}")

    with torch.no_grad():
        fits[width] = model(x_wide).squeeze().numpy()

# Visualization
fig, axes = plt.subplots(1, len(widths), figsize=(18, 3.8), sharey=True)
for ax, width in zip(axes, widths):
    ax.axvspan(-math.pi, math.pi, color='green', alpha=0.08, label='Training region')
    ax.plot(x_wide.squeeze().numpy(), torch.sin(x_wide).squeeze().numpy(),
            'k--', linewidth=1.5, label='sin(x)')
    ax.plot(x_wide.squeeze().numpy(), fits[width], 'r-', linewidth=2, label='Network')
    ax.set_title(f'{width} hidden neuron(s)', fontsize=12, fontweight='bold')
    ax.set_xlabel('x')
    ax.set_ylim(-2, 2)
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel('y')
axes[0].legend(fontsize=8, loc='upper left')

plt.tight_layout()
plt.savefig('lab4_3_universal_approximation.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Output of Lab 4.3: Universal Approximation in Practice](images/lab4_3_universal_approximation.png)

### Analyzing the Results

| Hidden neurons | Parameters | Final MSE |
| --- | --- | --- |
| 1 | 4 | 0.065407 |
| 2 | 7 | 0.003341 |
| 3 | 10 | 0.000476 |
| 10 | 31 | 0.000001 |
| 50 | 151 | 0.000047 |

1. **One Block Is Not Enough:** A single tanh neuron is one S-shaped step. A sine wave turns around twice in this region, and one step cannot turn around at all.

2. **Error Falls Fast with Width:** Two neurons already capture the shape. Ten neurons, just 31 parameters, match the wave to six decimal places. This is the theorem at work: more building blocks, a closer fit.

3. **More Is Not Automatically Better:** The 50-neuron network finishes slightly worse than the 10-neuron one. It can represent a better fit, but after the same 3,000 steps the optimizer has not found it. That is limit number 1: existence is not discovery.

4. **Outside the Green Band, Anything Goes:** Every network tracks the sine wave inside the training region and abandons it outside. Some flatten out, some dive away. None of them continues the oscillation. The network never learned "sine." It learned a curve that agrees with sine where it was shown data. That is limit number 3, and it is why a model should not be trusted far outside the range of its training data.

---

## Counting Degrees of Freedom

A molecule with $N$ atoms needs $3N$ coordinates to describe where everything is. Physicists call these its degrees of freedom. A network's degrees of freedom are its parameters, and counting them is a skill worth having because the count tells you how much data the model can absorb and how much memory it needs.

A fully connected layer with $n_{in}$ inputs and $n_{out}$ neurons has one weight per connection and one bias per neuron:

$$\text{parameters} = n_{out} \times (n_{in} + 1)$$

| Network (layer sizes) | Calculation | Parameters |
| --- | --- | --- |
| $2 \to 4 \to 1$ (Lab 4.1) | $4 \times 3 + 1 \times 5$ | 17 |
| $1 \to 50 \to 1$ (Lab 4.3) | $50 \times 2 + 1 \times 51$ | 151 |
| $784 \to 128 \to 10$ (a small digit classifier) | $128 \times 785 + 10 \times 129$ | 101,770 |

Each parameter is one axis of the loss landscape from Chapter 1. The small digit classifier in the last row is a ball rolling in a space with 101,770 dimensions.

### Deep vs. Wide: Shaping the Brain

When you spend a parameter budget, you have two choices:

- **Wide:** Add more neurons to the hidden layer (e.g., 1000 neurons).
  - **Physics:** More building blocks in a single superposition. This is the Universal Approximation route: more bumps, a finer staircase.
- **Deep:** Add more layers (e.g., Layer 1 $\rightarrow$ Layer 2 $\rightarrow$ ... $\rightarrow$ Layer 10).
  - **Physics:** Composition. Each layer warps the sheet that the previous layer already warped. Fold a sheet of paper in half ten times and a single cut passes through 1,024 layers. Depth reuses work in the same way, and there are functions that a deep network represents with a few hundred neurons while a shallow one needs exponentially many (Telgarsky, 2016).

In vision networks this composition is visible: early layers respond to edges, middle layers to textures and corners, later layers to object parts. We will build that hierarchy in Chapter 5.

**TIP:** For the same number of parameters, a few layers of moderate width usually beat one enormous layer. The price of depth is the one we paid in Chapter 3: gradients have to survive a longer chain of multiplications. Start with two or three hidden layers and ReLU activations, and add depth only when the validation error says you need it.

---

## The Hazard: Overfitting

If you make your network too big (too many parameters) for a small dataset, something dangerous happens.

Every real measurement is a signal plus noise:

$$y = f(x) + \varepsilon$$

Here $f$ is the physical law we care about and $\varepsilon$ is the thermal jitter of the instrument, the typo in the spreadsheet, the customer who clicked by accident. Imagine trying to fit a curve to 5 such data points.

- **Good Fit:** A simple curve that misses some points slightly but captures the trend.
- **Overfitting:** A chaotic squiggle that passes perfectly through every single point but looks like a seismograph during an earthquake between them.

A model with more degrees of freedom than data points can drive the training loss all the way to zero. To do that it must fit $\varepsilon$ as well as $f$. But the noise is random: it will be different in the next batch of data. The model has memorized the thermal fluctuations of one particular sample rather than the underlying law.

**REMEMBER:** Training loss measures memory. Only data the model has never seen measures understanding. Always hold some data back (a validation set), and watch both curves. Training loss falling while validation loss rises is the signature of overfitting.

### Regularization: Adding a Restoring Force

To prevent overfitting we add a force that opposes complexity.

- **More Data:** Dilute the noise. With enough samples the fluctuations average out and only the signal survives.
- **Weight Decay:** Add a spring to every weight. We add a second potential energy term to the loss:

$$\mathcal{L}_{total} = \mathcal{L}_{data} + \frac{\lambda}{2} \sum_i w_i^2$$

  The extra term is the potential energy of a spring, $\frac{1}{2}kx^2$, with the weight in the role of the extension. Its force is $-\lambda w$: Hooke's law, pulling each weight back toward zero. A weight only grows if the data pulls harder than the spring. Wild squiggles need large weights, so the spring keeps the curve smooth. In PyTorch this is the `weight_decay` argument of the optimizer.
- **Dropout:** A technique where we randomly "turn off" each hidden neuron with probability $p$ on every training step (Srivastava et al., 2014). It forces the network to be redundant and robust. It's like training a sports team by randomly benching star players so the team doesn't rely on just one person. Dropout is active only during training: call `model.train()` before training steps and `model.eval()` before measuring, or your test results will be noisy.
- **Early Stopping:** Stop training at the moment the validation loss starts to rise.

---

## Lab 4.4: Fitting the Noise

**Objective:** Give a large network a tiny, noisy dataset, watch it overfit, and then measure how much a restoring force helps.

We take 15 noisy measurements of a sine wave and hand them to a network with 16,897 parameters. We then train the same network again with weight decay switched on.

```python
"""
Lab 4.4: Overfitting and the Restoring Force
A large network memorizes noise; weight decay pulls it back
"""
import math
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

DATA_SEED = 4  # Which random set of 15 measurements we draw

def make_data():
    torch.manual_seed(DATA_SEED)
    # 15 noisy measurements: signal sin(x) plus thermal noise
    x_train = torch.rand(15, 1) * 2 * math.pi - math.pi
    y_train = torch.sin(x_train) + 0.3 * torch.randn(15, 1)
    # Clean test data: the underlying physical law
    x_test = torch.linspace(-math.pi, math.pi, 200).unsqueeze(1)
    y_test = torch.sin(x_test)
    return x_train, y_train, x_test, y_test

def train(weight_decay):
    x_train, y_train, x_test, y_test = make_data()
    torch.manual_seed(1)
    model = nn.Sequential(
        nn.Linear(1, 128), nn.ReLU(),
        nn.Linear(128, 128), nn.ReLU(),
        nn.Linear(128, 1)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=weight_decay)

    train_curve, test_curve = [], []
    for step in range(5000):
        optimizer.zero_grad()
        loss = ((model(x_train) - y_train) ** 2).mean()
        loss.backward()
        optimizer.step()

        if step % 50 == 0:
            with torch.no_grad():
                test_loss = ((model(x_test) - y_test) ** 2).mean()
            train_curve.append(loss.item())
            test_curve.append(test_loss.item())

    with torch.no_grad():
        prediction = model(x_test).squeeze().numpy()
    return prediction, train_curve, test_curve

x_train, y_train, x_test, y_test = make_data()
runs = {
    'No regularization': train(weight_decay=0.0),
    'Weight decay (0.01)': train(weight_decay=0.01),
}

print(f"{'Model':<26} {'Train MSE':<12} {'Test MSE':<12}")
print("-" * 50)
for name, (_, train_curve, test_curve) in runs.items():
    print(f"{name:<26} {train_curve[-1]:<12.4f} {test_curve[-1]:<12.4f}")

# Visualization
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(x_test.squeeze().numpy(), y_test.squeeze().numpy(), 'k--', linewidth=1.5,
         label='True law: sin(x)')
ax1.scatter(x_train.squeeze().numpy(), y_train.squeeze().numpy(), color='black', s=50,
            zorder=5, label='Noisy measurements')
for (name, (prediction, _, _)), color in zip(runs.items(), ['red', 'green']):
    ax1.plot(x_test.squeeze().numpy(), prediction, color=color, linewidth=2, label=name)
ax1.set_xlabel('x', fontsize=11)
ax1.set_ylabel('y', fontsize=11)
ax1.set_title('What the Network Learned', fontsize=12, fontweight='bold')
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)

steps = [50 * i for i in range(len(runs['No regularization'][1]))]
for (name, (_, train_curve, test_curve)), color in zip(runs.items(), ['red', 'green']):
    ax2.semilogy(steps, train_curve, color=color, linestyle=':', linewidth=2, label=f'{name}: train')
    ax2.semilogy(steps, test_curve, color=color, linestyle='-', linewidth=2, label=f'{name}: test')
ax2.set_xlabel('Training step', fontsize=11)
ax2.set_ylabel('MSE (log scale)', fontsize=11)
ax2.set_title('Memory vs Understanding', fontsize=12, fontweight='bold')
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lab4_4_overfitting.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Output of Lab 4.4: Overfitting and the Restoring Force](images/lab4_4_overfitting.png)

### Analyzing the Results

| Model | Train MSE | Test MSE |
| --- | --- | --- |
| No regularization | 0.0146 | 0.4496 |
| Weight decay (0.01) | 0.0726 | 0.0140 |

1. **Better at the Exam It Has Seen, Worse at the One It Has Not:** The unregularized network has a training error five times lower than the regularized one, and a test error about thirty times higher.

2. **The Squiggle:** In the left plot, the red curve chases individual measurements. Between two noisy points near $x = -1.7$ it plunges to $-4$, far outside anything the data or the true law suggests. Nothing in the training loss objects, because there are no measurements there.

3. **Below the Noise Floor:** We added noise with a standard deviation of 0.3, so its variance is 0.09. A model that has learned the law and nothing else should have a training error near 0.09. The regularized network sits at 0.073. The unregularized one sits at 0.015, far below the noise floor. A training error lower than the noise in your measurements is a red flag: the model is fitting the noise.

4. **The Signature:** In the right plot, the red test curve reaches its lowest point around step 100 and then climbs while the training curve keeps falling. Early stopping would have caught it there.

One dataset is an anecdote, so repeat the experiment. Changing `DATA_SEED` from 0 to 7 gives eight different sets of 15 measurements. Across them the median test error falls from 0.24 without regularization to 0.09 with weight decay, and the worst case falls from 45 to 0.26. Weight decay wins or ties on seven of the eight datasets. It is a restoring force, not a guarantee.

---

## Exercises

### Exercise 4.1: The Smallest Molecule
In Lab 4.1, change the hidden layer size from 4 to 2, and then to 1. Train each version from 20 different random seeds and count how many runs solve XOR. Two is the theoretical minimum for this problem. Why does a network with enough capacity still fail on some seeds?

### Exercise 4.2: Change the Activation
Add a second activation inside the `__init__` method of Lab 4.1, `self.hidden_activation = nn.ReLU()`, and use it after `layer1` in `forward`. Keep the Sigmoid on the output, because `nn.BCELoss` only accepts values between 0 and 1. Rerun the training. Does it learn faster or slower?

### Exercise 4.3: Build a Bump by Hand
Without any training, set the weights of a $1 \to 2 \to 1$ network by hand so that its output is approximately 1 for inputs between 2 and 3 and approximately 0 everywhere else. Use sigmoid hidden neurons and a linear output. (Hint: this is the bump from the Universal Approximation section.)

### Exercise 4.4: Count the Parameters
Calculate by hand the number of parameters in a $784 \to 256 \to 128 \to 10$ network. Then build it with `nn.Sequential` and check your answer with `sum(p.numel() for p in model.parameters())`.

### Exercise 4.5: Dropout vs. Weight Decay
In Lab 4.4, remove the weight decay and insert `nn.Dropout(0.2)` after each ReLU. Remember to call `model.train()` before the training loop and `model.eval()` before measuring the test error. How does the test error compare with the two runs in the lab?

---

## Exercise Solutions

### Solution 4.1: The Smallest Molecule

```python
import torch
import torch.nn as nn
import torch.optim as optim

X = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
Y = torch.tensor([[0.0], [1.0], [1.0], [0.0]])

for hidden in [4, 2, 1]:
    solved = 0
    for seed in range(20):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(2, hidden), nn.Sigmoid(),
                              nn.Linear(hidden, 1), nn.Sigmoid())
        optimizer = optim.Adam(model.parameters(), lr=0.1)
        for epoch in range(1000):
            optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy(model(X), Y)
            loss.backward()
            optimizer.step()
        solved += int((model(X).round() == Y).all())
    print(f"Hidden neurons: {hidden} -> solved {solved} of 20 runs")
```

**Expected Result:** The script prints 18 of 20 for four hidden neurons, 9 of 20 for two, and 0 of 20 for one (exact counts can shift by a run or two between PyTorch versions). One hidden neuron draws one line, and no amount of training makes one line enough. Two hidden neurons can represent the solution, but about half of the random starts roll into a stuck state instead. Four give the optimizer spare routes. Capacity and trainability are different things.

### Solution 4.3: A Hand-Built Bump

```python
import torch
import torch.nn as nn

k = 20.0  # Steepness of each step

model = nn.Sequential(nn.Linear(1, 2), nn.Sigmoid(), nn.Linear(2, 1))
with torch.no_grad():
    # Hidden neuron 1 switches on at x = 2, hidden neuron 2 at x = 3
    model[0].weight.copy_(torch.tensor([[k], [k]]))
    model[0].bias.copy_(torch.tensor([-2 * k, -3 * k]))
    # Output = neuron 1 minus neuron 2
    model[2].weight.copy_(torch.tensor([[1.0, -1.0]]))
    model[2].bias.zero_()

    for x in [0.0, 1.5, 2.5, 3.5, 5.0]:
        y = model(torch.tensor([[x]])).item()
        print(f"x = {x:.1f} -> output = {y:.4f}")
```

**Expected Result:** The output is 0.0000 at $x = 0$, 1.5, 3.5, and 5, and 0.9999 at $x = 2.5$. Two neurons, four weights, and no training: one bump.

### Solution 4.4: Count the Parameters

Layer 1 has $256 \times (784 + 1) = 200{,}960$ parameters. Layer 2 has $128 \times (256 + 1) = 32{,}896$. Layer 3 has $10 \times (128 + 1) = 1{,}290$. The total is 235,146.

---

## Chapter Summary

In this chapter, you've learned:

1. **Bonds Create New Properties:** A hidden layer between input and output lets a network solve problems, such as XOR, that no single neuron can.

2. **Hidden Layers Change Coordinates:** The hidden layer warps the input space until a straight line can separate the data. We plotted the warped space and saw the line.

3. **One Hidden Layer Is Universal, in Principle:** Enough neurons can approximate any continuous function on a bounded region. The theorem promises existence, not that training will find the weights, and nothing outside the training region.

4. **Parameters Are Degrees of Freedom:** A layer has $n_{out}(n_{in} + 1)$ of them. Depth composes, width superposes, and depth is usually the more efficient way to spend the budget.

5. **Too Much Freedom Fits the Noise:** Overfitting is memorizing thermal fluctuations. Validation data detects it; weight decay, dropout, more data, and early stopping resist it.

**REMEMBER:** A network is judged on data it has never seen. Training loss tells you the molecule can bend. Validation loss tells you whether it bent into the right shape.

---

## Looking Ahead

Our molecule has a blind spot. Before an MLP can look at an image, the image must be flattened into one long line of numbers, and with that the network loses all sense of which pixels were neighbors. In **Chapter 5**, we build an architecture that respects the geometry of space, borrowing its central idea from optics: the Convolutional Neural Network.

---

[Previous: Part II](06-part-2-thermodynamics.md) | [Contents](SUMMARY.md) | [Next: Chapter 5](08-chapter-5.md)
