# Part I: The Kinematics of Intelligence

# Chapter 1: The Potential Energy of Error: Understanding Loss Landscapes

## In This Chapter
- Defining Intelligence as Energy Minimization
- Visualizing the Loss Landscape in 1D, 2D, and Beyond
- Setting up your Python Laboratory
- Running Energy Minimization experiments
- Understanding Learning Rates and Convergence
- The Mathematics of Gradient Descent
- Real-world Applications and Production Insights

---

## The Physics of Learning

You're standing at the summit of Mount Stupid. Below you lies the Valley of Understanding. You can't see the bottom: it's dark, foggy, and the terrain is treacherous. But you have one tool: your feet. You can feel which way is downhill.

This is Machine Learning.

In classical mechanics, a ball placed at the top of a bowl will roll to the bottom. Why? Because **the universe prefers states of lowest potential energy**. This isn't philosophy; it's the Second Law of Thermodynamics. Systems naturally evolve toward minimum energy configurations.

Artificial Intelligence works on the exact same principle. We don't "teach" a computer in the human sense; we don't give it lectures or homework. Instead, we construct a mathematical bowl (a **Loss Function**) and "drop" the computer into it. The computer's job is simply to find the bottom.

When you hear that a model "learned" to recognize cats, what really happened is this: The model started with random garbage parameters, calculated how wrong it was (potential energy), felt which direction was downhill (gradient), took a step, and repeated this process millions of times until it settled at the bottom of the valley.

**THEORY LAB:** In physics, potential energy $U$ creates a force $F$. The relationship is:

$$F = -\nabla U$$

The force is the negative gradient of potential energy. In AI, we use the gradient of the Loss function $\mathcal{L}$ to "push" our parameters $\theta$ toward the solution:

$$\theta_{\text{new}} = \theta_{\text{old}} - \eta \nabla \mathcal{L}(\theta)$$

This is **Gradient Descent**: the law of gravity in parameter space.

---

## Defining the Landscape

Imagine you're standing on rugged terrain at night. You have:

- **Longitude and Latitude** ($\theta_1, \theta_2, \dots, \theta_n$): These are the **Parameters** (weights and biases) of your model. You can adjust these values. They represent your position in parameter space.

- **Altitude** ($\mathcal{L}$): This is the **Loss** (or Error). It's a scalar value that tells you how wrong your model is.
  - High Altitude = High Error: the model is "dumb"
  - Low Altitude = Low Error: the model is "smart"
  - Sea Level (Zero Error) = Perfect predictions

Your goal is to reach the lowest point in the valley. But it's pitch dark, and you can only feel the slope of the ground beneath your feet.

**REMEMBER:** The Loss function is our energy landscape. Everything in Machine Learning is about navigating this landscape efficiently.

---

## Setting Up Your Laboratory

Before we run experiments, we need our tools. We'll use **PyTorch**, the standard library for AI research and production.

### Installation

Open your terminal or PyCharm terminal and install the necessary packages:

```bash
pip install torch numpy matplotlib
```

**What These Tools Do:**
- `torch`: PyTorch, our physics engine for automatic differentiation
- `numpy`: Numerical computing library for array operations
- `matplotlib`: Scientific plotting library for visualizing our results

### Laboratory Safety Check

Let's verify your installation:

```python
import torch
import numpy as np
import matplotlib.pyplot as plt

print(f"PyTorch Version: {torch.__version__}")
print(f"CUDA Available: {torch.cuda.is_available()}")
```

If this runs without errors, your laboratory is operational.

---

## Lab 1.1: The Gravity Simulation

**Objective:** Simulate a physical system where a particle finds the minimum of a parabolic energy landscape using gradient descent.

We'll simulate a simple 1D system: a particle trying to find the minimum point of a parabola $U(x) = x^2$. We mathematically know the minimum is at $x = 0$, but let's see if the machine can discover this using only local gradient information.

### The Physics Setup

- **System:** 1D parabolic potential well
- **Particle:** Initial position at $x_0 = 10.0$ meters
- **Potential Energy:** $U(x) = x^2$ Joules
- **Force:** $F(x) = -dU/dx = -2x$ Newtons
- **Learning Rate ($\eta$):** 0.1 (dimensionless step size)
- **Time Steps:** 20 iterations

### The Python Experiment

```python
"""
Lab 1.1: Gradient Descent in 1D
Watching a particle slide down a potential energy curve
"""
import torch
import matplotlib.pyplot as plt
import numpy as np

# 1. Initialize the Particle (The Parameter)
# We place the particle at x = 10.0 meters (arbitrary starting point)
# requires_grad=True activates the "Physics Engine" (Autograd)
position = torch.tensor([10.0], requires_grad=True)

# 2. Define the Physics Constants
# Learning Rate η controls step size
# Think of it as time-step size or friction coefficient
learning_rate = 0.1

# We use Stochastic Gradient Descent (SGD) as our force applicator
optimizer = torch.optim.SGD([position], lr=learning_rate)

# 3. Storage for visualization
positions = []
energies = []
gradients = []

print("=" * 60)
print("GRADIENT DESCENT SIMULATION: 1D Parabolic Potential")
print("=" * 60)
print(f"Initial Position: {position.item():.4f} m")
print(f"Learning Rate: {learning_rate}")
print(f"\n{'Iteration':<10} {'Position (m)':<15} {'Energy (J)':<15} {'Gradient':<15}")
print("-" * 60)

# 4. The Time Evolution Loop
for t in range(20):
    optimizer.zero_grad()   # Reset forces to zero
    
    # Calculate Potential Energy (Loss Function)
    # U(x) = x²
    energy = position ** 2
    
    # Calculate Force (Gradient)
    # PyTorch computes dU/dx automatically
    energy.backward()
    
    # Store for plotting
    positions.append(position.item())
    energies.append(energy.item())
    gradients.append(position.grad.item())
    
    # Apply Force (Update position using gradient)
    optimizer.step()
    
    # Print status
    print(f"{t+1:<10} {position.item():<15.4f} {energy.item():<15.4f} {position.grad.item():<15.4f}")

print("-" * 60)
print(f"Final Position: {position.item():.6f} m")
print(f"Final Energy: {energy.item():.6f} J")
print("=" * 60)

# 5. Visualization
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Plot 1: Energy Landscape with particle trajectory
x_range = np.linspace(-11, 11, 1000)
y_range = x_range ** 2
axes[0, 0].plot(x_range, y_range, 'b-', linewidth=2, label='Potential Energy U(x)=x²')
axes[0, 0].plot(positions, energies, 'ro-', markersize=4, linewidth=1.5, 
                label='Particle Trajectory', alpha=0.7)
axes[0, 0].scatter(positions[0], energies[0], color='green', s=100, 
                   zorder=5, label='Start', marker='s')
axes[0, 0].scatter(positions[-1], energies[-1], color='red', s=100, 
                   zorder=5, label='End', marker='*')
axes[0, 0].set_xlabel('Position x (m)', fontsize=11)
axes[0, 0].set_ylabel('Potential Energy U(x) (J)', fontsize=11)
axes[0, 0].set_title('Energy Landscape & Particle Descent', fontsize=12, fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Position vs Time
axes[0, 1].plot(range(len(positions)), positions, 'b-o', linewidth=2, markersize=5)
axes[0, 1].axhline(y=0, color='r', linestyle='--', label='Target (x=0)')
axes[0, 1].set_xlabel('Iteration (Time Step)', fontsize=11)
axes[0, 1].set_ylabel('Position x (m)', fontsize=11)
axes[0, 1].set_title('Convergence: Position vs Time', fontsize=12, fontweight='bold')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Energy vs Time (Log scale)
axes[1, 0].semilogy(range(len(energies)), energies, 'g-o', linewidth=2, markersize=5)
axes[1, 0].set_xlabel('Iteration (Time Step)', fontsize=11)
axes[1, 0].set_ylabel('Energy U(x) (J) [Log Scale]', fontsize=11)
axes[1, 0].set_title('Energy Decay (Logarithmic)', fontsize=12, fontweight='bold')
axes[1, 0].grid(True, alpha=0.3)

# Plot 4: Gradient Magnitude vs Time
axes[1, 1].plot(range(len(gradients)), np.abs(gradients), 'r-o', linewidth=2, markersize=5)
axes[1, 1].set_xlabel('Iteration (Time Step)', fontsize=11)
axes[1, 1].set_ylabel('|Gradient| (Force Magnitude)', fontsize=11)
axes[1, 1].set_title('Gradient Decay', fontsize=12, fontweight='bold')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lab1_1_gradient_descent_1d.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nVisualization saved as 'lab1_1_gradient_descent_1d.png'")
```

![Output of Lab 1.1: Gradient Descent in 1D](images/lab1_1_gradient_descent_1d.png)

### Analyzing the Results

If you run this experiment, you'll observe several key phenomena:

1. **Initial Rapid Descent:** At $x = 10$, the gradient is steep ($dU/dx = 2x = 20$). The force is strong, and the particle moves quickly.

2. **Exponential Convergence:** The position decreases exponentially: $10 \to 8.0 \to 6.4 \to 5.12 \dots$

3. **Gradient Decay:** As $x \to 0$, the slope decreases. The force gets weaker. The particle gently settles at the bottom.

4. **Final State:** After 20 steps the particle is at $x \approx 0.115$. It has not reached zero, and it never will exactly: every step removes one fifth of the remaining distance.

**Why This Matters in Production:**
This exact gradient descent algorithm runs inside every deep learning framework when you call `model.fit()` or `optimizer.step()`. Understanding it means you'll know why your model converges in 50 epochs instead of 5000, or why it doesn't converge at all.

---

## The Mathematics of Convergence

Let's derive why the convergence is exponential for this specific case.

**Given:**
- Potential Energy: $U(x) = x^2$
- Update Rule: $x_{t+1} = x_t - \eta \frac{dU}{dx} = x_t - \eta \cdot 2x_t = x_t(1 - 2\eta)$

**Recursive Solution:**

$$x_t = x_0 (1 - 2\eta)^t$$

For $\eta = 0.1$:

$$x_t = x_0 \cdot (0.8)^t$$

This is **geometric decay** with ratio $r = 0.8$.

After 10 steps: $x_{10} = 10 \cdot (0.8)^{10} \approx 1.07$ m

After 20 steps: $x_{20} = 10 \cdot (0.8)^{20} \approx 0.115$ m

**REMEMBER:** Convergence rate depends on both the landscape curvature and the learning rate. For quadratic loss functions, gradient descent converges exponentially.

---

## Lab 1.2: The Danger Zone (Exploding Gradients)

**Objective:** Understand what happens when the learning rate is too large.

**WARNING:** If you set your learning rate too high, the particle will gain too much kinetic energy and fly off to infinity. In physics, this is an explosion. In AI, we call this the **Exploding Gradient Problem**.

### The Experiment

```python
"""
Lab 1.2: Exploding Gradients
What happens when we give the particle too much energy?
"""
import torch
import matplotlib.pyplot as plt

# Test different learning rates
learning_rates = [0.1, 0.5, 0.99, 1.01]
results = {}

for lr in learning_rates:
    position = torch.tensor([10.0], requires_grad=True)
    optimizer = torch.optim.SGD([position], lr=lr)
    
    trajectory = []
    
    for t in range(30):
        optimizer.zero_grad()
        energy = position ** 2
        energy.backward()
        
        trajectory.append(position.item())
        
        # Check for explosion
        if abs(position.item()) > 1e10:
            print(f"⚠️  Learning Rate {lr}: EXPLODED at iteration {t}")
            break
        
        optimizer.step()
    
    results[lr] = trajectory

# Visualization
plt.figure(figsize=(12, 6))

for lr, traj in results.items():
    if len(traj) < 30:
        label = f'η={lr} (EXPLODED)'
        linestyle = '--'
    else:
        label = f'η={lr}'
        linestyle = '-'
    
    plt.plot(range(len(traj)), traj, linestyle=linestyle, 
             linewidth=2, marker='o', markersize=4, label=label)

plt.axhline(y=0, color='black', linestyle=':', alpha=0.5)
plt.xlabel('Iteration', fontsize=12)
plt.ylabel('Position x (m)', fontsize=12)
plt.title('Effect of Learning Rate on Convergence', fontsize=14, fontweight='bold')
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.yscale('symlog')  # Symmetric log scale to handle explosions
plt.savefig('lab1_2_learning_rate_comparison.png', dpi=300, bbox_inches='tight')
plt.show()
```

![Output of Lab 1.2: Exploding Gradients](images/lab1_2_learning_rate_comparison.png)

### Understanding the Stability Boundary

For the update rule $x_{t+1} = x_t(1 - 2\eta)$, stability requires:

$$\lvert 1 - 2\eta \rvert < 1$$

Solving this inequality:
- $-1 < 1 - 2\eta < 1$
- $-2 < -2\eta < 0$
- $0 < \eta < 1$

**Critical Value:** At $\eta = 0.5$, we have $x_{t+1} = x_t(1 - 1) = 0$: the particle lands on the minimum in a single step.

For $0.5 < \eta < 1$, the factor $(1 - 2\eta)$ is negative. The particle jumps to the other side of the valley on every step, but each jump is smaller than the last, so it still converges, slowly when $\eta$ is close to 1 (this is the 0.99 run in Lab 1.2). For $\eta > 1$ the factor is below $-1$: each jump is larger than the last, and the particle never comes back. In the 1.01 run each jump is only 2% larger, so after 30 steps the particle has drifted from 10 to about 18. Raise the learning rate to 1.5 and the distance doubles on every step, passing ten billion within 30 steps.

**REMEMBER:** The maximum safe learning rate depends on the landscape's curvature. For general loss functions, we don't have a closed-form stability bound, so we must experiment or use adaptive optimizers.

---

## Lab 1.3: Adding Friction (Momentum-Based Optimization)

**Objective:** Improve convergence speed by adding momentum.

In physics, a heavy ball rolling down a hill doesn't stop immediately when the slope flattens; it has inertia. We can add this property to our optimizer.

### The Experiment

```python
"""
Lab 1.3: SGD with Momentum
Comparing vanilla SGD vs SGD with momentum
"""
import torch
import matplotlib.pyplot as plt

# Test configurations
configs = [
    {'name': 'Vanilla SGD', 'momentum': 0.0, 'lr': 0.1, 'color': 'blue'},
    {'name': 'SGD + Light Momentum', 'momentum': 0.5, 'lr': 0.1, 'color': 'green'},
    {'name': 'SGD + Heavy Momentum', 'momentum': 0.9, 'lr': 0.1, 'color': 'red'}
]

results = {}

for config in configs:
    position = torch.tensor([10.0], requires_grad=True)
    optimizer = torch.optim.SGD([position], 
                                lr=config['lr'], 
                                momentum=config['momentum'])
    
    trajectory = []
    
    for t in range(30):
        optimizer.zero_grad()
        energy = position ** 2
        energy.backward()
        trajectory.append(position.item())
        optimizer.step()
    
    results[config['name']] = {'trajectory': trajectory, 'color': config['color']}

# Visualization
plt.figure(figsize=(12, 6))

for name, data in results.items():
    plt.plot(range(len(data['trajectory'])), data['trajectory'], 
             linewidth=2.5, marker='o', markersize=4, 
             label=name, color=data['color'], alpha=0.8)

plt.axhline(y=0, color='black', linestyle='--', alpha=0.5, label='Target')
plt.xlabel('Iteration', fontsize=12)
plt.ylabel('Position x (m)', fontsize=12)
plt.title('Effect of Momentum on Convergence Speed', fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.yscale('symlog')
plt.savefig('lab1_3_momentum_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# Print convergence times (iterations to reach |x| < 0.01)
print("\nConvergence Analysis (Iterations to reach |x| < 0.01):")
print("-" * 50)
for name, data in results.items():
    try:
        conv_iter = next(i for i, x in enumerate(data['trajectory']) if abs(x) < 0.01)
        print(f"{name:<25}: {conv_iter} iterations")
    except StopIteration:
        print(f"{name:<25}: Did not converge in 30 iterations")
```

![Output of Lab 1.3: SGD with Momentum](images/lab1_3_momentum_comparison.png)

### Analyzing the Results

- **Light momentum (0.5)** is the clear winner: it is within 0.01 of the minimum after 13 iterations.
- **Vanilla SGD** is steady but slower. It has not quite reached 0.01 after 30 iterations (it gets there on the next one).
- **Heavy momentum (0.9)** arrives at the bottom first, at speed, and shoots straight past it. After 30 iterations it is still swinging from one side to the other.

Momentum is a trade. It adds speed, and that speed has to be shed again at the bottom.

### The Physics of Momentum

With momentum $\beta$, the update rule becomes:

$$v_t = \beta v_{t-1} - \eta \nabla \mathcal{L}$$

$$\theta_t = \theta_{t-1} + v_t$$

Where $v_t$ is the **velocity** (accumulated gradient).

**Benefits:**
1. **Faster Convergence:** The particle builds up speed in consistent directions
2. **Escape Local Minima:** Momentum can carry the particle over small bumps
3. **Reduced Oscillation:** Dampens zigzagging in narrow valleys

**TIP:** In production, momentum values between 0.9 and 0.99 are standard for deep learning. Those loss landscapes are long, narrow, noisy valleys, where the extra inertia pays off. On the small round bowl of this lab, 0.9 is too much.

---

## Lab 1.4: Complex Terrain (Shifted Parabola)

**Objective:** Navigate a potential well whose minimum is NOT at the origin.

### The Experiment

```python
"""
Lab 1.4: Shifted Potential Energy Landscape
Finding a minimum that's not at x=0
"""
import torch
import matplotlib.pyplot as plt
import numpy as np

# Define a shifted parabola: U(x) = (x - 5)²
# Minimum is at x = 5
target_minimum = 5.0
position = torch.tensor([10.0], requires_grad=True)
optimizer = torch.optim.SGD([position], lr=0.1, momentum=0.9)

positions = []
energies = []

for t in range(40):
    optimizer.zero_grad()
    
    # Shifted potential energy
    energy = (position - target_minimum) ** 2
    
    energy.backward()
    positions.append(position.item())
    energies.append(energy.item())
    optimizer.step()

# Visualization
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Landscape with trajectory
x_range = np.linspace(0, 12, 1000)
y_range = (x_range - target_minimum) ** 2

ax1.plot(x_range, y_range, 'b-', linewidth=2, label=f'U(x) = (x-{target_minimum})²')
ax1.plot(positions, energies, 'ro-', markersize=5, linewidth=1.5, 
         label='Particle Path', alpha=0.7)
ax1.axvline(x=target_minimum, color='green', linestyle='--', 
            linewidth=2, label=f'True Minimum (x={target_minimum})')
ax1.scatter(positions[0], energies[0], color='orange', s=150, 
            zorder=5, label='Start', marker='s')
ax1.scatter(positions[-1], energies[-1], color='red', s=150, 
            zorder=5, label='End', marker='*')
ax1.set_xlabel('Position x (m)', fontsize=11)
ax1.set_ylabel('Potential Energy U(x) (J)', fontsize=11)
ax1.set_title('Shifted Parabola Landscape', fontsize=12, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Convergence
ax2.plot(range(len(positions)), positions, 'b-o', linewidth=2, markersize=4)
ax2.axhline(y=target_minimum, color='green', linestyle='--', linewidth=2, 
            label=f'Target (x={target_minimum})')
ax2.set_xlabel('Iteration', fontsize=11)
ax2.set_ylabel('Position x (m)', fontsize=11)
ax2.set_title('Convergence to Shifted Minimum', fontsize=12, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lab1_4_shifted_parabola.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"Target Minimum: {target_minimum:.4f} m")
print(f"Final Position: {positions[-1]:.4f} m")
print(f"Error: {abs(positions[-1] - target_minimum):.6f} m")
```

![Output of Lab 1.4: Shifted Potential Energy Landscape](images/lab1_4_shifted_parabola.png)

After 40 iterations the particle is at 5.46, not yet at 5.00. This lab uses heavy momentum (0.9), so the particle is still swinging around the target, a little closer on every pass.

**Key Insight:** The algorithm doesn't need to "know" where the minimum is. It only needs local gradient information. This is why gradient descent scales to billions of parameters: we never need the global view.

---

## Real-World Connection: Training a Simple Model

Let's connect this to actual machine learning. We'll train a trivial linear model to predict $y = 2x + 3$.

### The Experiment

```python
"""
Lab 1.5: Training a Linear Model
Using gradient descent to learn y = 2x + 3
"""
import torch
import matplotlib.pyplot as plt

# Generate synthetic data
# True relationship: y = 2x + 3
torch.manual_seed(42)
X = torch.linspace(0, 10, 50).reshape(-1, 1)
y_true = 2 * X + 3 + torch.randn(X.shape) * 0.5  # Add noise

# Initialize model parameters (randomly)
# We're learning: y = w*x + b
w = torch.tensor([[0.0]], requires_grad=True)
b = torch.tensor([[0.0]], requires_grad=True)

# Optimizer
optimizer = torch.optim.SGD([w, b], lr=0.01)

# Training loop
losses = []
w_history = []
b_history = []

for epoch in range(1000):
    optimizer.zero_grad()
    
    # Forward pass: prediction
    y_pred = X @ w + b
    
    # Calculate loss (Mean Squared Error)
    loss = ((y_pred - y_true) ** 2).mean()
    
    # Backward pass
    loss.backward()
    
    # Store history
    # .item() extracts the standard Python float value from the tensor
    losses.append(loss.item())
    w_history.append(w.item())
    b_history.append(b.item())
    
    # Update parameters
    optimizer.step()
    
    if (epoch + 1) % 200 == 0:
        print(f"Epoch {epoch+1}: Loss = {loss.item():.4f}, w = {w.item():.4f}, b = {b.item():.4f}")

# Final parameters
print(f"\nTrue parameters: w = 2.0, b = 3.0")
print(f"Learned parameters: w = {w.item():.4f}, b = {b.item():.4f}")

# Visualization
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Matplotlib requires data to be detached from the computational graph and 
# converted to numpy arrays. We use .detach().numpy() for tensors with grads.
# X and y_true do not have requires_grad, so .numpy() is enough for them.
X_np = X.numpy()
y_true_np = y_true.numpy()

# Calculate fitted line. Since w and b have requires_grad=True, we must detach.
y_pred_np = (X @ w + b).detach().numpy()
y_true_line_np = (2 * X + 3).numpy()

# Plot 1: Data and fitted line
axes[0].scatter(X_np, y_true_np, alpha=0.6, label='Training Data')
axes[0].plot(X_np, y_pred_np, 'r-', linewidth=2, label=f'Fitted: y={w.item():.2f}x+{b.item():.2f}')
axes[0].plot(X_np, y_true_line_np, 'g--', linewidth=2, label='True: y=2x+3')

axes[0].set_xlabel('X', fontsize=11)
axes[0].set_ylabel('y', fontsize=11)
axes[0].set_title('Linear Regression via Gradient Descent', fontsize=12, fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Loss convergence
axes[1].semilogy(losses, 'b-', linewidth=2)
axes[1].set_xlabel('Epoch', fontsize=11)
axes[1].set_ylabel('Loss (MSE) [Log Scale]', fontsize=11)
axes[1].set_title('Loss Function Convergence', fontsize=12, fontweight='bold')
axes[1].grid(True, alpha=0.3)

# Plot 3: Parameter evolution
axes[2].plot(w_history, label='w (slope)', linewidth=2)
axes[2].plot(b_history, label='b (intercept)', linewidth=2)
axes[2].axhline(y=2.0, color='r', linestyle='--', alpha=0.5, label='True w=2')
axes[2].axhline(y=3.0, color='g', linestyle='--', alpha=0.5, label='True b=3')
axes[2].set_xlabel('Epoch', fontsize=11)
axes[2].set_ylabel('Parameter Value', fontsize=11)
axes[2].set_title('Parameter Convergence', fontsize=12, fontweight='bold')
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lab1_5_linear_regression.png', dpi=300, bbox_inches='tight')
plt.show()
```

![Output of Lab 1.5: Training a Linear Model](images/lab1_5_linear_regression.png)

**Why This Matters:** This is the foundation of ALL supervised learning. Whether you're training GPT-4 or a simple spam classifier, the core mechanism is identical: define a loss, compute gradients, update parameters.

---

## Exercises

### Exercise 1.1: Friction and Viscosity
Modify Lab 1.1 to use `momentum=0.9`. How does this change:
- The number of iterations to reach $\lvert x \rvert < 0.001$?
- The smoothness of the trajectory?

### Exercise 1.2: Double-Well Landscape
Create a loss function $U(x) = x^4 - 4x^2$ (double-well potential). It has two equally deep minima, at $x = \pm\sqrt{2}$. Start the particle at $x = 3$ with learning rate 0.05. Which minimum does it end in, and why?

### Exercise 1.3: Learning Rate Schedule
Implement a **learning rate decay**: Start with $\eta_0 = 0.5$, then multiply by 0.9 every 5 iterations. Compare convergence with constant learning rate.

### Exercise 1.4: 2D Gradient Descent
Extend Lab 1.1 to 2D: $U(x, y) = x^2 + y^2$. Start at $(10, 10)$. Plot the trajectory on a 2D contour plot of the energy landscape.

**Hint:**
```python
x = torch.tensor([10.0], requires_grad=True)
y = torch.tensor([10.0], requires_grad=True)
optimizer = torch.optim.SGD([x, y], lr=0.1)
```

---

## Exercise Solutions

### Solution 1.1: Momentum Impact

```python
import torch

def iterations_to_settle(momentum, threshold=0.001, max_steps=500):
    """Return the first iteration from which |x| stays below the threshold"""
    position = torch.tensor([10.0], requires_grad=True)
    optimizer = torch.optim.SGD([position], lr=0.1, momentum=momentum)

    last_outside = 0
    for t in range(1, max_steps + 1):
        optimizer.zero_grad()
        energy = position ** 2
        energy.backward()
        optimizer.step()

        if abs(position.item()) >= threshold:
            last_outside = t

    return last_outside + 1


for momentum in [0.0, 0.5, 0.9]:
    print(f"momentum={momentum}: settles at iteration {iterations_to_settle(momentum)}")
```

**Expected Result:** Without momentum the particle settles at iteration 42. With `momentum=0.9` it needs 172: the heavy ball overshoots the bottom and swings from side to side before it comes to rest, so the trajectory is no longer smooth. Light momentum (0.5) is the fastest of the three, at 27 iterations.

**Key Insight:** Momentum is not free speed. On a simple round bowl, too much of it makes convergence slower. It earns its place in long, narrow valleys, which we meet in Chapter 3.

### Solution 1.2: Double-Well Potential

```python
import torch
import matplotlib.pyplot as plt
import numpy as np

position = torch.tensor([3.0], requires_grad=True)
optimizer = torch.optim.SGD([position], lr=0.05)

trajectory = []
for t in range(100):
    optimizer.zero_grad()
    energy = position**4 - 4*position**2  # Double-well potential
    energy.backward()
    trajectory.append(position.item())
    optimizer.step()

# Visualization
x_range = np.linspace(-3, 3, 1000)
y_range = x_range**4 - 4*x_range**2

plt.figure(figsize=(10, 6))
plt.plot(x_range, y_range, 'b-', linewidth=2, label='U(x) = x⁴ - 4x²')
plt.plot(trajectory, [x**4 - 4*x**2 for x in trajectory], 
         'ro-', markersize=3, label='Particle Path')
plt.axvline(x=np.sqrt(2), color='g', linestyle='--', label='Minima (±√2)')
plt.axvline(x=-np.sqrt(2), color='g', linestyle='--')
plt.xlabel('Position x')
plt.ylabel('Potential Energy U(x)')
plt.title('Double-Well Potential: Two Equally Deep Minima')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

print(f"Final position: {trajectory[-1]:.4f}")
print(f"Minima at: ±{np.sqrt(2):.4f}")
```

**Key Insight:** The particle ends at $x \approx -1.414$, which is $-\sqrt{2}$: the well on the far side from where it started. The slope at $x = 3$ is 84, so the first step is $0.05 \times 84 = 4.2$ wide and carries the particle over the hill at $x = 0$ to $x = -1.2$. From there it slides gently to the bottom of the left well. Both wells are equally deep, so either one is a correct answer. Which one the particle ends in is decided by the starting point and the learning rate, not by which is better. When the wells have different depths, the same behaviour can leave the particle in the shallower one: this is the **local minima problem** in optimization.

---

## Chapter Summary

In this chapter, you've learned:

1. **Intelligence is Energy Minimization:** Machine Learning is fundamentally about navigating loss landscapes to find minimum energy states.

2. **Gradient Descent is Gravity:** The gradient vector points "uphill," and we move in the opposite direction to descend.

3. **Learning Rates Control Stability:** Too high and the system explodes; too low and convergence is slow.

4. **Momentum Accelerates Convergence:** Adding velocity terms helps overcome local bumps and speeds up descent.

5. **The Algorithm is Local:** Gradient descent only needs local information (the slope), not global knowledge of the landscape.

**REMEMBER:** This chapter established the foundation. Every optimization algorithm in AI, from Adam to LBFGS, is a variation on this basic principle: calculate gradients, update parameters, repeat.

---

## Looking Ahead

We've mastered 1D gradient descent. But real neural networks live in spaces with billions of dimensions. In Chapter 2, we'll build the fundamental unit of computation, the **Perceptron**, and see how multiple neurons combine to solve problems that no single neuron can solve alone.

We'll discover that intelligence emerges not from the complexity of individual units, but from their connections, just like in the human brain.

The journey into deep learning begins now.

---

[Previous: Part I](02-part-1-kinematics.md) | [Contents](SUMMARY.md) | [Next: Chapter 2](04-chapter-2.md)
