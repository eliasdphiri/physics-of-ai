# Part III: Statistical Mechanics (Generative AI)

# Chapter 7: Entropy and Chaos: How Diffusion Models Create Images

## In This Chapter
- The Physics of Ink in Water (Brownian Motion)
- Why diffusion only runs one way: entropy and the Second Law
- Forward Diffusion: Systematically destroying information
- The shortcut formula that jumps to any moment in time
- Reverse Diffusion: Maxwell's Demon and the Denoising U-Net
- Lab: Simulating the Forward Diffusion Process
- Lab: Training a complete diffusion model and running time backward
- Latent space and guidance: how the real systems work

---

## Sculpting from Noise

Most of the AI we have built so far is "Discriminative." It looks at a dog and says, "Dog."

Now, we have "Generative" AI (like Midjourney or Stable Diffusion). You say "Dog," and it produces a picture of a dog that has never existed.

How does it do this? It doesn't paint; it sculpts from noise. It starts with a canvas of pure static and removes the noise a little at a time until an image is left. To do that it uses the physics of Diffusion, the same math that describes how heat spreads through a metal rod or how a drop of ink disperses in a glass of water.

---

## The Physics of Ink in Water

In 1827 the botanist Robert Brown looked through his microscope at tiny particles from pollen grains suspended in water. They never sat still. They jittered and wandered without rest and without pattern.

In 1905 Albert Einstein explained why. The particle is being hit from all sides by water molecules. In any instant, slightly more molecules strike one side than the other, and the particle is knocked a tiny distance in a random direction. The next instant, it is knocked again, in a new random direction. This is **Brownian motion**, and its mathematical skeleton is the **random walk**.

A random walk has one famous property. After $t$ steps, the walker's average squared distance from the start is proportional to $t$:

$$\langle r^2 \rangle = 2 d D t$$

Here $d$ is the number of dimensions and $D$ is the **diffusion coefficient**, which measures how violent the jitter is. Distance itself therefore grows only as $\sqrt{t}$. To wander twice as far takes four times as long.

Put a million walkers in the same place (a drop of ink) and let them all walk. The cloud spreads into a Gaussian bell shape whose width grows as $\sqrt{t}$. The density $p$ of the cloud obeys the **diffusion equation**:

$$\frac{\partial p}{\partial t} = D \nabla^2 p$$

This is the same equation that governs heat flowing through a metal rod.

### The One-Way Street

Every individual collision between molecules is reversible: film it, play the film backward, and nothing looks wrong. Yet nobody has ever seen a glass of evenly tinted water gather itself back into a drop of ink. Why not?

The answer is counting. Ludwig Boltzmann defined the **entropy** of a state as:

$$S = k_B \ln \Omega$$

where $\Omega$ is the number of microscopic arrangements that look the same from the outside. There are very few ways to arrange the ink molecules so that they form a neat drop, and an astronomically larger number of ways to arrange them so that the water looks evenly tinted. A system that shuffles at random will almost certainly be found in the kind of state that has the most arrangements. That is the Second Law of Thermodynamics: entropy increases, because disorder is overwhelmingly more probable than order.

**REMEMBER:** The Second Law does not forbid going from disorder to order. It says that doing so is not free. Something has to supply information about where the molecules must go. Hold on to that sentence. It is the whole idea of this chapter.

---

## Lab 7.1: The Drunkard's Walk

**Objective:** Release a drop of "ink" (5,000 random walkers) at one point, watch it diffuse, and check the $\sqrt{t}$ law against the simulation.

```python
"""
Lab 7.1: The Drunkard's Walk
Brownian motion of an ink drop, and the law of diffusion
"""
import torch
import matplotlib.pyplot as plt

torch.manual_seed(0)

walkers, steps = 5000, 1000

# Every walker starts at the origin: a concentrated drop of ink
position = torch.zeros(walkers, 2)
snapshots = {}
mean_squared_distance = []

for t in range(1, steps + 1):
    # One molecular kick: a random step in x and y (standard deviation 1 on each axis)
    position = position + torch.randn(walkers, 2)
    mean_squared_distance.append((position ** 2).sum(dim=1).mean().item())
    if t in (10, 100, 1000):
        snapshots[t] = position.clone()

# Theory: <r^2> = 2 d D t. With unit steps in d = 2 dimensions, D = 1/2, so <r^2> = 2t.
print(f"{'Time t':<10} {'Measured <r^2>':<18} {'Theory 2t':<12} {'Typical distance':<16}")
print("-" * 58)
for t in (10, 100, 1000):
    msd = mean_squared_distance[t - 1]
    print(f"{t:<10} {msd:<18.1f} {2 * t:<12} {msd ** 0.5:<16.1f}")

# Visualization
fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
for ax, (t, cloud) in zip(axes[:3], snapshots.items()):
    ax.scatter(cloud[:, 0], cloud[:, 1], s=2, alpha=0.4, color='navy')
    ax.set_xlim(-100, 100)
    ax.set_ylim(-100, 100)
    ax.set_aspect('equal')
    ax.set_title(f'The ink cloud at t = {t}', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

times = range(1, steps + 1)
axes[3].plot(times, mean_squared_distance, 'b-', linewidth=2.5, label='Simulation')
axes[3].plot(times, [2 * t for t in times], 'r--', linewidth=2, label='Theory: 2t')
axes[3].set_xlabel('Time t (steps)', fontsize=11)
axes[3].set_ylabel('Mean squared distance', fontsize=11)
axes[3].set_title('The Law of Diffusion', fontsize=12, fontweight='bold')
axes[3].legend()
axes[3].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lab7_1_brownian_motion.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Output of Lab 7.1: The Drunkard's Walk](images/lab7_1_brownian_motion.png)

### Analyzing the Results

| Time $t$ | Measured $\langle r^2 \rangle$ | Theory $2t$ | Typical distance |
| --- | --- | --- | --- |
| 10 | 20.0 | 20 | 4.5 |
| 100 | 200.8 | 200 | 14.2 |
| 1000 | 1963.6 | 2000 | 44.3 |

1. **The Law Holds:** The measured values follow $2t$ to within 2%. The small gap is the sampling noise of using 5,000 walkers and not an infinite number.

2. **A Hundred Times Longer, Ten Times Farther:** From $t = 10$ to $t = 1000$ the time grows by a factor of 100 and the typical distance grows from 4.5 to 44.3, a factor of 10. Diffusion is quick over short distances and very slow over long ones.

3. **Order from Ignorance:** No walker knows the law. Each one takes independent random steps and has no memory of where it started. The smooth, predictable spreading of the cloud is a property of the crowd, not of any individual. That is statistical mechanics in one picture.

---

## The Thermodynamics of Data

Now replace the ink with an image.

Imagine you take a photograph of the Mona Lisa. This image has Low Entropy. It is highly ordered. The pixels are arranged in a specific, meaningful pattern. Of all the possible ways to fill a canvas with pixel values, almost none look like a painting.

Now, imagine you slowly add static (random Gaussian noise) to the image.

- $t=0$: Perfect Mona Lisa.
- $t=10$: Grainy Mona Lisa.
- $t=100$: Pure static. White noise. Maximum Entropy.

This transition from Order to Chaos is natural. It is the Second Law of Thermodynamics again: every pixel value is doing its own random walk, and the picture diffuses away just as the ink drop did. The universe wants to turn the Mona Lisa into static.

**The Generative Trick:** If we could train a Neural Network to learn exactly what "Noise" was added at each step, we could reverse time. We could start with a box of random static (Chaos) and mathematically subtract the noise, step by step, until we reveal a brand new Mona Lisa that never existed before.

The idea of building a generative model this way came directly from statistical physics (Sohl-Dickstein et al., 2015). Five years later, Ho, Jain, and Abbeel showed that it could produce images of very high quality, and the modern wave of image generators began.

---

## The Forward Process: Increasing Entropy ($q$)

We model the destruction of the image using a Markov Chain. Each step depends only on the previous step.

$$x_t = \sqrt{1 - \beta_t}\, x_{t-1} + \sqrt{\beta_t}\, \epsilon$$

- $x_t$: The image at time $t$.
- $\beta_t$ (Beta): The variance schedule (how much noise we add). Think of this as the "Temperature" of the system. High $\beta$ = High Heat = Fast destruction.
- $\epsilon$ (Epsilon): The actual noise (sampled from a standard Normal Distribution).

We systematically destroy the data until it is indistinguishable from the background radiation of the universe.

### Why the Square Roots?

A plain random walk spreads without limit, as Lab 7.1 showed. We do not want pixel values to wander off to infinity, so each step also shrinks the existing image slightly by the factor $\sqrt{1 - \beta_t}$. Variances of independent quantities add, so if $x_{t-1}$ has a variance of 1:

$$\text{Var}(x_t) = (1 - \beta_t) \cdot 1 + \beta_t \cdot 1 = 1$$

The total variance stays at 1 forever. The image fades out at exactly the rate the noise fades in. In physics this is a particle on a spring in a heat bath: the spring keeps pulling it back to the center while the molecular kicks keep pushing it around, and the two settle into a fixed-width Gaussian cloud.

### The Shortcut Through Time

To train the network we will need noisy images at random times $t$. Running the chain step by step would be slow. Fortunately the chain can be collapsed. Define $\alpha_t = 1 - \beta_t$ and apply the rule twice:

$$x_t = \sqrt{\alpha_t \alpha_{t-1}}\, x_{t-2} + \sqrt{\alpha_t (1 - \alpha_{t-1})}\, \epsilon_1 + \sqrt{1 - \alpha_t}\, \epsilon_2$$

The two noise terms are independent Gaussians, so they combine into a single Gaussian whose variance is the sum: $\alpha_t(1 - \alpha_{t-1}) + (1 - \alpha_t) = 1 - \alpha_t \alpha_{t-1}$. The pattern repeats all the way back to the clean image. Writing $\bar{\alpha}_t = \alpha_1 \alpha_2 \cdots \alpha_t$ for the cumulative product:

$$x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon$$

This one line is the entire forward process. $\sqrt{\bar{\alpha}_t}$ is the fraction of the original signal that survives to time $t$, and $\sqrt{1 - \bar{\alpha}_t}$ is the strength of the noise. Their squared ratio, $\bar{\alpha}_t / (1 - \bar{\alpha}_t)$, is the **signal-to-noise ratio**, the same quantity an engineer uses to judge a radio link.

---

## Lab 7.2: The Entropy Engine

**Objective:** Build the Forward Diffusion Process (the Noise Scheduler) and watch a simple image dissolve.

We will write a script that takes an image and destroys it using a linear variance schedule, the one used in the original paper: 1,000 steps with $\beta$ rising from 0.0001 to 0.02.

```python
"""
Lab 7.2: The Entropy Engine
The forward diffusion process: dissolving an image into noise
"""
import torch
import matplotlib.pyplot as plt

torch.manual_seed(0)

# 1. Define the Physics Constants (The Schedule)
# T is the total number of time steps (e.g., 1000 steps of destruction)
T = 1000

# Beta is our temperature schedule. We ramp it up linearly.
# This means we add a little noise at first, then more and more.
betas = torch.linspace(0.0001, 0.02, T)

# Pre-calculate alphas (Alpha = 1 - Beta)
# These constants help us jump to any point in time without a loop.
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)  # Cumulative product (alpha-bar)

def forward_diffusion(x_0, t):
    """
    Takes an original image x_0 and a time step t.
    Returns the noisy version x_t and the noise used.
    """
    # Get the specific alpha value for time t
    # We reshape it to allow broadcasting [Batch, 1, 1, 1]
    sqrt_alpha_hat = torch.sqrt(alphas_cumprod[t]).view(-1, 1, 1, 1)
    sqrt_one_minus_alpha_hat = torch.sqrt(1 - alphas_cumprod[t]).view(-1, 1, 1, 1)

    # Generate random noise (Epsilon) ~ Normal Distribution (0, 1)
    epsilon = torch.randn_like(x_0)

    # The Physics Formula: Signal + Noise
    # x_t = (Signal_Strength * x_0) + (Noise_Strength * epsilon)
    x_t = sqrt_alpha_hat * x_0 + sqrt_one_minus_alpha_hat * epsilon

    return x_t, epsilon

# 2. Simulation
# Create a dummy "Image" (3 color channels, 64x64 pixels)
# In reality, this would be your loaded JPEG.
x_0 = torch.zeros(1, 3, 64, 64)  # A black image
# Let's put a white square in the middle so we can see it dissolve
x_0[:, :, 20:44, 20:44] = 1.0

steps = [0, 100, 250, 500, 999]

# 3. The Instrument Panel: how much signal is left at each step?
print(f"{'Step t':<8} {'Signal strength':<17} {'Noise strength':<16} {'Signal-to-noise':<16}")
print("-" * 58)
for step in steps:
    a_bar = alphas_cumprod[step].item()
    print(f"{step:<8} {a_bar ** 0.5:<17.4f} {(1 - a_bar) ** 0.5:<16.4f} {a_bar / (1 - a_bar):<16.4f}")

# 4. Visualize the destruction
fig, axs = plt.subplots(1, 5, figsize=(15, 3.4))

for i, step in enumerate(steps):
    t_tensor = torch.tensor([step])
    x_t, noise = forward_diffusion(x_0, t_tensor)

    # Clip values to be visible as image (0 to 1)
    img_display = x_t[0].permute(1, 2, 0).clamp(0, 1).numpy()

    axs[i].imshow(img_display)
    axs[i].set_title(f"Time t={step}", fontsize=12, fontweight='bold')
    axs[i].axis("off")

plt.tight_layout()
plt.savefig('lab7_2_forward_diffusion.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Output of Lab 7.2: The Entropy Engine](images/lab7_2_forward_diffusion.png)

### Analyzing the Decay

The instrument panel shows how the balance shifts:

| Step $t$ | Signal strength | Noise strength | Signal-to-noise |
| --- | --- | --- | --- |
| 0 | 0.9999 | 0.0100 | 9997 |
| 100 | 0.9461 | 0.3238 | 8.54 |
| 250 | 0.7221 | 0.6918 | 1.09 |
| 500 | 0.2789 | 0.9603 | 0.084 |
| 999 | 0.0064 | 1.0000 | 0.00004 |

When you run this, you will see the crisp white square slowly get consumed by static.

- **At $t=0$:** Perfect square.
- **At $t=250$:** Signal and noise are almost equal partners. The square is still there, but it is fighting.
- **At $t=500$:** A ghostly shape in the mist. Only 28% of the signal strength remains.
- **At $t=999$:** Pure Gaussian noise. Less than 1% of the signal is left, and no instrument could recover the square from this single image.

Notice also that in every row the squares of the two strengths add up to 1. The total variance is conserved, as the algebra promised.

The AI's job is to look at the image at $t=999$ and guess what it looked like at $t=998$.

---

## The Reverse Process: Maxwell's Demon ($p$)

In 1867, physicist James Clerk Maxwell proposed a thought experiment: a tiny being controlling a door between two gas chambers, sorting fast molecules from slow ones. By opening the door only for the right molecules, it could make one chamber hot and the other cold, reversing entropy without doing any work. Lord Kelvin gave the creature its name: Maxwell's Demon.

In Generative AI, the denoising network is Maxwell's Demon.

The network (usually a **U-Net**, an hourglass-shaped CNN from Chapter 5 that squeezes the image down and expands it back, with shortcut connections between the two halves) takes a noisy image and the time $t$ as input and answers one question:

"What part of this image is the noise, and what part is the signal?"

It predicts the noise vector $\epsilon$. We then take the noisy image, subtract a fraction of that predicted noise, and move one step backward in time ($t \rightarrow t-1$).

### Training the Demon

Training is surprisingly simple, because the shortcut formula lets us manufacture unlimited examples with known answers.

1. Take a clean image $x_0$ from the training set.
2. Pick a random time $t$ and a random noise pattern $\epsilon$.
3. Use the shortcut to make the noisy image $x_t$.
4. Ask the network to guess the noise, and score the guess with the mean squared error from Chapter 1:

$$\mathcal{L} = \left\| \epsilon - \epsilon_\theta(x_t, t) \right\|^2$$

That is the whole training loop: a regression problem. The network $\epsilon_\theta$ never sees the instruction "draw a face." It only ever practices finding the noise.

### Running Time Backward

To generate, start from pure static $x_T$ and repeat this update from $t = T$ down to $t = 1$:

$$x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{\beta_t}{\sqrt{1 - \bar{\alpha}_t}}\, \epsilon_\theta(x_t, t) \right) + \sqrt{\beta_t}\, z$$

The first term removes a small part of the predicted noise and undoes the shrinking. The last term adds a little fresh random noise $z$ (it is left out at the final step). Adding noise while trying to remove it looks strange, but it is what keeps the result a fair sample from the whole range of possible images instead of an average of them.

**THEORY LAB: The Demon Is a Force Field.** Why should predicting noise be enough to create images? Imagine the probability of every possible image as a landscape, and define an energy $U(x) = -\log p(x)$, so that likely images sit in deep valleys, exactly as in Chapter 1. The force in this landscape is $F = -\nabla U = \nabla \log p(x)$, a vector that points toward more probable images. Statisticians call this vector the **score**. It turns out that the noise prediction is the score in disguise:

$$\nabla \log p(x_t) \approx -\frac{\epsilon_\theta(x_t, t)}{\sqrt{1 - \bar{\alpha}_t}}$$

So the reverse process is a particle rolling downhill in an energy landscape while being shaken by thermal noise. That is Chapter 1 with a heat bath, and physicists call it Langevin dynamics. The network has learned the shape of the landscape of natural images.

**WARNING:** Does the Demon break the Second Law? No, and neither does the network. Physicists resolved Maxwell's paradox by noticing that the demon must gather and erase information about every molecule, and erasing information has an unavoidable energy cost (Landauer's principle). The network pays in the same currency. Its knowledge of where the pixels should go was extracted from millions of training images at great expense: the first version of Stable Diffusion reports about 150,000 GPU-hours of training. The order in a generated image is not free. It was paid for in advance.

---

## Lab 7.3: Reversing Time

**Objective:** Train a complete diffusion model, forward process, denoising network and reverse sampler, and use it to turn pure noise into structured data.

Training an image model takes a GPU cluster. The physics, though, does not care how many dimensions the data has. So we shrink the problem: our "images" will have just two pixels, which lets us plot each one as a point on a plane. The dataset is a pair of interlocking crescents. A model that has learned it should be able to turn a shapeless Gaussian cloud into two crescents.

Because the data is two numbers and not a picture, a small MLP from Chapter 4 can play the role of the U-Net. It trains in under a minute on a laptop CPU.

```python
"""
Lab 7.3: Reversing Time
A complete diffusion model in two dimensions
"""
import math
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons

torch.manual_seed(0)

# 1. The Data: two interlocking crescents, scaled to zero mean and unit variance
def sample_data(n, seed=None):
    points, _ = make_moons(n_samples=n, noise=0.05, random_state=seed)
    x = torch.tensor(points, dtype=torch.float32)
    return (x - torch.tensor([0.5, 0.25])) / torch.tensor([0.87, 0.50])

# 2. The Schedule: 100 steps, enough to destroy a 2D shape completely
T = 100
betas = torch.linspace(1e-4, 0.1, T)
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)

# 3. The Demon: a network that looks at a noisy point and the time, and predicts the noise
class Denoiser(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 + 2, hidden), nn.ReLU(),     # Inputs: x, y, and two clock features
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 2))                    # Output: predicted noise in x and y

    def forward(self, x, t):
        # Tell the network what time it is, as a point on a half circle
        phase = t.float().unsqueeze(1) / T * math.pi
        return self.net(torch.cat([x, torch.sin(phase), torch.cos(phase)], dim=1))

model = Denoiser()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# 4. Training: manufacture noisy points with known noise, and practice finding it
print("Training the demon...")
for step in range(4000):
    x_0 = sample_data(512, seed=step)
    t = torch.randint(0, T, (512,))
    epsilon = torch.randn_like(x_0)

    # The shortcut through time
    signal = alphas_cumprod[t].sqrt().unsqueeze(1)
    noise = (1 - alphas_cumprod[t]).sqrt().unsqueeze(1)
    x_t = signal * x_0 + noise * epsilon

    loss = ((model(x_t, t) - epsilon) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 1000 == 0 or step == 3999:
        print(f"  Step {step:4d}: loss = {loss.item():.4f}")

# 5. Generation: start from pure noise and run time backward
@torch.no_grad()
def generate(n):
    x = torch.randn(n, 2)                    # Maximum entropy: a Gaussian cloud
    history = {T: x.clone()}
    for t in reversed(range(T)):
        predicted_noise = model(x, torch.full((n,), t))
        x = (x - betas[t] / (1 - alphas_cumprod[t]).sqrt() * predicted_noise) / alphas[t].sqrt()
        if t > 0:
            x = x + betas[t].sqrt() * torch.randn_like(x)   # A little fresh noise
        if t in (50, 20, 0):
            history[t] = x.clone()
    return x, history

generated, history = generate(2000)

# 6. How good is it? Average distance from each point to the nearest real data point
real = sample_data(2000, seed=10_000)
fresh_real = sample_data(2000, seed=20_000)

def distance_to_data(points):
    return torch.cdist(points, real).min(dim=1).values.mean().item()

print("\nAverage distance to the nearest real data point:")
print(f"  Pure noise:        {distance_to_data(torch.randn(2000, 2)):.3f}")
print(f"  Generated points:  {distance_to_data(generated):.3f}")
print(f"  Fresh real points: {distance_to_data(fresh_real):.3f}")

# Visualization
fig, axes = plt.subplots(1, 5, figsize=(20, 4.2))
panels = [(history[T], f'Reverse time t = {T} (pure noise)'), (history[50], 't = 50'),
          (history[20], 't = 20'), (history[0], 't = 0 (generated)'), (real, 'Real data')]
for ax, (points, title) in zip(axes, panels):
    color = 'darkgreen' if title == 'Real data' else 'navy'
    ax.scatter(points[:, 0], points[:, 1], s=3, alpha=0.5, color=color)
    ax.set_xlim(-3, 3)
    ax.set_ylim(-3, 3)
    ax.set_aspect('equal')
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lab7_3_reverse_diffusion.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Output of Lab 7.3: Reversing Time](images/lab7_3_reverse_diffusion.png)

### Analyzing the Results

```text
Average distance to the nearest real data point:
  Pure noise:        0.282
  Generated points:  0.034
  Fresh real points: 0.021
```

1. **Order from Chaos:** The left panel is a shapeless Gaussian cloud. The fourth panel, produced from it by 100 reverse steps, is two crescents. Compare it with the real data in the last panel.

2. **The Numbers Agree:** A point of pure noise lies on average 0.282 from the nearest real data point. A generated point lies 0.034 away, close to the 0.021 that separates fresh real points from each other. The demon is not perfect (a few strays sit between the crescents), but it has clearly learned the shape.

3. **Structure Returns Last:** At $t = 50$ the cloud is still shapeless, and at $t = 20$ there is only a hint of a tilt. Almost all the visible structure appears in the final steps. This mirrors the forward process, where fine structure was the first thing destroyed.

4. **The Loss Never Reaches Zero:** Training settles at a loss of about 0.3 and stays there. That is not a failure. At high noise levels many different clean points could have produced the same noisy point, so the noise cannot be identified exactly. The remaining loss is real, irreducible uncertainty.

5. **Nothing Was Copied:** The generated points are not training points. The network stores no data, only a rule for which direction to move at each location and time. Every run with a different random seed produces 2,000 new points on the same two crescents.

---

## Latent Diffusion: Compressing the Universe

Our toy had two dimensions. Working with real pixels ($512 \times 512 \times 3$) is computationally expensive. It requires massive energy.

To solve this, modern models (like Stable Diffusion) use Latent Space (Rombach et al., 2022).

They use an Autoencoder (VAE) to compress the image into a much smaller mathematical representation (a latent tensor) first.

- **Pixel Space:** $512 \times 512 \times 3 = 786,432$ dimensions.
- **Latent Space:** $64 \times 64 \times 4 = 16,384$ dimensions.

They perform the diffusion (creation and destruction) in this smaller, compressed universe, 48 times smaller than the pixel one, then decode the result back to pixels at the end. This is how you can run Stable Diffusion on a home gaming PC instead of a supercomputer.

### Steering with Words

So far the demon sculpts a random image. To get "a cat eating pizza," the text prompt is converted into vectors by a language model, and the denoising network consults those vectors at every step through the attention mechanism of Chapter 6. The network now predicts the noise given the prompt.

**THEORY LAB:** Guidance Scale (CFG).

When you prompt an AI, "A cat eating pizza," you are applying a Force to the diffusion process.

At each step the network is run twice: once with your prompt and once with an empty prompt. The difference between the two predictions is the direction in which the prompt is pushing. Classifier-free guidance (Ho and Salimans, 2022) exaggerates that push, in the form most software uses:

$$\hat{\epsilon} = \epsilon_{empty} + w \cdot \left( \epsilon_{prompt} - \epsilon_{empty} \right)$$

The Guidance Scale $w$ is the magnitude of this force. A value of 1 means "follow the prompt normally"; image generators commonly default to a value around 7.

- **Low Scale:** The model wanders freely. The cat might look like a cloud.
- **High Scale:** The model is forced strictly to adhere to the prompt. The cat is sharp, but the image might look "fried" or over-exposed if the force is too high.

---

## Exercises

### Exercise 7.1: The Square-Root Law
Using the law $\langle r^2 \rangle = 2 d D t$, how much longer does a drop of ink take to spread 10 times farther? Check your answer by reading the typical distances from the table printed in Lab 7.1.

### Exercise 7.2: The Point of No Return
For the schedule of Lab 7.2, find the first time step at which the signal-to-noise ratio falls below 1, meaning the image contains more noise than signal. Then find the first step at which less than 1% of the signal strength remains.

### Exercise 7.3: A Demon Without Dice
In the `generate` function of Lab 7.3, remove the line that adds fresh noise during the reverse process. Generate 2,000 points again. What happens to the crescents, and what does that tell you about the role of the fresh noise?

### Exercise 7.4: Guidance Arithmetic
At one pixel, the network predicts $\epsilon_{empty} = (0.2, -0.1)$ and $\epsilon_{prompt} = (0.5, 0.3)$. Calculate the guided prediction $\hat{\epsilon}$ for $w = 1$, $w = 3$, and $w = 7.5$. What does a large $w$ do to the size of the prediction?

### Exercise 7.5: A New Universe
Replace the `sample_data` function in Lab 7.3 with a distribution of your own design, for example points on a circle, or four separate blobs. Retrain and generate. Does the same demon architecture learn the new shape?

---

## Exercise Solutions

### Solution 7.1: The Square-Root Law

Distance grows as $\sqrt{t}$, so 10 times the distance needs $10^2 = 100$ times the time. The Lab 7.1 table agrees: the typical distance is about 4.5 at $t = 10$ and about 44 at $t = 1000$. This is why diffusion is fast over the width of a living cell and hopelessly slow over the length of a room, and why you stir your coffee.

### Solution 7.2: The Point of No Return

```python
import torch

T = 1000
betas = torch.linspace(0.0001, 0.02, T)
alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)

snr = alphas_cumprod / (1 - alphas_cumprod)
signal_strength = alphas_cumprod.sqrt()

step_snr = int((snr < 1).nonzero()[0])
step_signal = int((signal_strength < 0.01).nonzero()[0])

print(f"Signal-to-noise ratio first drops below 1 at step {step_snr}")
print(f"Signal strength first drops below 1% at step {step_signal}")
```

**Expected Result:**

```text
Signal-to-noise ratio first drops below 1 at step 259
Signal strength first drops below 1% at step 954
```

The image crosses into "more noise than signal" about a quarter of the way through the schedule. The remaining three quarters of the steps are spent grinding away the last traces.

### Solution 7.3: A Demon Without Dice

```python
import math
import torch
import torch.nn as nn
from sklearn.datasets import make_moons

torch.manual_seed(0)

def sample_data(n, seed=None):
    points, _ = make_moons(n_samples=n, noise=0.05, random_state=seed)
    x = torch.tensor(points, dtype=torch.float32)
    return (x - torch.tensor([0.5, 0.25])) / torch.tensor([0.87, 0.50])

T = 100
betas = torch.linspace(1e-4, 0.1, T)
alphas = 1.0 - betas
alphas_cumprod = torch.cumprod(alphas, dim=0)

class Denoiser(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 2))

    def forward(self, x, t):
        phase = t.float().unsqueeze(1) / T * math.pi
        return self.net(torch.cat([x, torch.sin(phase), torch.cos(phase)], dim=1))

model = Denoiser()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
for step in range(4000):
    x_0 = sample_data(512, seed=step)
    t = torch.randint(0, T, (512,))
    epsilon = torch.randn_like(x_0)
    x_t = alphas_cumprod[t].sqrt().unsqueeze(1) * x_0 + (1 - alphas_cumprod[t]).sqrt().unsqueeze(1) * epsilon
    loss = ((model(x_t, t) - epsilon) ** 2).mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

@torch.no_grad()
def generate(n, fresh_noise):
    x = torch.randn(n, 2)
    for t in reversed(range(T)):
        predicted_noise = model(x, torch.full((n,), t))
        x = (x - betas[t] / (1 - alphas_cumprod[t]).sqrt() * predicted_noise) / alphas[t].sqrt()
        if fresh_noise and t > 0:
            x = x + betas[t].sqrt() * torch.randn_like(x)
    return x

real = sample_data(2000, seed=10_000)
for fresh_noise in [True, False]:
    points = generate(2000, fresh_noise)
    spread = points.std(dim=0)
    distance = torch.cdist(points, real).min(dim=1).values.mean().item()
    print(f"Fresh noise = {str(fresh_noise):<5}  spread (x, y) = ({spread[0].item():.2f}, {spread[1].item():.2f})"
          f"  distance to data = {distance:.3f}")
```

**Expected Result:**

```text
Fresh noise = True   spread (x, y) = (1.03, 0.98)  distance to data = 0.034
Fresh noise = False  spread (x, y) = (0.44, 0.31)  distance to data = 0.040
```

(The script retrains the model first, so it takes about as long as the lab.) Without the dice, the generated points still land near the data, but the cloud has shrunk to less than half its proper width. The points crowd into the middle of the shape and the ends of the crescents are empty. At each step the network's best guess is an average over everything the clean point could be, and averages sit in the middle. The fresh noise is what spreads the samples back out over the full range of possibilities. A good generator needs both the demon and the dice.

### Solution 7.4: Guidance Arithmetic

The push of the prompt is $\epsilon_{prompt} - \epsilon_{empty} = (0.3, 0.4)$.

| $w$ | $\hat{\epsilon}$ | Length of $\hat{\epsilon}$ |
| --- | --- | --- |
| 1 | (0.5, 0.3) | 0.58 |
| 3 | (1.1, 1.1) | 1.56 |
| 7.5 | (2.45, 2.9) | 3.80 |

A large $w$ makes the prediction much longer than anything the network produced during training. A little of that sharpens the image. Too much pushes the pixel values to extremes, which is the "fried" look.

---

## Chapter Summary

In this chapter, you've learned:

1. **Diffusion Is a Random Walk:** Brownian motion spreads a drop of ink as $\sqrt{t}$, and the same mathematics spreads an image into noise.

2. **Entropy Explains the Arrow:** Noise is what almost all arrangements of pixels look like. Going from order to noise is free; going back requires information.

3. **The Forward Process Has a Shortcut:** $x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1 - \bar{\alpha}_t}\, \epsilon$ gives the noisy image at any time in one line, with the total variance held constant.

4. **The Network Is a Trained Demon:** It learns one skill, predicting the noise in a noisy image, by ordinary regression. Predicting noise is equivalent to knowing the force that points toward likely images.

5. **Generation Is Time Run Backward:** Starting from static and repeatedly removing predicted noise turned a Gaussian cloud into two crescents in our lab, and turns static into photographs in the real systems, which work in a compressed latent space and steer with a guidance force.

**REMEMBER:** A diffusion model does not store images and does not retrieve them. It stores a force field over the space of all possible images, learned from data, and every new image is a new trajectory through that field.

---

## Looking Ahead

We have mastered images (Matter). Now we must master Language (Information).

In **Chapter 8**, we will look at Large Language Models (LLMs) and model them not as grammar machines, but as statistical distributions of probability. The central formula will be one we have already met twice, in the attention weights of Chapter 6 and in the entropy of this chapter: the Boltzmann distribution.

---

[Previous: Part III](10-part-3-statistical-mechanics.md) | [Contents](SUMMARY.md) | [Next: Chapter 8](12-chapter-8.md)
