# Chapter 5: Vision and Optics: Convolutional Neural Networks (CNNs)

## In This Chapter
- Why standard networks are blind to shapes
- The Physics of Images: Tensors and Photons
- The Convolution Operation: Scanning with Lenses
- Stride, padding, and the geometry of the scan
- Symmetry: why one lens is enough for the whole image
- Max Pooling: coarse-graining the picture
- Lab: Building an Optical Bench in PyTorch
- Lab: Training an eye and testing it in a shifted world

---

## Why the MLP Is Blind

In Chapter 4, we built a Multi-Layer Perceptron (MLP). It was great at logic (XOR), but if you showed it a picture of a cat, it would struggle.

Why? Because an MLP flattens the world. If you feed a $28 \times 28$ pixel image into an MLP, you have to crush it into a single line of 784 numbers. This destroys all spatial relationships. The network no longer knows that Pixel A is next to Pixel B. It loses the concept of "up," "down," and "shape."

Here is a test that makes the blindness concrete. Take every image in a dataset and scramble its pixels using the same fixed shuffle, so that each picture looks like television static to you. Train an MLP on the scrambled images. It learns almost exactly as well as it did on the originals, because to an MLP every input is simply "input number 417," with no neighbors. You will run this experiment in Exercise 5.4. A system that cannot tell a picture from its scrambled version is not really seeing.

There is also a cost problem. Connecting 784 pixels to just 128 hidden neurons takes 100,352 weights. A modest $1000 \times 1000$ color photograph has three million input values, and the same hidden layer would need 384 million weights before it has learned anything.

To fix this, we need a new architecture that respects the geometry of space. We need Convolutional Neural Networks (CNNs).

---

## The Physics of Images

To a computer, an image is not a picture; it is a Tensor. A tensor is just a multi-dimensional array of numbers. Each number is the brightness recorded at one sensor site: a count of the photons that landed there.

- **Height ($H$):** Vertical spatial dimension.
- **Width ($W$):** Horizontal spatial dimension.
- **Channels ($C$):** The spectrum of light.
  - Grayscale = 1 Channel (Intensity)
  - RGB = 3 Channels (Red, Green, Blue)

So, a standard color photo is a block of numbers with dimensions $C \times H \times W$. PyTorch adds one more dimension at the front for the batch, so a stack of 32 color photos of size $64 \times 64$ has the shape `[32, 3, 64, 64]`.

**REMEMBER:** PyTorch image tensors are ordered `[Batch, Channels, Height, Width]`. Most shape errors in vision code come from forgetting one of these four.

---

## The Convolution: The Sliding Lens

Imagine you are searching for a specific pattern (say, a vertical edge) in a dark room using a flashlight. You don't look at the whole room at once. You sweep the flashlight from top-left to bottom-right.

This sweeping motion is Convolution.

The "flashlight" is called a Kernel or Filter. It is a small matrix (usually $3 \times 3$ or $5 \times 5$) containing weights.

**The Math of the Scan:**

1. Place the $3 \times 3$ Kernel over a $3 \times 3$ patch of the image.
2. Multiply the pixels by the kernel weights (element-wise).
3. Sum them up to get a single number.
4. Slide the Kernel one step to the right (Stride) and repeat.

Written as an equation, the output at position $(i, j)$ for an image $I$ and a kernel $K$ is:

$$O(i, j) = \sum_{m} \sum_{n} I(i + m,\ j + n)\, K(m, n) + b$$

That is the weighted sum of Chapter 2 again. A convolution is a single neuron, with its weights $K$ and bias $b$, applied to one small patch at a time and carried across the whole image.

### A Worked Patch

Take this kernel:

```text
K = [ 1  0  -1 ]
    [ 1  0  -1 ]
    [ 1  0  -1 ]
```

Place it on a patch where the left two columns are dark (0) and the right column is bright (1). Each row contributes $0 \cdot 1 + 0 \cdot 0 + 1 \cdot (-1) = -1$, so the output is $-3$. Now place it on a patch that is uniformly bright. Each row contributes $1 + 0 - 1 = 0$, so the output is $0$. The kernel ignores flat regions and responds only where brightness changes from left to right. It is a finite-difference derivative of the intensity field, and it is a vertical edge detector.

**THEORY LAB:** Convolution is not an invention of computer science. It is how every optical instrument works. No lens focuses a point of light to a perfect point; it smears it into a small pattern called the Point Spread Function (PSF). The image a telescope records is the true scene convolved with the telescope's PSF. A kernel is a PSF that we get to design, or better, to learn.

Think of the Kernel as an Interference Pattern. The output is a dot product between the kernel and the patch, and a dot product is largest when the two patterns line up. If the image patch matches the pattern on the Kernel, the signal amplifies (Constructive Interference). If they don't match, the signal cancels out. Radar engineers call this a matched filter.

- A "Vertical Edge" kernel will light up only when it passes over a vertical edge.
- An "Eye Detector" kernel, built from many simpler kernels in earlier layers, will light up only when it passes over an eye.

**TIP:** Strictly speaking, the equation above is called cross-correlation. A mathematician's convolution flips the kernel first. Deep learning libraries skip the flip, and since the kernel weights are learned anyway, the network simply learns the flipped version. Everyone calls the operation convolution.

---

## Lab 5.1: Grinding a Lens by Hand

**Objective:** Apply hand-written kernels to a simple image, read the output, and test the symmetry that makes convolution special.

Before we let gradient descent design our lenses, let's grind two ourselves.

```python
"""
Lab 5.1: Grinding a Lens by Hand
Edge detection with hand-written kernels, and a test of translation symmetry
"""
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

# 1. The Scene: a bright square on a dark background
# Shape: [Batch=1, Channels=1, Height=16, Width=16]
image = torch.zeros(1, 1, 16, 16)
image[:, :, 4:12, 4:12] = 1.0

# 2. The Lenses (Kernels), written by hand
# Shape: [Out_Channels=1, In_Channels=1, Height=3, Width=3]
vertical_edge = torch.tensor([[1.0, 0.0, -1.0],
                              [1.0, 0.0, -1.0],
                              [1.0, 0.0, -1.0]]).view(1, 1, 3, 3)
horizontal_edge = vertical_edge.transpose(2, 3)   # Rotate the lens by 90 degrees

# 3. The Scan
# padding=1 adds a border of zeros so the output keeps the 16x16 size
v_map = F.conv2d(image, vertical_edge, padding=1)
h_map = F.conv2d(image, horizontal_edge, padding=1)

# Read one row through the middle of the square
print("Image row 8:         ", [int(v) for v in image[0, 0, 8].tolist()])
print("Vertical-edge row 8: ", [int(v) for v in v_map[0, 0, 8].tolist()])

# 4. The Symmetry Test
# Move the square 3 pixels right and 2 pixels down, then scan again.
shifted_image = torch.roll(image, shifts=(2, 3), dims=(2, 3))
map_of_shifted = F.conv2d(shifted_image, vertical_edge, padding=1)
shifted_map = torch.roll(v_map, shifts=(2, 3), dims=(2, 3))

print("\nScan of the shifted image == shifted scan of the original image?")
print(torch.allclose(map_of_shifted, shifted_map))

# 5. Visualization
fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
panels = [
    (image, 'The Scene', 'gray'),
    (v_map, 'Vertical-Edge Lens', 'RdBu'),
    (h_map, 'Horizontal-Edge Lens', 'RdBu'),
    (map_of_shifted, 'Vertical-Edge Lens, Shifted Scene', 'RdBu'),
]
for ax, (tensor, title, cmap) in zip(axes, panels):
    limits = dict(vmin=-3, vmax=3) if cmap == 'RdBu' else {}
    picture = ax.imshow(tensor[0, 0].numpy(), cmap=cmap, **limits)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.axis('off')
    plt.colorbar(picture, ax=ax, fraction=0.046)

plt.tight_layout()
plt.savefig('lab5_1_edge_detection.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Output of Lab 5.1: Grinding a Lens by Hand](images/lab5_1_edge_detection.png)

### Analyzing the Results

The script prints one row of the image and the same row of the vertical-edge map:

```text
Image row 8:          [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]
Vertical-edge row 8:  [0, 0, 0, -3, -3, 0, 0, 0, 0, 0, 0, 3, 3, 0, 0, 0]
```

1. **Flat Regions Vanish:** Inside the square and outside it, the output is 0. The lens responds only to change.

2. **The Sign Carries the Direction:** The left edge (dark to bright) gives -3 and the right edge (bright to dark) gives +3. Each edge appears in two neighboring columns because the 3-pixel-wide lens straddles the boundary from two positions.

3. **Each Lens Asks One Question:** The vertical-edge lens is blind to the top and bottom of the square. The horizontal-edge lens sees only those. A real CNN layer carries many kernels because one question is never enough.

4. **The Symmetry Holds:** The final check prints `True`. Scanning the shifted scene gives exactly the shifted version of the original scan. Nothing about the lens had to change when the object moved.

---

## The Geometry of the Scan

Three settings control how the lens moves, and together they fix the size of the output.

- **Kernel size ($K$):** The width of the lens.
- **Stride ($S$):** How many pixels the lens jumps between measurements. A stride of 2 skips every other position and halves the output.
- **Padding ($P$):** A border of zeros added around the image so the lens can be centered on edge pixels.

For an input of width $N$, the output width is:

$$O = \left\lfloor \frac{N + 2P - K}{S} \right\rfloor + 1$$

| Input $N$ | Kernel $K$ | Padding $P$ | Stride $S$ | Output $O$ |
| --- | --- | --- | --- | --- |
| 28 | 3 | 0 | 1 | 26 |
| 28 | 3 | 1 | 1 | 28 |
| 28 | 5 | 2 | 1 | 28 |
| 28 | 2 | 0 | 2 | 14 |
| 32 | 5 | 0 | 1 | 28 |

The second and third rows show the common trick: with a stride of 1, a padding of $(K - 1)/2$ keeps the size unchanged.

### The Receptive Field

A single $3 \times 3$ kernel sees a $3 \times 3$ patch. Stack a second $3 \times 3$ layer on top and each of its outputs depends on a $5 \times 5$ patch of the original image, because each of its nine inputs already summarizes a $3 \times 3$ neighborhood. This region is the neuron's **receptive field**, a term borrowed directly from the neuroscience of the retina. Depth widens the field of view: early layers see edges, later layers see whole objects, with no kernel ever being larger than a few pixels.

---

## Symmetry: Why One Lens Is Enough

A major property of physics is symmetry. If I drop a ball in my kitchen, it falls down. If I drop it on the other side of the planet, it falls down. The laws of physics are the same at every location. Physicists call this translation symmetry.

Images have the same property. A vertical edge is a vertical edge whether it appears in the top-left corner or the bottom-right corner. So there is no reason to learn a separate edge detector for every position. A CNN learns one kernel and reuses it everywhere. This is called **weight sharing**, and it has two consequences.

**1. Far fewer parameters.** A convolutional layer with $C_{in}$ input channels, $C_{out}$ output channels, and a $K \times K$ kernel has:

$$\text{parameters} = C_{out} \times (C_{in} \times K \times K + 1)$$

The image size does not appear in this formula. Eight $3 \times 3$ kernels on a grayscale image cost $8 \times (1 \times 9 + 1) = 80$ parameters, whether the image is $28 \times 28$ or $4000 \times 4000$.

**2. Equivariance.** If the input shifts, the output shifts by the same amount. Lab 5.1 tests this directly. In symbols, with $T$ for a shift and $f$ for the convolution:

$$f(T x) = T f(x)$$

**WARNING:** Equivariance is not the same as invariance. Equivariant means "the feature map moves when the object moves." Invariant means "the answer does not change when the object moves," which is what we want from a classifier. A convolution gives you the first for free. The second depends on what you do with the feature map afterwards, and Lab 5.3 shows how much that choice matters.

---

## Pooling: Coarse-Graining the Picture

After convolution, we have a map of where the features are. But this map is still big and noisy. We need to compress it and keep only the most important signals.

We use Max Pooling.

We take a $2 \times 2$ window and look at the four values inside. We pick the maximum value and throw the other three away.

- **Physics:** This is coarse-graining, the same move a physicist makes when describing a gas by its pressure instead of tracking every molecule. We give up fine detail on purpose. Each pooled value answers the question "was this feature present anywhere in this small block?" and forgets exactly where.
- **Result:** The map shrinks by half in height and width ($H/2, W/2$). Three quarters of the numbers are discarded, the next layer runs four times faster, and the network becomes less sensitive to tiny shifts of the input.

---

## Lab 5.2: The Shape Inspector

**Objective:** Build a complete CNN, follow a tensor through it layer by layer, and count where the parameters live.

Constructing a CNN requires careful management of dimensions. If you try to push a square peg into a round hole (mismatched tensor shapes), PyTorch will raise an error.

Let's build a CNN that simulates a simple visual pathway.

```python
"""
Lab 5.2: The Shape Inspector
Following a tensor through a small CNN and counting its parameters
"""
import torch
import torch.nn as nn

# 1. The Optical Bench (The Model)
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()

        # Layer 1: The Retina
        # We take 1 input channel (Grayscale) and output 8 Feature Maps.
        # Kernel size 3x3 acts as our lens.
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=8, kernel_size=3, padding=1)
        self.relu = nn.ReLU()  # The activation (allows light to pass or blocks it)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)  # Downsample by half

        # Layer 2: Visual Cortex V1
        # Input is now 8 channels (from prev layer). We expand to 16 feature maps.
        self.conv2 = nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding=1)

        # Layer 3: Decision Making (Fully Connected)
        # We must FLATTEN the 3D tensor into a 1D vector to feed the final classifier.
        # We need to calculate the size: 16 channels * H * W.
        # If input is 28x28 -> pool -> 14x14 -> pool -> 7x7.
        self.fc = nn.Linear(16 * 7 * 7, 10)  # 10 Output classes (e.g., digits 0-9)

    def forward(self, x, verbose=False):
        def report(stage, tensor):
            if verbose:
                print(f"  {stage:<22} {str(list(tensor.shape)):<20}")

        report("Input", x)

        # Pass through Layer 1
        x = self.relu(self.conv1(x))
        report("After conv1 + ReLU", x)
        x = self.pool(x)  # Image size drops from 28->14
        report("After pool", x)

        # Pass through Layer 2
        x = self.relu(self.conv2(x))
        report("After conv2 + ReLU", x)
        x = self.pool(x)  # Image size drops from 14->7
        report("After pool", x)

        # Flatten: Reshape 3D block (16, 7, 7) to 1D line (784)
        x = x.view(x.size(0), -1)
        report("After flatten", x)

        # Classification
        x = self.fc(x)
        report("Output (logits)", x)
        return x

# 2. Run a Photon Simulation
model = SimpleCNN()

# Create a dummy image: Batch Size 1, 1 Channel, 28x28 Pixels
dummy_image = torch.randn(1, 1, 28, 28)

print("Tracing the optical path:")
output = model(dummy_image, verbose=True)
# Output should be [1, 10] -> Raw scores (logits) for 10 classes

# 3. Count the degrees of freedom, layer by layer
print("\nParameters per layer:")
total = 0
for name, layer in [("conv1", model.conv1), ("conv2", model.conv2), ("fc", model.fc)]:
    count = sum(p.numel() for p in layer.parameters())
    total += count
    print(f"  {name:<6} {count:>6}")
print(f"  {'total':<6} {total:>6}")

# For comparison: the small MLP digit classifier from Chapter 4 (784 -> 128 -> 10)
mlp = nn.Sequential(nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
print(f"\nMLP 784 -> 128 -> 10: {sum(p.numel() for p in mlp.parameters())} parameters")
```

### Analyzing the Optical Path

- **Input:** A $28 \times 28$ grid of intensity values.
- **Conv1:** Scans the grid, creating 8 "maps" of features (edges, corners).
- **Pool1:** Shrinks the maps to $14 \times 14$ to save processing power.
- **Conv2:** Scans the simpler maps to find complex combinations (shapes, loops).
- **Pool2:** Shrinks to $7 \times 7$.
- **FC:** Looks at the combination of shapes and decides "That is the number 5."

Two patterns in the printout are worth remembering.

1. **Space Shrinks, Channels Grow:** The spatial size goes 28, 14, 7 while the channel count goes 1, 8, 16. The network trades "where" for "what": fewer positions, more kinds of feature at each one.

2. **The Lenses Are Almost Free:** The whole network has 9,098 parameters, about eleven times fewer than the 101,770 of the small MLP. Of those, 7,850 (86%) sit in the final fully connected layer. The two convolutional layers together cost only 1,248.

---

## Lab 5.3: Training the Eye

**Objective:** Train an MLP and two CNNs on real handwritten digits, then move the digits and see which networks still recognize them.

We use the handwritten digits dataset that ships with scikit-learn: 1,797 images of $8 \times 8$ pixels. We place each digit in the middle of a $12 \times 12$ canvas so there is room to shift it later. All three networks train only on centered digits. Then we test them on digits moved by one or two pixels.

The three observers are:

- **MLP:** Flattens the image, as in Chapter 4.
- **CNN + Flatten:** The design of Lab 5.2. Convolution and pooling, then a fully connected layer that reads the feature maps position by position.
- **Symmetric CNN:** Convolutions with no downsampling, then a **global max pool** that keeps one number per feature map: the strongest response anywhere in the image. Position is discarded on purpose.

```python
"""
Lab 5.3: Training the Eye
An MLP and two CNNs learn centered digits, then face a shifted world
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# 1. The Data: 1,797 handwritten digits, 8x8 pixels, intensities 0 to 16
digits = load_digits()
X = torch.tensor(digits.images, dtype=torch.float32) / 16.0
y = torch.tensor(digits.target)

# Place each digit in the middle of a 12x12 canvas, then add the channel dimension
X = F.pad(X, (2, 2, 2, 2)).unsqueeze(1)   # Shape: [1797, 1, 12, 12]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y)

# 2. The Three Observers
def make_mlp():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(144, 64), nn.ReLU(),
        nn.Linear(64, 10))

def make_cnn_flatten():
    return nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),    # 12x12 -> 6x6
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 6x6 -> 3x3
        nn.Flatten(),
        nn.Linear(16 * 3 * 3, 10))

def make_symmetric_cnn():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
        nn.AdaptiveMaxPool2d(1),    # Global max pool: one number per feature map
        nn.Flatten(),
        nn.Linear(32, 10))

def train(model, epochs=30):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for epoch in range(epochs):
        order = torch.randperm(len(X_train))
        for start in range(0, len(X_train), 64):       # Mini-batches of 64 images
            batch = order[start:start + 64]
            optimizer.zero_grad()
            loss = F.cross_entropy(model(X_train[batch]), y_train[batch])
            loss.backward()
            optimizer.step()

def accuracy(model, images, labels):
    with torch.no_grad():
        return (model(images).argmax(dim=1) == labels).float().mean().item()

def shift(images, dx, dy):
    """Move every image dx pixels right and dy pixels down."""
    return torch.roll(images, shifts=(dy, dx), dims=(2, 3))

# 3. Train on centered digits, test on shifted ones
tests = {'Centered': (0, 0), 'Right 1 px': (1, 0), 'Right 2 px': (2, 0), 'Diagonal 1 px': (1, 1)}
observers = {'MLP': make_mlp, 'CNN + Flatten': make_cnn_flatten, 'Symmetric CNN': make_symmetric_cnn}
results = {}

print(f"{'Model':<16} {'Params':<8} " + " ".join(f"{name:<14}" for name in tests))
print("-" * 84)
for name, make_model in observers.items():
    torch.manual_seed(0)
    model = make_model()
    train(model)
    n_params = sum(p.numel() for p in model.parameters())
    results[name] = [accuracy(model, shift(X_test, dx, dy), y_test) for dx, dy in tests.values()]
    print(f"{name:<16} {n_params:<8} " + " ".join(f"{a:<14.3f}" for a in results[name]))

# 4. Visualization
fig, axes = plt.subplots(1, 2, figsize=(15, 5), gridspec_kw={'width_ratios': [1, 2]})

# What a shift looks like
sample = X_test[0:1]
strip = torch.cat([shift(sample, dx, dy)[0, 0] for dx, dy in tests.values()], dim=1)
axes[0].imshow(strip.numpy(), cmap='gray')
axes[0].set_title('One Digit: Centered, Right 1, Right 2, Diagonal', fontsize=10, fontweight='bold')
axes[0].axis('off')

# Accuracy of each observer on each test
bar_width = 0.25
for i, (name, accs) in enumerate(results.items()):
    positions = [j + i * bar_width for j in range(len(tests))]
    axes[1].bar(positions, accs, width=bar_width, label=name)
axes[1].axhline(y=0.1, color='black', linestyle='--', alpha=0.6, label='Random guess (10%)')
axes[1].set_xticks([j + bar_width for j in range(len(tests))])
axes[1].set_xticklabels(tests.keys())
axes[1].set_ylabel('Test accuracy', fontsize=11)
axes[1].set_title('Trained on Centered Digits, Tested on Shifted Digits', fontsize=12, fontweight='bold')
axes[1].set_ylim(0, 1.25)
axes[1].legend(loc='upper center', ncol=4, fontsize=9)
axes[1].grid(True, axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('lab5_3_translation_test.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Output of Lab 5.3: Training the Eye](images/lab5_3_translation_test.png)

### Analyzing the Results

| Model | Parameters | Centered | Right 1 px | Right 2 px | Diagonal 1 px |
| --- | --- | --- | --- | --- | --- |
| MLP | 9,930 | 97.8% | 52.2% | 14.9% | 11.1% |
| CNN + Flatten | 2,698 | 98.2% | 60.9% | 29.8% | 21.3% |
| Symmetric CNN | 5,130 | 98.7% | 98.7% | 98.7% | 99.1% |

1. **On Familiar Ground, Everyone Passes:** All three reach about 98% on centered digits. The CNNs get there with a fraction of the MLP's parameters.

2. **The MLP Collapses:** A shift of a single pixel costs it almost half its accuracy. At two pixels it scores 14.9%, barely above the 10% of random guessing. It never learned shapes. It learned which pixels tend to be bright.

3. **The Surprise: So Does the Classic CNN:** The CNN with a flatten layer does only a little better. Its kernels are equivariant and its feature maps shift exactly as they should. But the final fully connected layer reads those maps position by position, just like an MLP. It learned "a loop in the upper cells means 9," and a shifted loop lands in the wrong cells. Convolution did its job; the readout threw the symmetry away.

4. **The Symmetric CNN Does Not Notice:** Its accuracy is the same wherever the digit sits. The global max pool asks only "did this feature fire anywhere?", so position is discarded by construction. It was never shown a shifted digit and did not need to be. The small wobble on the diagonal test comes from the canvas border, where the zero padding breaks the symmetry slightly.

**TIP:** Real vision networks use both ideas. Pooling and strides in the middle keep the computation small, and most modern architectures end with a global pooling layer instead of a large flatten layer. For the symmetries the architecture does not guarantee (rotation, scale, lighting), engineers use **data augmentation**: training on randomly shifted, flipped, and rescaled copies of each image, so the network learns the invariance from examples.

---

## From Cat Brains to ImageNet

The CNN is one of the clearest cases of biology handing a blueprint to engineering.

- **1962:** David Hubel and Torsten Wiesel record from single neurons in a cat's visual cortex. They find "simple cells" that fire for an edge at one orientation and one position, and "complex cells" that fire for the same edge over a wider area. That is a kernel followed by a pool.
- **1980:** Kunihiko Fukushima builds the Neocognitron, a network of alternating simple-cell and complex-cell layers.
- **1998:** Yann LeCun and colleagues train a convolutional network, LeNet-5, with backpropagation to read handwritten digits.
- **2012:** Krizhevsky, Sutskever, and Hinton train a deep CNN on GPUs and win the ImageNet competition with a top-5 error of 15.3%, against 26.2% for the runner-up. The modern deep learning era starts here.

When researchers later looked inside trained CNNs (Zeiler and Fergus, 2013), they found the hierarchy Hubel and Wiesel would have predicted: first-layer kernels respond to edges and color blobs, middle layers to corners and textures, deep layers to object parts.

**Why This Matters in Production:** You will rarely train a vision model from zero. The edge and texture detectors in the early layers of a network trained on millions of photographs are useful for almost any image task, so the standard practice is to download a pre-trained network and retrain only its last layers on your own data. This is called transfer learning, and it works because of the hierarchy described above.

---

## Exercises

### Exercise 5.1: The Math of Shapes
If you have an input image of $32 \times 32$ and you apply a `kernel_size=5` with `stride=1` and no padding, what is the output size? What if you change the stride to 2? Check both answers with `nn.Conv2d` and a dummy tensor.

### Exercise 5.2: Color Vision
Change the code of Lab 5.2 to accept color images. You need to change `in_channels` in `conv1` from 1 to 3 and the dummy image to `torch.randn(1, 3, 28, 28)`. How many parameters does `conv1` have now, and why?

### Exercise 5.3: More Lenses
In Lab 5.1, add two more hand-written kernels: a blur (every weight equal to 1/9) and a sharpen kernel (5 in the center, -1 directly above, below, left, and right, 0 in the corners). Apply them to the square. What does each do to the edges?

### Exercise 5.4: Scrambled Vision
Using the data and the models of Lab 5.3, shuffle the 144 pixels of every image with one fixed random permutation (the same one for training and test images). Train the MLP and the Symmetric CNN on the scrambled images. Which network cares, and why?

### Exercise 5.5: Field of View
In Lab 5.2, how large is the patch of the original $28 \times 28$ image that influences a single value in the final $7 \times 7$ feature map? (Hint: work forward through conv1, pool, conv2, pool, and track how many input pixels each step adds.)

---

## Exercise Solutions

### Solution 5.1: The Math of Shapes

With stride 1: $(32 + 0 - 5)/1 + 1 = 28$. With stride 2: $\lfloor 27/2 \rfloor + 1 = 14$.

```python
import torch
import torch.nn as nn

x = torch.randn(1, 1, 32, 32)
for stride in [1, 2]:
    conv = nn.Conv2d(1, 1, kernel_size=5, stride=stride)
    print(f"stride={stride}: output shape {list(conv(x).shape)}")
```

**Expected Result:** `[1, 1, 28, 28]` for stride 1 and `[1, 1, 14, 14]` for stride 2.

### Solution 5.4: Scrambled Vision

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()
X = torch.tensor(digits.images, dtype=torch.float32) / 16.0
y = torch.tensor(digits.target)
X = F.pad(X, (2, 2, 2, 2)).unsqueeze(1)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y)

# One fixed shuffle of the 144 pixel positions, applied to every image
torch.manual_seed(0)
pixel_order = torch.randperm(144)

def scramble(images):
    return images.flatten(1)[:, pixel_order].view(-1, 1, 12, 12)

def make_mlp():
    return nn.Sequential(nn.Flatten(), nn.Linear(144, 64), nn.ReLU(), nn.Linear(64, 10))

def make_symmetric_cnn():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
        nn.AdaptiveMaxPool2d(1), nn.Flatten(), nn.Linear(32, 10))

def train_and_test(make_model, train_images, test_images):
    torch.manual_seed(0)
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for epoch in range(30):
        order = torch.randperm(len(train_images))
        for start in range(0, len(train_images), 64):
            batch = order[start:start + 64]
            optimizer.zero_grad()
            loss = F.cross_entropy(model(train_images[batch]), y_train[batch])
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        return (model(test_images).argmax(dim=1) == y_test).float().mean().item()

print(f"{'Model':<16} {'Original':<10} {'Scrambled':<10}")
for name, make_model in [('MLP', make_mlp), ('Symmetric CNN', make_symmetric_cnn)]:
    original = train_and_test(make_model, X_train, X_test)
    scrambled = train_and_test(make_model, scramble(X_train), scramble(X_test))
    print(f"{name:<16} {original:<10.3f} {scrambled:<10.3f}")
```

**Expected Result:** | Model | Original | Scrambled |
| --- | --- | --- |
| MLP | 97.8% | 97.3% |
| Symmetric CNN | 98.7% | 94.9% |

The MLP barely notices: the half-point difference is ordinary run-to-run noise. It never used the arrangement of the pixels, so nothing was lost when the arrangement was destroyed. The CNN's error rate roughly quadruples, from 1.3% to 5.1%. Its $3 \times 3$ kernels assume that neighboring pixels belong together, and after scrambling, the neighbors are strangers. The CNN's advantage comes entirely from an assumption about the structure of images. Remove the structure and the advantage goes with it.

### Solution 5.5: Field of View

Track the receptive field $r$ and the spacing $j$ between neighboring outputs, measured in input pixels. Each layer with kernel $k$ and stride $s$ updates them as $r \leftarrow r + (k - 1) \times j$ and then $j \leftarrow j \times s$.

| Step | Kernel | Stride | Receptive field $r$ | Spacing $j$ |
| --- | --- | --- | --- | --- |
| Input | | | 1 | 1 |
| conv1 | 3 | 1 | 3 | 1 |
| pool | 2 | 2 | 4 | 2 |
| conv2 | 3 | 1 | 8 | 2 |
| pool | 2 | 2 | 10 | 4 |

Each value in the final $7 \times 7$ map depends on a $10 \times 10$ patch of the input: more than a tenth of the whole image, seen through kernels no larger than $3 \times 3$.

---

## Chapter Summary

In this chapter, you've learned:

1. **MLPs Are Blind to Geometry:** Flattening an image throws away the information about which pixels are neighbors, and costs a weight for every pixel.

2. **A Kernel Is a Learned Lens:** Convolution slides a small set of weights across the image and reports how well each patch matches. It is the same operation that describes blurring in a telescope.

3. **Symmetry Buys Efficiency:** Because the same kernel is used everywhere, the parameter count does not depend on the image size, and a shifted input gives a shifted output (equivariance).

4. **Pooling Is Coarse-Graining:** It trades positional detail for a smaller, faster, more shift-tolerant representation.

5. **Invariance Is a Design Choice:** Convolution alone does not make a classifier ignore position. How the feature maps are read out decides that, as the shifted-digit experiment showed.

**REMEMBER:** Build the symmetries of the problem into the architecture and the network does not have to learn them from data. This is the single most successful idea in deep learning, and we are about to use it again.

---

## Looking Ahead

We have given our networks eyes. But an image is a snapshot: everything in it exists at once. Language, music, and sensor readings arrive in order, and their meaning depends on that order. In **Chapter 6**, we move from space to time. We will build networks with memory, discover why that memory fades, and then meet the architecture that replaced them: the Transformer.

---

[Previous: Chapter 4](07-chapter-4.md) | [Contents](SUMMARY.md) | [Next: Chapter 6](09-chapter-6.md)
