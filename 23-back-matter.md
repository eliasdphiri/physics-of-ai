# BACK MATTER

## Appendix A: Glossary of Terms (The Translation Layer)

A quick reference guide translating AI jargon into Physics concepts.

| AI Term | Physics Analogy | Definition |
| --- | --- | --- |
| Model Weights | Mass / Permeability | The internal parameters that determine how input "forces" are processed. |
| Loss Function | Potential Energy | A measure of error. The system always seeks to minimize this value. |
| Gradient Descent | Gravity | The force that pulls the weights toward the bottom of the energy landscape. |
| Learning Rate | Step Size / Viscosity | How far the system moves in response to a force. |
| Epoch | Time Cycle | One full pass of the entire dataset through the system. |
| Batch Size | Sample Mass | How many data points are processed at once before updating the system. |
| Temperature | Thermodynamic Temp ($T$) | A parameter controlling the randomness (entropy) of the output distribution. |
| Latent Space | Phase Space | A high-dimensional coordinate system where data points (images, text) exist as vectors. |
| Overfitting | Signal-to-Noise Failure | When a model learns the random thermal noise of the data instead of the underlying physical law. |
| Embeddings | Coordinates | Converting a discrete object (word) into a continuous vector ($x, y, z...$). |
| Agent | Particle with Agency | An entity that perceives the environment and exerts force (actions) to maximize reward. |
| Logit | Negative Energy | The raw score a model gives a candidate output. A high logit is a low-energy, likely state. |
| Softmax | Boltzmann Distribution | The formula that turns logits into probabilities; its denominator is the partition function. |
| Perplexity | Effective Number of States | The exponential of the entropy: how many equally likely choices the model is effectively deciding between. |
| Convolution Kernel | Matched Filter | A small pattern detector that is scanned across the whole input with the same weights. |
| Discount Factor | Decay Constant | How quickly future rewards lose value; it sets a horizon of about $1/(1-\gamma)$ steps. |
| Agent Loop | Closed-Loop Control | Act, observe the result, correct. The observation is the feedback signal. |
| Rate Limit | Fuse / Capacitor | The cap on how many requests a server accepts; a token bucket allows short bursts and a fixed sustained rate. |
| Queue | Reservoir | A buffer that absorbs bursts in front of a slow stage. Governed by Little's law, $L = \lambda W$. |
| Idempotency | A Dial, Not a Button | An operation that has the same effect whether performed once or many times, and is therefore safe to retry. |

---

## Appendix B: The Standard Python Laboratory

To run the experiments in this book, we recommend the following "Standard Model" environment.

### 1. The Virtual Environment (The Vacuum Chamber)

Always create a clean environment to avoid conflicting dependencies.

```bash
python -m venv ai_lab
source ai_lab/bin/activate  # Mac/Linux
ai_lab\Scripts\activate     # Windows
```

### 2. The Essential Libraries (The Instruments)

Save this as `requirements.txt`:

```text
torch>=2.0.0          # The Physics Engine
numpy>=1.24.0         # The Math
matplotlib>=3.7.0     # The Visualization
scikit-learn>=1.2.0   # The Datasets (Labs 2.5, 5.3, 7.3)
requests>=2.28.0      # The Networking
langchain>=0.1.0      # The Agent Framework
openai>=1.0.0         # The LLM Access
chromadb>=0.4.0       # The Memory (Vector DB)
```

### 3. Installation

```bash
pip install -r requirements.txt
```

---

## Index of Key Concepts

### A

- Activation Energy (Few-Shot Prompting), Ch. 9
- Adam Optimizer, Ch. 3
- Agentic Loops, Ch. 11
- Alignment Problem, Ch. 10, Ch. 15
- APIs (Application Programming Interfaces), Ch. 13
- Attention Mechanism, Ch. 6

### B

- Backoff and Jitter, Ch. 13
- Backpropagation, Ch. 3
- Bandits (Multi-Armed), Ch. 10
- Bellman Equation, Ch. 10
- Bias (Neuron), Ch. 2
- Boltzmann Distribution, Ch. 8
- Bottlenecks, Ch. 14
- Brownian Motion, Ch. 7

### C

- Chain of Thought (CoT), Ch. 9
- Chaos (Sensitivity to Initial Conditions), Ch. 9
- Context Window, Ch. 8
- Control Theory (Feedback), Ch. 11
- Convolutional Neural Networks (CNN), Ch. 5
- Cosine Similarity, Ch. 11
- Cross-Entropy, Ch. 8
- Curse of Dimensionality, Ch. 15

### D

- Diffusion Models, Ch. 7
- Discount Factor, Ch. 10
- Dropout, Ch. 4

### E

- Entropy (Information Theory), Ch. 7, Ch. 8
- Equivariance and Invariance, Ch. 5
- Exploration vs. Exploitation, Ch. 10

### G

- Generative Pre-trained Transformer (GPT), Ch. 8
- Goodhart's Law, Ch. 15
- Gradient Descent, Ch. 1, Ch. 3

### H

- Hallucinations, Ch. 8
- Hidden Layers, Ch. 4
- HTTP Methods and Status Codes, Ch. 13

### I

- Idempotency, Ch. 13, Ch. 14

### J

- JSON, Ch. 13

### K

- Kuramoto Model (Synchronization), Ch. 12

### L

- Large Language Models (LLM), Ch. 8
- Latent Space, Ch. 7
- Little's Law, Ch. 14
- Logic Gates, Ch. 13
- Long Short-Term Memory (LSTM), Ch. 6
- Loss Function, Ch. 1

### M

- Markov Decision Process (MDP), Ch. 10
- Multi-Agent Systems (Swarm), Ch. 12

### N

- Nucleus Sampling (Top-P), Ch. 8

### O

- Overfitting, Ch. 4

### P

- Perceptron, Ch. 2
- Perplexity, Ch. 8
- Positional Encoding, Ch. 6
- Prompt Engineering, Ch. 9
- Prompt Injection, Ch. 9, Ch. 11

### Q

- Q-Learning, Ch. 10
- Queues, Ch. 14

### R

- Rate Limits, Ch. 13
- ReAct Loop, Ch. 11
- Reinforcement Learning (RL), Ch. 10
- Retrieval Augmented Generation (RAG), Ch. 8, Ch. 11

### S

- Self-Consistency (Voting), Ch. 9, Ch. 12

### T

- Temperature (Sampling), Ch. 8
- Tokens, Ch. 8
- Transformers, Ch. 6

### U

- Universal Approximation Theorem, Ch. 4

### V

- Vanishing Gradient, Ch. 6
- Vector Databases, Ch. 11

### W

- Webhooks, Ch. 13
- Weight Decay, Ch. 4

### Z

- Zero-shot Learning, Ch. 9

[End of Book]

---

[Previous: Bibliography](22-bibliography.md) | [Contents](SUMMARY.md)
