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
scikit-learn>=1.2.0   # The Datasets (Lab 2.5)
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

- Activation Energy, see Prompt Engineering
- Adam Optimizer, Ch. 3
- Agentic Loops, Ch. 11
- APIs (Application Programming Interfaces), Ch. 13
- Attention Mechanism, Ch. 6

### B

- Backpropagation, Ch. 3
- Bellman Equation, Ch. 10
- Bias (Neuron), Ch. 2

### C

- Chain of Thought (CoT), Ch. 9
- Convolutional Neural Networks (CNN), Ch. 5
- Cosine Similarity, see Vector Space

### D

- Diffusion Models, Ch. 7
- Dropout, Ch. 4

### E

- Entropy (Information Theory), Ch. 7, Ch. 8
- Exploration vs. Exploitation, Ch. 10

### G

- Generative Pre-trained Transformer (GPT), Ch. 8
- Gradient Descent, Ch. 1, Ch. 3

### H

- Hallucinations, Ch. 8
- Hidden Layers, Ch. 4

### L

- Large Language Models (LLM), Ch. 8
- Latent Space, Ch. 7
- Loss Function, Ch. 1

### M

- Multi-Agent Systems (Swarm), Ch. 12

### P

- Perceptron, Ch. 2
- Prompt Engineering, Ch. 9

### R

- Reinforcement Learning (RL), Ch. 10
- Retrieval Augmented Generation (RAG), Ch. 11

### T

- Temperature (Sampling), Ch. 8
- Transformers, Ch. 6

### V

- Vector Databases, Ch. 11

### Z

- Zero-shot Learning, Ch. 9

[End of Book]

---

[Previous: Bibliography](22-bibliography.md) | [Contents](SUMMARY.md)
