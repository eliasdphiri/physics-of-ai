# Chapter 8: The Boltzmann Distribution of Words: Large Language Models (LLMs)

## In This Chapter
- Words as Atoms: Tokens and the Vocabulary
- The "Next Word" as a Probability Distribution (and Why "Wave Function" Is Only a Metaphor)
- The Boltzmann Distribution: Why Softmax Is Statistical Mechanics
- Entropy, Perplexity, and How an LLM Is Trained
- Temperature, Top-K, and Top-P: Controlling the State of Matter
- The Context Window and Retrieval
- Labs: Maxwell's Dictionary, the Entropy Thermometer, and a Language Model in a Bottle

---

## A Gas of Words

When you chat with a modern assistant such as ChatGPT, it feels like you are talking to a conscious being. It argues, jokes, and apologizes.

But physically, an LLM is a Statistical Engine. It is a machine that predicts the next "atom" in a sequence from the state of the atoms that came before. It was not handed a list of facts. It was shown an enormous amount of text and tuned, by gradient descent, to answer one question over and over: *given everything so far, how likely is each possible next piece?*

A physicist has seen this kind of machine before. Nobody can predict where a single gas molecule will be one second from now, yet the gas as a whole obeys precise laws, because we know the *distribution* its molecules are drawn from. Ludwig Boltzmann wrote that distribution down in the 1870s. In this chapter you will see that the last layer of every language model computes exactly Boltzmann's formula, and that the "temperature" dial you find in every LLM API is temperature in his sense.

---

## The Atom of Language: The Token

Computers don't read English. They read numbers. Before an LLM sees your text, the text is broken down into Tokens.

A token is the model's indivisible unit of text. It can be a whole word ("apple"), a part of a word ("ing"), a punctuation mark, or a space glued to the front of a word.

- **Mass:** As a rule of thumb for English, about 4 characters per token, so 100 tokens is roughly 75 words.
- **Vocabulary:** The Periodic Table of the LLM. The tokenizer used by GPT-4 (called `cl100k_base`) has 100,277 distinct tokens.

Why not simply use whole words? Because the list of words never ends: names, typos, new slang, and code identifiers appear every day. And why not single characters? Because sequences would become very long, and attention cost grows with the square of the length (Chapter 6). The compromise used by most LLMs is **Byte Pair Encoding** (Sennrich, Haddow and Birch, 2016):

1. Start with single characters as the vocabulary.
2. Find the pair of adjacent symbols that occurs most often in the training text.
3. Fuse that pair into a new symbol and add it to the vocabulary.
4. Repeat until the vocabulary reaches the size you want.

Frequent words end up as single tokens; rare words are spelled out of smaller pieces. It is chemistry: common molecules get their own name, rare ones are described by their atoms. You will build a small version in Exercise 8.5.

Once text is a list of token numbers, each number is looked up in an embedding table and becomes a vector (Chapter 6), the Transformer layers mix those vectors with attention, and the final layer turns the last vector into one score for every token in the vocabulary. Those scores are called **logits**. The rest of this chapter is about what happens to them.

---

## One Token at a Time

An LLM never writes a sentence. It writes one token, appends it to the input, and runs again. This is called **autoregressive** generation, and it rests on an identity from probability theory, the chain rule:

$$P(w_1, w_2, \dots, w_n) = \prod_{i=1}^{n} P(w_i \mid w_1, \dots, w_{i-1})$$

The probability of a whole text is the product of the probabilities of each token given the tokens before it. No approximation is involved. This means that a machine able to compute the single factor $P(\text{next} \mid \text{previous})$ has, in principle, a model of entire documents. That one factor is all a language model ever computes.

Physicists will recognize the structure. It is how we simulate a trajectory: we do not solve for the whole path at once; we compute the next state from the current one, and repeat.

---

## The Probability "Wave Function"

When you type "The cat sat on the...", the LLM does not immediately pick "mat."

Instead, it calculates a Probability Distribution over its entire vocabulary:

- "mat": 15% probability
- "couch": 10% probability
- "floor": 8% probability
- "moon": 0.00001% probability (Unlikely, but non-zero)

At this moment, the next word has not been chosen. Every candidate is still possible, each with its own weight. It is tempting to call this a wave function in superposition, and to call the act of picking a word the "collapse."

**WARNING: Know where the metaphor stops.**

The picture is useful, but it is not quantum mechanics. A wave function holds complex *amplitudes* that can interfere and cancel; probabilities appear only after squaring them. An LLM's output is a list of ordinary, positive probabilities that add up to 1. Nothing interferes. The honest physical analogue is classical: a thermal system that could be found in any of its states, with odds set by energy and temperature. That is the picture we develop next, and unlike the quantum one, it is not a metaphor. It is the same equation.

---

## The Boltzmann Distribution

Take any physical system in contact with a heat bath at temperature $T$: a gas molecule in the atmosphere, an electron in an atom. Statistical mechanics says the probability of finding it in a state with energy $E_i$ is

$$P_i = \frac{e^{-E_i / k_B T}}{Z}, \qquad Z = \sum_j e^{-E_j / k_B T}$$

where $k_B$ is Boltzmann's constant and $Z$, the **partition function**, is the number that makes the probabilities sum to 1. Low-energy states are favored. How strongly they are favored depends on temperature.

Now look at the last layer of an LLM. It produces a logit $z_i$ for each token and converts the logits to probabilities with a temperature-scaled softmax:

$$P_i = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$

Set $z_i = -E_i$ and choose units where $k_B = 1$, and the two formulas are identical. A logit is a **negative energy**: a high score means a low-energy, comfortable state. The denominator of softmax is the partition function. (Many texts loosely call the logit itself the "energy score"; just remember the sign: high logit, low energy, high probability.)

Three consequences follow at once, and each one is a fact you will use when working with LLMs.

**1. Only differences matter.** Divide one probability by another and $Z$ cancels:

$$\frac{P_i}{P_j} = e^{(z_i - z_j)/T}$$

Add 100 to every logit and nothing changes, exactly as the zero of energy in physics is arbitrary. What matters is the *gap* between two candidates, measured in units of $T$.

**2. Temperature rescales every gap.** Suppose "mat" beats "couch" by 2 logits.

| Temperature | Odds of "mat" over "couch" ($e^{2/T}$) |
| --- | --- |
| $T = 0.5$ | 54.6 to 1 |
| $T = 1$ | 7.4 to 1 |
| $T = 2$ | 2.7 to 1 |
| $T = 10$ | 1.2 to 1 |

**3. The two limits are fixed by the mathematics.** As $T \to 0$, the largest logit takes all the probability: the system falls into its ground state. As $T \to \infty$, every gap is divided away and all tokens become equally likely: the system forgets its energies altogether.

**THEORY LAB: Why is it an exponential?**

Boltzmann's formula is not an arbitrary choice. Among all distributions with a given average energy, the exponential one has the largest entropy: it is the least biased guess that is consistent with what you know. Softmax inherits the same property. It is the most noncommittal way to turn a list of scores into probabilities, which is one reason it sits at the output of nearly every classifier you met in Part II.

---

## Lab 8.1: Maxwell's Dictionary

**Objective:** Simulate the final step of an LLM, the sampling layer. We take a set of raw scores (logits) for six candidate next words and watch how temperature changes what the model writes.

```python
"""
Lab 8.1: Maxwell's Dictionary
A Boltzmann sampler for the next word
"""
import math
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

torch.manual_seed(42)

# 1. The Vocabulary (Our Periodic Table)
words = ["mat", "couch", "floor", "bed", "moon", "toaster"]

# 2. The Raw Scores (Logits = negative energies)
# These usually come from the neural network.
# "mat" (index 0) has the highest score (lowest energy, most likely).
# "toaster" (index 5) has the lowest.
logits = torch.tensor([10.0, 8.0, 7.0, 6.0, 2.0, -5.0])

def apply_temperature(logits, temperature):
    """
    Scales logits by temperature and returns probabilities.
    """
    if temperature == 0:
        # Absolute Zero: all probability on the ground state
        probs = torch.zeros_like(logits)
        probs[torch.argmax(logits)] = 1.0
        return probs

    # The Boltzmann distribution: softmax(z / T)
    scaled_logits = logits / temperature
    return F.softmax(scaled_logits, dim=0)

def entropy(probs):
    """Shannon entropy in nats: H = -sum p ln p"""
    p = probs[probs > 0]
    return -(p * torch.log(p)).sum().item()

# 3. Simulation: Varying the Heat
temps = [0.1, 1.0, 2.0, 10.0]
plt.figure(figsize=(15, 4))

print("  T    " + "".join(f"{w:>9}" for w in words) + "   entropy")
for i, T in enumerate(temps):
    probs = apply_temperature(logits, T)
    row = "".join(f"{100 * p:8.2f}%" for p in probs.tolist())
    print(f"{T:5.1f}  {row}   {entropy(probs):.3f}")

    plt.subplot(1, 4, i + 1)
    plt.bar(words, probs.numpy(), color='skyblue', edgecolor='navy')
    plt.title(f"T = {T}")
    plt.ylim(0, 1)
    plt.xticks(rotation=45)
    if i == 0:
        plt.ylabel("Probability")

print(f"Maximum possible entropy: ln(6) = {math.log(6):.3f}")

plt.tight_layout()
plt.savefig('lab8_1_temperature.png', dpi=150, bbox_inches='tight')
plt.show()

# 4. "Collapse" the distribution (Sample)
# Draw 10 words at each temperature
for T in [0, 1.0, 2.0, 10.0]:
    probs = apply_temperature(logits, T)
    # torch.multinomial draws samples according to the probabilities
    picks = torch.multinomial(probs, 10, replacement=True)
    print(f"T = {T:<4}: " + ", ".join(words[j] for j in picks.tolist()))
```

![Output of Lab 8.1: Maxwell's Dictionary](images/lab8_1_temperature.png)

### Analyzing the Results

The script prints the full distribution at each temperature:

| Temperature | mat | couch | floor | bed | moon | toaster | Entropy (nats) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 100.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.000 |
| 1.0 | 83.07% | 11.24% | 4.14% | 1.52% | 0.03% | 0.00% | 0.597 |
| 2.0 | 57.30% | 21.08% | 12.79% | 7.75% | 1.05% | 0.03% | 1.159 |
| 10.0 | 25.63% | 20.98% | 18.98% | 17.18% | 11.51% | 5.72% | 1.707 |

1. **$T = 0.1$ (Solid):** "mat" holds essentially all the probability. A gap of 2 logits has become a gap of 20, and $e^{-20}$ is two parts in a billion. The model is rigid, and ten samples give "mat" ten times.

2. **$T = 1.0$ (Liquid):** "mat" is still the clear favorite at 83%, but "couch" and "floor" have a fighting chance. This is the distribution the network itself produced, and the default setting in most APIs. Our ten samples contained "mat" eight times and "couch" twice.

3. **$T = 2.0$ (Gas):** The bars flatten out. "mat" drops to about 57%, and "moon" climbs from 0.03% to about 1%, more than a thirty-fold increase. The model is getting "creative."

4. **$T = 10.0$ (Plasma):** The bars are close to level. "mat" falls to about 26%, and even "toaster" reaches about 6%. In our run a "moon" appeared among ten samples. The entropy, 1.707, is close to the maximum $\ln 6 = 1.792$ of pure noise.

5. **The network never changed:** All four panels come from the same six logits. Temperature is applied after the model has finished thinking. It cannot add knowledge; it only decides how strictly the model's preferences are followed.

---

## Entropy and Perplexity: Measuring the Disorder

Lab 8.1 printed a number called entropy next to each distribution. It deserves a proper introduction, because it is the quantity an LLM is trained on.

For a probability distribution $P$, the entropy is

$$H = -\sum_i P_i \ln P_i$$

Josiah Willard Gibbs wrote this formula for thermodynamic systems (with a factor of $k_B$ in front), and in 1948 C. E. Shannon showed that the same expression measures information: the average surprise of an outcome. If one outcome is certain, $H = 0$. If $N$ outcomes are equally likely, $H = \ln N$, the largest value possible.

Entropy in nats is hard to feel. Its exponential is easier:

$$\text{Perplexity} = e^{H}$$

Perplexity is the **effective number of choices**. A fair six-sided die has perplexity 6. A distribution over 100,000 tokens with perplexity 20 is, as far as uncertainty goes, like rolling a fair 20-sided die at every step. When you read that a language model reaches "a perplexity of 20" on some text, that is the claim being made.

### How the Engine Is Trained

Training an LLM uses exactly the tools of Chapter 3; only the loss is new. Take a real sentence, hide the next token, and ask the model for its distribution. If the model gave the true token a probability $P_\text{correct}$, the loss for that position is

$$L = -\ln P_\text{correct}$$

This is the **cross-entropy** loss. A confident correct answer ($P = 0.99$) costs almost nothing. Assigning the truth a probability of one in a million costs 13.8. Averaged over billions of positions, the loss measures how surprised the model is by real text, and gradient descent lowers that surprise.

Two reference points make any training curve readable:

- **The ceiling.** A model that knows nothing spreads probability evenly, so $L = \ln V$. For a vocabulary of 100,277 tokens that is 11.5 nats. An untrained LLM starts near this value.
- **The floor.** Language is not fully predictable: after "The cat sat on the" several words are acceptable. The source has an entropy of its own, and Shannon proved that no model, however large, can have an average cross-entropy below it. The gap between a model's loss and this floor is the only part that learning can remove.

**REMEMBER:** The loss of a language model is a measured entropy. "Training" means lowering the model's surprise at real text until it approaches the true unpredictability of the text itself.

---

## Collapsing the Distribution: The Sampling Strategy

To generate text, we must pick one token. How we pick determines whether the model sounds robotic, sensible, or unhinged. The rules below are applied after the network has run; they change nothing inside the model.

### Greedy Decoding (Absolute Zero)

We always pick the token with the highest probability.

- **Physics:** The system is frozen into its ground state.
- **Result:** Deterministic output, which is useful for tests. But frozen systems get trapped: greedy text often falls into loops ("I don't know. I don't know. I don't know."), because once a phrase has been produced, repeating it becomes the most probable continuation. Holtzman and colleagues (2020) documented this degeneration carefully for the language models of the time, and Lab 8.3 reproduces it.

### Temperature Sampling ($T > 0$)

We draw the token at random from the Boltzmann distribution.

- **Low Temperature** ($T < 1$): Peaks sharpen. Likely tokens become more likely, unlikely ones fade. (Solid, drifting toward liquid.) Good for code, extraction, and math.
- **$T = 1$:** The distribution exactly as the model learned it.
- **High Temperature** ($T > 1$): The curve flattens. The gap between "mat" and "moon" shrinks. (Gas, then plasma.) Useful for brainstorming, risky for anything factual.

The states-of-matter labels are a memory aid, not a claim about phase transitions. Real melting is abrupt; the softmax over a fixed vocabulary changes smoothly with $T$, although, as the entropy curve in Lab 8.2 will show, "smoothly" can still be steep.

### Top-K: A Hard Wall

Keep only the $K$ most probable tokens, set the rest to zero, and renormalize. This is simple, but $K$ is the same whether the model is sure or unsure. After "The capital of France is", 50 candidates is far too many. After "My favorite food is", 50 may be too few.

### Nucleus Sampling (Top-P): Trimming the Tail

Holtzman and colleagues proposed a cut that adapts. Choose a probability mass, say $p = 0.9$:

1. Sort the tokens by probability.
2. Add them up from the top: "mat" + "couch" + "floor" + ...
3. Stop as soon as the sum reaches 90%. This set is the **nucleus**.
4. Discard everything else and renormalize.

When the model is confident the nucleus may hold two tokens; when it is unsure, two thousand. The reason this matters is the shape of language itself: the vocabulary has a very long tail of tokens that are each almost impossible, but there are tens of thousands of them, so *together* they can hold a large share of the probability. Sample often enough and you will land in the tail. Top-P removes it.

**WARNING: Temperature does not cause hallucinations.**

It is tempting to say that models invent facts because they run "too hot." A very hot model does produce garbage ("The cat sat on the... algorithm"), but that kind of failure is easy to spot. The dangerous failure happens at low temperature. The training objective rewards *plausible* text, and nothing in the cross-entropy loss checks whether a statement is true. When the model has no solid knowledge of a topic, the most probable continuation is still fluent and still confident: a made-up citation looks, statistically, just like a real one. Lowering the temperature makes the output more repeatable. It does not make it more truthful.

**TIP: Prompt Engineering Insight.**

LLM APIs usually expose both `temperature` and `top_p`.

- Lower `temperature` to make outputs more deterministic (logic over poetry).
- Lower `top_p` to cut the range of vocabulary (common words over rare ones).
- Change one or the other, not both at once, or you will not know which change did what.

---

## Lab 8.2: The Entropy Thermometer

**Objective:** Use a realistic vocabulary of 50,000 tokens to measure how temperature changes the entropy and the tail of the distribution, and implement Top-K and Top-P filters.

Word frequencies in real text roughly follow Zipf's law: the token of rank $r$ has probability proportional to $1/r$. We build logits with exactly that shape.

```python
"""
Lab 8.2: The Entropy Thermometer
Temperature, the long tail, and nucleus sampling
"""
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

torch.manual_seed(0)

# 1. A vocabulary of 50,000 tokens with Zipf-like scores:
#    at T = 1 the token of rank r has probability proportional to 1/r
V = 50_000
ranks = torch.arange(1, V + 1, dtype=torch.float64)
logits = -torch.log(ranks)

def entropy(probs):
    p = probs[probs > 0]
    return -(p * torch.log(p)).sum().item()

def top_k_filter(probs, k):
    """Keep the k most probable tokens and renormalize."""
    values, indices = torch.topk(probs, k)
    filtered = torch.zeros_like(probs)
    filtered[indices] = values
    return filtered / filtered.sum()

def top_p_filter(probs, p):
    """Keep the smallest set of tokens whose total probability reaches p."""
    sorted_probs, sorted_idx = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=0)
    # A token stays if the mass *before* it is still below p
    keep = (cumulative - sorted_probs) < p
    filtered = torch.zeros_like(probs)
    filtered[sorted_idx[keep]] = sorted_probs[keep]
    return filtered / filtered.sum()

# 2. Read the thermometer at several temperatures
print("   T   top token   entropy  perplexity  mass outside top 100  nucleus size (p=0.9)")
for T in [0.5, 0.7, 1.0, 1.3, 2.0]:
    probs = F.softmax(logits / T, dim=0)
    H = entropy(probs)
    tail = probs[100:].sum().item()
    nucleus = int((top_p_filter(probs, 0.9) > 0).sum())
    print(f"{T:4.1f}   {100 * probs[0].item():7.2f}%   {H:7.3f}  {torch.exp(torch.tensor(H)).item():10.1f}"
          f"  {100 * tail:19.2f}%  {nucleus:12d}")

# 3. Sample 10,000 tokens at T = 1 with different filters
probs = F.softmax(logits, dim=0)
samplers = {
    "No filter": probs,
    "Top-K (k = 50)": top_k_filter(probs, 50),
    "Top-P (p = 0.9)": top_p_filter(probs, 0.9),
}
print("\nOut of 10,000 samples at T = 1:")
for name, dist in samplers.items():
    draws = torch.multinomial(dist, 10_000, replacement=True) + 1   # ranks
    rare = int((draws > 10_000).sum())
    print(f"  {name:16s} deepest rank drawn: {int(draws.max()):6d}   draws beyond rank 10,000: {rare}")

# 4. Plot the full curves
temps = torch.linspace(0.3, 3.0, 55)
perplexities, nuclei = [], []
for T in temps:
    probs_T = F.softmax(logits / T.item(), dim=0)
    perplexities.append(torch.exp(torch.tensor(entropy(probs_T))).item())
    nuclei.append(int((top_p_filter(probs_T, 0.9) > 0).sum()))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

axes[0].loglog(ranks.numpy(), F.softmax(logits / 0.7, dim=0).numpy(), label="T = 0.7")
axes[0].loglog(ranks.numpy(), F.softmax(logits, dim=0).numpy(), label="T = 1.0")
axes[0].loglog(ranks.numpy(), F.softmax(logits / 2.0, dim=0).numpy(), label="T = 2.0")
axes[0].set_xlabel("Token rank")
axes[0].set_ylabel("Probability")
axes[0].set_title("The Long Tail at Three Temperatures")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].semilogy(temps.numpy(), perplexities, label="Perplexity (effective choices)", linewidth=2)
axes[1].semilogy(temps.numpy(), nuclei, label="Nucleus size (p = 0.9)", linewidth=2, linestyle="--")
axes[1].axhline(V, color="gray", linestyle=":", label="Vocabulary size")
axes[1].set_xlabel("Temperature T")
axes[1].set_ylabel("Number of tokens")
axes[1].set_title("The Entropy Thermometer")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lab8_2_entropy_thermometer.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Output of Lab 8.2: The Entropy Thermometer](images/lab8_2_entropy_thermometer.png)

### Analyzing the Results

| Temperature | Top token | Entropy (nats) | Perplexity | Mass outside top 100 | Nucleus size ($p = 0.9$) |
| --- | --- | --- | --- | --- | --- |
| 0.5 | 60.79% | 1.637 | 5.1 | 0.60% | 6 |
| 0.7 | 34.27% | 3.557 | 35.1 | 10.31% | 107 |
| 1.0 | 8.77% | 7.563 | 1,925.4 | 54.48% | 15,996 |
| 1.3 | 2.05% | 9.558 | 14,161.2 | 82.02% | 32,781 |
| 2.0 | 0.22% | 10.529 | 37,365.8 | 95.83% | 40,530 |

1. **The tail is heavier than it looks:** At $T = 1$ the top token has 8.77% and each token beyond rank 100 has less than 0.09%. Yet there are 49,900 of them, and together they hold 54% of the probability. In a long-tailed vocabulary the "unlikely" words are, collectively, the most likely outcome.

2. **A small change in temperature moves the effective vocabulary enormously:** Going from $T = 0.7$ to $T = 1.3$ takes the perplexity from 35 to over 14,000 effective choices. This is why temperature settings between about 0.5 and 1.0 feel so different in practice, while differences above 2 hardly matter: by then the model is already near uniform noise.

3. **The curve is smooth but steep near $T = 1$:** There is a reason. The probability of rank $r$ is proportional to $r^{-1/T}$. For $T < 1$ the sum of these terms settles to a finite number however large the vocabulary; for $T > 1$ it keeps growing with every token added. In a vocabulary of unlimited size this would be a true phase transition at $T = 1$. With 50,000 tokens it is a rapid crossover, the closest thing softmax has to a melting point.

4. **The filters do what they promise:** Out of 10,000 unfiltered samples at $T = 1$, 1,482 came from beyond rank 10,000. Top-K with $K = 50$ never went past rank 50. Top-P with $p = 0.9$ cut the deep-tail draws to 448 and never went past rank 15,993.

5. **Top-P is only as tight as the distribution:** A nucleus of 15,996 tokens is hardly a filter. That is the honest result for a model this unsure. Zipf's law describes word frequencies with *no context at all*. A real LLM that has read your prompt is usually far more peaked, and its nucleus often holds only a handful of tokens. The lab shows the worst case, and it shows why Top-P is commonly combined with a temperature a little below 1: at $T = 0.7$ the same nucleus shrinks to 107 tokens.

---

## Lab 8.3: A Language Model in a Bottle

**Objective:** Train a complete (tiny) language model with the cross-entropy loss, compare it with the Shannon floor, and measure how sampling temperature affects what it writes.

Real LLMs are trained on text whose true entropy nobody knows. So we build a toy language where we *do* know it. Every sentence has the form "the (adjective) (noun) (verb) the (place)." with four options in each slot, chosen at random. That gives $4^4 = 256$ possible sentences, all equally likely, so the entropy of the language can be computed exactly.

Our model works on single characters and sees only the last $k$ of them: $k$ is its context window. Inside is an embedding table and one hidden layer, the architecture of Chapter 4.

```python
"""
Lab 8.3: A Language Model in a Bottle
Cross-entropy training, the Shannon floor, and sampling temperature
"""
import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

random.seed(0)
torch.manual_seed(0)

# 1. A toy language with a known entropy
adjectives = ["small", "sleepy", "curious", "quiet"]
nouns = ["cat", "dog", "robot", "physicist"]
verbs = ["sat on", "slept on", "jumped over", "looked at"]
places = ["mat", "couch", "floor", "moon"]

def sentence():
    return (f"the {random.choice(adjectives)} {random.choice(nouns)} "
            f"{random.choice(verbs)} the {random.choice(places)}. ")

all_sentences = {f"the {a} {n} {v} the {p}."
                 for a in adjectives for n in nouns for v in verbs for p in places}

train_text = "".join(sentence() for _ in range(2000))
test_text = "".join(sentence() for _ in range(500))

chars = sorted(set(train_text))
V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}

# 2. The two reference points
ceiling = math.log(V)                                   # knowing nothing
mean_length = len(train_text) / 2000                    # characters per sentence
floor = math.log(len(all_sentences)) / mean_length      # true entropy per character
print(f"Training text: {len(train_text)} characters, vocabulary of {V} characters")
print(f"Ceiling (uniform guess): {ceiling:.4f} nats per character")
print(f"Floor (true entropy):    {floor:.4f} nats per character\n")

# 3. The model: predict the next character from the previous k characters
def make_dataset(text, k):
    ids = [stoi[c] for c in text]
    X = torch.tensor([ids[i:i + k] for i in range(len(ids) - k)])
    Y = torch.tensor([ids[i + k] for i in range(len(ids) - k)])
    return X, Y

class CharModel(nn.Module):
    def __init__(self, k, emb=16, hidden=128):
        super().__init__()
        self.k = k
        self.emb = nn.Embedding(V, emb)
        self.net = nn.Sequential(
            nn.Linear(k * emb, hidden), nn.Tanh(), nn.Linear(hidden, V))

    def forward(self, x):
        return self.net(self.emb(x).flatten(1))     # logits for the next character

def train(k, steps=1500):
    torch.manual_seed(0)
    X_train, Y_train = make_dataset(train_text, k)
    X_test, Y_test = make_dataset(test_text, k)
    model = CharModel(k)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(steps):
        batch = torch.randint(0, len(X_train), (256,))
        loss = F.cross_entropy(model(X_train[batch]), Y_train[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        test_loss = F.cross_entropy(model(X_test), Y_test).item()
    return model, test_loss

context_sizes = [1, 2, 4, 8]
models, test_losses = {}, []
print("Context k   Test loss   Perplexity")
for k in context_sizes:
    models[k], loss_k = train(k)
    test_losses.append(loss_k)
    print(f"{k:9d}   {loss_k:9.4f}   {math.exp(loss_k):10.3f}")
print(f"{'floor':>9}   {floor:9.4f}   {math.exp(floor):10.3f}\n")

# 4. Generate text at several temperatures
def generate(model, T, n_chars, seed=0):
    g = torch.Generator().manual_seed(seed)
    k = model.k
    context = [stoi[c] for c in train_text[:k]]
    out = []
    with torch.no_grad():
        for _ in range(n_chars):
            logits = model(torch.tensor([context[-k:]]))[0]
            if T == 0:
                nxt = int(torch.argmax(logits))
            else:
                probs = F.softmax(logits / T, dim=0)
                nxt = int(torch.multinomial(probs, 1, generator=g))
            out.append(itos[nxt])
            context.append(nxt)
    return "".join(out)

def score(text):
    """Split generated text into sentences and check them against the grammar."""
    sents = [s.strip() + "." for s in text.split(".")[1:-1]]
    valid = [s for s in sents if s in all_sentences]
    return len(valid) / max(len(sents), 1), len(set(valid))

print("Bigram model (k = 1), T = 1.0:")
print("  " + generate(models[1], 1.0, 90))
print("Context model (k = 8):")
temps = [0, 0.5, 1.0, 1.5, 2.0, 2.5]
valid_fracs, distinct_counts = [], []
for T in temps:
    text = generate(models[8], T, 4000)
    frac, distinct = score(text)
    valid_fracs.append(frac)
    distinct_counts.append(distinct)
    print(f"  T = {T:<3}: {100 * frac:5.1f}% valid sentences, {distinct:3d} different ones | {text[:75]}")

# 5. Plot
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

axes[0].plot(context_sizes, test_losses, "o-", linewidth=2, label="Model (test loss)")
axes[0].axhline(ceiling, color="firebrick", linestyle=":", label="Ceiling: ln V")
axes[0].axhline(floor, color="green", linestyle="--", label="Floor: true entropy")
axes[0].set_xscale("log", base=2)
axes[0].set_xticks(context_sizes)
axes[0].set_xticklabels(context_sizes)
axes[0].set_xlabel("Context length k (characters)")
axes[0].set_ylabel("Cross-entropy (nats per character)")
axes[0].set_title("More Context, Less Surprise")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

ax2 = axes[1].twinx()
axes[1].plot(temps, [100 * f for f in valid_fracs], "o-", color="navy", linewidth=2)
ax2.plot(temps, distinct_counts, "s--", color="darkorange", linewidth=2)
axes[1].set_xlabel("Sampling temperature T")
axes[1].set_ylabel("Valid sentences (%)", color="navy")
ax2.set_ylabel("Different valid sentences", color="darkorange")
axes[1].set_title("Frozen, Fluent, Then Melted")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('lab8_3_tiny_language_model.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Output of Lab 8.3: A Language Model in a Bottle](images/lab8_3_tiny_language_model.png)

### Analyzing the Results

The training text has 72,944 characters drawn from 25 distinct symbols.

| Context length $k$ | Test loss (nats per character) | Perplexity |
| --- | --- | --- |
| Ceiling (uniform guess) | 3.2189 | 25.000 |
| 1 | 1.3781 | 3.967 |
| 2 | 0.4002 | 1.492 |
| 4 | 0.2112 | 1.235 |
| 8 | 0.1604 | 1.174 |
| Floor (true entropy) | 0.1520 | 1.164 |

1. **Context is what turns statistics into language:** The bigram model ($k = 1$) knows only which character tends to follow which. Its output, "hee qusmobog t ovee t l t fll on. t mat t cathericiouisisle", has the texture of the language and none of its structure. Each doubling of the context removes more surprise, and with 8 characters the model writes flawless sentences.

2. **The model nearly reaches the Shannon floor:** With $k = 8$ the test loss is 0.1604 against a true entropy of 0.1520, a gap of about 5%. The remaining surprise is not the model's fault. When a sentence begins, nobody can know whether the adjective will be "small" or "sleepy"; that uncertainty is built into the language. Most characters ("s-l-e-e-p-y" after "sl") cost almost nothing, and the average cost of 0.152 nats comes almost entirely from the four choice points per sentence.

3. **Absolute zero freezes the model into a loop:** With greedy decoding, 100% of sentences are valid, and there is exactly 1 of them: "the sleepy cat slept on the moon." repeated forever. The model knows 256 sentences and can say only one.

4. **Moderate temperatures give variety without errors:** At $T = 0.5$ every sentence is valid and 64 different ones appear in 4,000 characters. At $T = 1.0$ there are 79 different sentences and 98.1% are valid.

5. **Too much heat melts the grammar:** At $T = 1.5$ only 53.3% of sentences survive, at $T = 2.0$ only 9.6% ("the small cat lookeqrat the couch"), and at $T = 2.5$ none. One wrong character is enough to ruin a sentence, and a sentence has about 36 characters, so small per-step error rates multiply. The same arithmetic governs long LLM outputs, and we will meet it again when agents chain many steps together in Chapter 12.

**REMEMBER:** Ask the $k = 8$ model whether the sleepy cat *really* slept on the moon and it has no way to answer. It knows the sentence is typical of its training text, nothing more. Every sentence it writes at $T = 0.5$ is grammatical, and none of them is a statement about the world. This is the hallucination problem in miniature.

---

## The Context Window: The Observable Universe

Lab 8.3 gave its model a window of at most 8 characters. Everything earlier than that did not exist for it. Real LLMs are in the same position, only with a larger horizon.

An LLM has a **Context Window**: the maximum number of tokens it can take as input at once. GPT-3 could see 2,048 tokens (Brown et al., 2020); current models accept hundreds of thousands. Whatever the size, the rule is absolute: a token outside the window has no influence on the output. The model has no other memory of your conversation. Each time you send a message, the application sends the *entire* visible conversation again, and when the conversation outgrows the window, the application must drop or summarize the oldest part. The model "forgets" your name because your name is no longer in its input.

Two practical facts follow.

- **A bigger window is not free.** Attention compares every token with every other token (Chapter 6), so cost grows roughly with the square of the length.
- **Seeing is not the same as using.** Liu and colleagues (2023) placed the relevant document at different positions in a long context and found that models answered best when it sat near the beginning or the end, and noticeably worse when it was buried in the middle. Put what matters first or last.

**RAG (Retrieval-Augmented Generation)** is the standard engineering answer (Lewis et al., 2020). Instead of hoping the model memorized a fact, or stuffing every document into the window, we keep the documents in an external database, search it for the passages most relevant to the question, and paste only those into the prompt just before the model answers. The model's parameters hold its general knowledge of language; the retrieved passages supply the specifics. We will build the retrieval half of this in Chapter 11.

---

## Exercises

### Exercise 8.1: The Two-Level System

The simplest system in statistical mechanics has two states. Consider a vocabulary of two tokens whose logits differ by $\Delta = 2$.

1. Show that the probability of the favored token is $P = 1 / (1 + e^{-\Delta/T})$.
2. Compute $P$ for $T = 0.5$, $T = 1$ and $T = 2$.
3. At what temperature does the favored token win only 60% of the time?

### Exercise 8.2: Reading the Thermometer

Using the logits of Lab 8.1, compute the entropy and the perplexity at $T = 0.1, 1, 2, 10$ and $100$. What value does the perplexity approach at high temperature, and why can it never exceed it?

### Exercise 8.3: Top-K Versus Top-P

Take two distributions over ten tokens: a "confident" one with logits `[9, 3, 2, 1, 1, 0, 0, 0, 0, 0]` and an "unsure" one with logits `[2.0, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3, 1.2, 1.1]`. For each, count how many tokens survive Top-K with $K = 3$ and Top-P with $p = 0.9$. Which filter adapts to the model's confidence?

### Exercise 8.4: Can You Beat the Shannon Floor?

In Lab 8.3, shrink the training text to 30 sentences and train the $k = 8$ model for 3,000 steps. Measure the loss on the training text and on the test text. One of them falls below the "floor." Explain why this does not contradict Shannon.

### Exercise 8.5: Build a Tokenizer

Implement Byte Pair Encoding on the text `"low lower lowest slow slower slowest"`. Start from single characters, perform six merges, and print the new token created at each step. Which fragments does the algorithm discover on its own?

---

## Exercise Solutions

### Solution 8.1: The Two-Level System

Let the logits be $z_1 = \Delta$ and $z_2 = 0$ (only the difference matters). Then

$$P = \frac{e^{\Delta/T}}{e^{\Delta/T} + 1} = \frac{1}{1 + e^{-\Delta/T}}$$

This is the sigmoid function of Chapter 2: a single neuron with a sigmoid output is a two-state Boltzmann system.

```python
import math

delta = 2.0
for T in [0.5, 1.0, 2.0]:
    print(f"T = {T}: P = {1 / (1 + math.exp(-delta / T)):.3f}")

# Solve 1 / (1 + exp(-delta / T)) = 0.6 for T
T_60 = delta / math.log(0.6 / 0.4)
print(f"P = 0.60 at T = {T_60:.2f}")
```

**Expected Result:**

$P = 0.982$ at $T = 0.5$, $P = 0.881$ at $T = 1$ and $P = 0.731$ at $T = 2$. Setting $P = 0.6$ gives $T = \Delta / \ln(0.6/0.4) = 4.93$. A two-logit lead is decisive at low temperature and nearly a coin flip at $T = 5$.

### Solution 8.2: Reading the Thermometer

```python
import math
import torch
import torch.nn.functional as F

logits = torch.tensor([10.0, 8.0, 7.0, 6.0, 2.0, -5.0])
for T in [0.1, 1.0, 2.0, 10.0, 100.0]:
    p = F.softmax(logits / T, dim=0)
    H = -(p * torch.log(p.clamp_min(1e-30))).sum().item()
    print(f"T = {T:5.1f}: entropy = {H:.3f} nats, perplexity = {math.exp(H):.2f}")
print(f"Upper limit: ln(6) = {math.log(6):.3f}, perplexity 6")
```

**Expected Result:**

| Temperature | Entropy (nats) | Perplexity |
| --- | --- | --- |
| 0.1 | 0.000 | 1.00 |
| 1.0 | 0.597 | 1.82 |
| 2.0 | 1.159 | 3.19 |
| 10.0 | 1.707 | 5.51 |
| 100.0 | 1.791 | 5.99 |

The perplexity approaches 6, the number of words. A uniform distribution is the most disordered one possible, so no temperature can make six words behave like more than six equally likely choices. At $T = 1$ the model is effectively choosing between fewer than two words.

### Solution 8.3: Top-K Versus Top-P

```python
import torch
import torch.nn.functional as F

def nucleus_size(probs, p):
    sorted_probs, _ = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=0)
    return int(((cumulative - sorted_probs) < p).sum())

cases = {
    "confident": torch.tensor([9.0, 3, 2, 1, 1, 0, 0, 0, 0, 0]),
    "unsure": torch.tensor([2.0, 1.9, 1.8, 1.7, 1.6, 1.5, 1.4, 1.3, 1.2, 1.1]),
}
for name, logits in cases.items():
    probs = F.softmax(logits, dim=0)
    top3_mass = torch.topk(probs, 3).values.sum().item()
    print(f"{name:10s} top token {100 * probs[0].item():5.1f}% | "
          f"Top-K keeps 3 tokens ({100 * top3_mass:5.1f}% of the mass) | "
          f"Top-P keeps {nucleus_size(probs, 0.9)} tokens")
```

**Expected Result:**

For the confident distribution the top token has 99.5% of the probability. Top-K still keeps 3 tokens, two of which the model considers nearly impossible. Top-P keeps 1. For the unsure distribution the top token has only 15.1%. Top-K keeps 3 tokens holding just 41.0% of the mass, throwing away most of the reasonable options, while Top-P keeps 9. Top-P adapts to the model's confidence; Top-K does not.

### Solution 8.4: Can You Beat the Shannon Floor?

```python
import math
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

random.seed(0)
torch.manual_seed(0)

adjectives = ["small", "sleepy", "curious", "quiet"]
nouns = ["cat", "dog", "robot", "physicist"]
verbs = ["sat on", "slept on", "jumped over", "looked at"]
places = ["mat", "couch", "floor", "moon"]

def sentence():
    return (f"the {random.choice(adjectives)} {random.choice(nouns)} "
            f"{random.choice(verbs)} the {random.choice(places)}. ")

full_text = "".join(sentence() for _ in range(2000))
test_text = "".join(sentence() for _ in range(500))
small_text = "".join(sentence() for _ in range(30))     # the tiny training set

chars = sorted(set(full_text))
V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}
floor = math.log(256) / (len(full_text) / 2000)

def make_dataset(text, k=8):
    ids = [stoi[c] for c in text]
    X = torch.tensor([ids[i:i + k] for i in range(len(ids) - k)])
    Y = torch.tensor([ids[i + k] for i in range(len(ids) - k)])
    return X, Y

X_train, Y_train = make_dataset(small_text)
X_test, Y_test = make_dataset(test_text)

emb = nn.Embedding(V, 16)
net = nn.Sequential(nn.Linear(8 * 16, 128), nn.Tanh(), nn.Linear(128, V))
optimizer = torch.optim.Adam(list(emb.parameters()) + list(net.parameters()), lr=3e-3)

for _ in range(3000):
    loss = F.cross_entropy(net(emb(X_train).flatten(1)), Y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

with torch.no_grad():
    train_loss = F.cross_entropy(net(emb(X_train).flatten(1)), Y_train).item()
    test_loss = F.cross_entropy(net(emb(X_test).flatten(1)), Y_test).item()
print(f"Floor: {floor:.4f}   Train loss: {train_loss:.4f}   Test loss: {test_loss:.4f}")
```

**Expected Result:**

The training loss falls to 0.1143, below the floor of 0.1520, while the test loss rises to 0.3971, more than twice the value reached in Lab 8.3.

The floor is the entropy of the *language*: 256 equally likely sentences. The 30 training sentences are a different, much smaller source. They contain at most 30 distinct sentences in one fixed order, and with only about a thousand characters to fit, the network can use its 8-character window to memorize which sentence follows which. Its low training loss measures the entropy of that memorized text, and Shannon's limit is not violated because the limit applies to fresh samples. On those, the memorizer does far worse than a model trained on enough data. This is the overfitting of Chapter 4 expressed in the language of entropy: a training loss below the entropy of the true source is a sign of memorization.

### Solution 8.5: Build a Tokenizer

```python
from collections import Counter

text = "low lower lowest slow slower slowest"
# Each word is a list of symbols; "_" marks the end of a word
words = [list(w) + ["_"] for w in text.split()]

for step in range(1, 7):
    # Count every adjacent pair of symbols
    pairs = Counter()
    for w in words:
        for a, b in zip(w, w[1:]):
            pairs[(a, b)] += 1
    (a, b), count = pairs.most_common(1)[0]

    # Fuse the most frequent pair everywhere it occurs
    merged = []
    for w in words:
        new_w, i = [], 0
        while i < len(w):
            if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                new_w.append(a + b)
                i += 2
            else:
                new_w.append(w[i])
                i += 1
        merged.append(new_w)
    words = merged
    print(f"Merge {step}: '{a}' + '{b}' -> '{a + b}'  (seen {count} times)")

print("Final tokens:", [" ".join(w) for w in words])
```

**Expected Result:**

```
Merge 1: 'l' + 'o' -> 'lo'  (seen 6 times)
Merge 2: 'lo' + 'w' -> 'low'  (seen 6 times)
Merge 3: 'low' + 'e' -> 'lowe'  (seen 4 times)
Merge 4: 'low' + '_' -> 'low_'  (seen 2 times)
Merge 5: 'lowe' + 'r' -> 'lower'  (seen 2 times)
Merge 6: 'lower' + '_' -> 'lower_'  (seen 2 times)
Final tokens: ['low_', 'lower_', 'lowe s t _', 's low_', 's lower_', 's lowe s t _']
```

Nobody told the algorithm that "low" is a word, yet it found the shared stem in two merges, because that string is the most frequent pattern in the data. "slow" is not a token; it is encoded as "s" followed by "low", the way a rare word in a real tokenizer is built from a common piece and a prefix. With more merges "est" would be discovered too. A production tokenizer is this loop run tens of thousands of times over a very large body of text.

---

## Chapter Summary

In this chapter, you've learned:

1. **Tokens are the atoms of language:** Text is split into sub-word tokens (about 4 characters each in English) by a merge procedure, and an LLM generates text one token at a time using the chain rule of probability.

2. **Softmax is the Boltzmann distribution:** A logit is a negative energy, the softmax denominator is the partition function, and only differences between logits, measured in units of temperature, matter.

3. **Entropy is the training signal:** The cross-entropy loss measures the model's surprise at real text. It starts near $\ln V$ and can never fall below the true entropy of the language, a floor our toy model reached to within a few percent.

4. **Sampling is a separate, controllable step:** Greedy decoding freezes the model into loops, temperature trades reliability for variety, and Top-K and Top-P cut off the long tail of unlikely tokens.

5. **The context window is the model's whole universe:** Anything outside it has no effect, long contexts are costly and unevenly used, and retrieval (RAG) brings outside knowledge into the window when it is needed.

**REMEMBER:** An LLM does not look up answers. It computes a Boltzmann distribution over the next token and draws from it. Fluency comes from the distribution being very good; errors come from the fact that "probable" and "true" are not the same thing.

---

## Looking Ahead

We have covered the creation of Images (Diffusion) and Text (LLMs). We understand the thermodynamics of creativity.

But notice what stayed fixed throughout this chapter: the model. Its weights never changed, and yet its output distribution depends completely on the tokens we put in front of it. The same engine can write a sonnet or a database query, depending on its initial conditions.

In Chapter 9, we will learn to set those initial conditions deliberately: the craft of prompting. Then, in Part IV, we will give these models agency. We will turn them into Agents that can use tools, browse the web, and pursue goals.

---

[Previous: Chapter 7](11-chapter-7.md) | [Contents](SUMMARY.md) | [Next: Chapter 9](13-chapter-9.md)
