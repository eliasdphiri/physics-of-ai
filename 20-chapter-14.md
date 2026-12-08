# Chapter 14: Constructing the Pipeline: Python and No-Code Integrations

## In This Chapter
- The Physics of Flow: Continuity, Bottlenecks, and Queues
- The Difference between Scripting and Orchestration
- Glue Code: Python as the Universal Solvent
- Lab: Building an "Intelligent News Analyst" Pipeline
- Circuit Breakers: Retries, Idempotency Keys, and Failure
- Visual Circuit Design: Zapier and Make (formerly Integromat)

---

## From Chips to Plumbing

In Chapter 13, we learned that the internet is a set of chips (APIs) waiting to be connected. Now, we build the Pipeline.

In fluid dynamics, a pipeline transports water from a reservoir to a tap, filtering and heating it along the way. In Automation, a pipeline transports Data from a Source to a Destination, transforming it with Intelligence (AI) along the way. Data engineers call the three stages **Extract, Transform, Load** (ETL).

The comparison with plumbing is more than a figure of speech. The equations that tell an engineer how wide a pipe must be also tell you how many workers your automation needs, and why a pipeline that looks comfortable at 80% load collapses at 98%.

---

## The Physics of Flow

### Continuity: What Goes In Must Come Out

For water in a pipe, the **continuity equation** says that the flow is the same through every cross-section. Where the pipe narrows the water must speed up, and the narrowest point limits how much can pass.

A data pipeline obeys the same conservation law, with one difference: data cannot speed up. Each stage has a maximum rate at which it can process items. If your pipeline has three stages that can handle 50, 2, and 20 items per second, its throughput is 2 items per second. The slowest stage is the **bottleneck**, and effort spent speeding up any other stage is wasted. In AI pipelines the bottleneck is almost always the model call: it is the slowest step and the one with a rate limit.

### Queues: The Reservoir

Items do not arrive evenly. Emails come in bursts; a scheduled job dumps a thousand records at once. A **queue** (a buffer) between stages plays the role of a reservoir: it absorbs the burst so the slow stage can work through it at its own pace.

A simple and very general law governs every queue. J. D. C. Little proved it in 1961:

$$L = \lambda W$$

- $L$: the average number of items in the system (waiting or being processed).
- $\lambda$: the average arrival rate.
- $W$: the average time an item spends in the system.

It holds regardless of how arrivals are distributed or in what order items are served. If 120 documents arrive per hour and each spends 3 minutes in your pipeline, then on average 6 documents are inside it. If your dashboard shows 30, each one is taking 15 minutes.

### Why Pipelines Collapse Near Capacity

Define the **utilization** $\rho = \lambda / \mu$: the arrival rate divided by the service rate $\mu$ of the stage. It seems that a stage running at 95% utilization is simply being used efficiently. Queueing theory says otherwise. For the simplest model of random arrivals and random service times, the average time in the system is

$$W = \frac{1}{\mu - \lambda}$$

As $\lambda$ approaches $\mu$ the denominator goes to zero and the waiting time grows without bound. The reason is the randomness. The server cannot save up its idle moments for later, so every burst creates a backlog, and when there is little spare capacity the backlog takes a very long time to drain.

---

## Lab 14.1: The Bottleneck

**Objective:** Simulate a queue in front of a single pipeline stage, verify Little's law, and measure what happens as the load approaches capacity.

Our stage (think of an LLM summarization step) can process 10 items per second on average. Items arrive at random. We raise the arrival rate from 2 to 9.5 per second.

```python
"""
Lab 14.1: The Bottleneck
Queues, Little's law, and the cost of running near capacity
"""
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
MU = 10.0                # service rate: items per second the stage can process
N_ITEMS = 200_000

def simulate(arrival_rate):
    gaps = rng.exponential(1 / arrival_rate, N_ITEMS)        # time between arrivals
    service = rng.exponential(1 / MU, N_ITEMS)               # processing time of each item
    arrivals = np.cumsum(gaps)

    # Each item waits for whatever work is still ahead of it when it arrives
    wait = np.zeros(N_ITEMS)
    for i in range(1, N_ITEMS):
        wait[i] = max(0.0, wait[i - 1] + service[i - 1] - gaps[i])
    departures = arrivals + wait + service
    time_in_system = wait + service

    # Independent measurement of L: look at the system at random moments
    # and count the items that have arrived but not yet left
    moments = rng.uniform(arrivals[0], arrivals[-1], 50_000)
    in_system = (np.searchsorted(arrivals, moments, side="right")
                 - np.searchsorted(departures, moments, side="right"))
    return time_in_system.mean(), in_system.mean()

rates = [2.0, 5.0, 8.0, 9.0, 9.5]
measured_W = []
print("arrival  utilization   W measured   W theory    L counted   lambda * W")
for lam in rates:
    W, L = simulate(lam)
    measured_W.append(W)
    print(f"{lam:7.1f}  {lam / MU:10.0%}   {W:9.3f} s  {1 / (MU - lam):8.3f} s  {L:10.2f}   {lam * W:10.2f}")

rho = np.linspace(0.05, 0.97, 200)
plt.figure(figsize=(9, 5))
plt.plot(100 * rho, 1 / (MU - rho * MU), label="Theory: W = 1 / (mu - lambda)")
plt.plot([100 * lam / MU for lam in rates], measured_W, "o", markersize=8, label="Simulation")
plt.axhline(1 / MU, color="gray", linestyle=":", label="Processing time alone (0.1 s)")
plt.xlabel("Utilization of the stage (%)")
plt.ylabel("Average time in the system (s)")
plt.title("The Hockey Stick: Waiting Time vs. Load")
plt.legend(loc="upper left")
plt.grid(True, alpha=0.3)
plt.savefig('lab14_1_bottleneck.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Output of Lab 14.1: The Bottleneck](images/lab14_1_bottleneck.png)

### Analyzing the Results

| Arrival rate | Utilization | $W$ measured | $W$ theory | $L$ counted | $\lambda W$ |
| --- | --- | --- | --- | --- | --- |
| 2.0 /s | 20% | 0.126 s | 0.125 s | 0.25 | 0.25 |
| 5.0 /s | 50% | 0.199 s | 0.200 s | 1.00 | 0.99 |
| 8.0 /s | 80% | 0.500 s | 0.500 s | 3.97 | 4.00 |
| 9.0 /s | 90% | 1.065 s | 1.000 s | 9.63 | 9.59 |
| 9.5 /s | 95% | 1.804 s | 2.000 s | 17.11 | 17.14 |

1. **Little's law holds:** The last two columns were measured in completely different ways. One counts the items present at random moments; the other multiplies the arrival rate by the average time each item spent inside. They agree to within about 1% at every load.

2. **The stage never ran out of capacity, and delays still grew:** Processing one item takes 0.1 seconds. At 50% utilization an item spends 0.2 seconds in the system: half of its time is waiting. At 90% it spends about 1 second, ten times the processing time, even though the stage can handle more work than arrives.

3. **The curve is a hockey stick:** Going from 20% to 80% utilization adds 0.37 seconds. Going from 80% to 95% adds another 1.3 seconds. Near capacity, a small increase in traffic produces a large increase in delay, which is why a pipeline that "worked fine in testing" can fall over on a busy Monday.

4. **Near saturation even the measurement becomes unstable:** At 95% our 200,000-item simulation gives 1.8 seconds where theory says 2.0. Backlogs at high load are long-lived, so averages converge slowly. Real dashboards show the same thing: a nearly saturated system looks fine for an hour and then terrible for the next.

5. **The cures are the plumber's:** Widen the narrow section (run several workers in parallel), smooth the inflow (batch, schedule, or rate limit upstream), or reduce the flow (filter before the expensive stage). What you should not do is plan to run the bottleneck at 95%.

---

## The Physics of Glue Code

You have two main ways to build these pipelines: Hard Piping (Code) and Flexible Hose (No-Code).

### 1. Hard Piping (Python)

- **Pros:** Complete flexibility. You can manipulate individual atoms of data. No fee per operation (you pay only for hosting and for the APIs you call).
- **Cons:** High friction. You have to handle every error, retry loop, and authentication handshake yourself.

### 2. Flexible Hose (No-Code Platforms)

Tools like Zapier, Make, or n8n.

- **Pros:** Visual. Fast. "Drag and drop." They handle the authentication physics for you.
- **Cons:** Usually priced per "operation." Less control over complex logic.

A **script** runs once, top to bottom, when you start it. **Orchestration** is everything around the script that makes it a dependable service: what triggers it, what happens when a step fails, where items wait, what is logged, and who is told when it breaks. The rest of this chapter is about that difference.

---

## The Logic Valves: If-This-Then-That

A pipeline is not just a straight pipe. It needs valves. They are the logic gates of Chapter 13, applied to a flow.

- **Trigger (The Source):** What starts the flow? (e.g., "New Email arrives" or "Every morning at 9 AM"). A webhook or a schedule.
- **Filter (The Sieve):** Stop the flow if the data doesn't match criteria. (e.g., "If email subject does NOT contain 'Urgent', stop"). Filter early: every item removed before the AI step saves the cost of the most expensive stage.
- **Router (The Splitter):** Send flow left or right. (e.g., "If 'Sales', send to the sales channel. If 'Support', open a ticket").

Once a pipeline has branches, it is no longer a line but a graph. As long as no step depends, directly or indirectly, on its own output, the graph is a **Directed Acyclic Graph (DAG)**, and it can always be arranged in an order where every step runs after the steps it needs. Steps that do not depend on each other can run in parallel. Exercise 14.4 computes such an order.

---

## Lab 14.2: The "Intelligent News Analyst"

**Objective:** Build a complete Extract, Transform, Load pipeline whose stages can be swapped without touching the rest.

We will build a pipeline that:

- **Extracts:** Fetches the top news headlines about "AI" using a News API.
- **Transforms:** Uses GPT-4 to summarize them into a "cynical" 3-bullet briefing.
- **Loads:** Saves this briefing to a text file (or imagine sending it to a chat channel).

We will use Python as our orchestration layer. This is pure "Glue Code." Each stage comes in two versions: a live one that calls a real API, and an offline stand-in that needs no key. The pipeline uses the live stage when the corresponding key is set in your environment and the stand-in otherwise, so you can run it immediately and connect real services one at a time.

```python
"""
Lab 14.2: The Intelligent News Analyst
An Extract-Transform-Load pipeline with swappable stages
"""
import os
from datetime import datetime

import requests

# --- Configuration (The Control Panel) ---
# Keys are read from environment variables so they never end up in your code.
NEWS_API_KEY = os.environ.get("NEWS_API_KEY")      # Get from newsapi.org
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")

# 1. The Source (Extraction Pump)
def fetch_news(topic):
    """Live source: returns a list of {'title', 'description'} dictionaries."""
    url = "https://newsapi.org/v2/everything"
    params = {"q": topic, "apiKey": NEWS_API_KEY, "pageSize": 3}
    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()
    return response.json().get("articles", [])

def fetch_news_offline(topic):
    """Offline stand-in with the same output shape as the live source."""
    return [
        {"title": "Chip maker announces faster AI processor",
         "description": "The new design promises twice the speed at the same power."},
        {"title": "Study questions benchmark results",
         "description": "Researchers find several popular tests leak into training data."},
        {"title": "City trials AI traffic lights",
         "description": "Early figures suggest shorter queues at busy junctions."},
    ]

# 2. The Transformer (The AI Reactor)
def summarize_with_ai(raw_news):
    """Live transformer: sends the text to a chat completion API."""
    url = "https://api.openai.com/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json"
    }

    # Prompt Engineering (Initial Conditions)
    payload = {
        "model": "gpt-4",
        "messages": [
            {"role": "system", "content": "You are a cynical tech reporter. Summarize these stories into 3 short, punchy bullet points."},
            {"role": "user", "content": f"Here is the raw news:\n{raw_news}"}
        ]
    }

    response = requests.post(url, json=payload, headers=headers, timeout=60)
    response.raise_for_status()
    return response.json()['choices'][0]['message']['content']

def summarize_offline(raw_news):
    """Offline stand-in: keeps the headline of each story. No intelligence involved."""
    headlines = [line.split(":")[0].lstrip("- ") for line in raw_news.splitlines() if line]
    return "\n".join(f"* {headline}. (Allegedly.)" for headline in headlines)

# 3. The Sink (The Output)
def save_briefing(briefing):
    filename = f"briefing_{datetime.now().strftime('%Y-%m-%d')}.txt"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(briefing)
    return filename

# --- The Orchestration Loop ---
def run_pipeline(topic, source, transformer, sink):
    print(f">>> Starting Pipeline (source: {source.__name__}, transformer: {transformer.__name__})")

    # Step 1: Get Matter
    print("Fetching News...")
    try:
        articles = source(topic)
    except Exception as e:
        print(f"Pipeline aborted: the Source failed ({e}).")
        return None

    # Filter (The Sieve): drop items with missing fields before the expensive step
    articles = [a for a in articles if a.get("title") and a.get("description")]
    if not articles:
        print("Pipeline aborted: No input matter.")
        return None
    # Keep just the titles and descriptions to save tokens
    raw_data = "\n".join(f"- {a['title']}: {a['description']}" for a in articles)

    # Step 2: Apply Intelligence
    print(f"Analyzing {len(articles)} articles...")
    try:
        analysis = transformer(raw_data)
    except Exception as e:
        print(f"Pipeline aborted: the AI Reactor failed ({e}).")
        return None

    # Step 3: Store Result
    print("Saving Output...")
    filename = sink(analysis)
    print(f"Pipeline complete. Data saved to {filename}")

    print("\n--- Final Output ---")
    print(analysis)
    return analysis

# Execute: live stages if the keys are set, offline stand-ins otherwise
if __name__ == "__main__":
    run_pipeline(
        "Artificial Intelligence",
        source=fetch_news if NEWS_API_KEY else fetch_news_offline,
        transformer=summarize_with_ai if OPENAI_API_KEY else summarize_offline,
        sink=save_briefing,
    )
```

### Analyzing the Flow

Run without any keys, the script uses the offline stages and prints:

```plaintext
>>> Starting Pipeline (source: fetch_news_offline, transformer: summarize_offline)
Fetching News...
Analyzing 3 articles...
Saving Output...
Pipeline complete. Data saved to briefing_YYYY-MM-DD.txt

--- Final Output ---
* Chip maker announces faster AI processor. (Allegedly.)
* Study questions benchmark results. (Allegedly.)
* City trials AI traffic lights. (Allegedly.)
```

(The filename carries the date of the day you run it.)

1. **The structure is modular:** `run_pipeline` knows nothing about news or language models. It receives three functions and calls them in order. You can unplug `fetch_news` and plug in a `fetch_emails` function, and the rest of the pipeline still works. This is the hallmark of good engineering.

2. **The contract between stages is the data shape:** Any source will do, provided it returns a list of dictionaries with a `title` and a `description`. Any transformer will do if it takes text and returns text. These agreements are the pipe fittings: as long as the threads match, the parts are interchangeable.

3. **The offline stages are test equipment, not decoration:** They let you check the orchestration (ordering, filtering, error handling, file output) quickly, for free, and with the same result every time, before any money is spent on API calls. Professional pipelines are tested this way.

4. **The filter sits before the expensive stage:** Articles with missing fields are dropped before the transformer runs, and only titles and descriptions are sent on, not whole articles. In a pipeline with an LLM in it, tokens are the fuel bill.

5. **Each stage fails loudly and separately:** A failure in the source stops the run with a message saying which stage broke and why. Nothing half-finished is written to disk. Every network call has a timeout, so a silent server cannot hang the pipeline forever.

To go live, set the `NEWS_API_KEY` and `OPENAI_API_KEY` environment variables and run the same file. The orchestration code does not change.

---

## Circuit Breakers: Handling Failure

In physics, if a pipe bursts, you have a valve to shut off the water. In automation, APIs will fail. The internet hiccups. Servers crash.

You must implement Error Handling (Try/Except). If the News API returns a 500 Error, your script should not crash and burn. It should:

- **Catch** the error.
- **Wait** (sleep).
- **Retry** (exponential backoff with jitter, as in Lab 13.3), a limited number of times.
- **Alert** (send you a message saying "Pipeline Broken") when the retries are used up.
- **Park** the item that failed in a separate "dead letter" queue, so it can be inspected and replayed instead of silently disappearing.

For a service that is failing persistently, add a **circuit breaker**, named after the electrical device. After several consecutive failures the breaker "opens" and the pipeline stops calling that service altogether for a cooling-off period, instead of queueing up thousands of doomed requests. After the pause it lets a single test request through, and closes again only if that succeeds.

**TIP: Idempotency.**

This is a fancy math word meaning "doing the same thing twice yields the same result." If your pipeline crashes halfway through, can you safely run it again?

- **Safe:** Reading news.
- **Unsafe:** Sending a payment. (You don't want to pay twice). Always design your write-actions to check "Did I already do this?" before acting.

The standard way to make an unsafe action safe is the **idempotency key**. The client attaches a unique ID to each logical operation (for example, the order number) and sends the same ID on every retry. The server remembers which IDs it has processed. When it sees one again, it does not repeat the work; it returns the stored result. Retries are what make pipelines reliable. Idempotency keys are what make retries safe. Lab 14.3 shows what happens with one and not the other.

---

## Lab 14.3: The Leaky Pipe

**Objective:** Measure how retries and idempotency keys change the outcome when a service fails in two different ways.

Our simulated payment service is unreliable. On 20% of calls the request is lost before it arrives. On another 20% the server *does the work* and then the reply is lost. From the client's side the two cases look identical: no answer. We process 500 orders in three ways.

```python
"""
Lab 14.3: The Leaky Pipe
Retries, lost replies, and idempotency keys
"""
import random

class PaymentService:
    """A flaky API. Some failures happen before the work, some after it."""
    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.ledger = []            # every charge actually made
        self.processed = {}         # idempotency key -> stored receipt

    def charge(self, order_id, amount, idempotency_key=None):
        roll = self.rng.random()
        if roll < 0.20:
            raise ConnectionError("request lost on the way to the server")

        if idempotency_key is not None and idempotency_key in self.processed:
            # We have seen this operation before: do NOT charge again,
            # just look up the receipt we issued the first time
            receipt = self.processed[idempotency_key]
        else:
            self.ledger.append((order_id, amount))      # the customer is charged
            receipt = f"receipt-{len(self.ledger)}"
            if idempotency_key is not None:
                self.processed[idempotency_key] = receipt

        if roll < 0.40:
            raise TimeoutError("charged, but the reply was lost on the way back")
        return receipt

def call_with_retry(action, max_attempts):
    """Try the action up to max_attempts times. Returns the result or None."""
    for attempt in range(max_attempts):
        try:
            return action()
        except (ConnectionError, TimeoutError):
            # A real client would sleep here: exponential backoff with jitter
            continue
    return None

def run(label, max_attempts, use_keys):
    service = PaymentService(seed=0)
    confirmed = 0
    for order_id in range(500):
        key = f"order-{order_id}" if use_keys else None
        receipt = call_with_retry(
            lambda: service.charge(order_id, 10, idempotency_key=key), max_attempts)
        if receipt is not None:
            confirmed += 1

    charged_orders = {order for order, _ in service.ledger}
    duplicates = len(service.ledger) - len(charged_orders)
    print(f"{label:28s} confirmed: {confirmed:3d}/500   customers charged: {len(charged_orders):3d}"
          f"   duplicate charges: {duplicates:3d}")

print("Each order should be charged exactly once.\n")
run("No retry", max_attempts=1, use_keys=False)
run("Retry (up to 6 attempts)", max_attempts=6, use_keys=False)
run("Retry + idempotency keys", max_attempts=6, use_keys=True)
```

### Analyzing the Results

| Strategy | Orders confirmed to the client | Customers actually charged | Duplicate charges |
| --- | --- | --- | --- |
| No retry | 315 of 500 | 403 | 0 |
| Retry (up to 6 attempts) | 498 of 500 | 500 | 158 |
| Retry + idempotency keys | 498 of 500 | 500 | 0 |

1. **Without retries, the books do not balance:** The client believes 315 orders went through. The service charged 403 customers. The difference, 88 orders, were charged without the client ever learning of it, and 97 orders were never charged at all. A pipeline with no retry logic silently loses work *and* silently does work it does not know about.

2. **Retries fix the failures and create a worse problem:** With up to six attempts, every customer is charged and 498 orders are confirmed. But there are now 158 duplicate charges. Every time the reply was lost, the client did the reasonable thing and tried again, and the server, seeing what looked like a new request, charged again.

3. **The client cannot tell the two failures apart:** "The request never arrived" and "the request succeeded but the answer never arrived" look identical from outside: silence. No amount of cleverness on the client side can distinguish them. The information has to come from the server.

4. **Idempotency keys make retries safe:** With a key on each order, all 500 customers are charged exactly once and there are no duplicates. When a retry arrives for an order that was already processed, the service recognizes the key and returns the original receipt without charging.

5. **A few items still need a human or a later replay:** Two orders used up all six attempts without a confirmed reply. These belong in the dead letter queue. Because they carry idempotency keys, replaying them later is harmless, whether or not the charge had already gone through.

---

## The "No-Code" Alternative (Make.com)

If the Python above looks scary, tools like Make (formerly Integromat) visualize this as bubbles.

- **Bubble 1 (HTTP Request):** Get News.
- **Line:** Connects Bubble 1 to 2.
- **Bubble 2 (LLM module):** Input = Data from Bubble 1.
- **Bubble 3 (Chat module):** Send Message = Result from Bubble 2.

This is "Visual Programming." It is exactly the same physics, just a different interface. The bubbles are your functions, the lines are your handoffs, and the platform supplies the triggers, the retries and the run history that you would otherwise write yourself.

**TIP: Choosing between pipe and hose.**

Reach for a no-code tool when the flow is simple, the volume is modest, the services involved have ready-made connectors, and the people who must maintain it do not write code. Reach for Python when you need custom logic, tests and version control, when the volume makes per-operation pricing painful, or when the data may not leave your own infrastructure. Many working systems use both: a no-code trigger that calls a small Python service for the hard part.

Whichever you choose, the laws of this chapter apply unchanged. Find the bottleneck. Leave headroom. Assume every call can fail in the middle. Make every write safe to repeat.

---

## Exercises

### Exercise 14.1: Find the Bottleneck

A pipeline has three stages: a fetcher that handles 50 documents per second, an LLM summarizer that handles 2 per second, and a database writer that handles 20 per second.

1. What is the throughput of the pipeline?
2. You run 4 summarizers in parallel. What is the throughput now?
3. How many parallel summarizers are worth paying for, and what limits the pipeline after that?

### Exercise 14.2: Little's Law at Work

1. Support tickets arrive at 90 per hour, and your dashboard shows that on average 15 are inside the automation at any moment. How long does a ticket spend in the system?
2. Your LLM step can process 12 documents per minute. Using $W = 1/(\mu - \lambda)$, compute the average time in the system at arrival rates of 6, 10, 11 and 11.8 per minute. At what utilization would you set an alert?

### Exercise 14.3: Swap the Source

Write a new source function for Lab 14.2, `fetch_support_tickets(topic)`, that returns three made-up support tickets in the same `title` / `description` format, and run the pipeline with it. Which other parts of the code did you have to change?

### Exercise 14.4: Order the Graph

A pipeline has these steps and dependencies: `summarize` needs `fetch_news` and `load_prompt`; `translate` needs `summarize`; `post_to_chat` needs `summarize`; `send_email` needs `translate`; `log_run` needs `post_to_chat` and `send_email`. Use Python's `graphlib` module to compute a valid execution order, and list which steps could run in parallel.

### Exercise 14.5: The Retry Budget

Each call to an API fails independently with probability 0.3.

1. What is the probability that an item fails 4 attempts in a row?
2. Out of 10,000 items, how many will end up in the dead letter queue with a limit of 4 attempts? With 6?
3. On average, how many calls are made per item when retrying until success? What does that do to your bill?

---

## Exercise Solutions

### Solution 14.1: Find the Bottleneck

1. $\min(50, 2, 20) = 2$ documents per second. The summarizer is the bottleneck.
2. Four summarizers handle 8 per second, so the throughput is $\min(50, 8, 20) = 8$.
3. Ten summarizers reach 20 per second, which matches the database writer. An eleventh buys nothing, because the bottleneck has moved to the writer.

**Expected Result:**

The bottleneck is a property of the whole pipeline, not of one stage. Each time you widen the narrowest section, look again for where the narrowest section now is. (And remember Lab 14.1: plan to run each stage well below its maximum rate.)

### Solution 14.2: Little's Law at Work

1. $W = L / \lambda = 15 / 90$ hours $= 10$ minutes.

2. With $\mu = 12$ per minute:

| Arrival rate (per minute) | Utilization | $W = 1/(\mu - \lambda)$ |
| --- | --- | --- |
| 6 | 50% | 10 seconds |
| 10 | 83% | 30 seconds |
| 11 | 92% | 60 seconds |
| 11.8 | 98% | 5 minutes |

**Expected Result:**

Between 50% and 83% utilization the delay triples; between 92% and 98% it grows fivefold. A sensible alert sits around 70% to 80%, while there is still time to add capacity before the queue takes off.

### Solution 14.4: Order the Graph

```python
from graphlib import TopologicalSorter

# step -> the steps it depends on
dependencies = {
    "summarize": {"fetch_news", "load_prompt"},
    "translate": {"summarize"},
    "post_to_chat": {"summarize"},
    "send_email": {"translate"},
    "log_run": {"post_to_chat", "send_email"},
}

sorter = TopologicalSorter(dependencies)
sorter.prepare()
wave = 1
while sorter.is_active():
    ready = sorted(sorter.get_ready())          # everything whose inputs are complete
    print(f"Wave {wave}: {', '.join(ready)}")
    sorter.done(*ready)
    wave += 1
```

**Expected Result:**

```
Wave 1: fetch_news, load_prompt
Wave 2: summarize
Wave 3: post_to_chat, translate
Wave 4: send_email
Wave 5: log_run
```

Steps listed in the same wave do not depend on each other and can run in parallel: fetching the news while loading the prompt, and posting to chat while translating. The pipeline needs five waves, not seven sequential steps. If you add a dependency that creates a loop (say, `fetch_news` needs `log_run`), `graphlib` raises a `CycleError`: a pipeline with a cycle has no valid order, which is why the graph must be acyclic.

### Solution 14.5: The Retry Budget

```python
p_fail = 0.3
for attempts in [4, 6]:
    p_dead = p_fail ** attempts
    print(f"{attempts} attempts: P(all fail) = {p_dead:.4%} -> about {10_000 * p_dead:.0f} of 10,000 items")
print(f"Average calls per item when retrying until success: {1 / (1 - p_fail):.2f}")
```

**Expected Result:**

1. $0.3^4 = 0.81\%$.
2. About 81 of 10,000 items with a limit of 4 attempts, and about 7 with a limit of 6. Two more attempts cut the dead letter queue by a factor of eleven.
3. $1 / (1 - 0.3) = 1.43$ calls per item on average. An API that fails 30% of the time raises your call volume, and your bill, by 43%. Retries are cheap insurance, but they are not free, and the extra calls also count against your rate limit.

---

## Chapter Summary

In this chapter, you've learned:

1. **Flow is conserved, so the bottleneck rules:** A pipeline's throughput is the rate of its slowest stage. Speeding up anything else changes nothing.

2. **Queues obey simple laws:** Little's law, $L = \lambda W$, connects the backlog, the arrival rate and the delay, and waiting time explodes as a stage approaches full utilization. Leave headroom.

3. **Good pipelines are modular:** Extract, Transform and Load are separate functions with agreed data shapes between them, so any stage can be replaced or tested alone.

4. **Failure is a design input:** Catch, wait, retry, alert, and park what cannot be processed. Open a circuit breaker when a service is down.

5. **Retries need idempotency:** A lost reply looks the same as a lost request. Without idempotency keys, retrying turns failures into duplicates; with them, each operation happens exactly once.

**REMEMBER:** A demo pipeline moves data from A to B. A production pipeline knows what to do when A is slow, B is down, and the item in the middle was already half processed. The difference is the engineering.

---

## Looking Ahead

We have wired the brain into the world. In Chapter 15, the final chapter, we compress everything in this book into three lists of ten: the laws to remember, the mistakes to avoid, and the tools to keep on your workbench.

---

[Previous: Chapter 13](19-chapter-13.md) | [Contents](SUMMARY.md) | [Next: Chapter 15](21-chapter-15.md)
