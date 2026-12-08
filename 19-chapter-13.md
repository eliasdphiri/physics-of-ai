# Part V: The Circuitry of Productivity (Workflow Automation)

# Chapter 13: Logic Gates and APIs: The Electronics of Automation

## In This Chapter
- Logic Gates: The Switches Behind Every Rule
- The Internet as a Printed Circuit Board
- APIs: The Connectors (Pins and Voltages)
- JSON: The Electrons of Modern Data
- HTTP Methods, Status Codes, and Idempotency
- Webhooks: The Interrupt Signals
- Rate Limits: Fuses, Capacitors, and Backoff
- Labs: From Gates to Rules, the Hand-Wired Request, and the Thundering Herd

---

## A Brain Needs Nerves

In the previous parts, we built "Brains." But a brain in a jar is useless. It needs nerves to sense the world and muscles to change it.

In the digital world, Workflow Automation is the nervous system. It connects the Brain (AI) to the Organs (Gmail, Excel, Slack, Salesforce).

We don't need quantum mechanics here. We need Electronics. We need to understand how signals flow from one service to another, what shape they have, and what happens when a wire is overloaded.

---

## Logic Gates: The Atoms of Decision

Every digital device is built from one component: the transistor, a switch that is opened or closed by a voltage instead of a finger. A switch has two states, which we call 0 and 1.

Wire a few switches together and you get a **logic gate**, a circuit whose output depends on its inputs according to a fixed rule:

- **AND:** two switches in series. Current flows only if the first *and* the second are closed.
- **OR:** two switches in parallel. Current flows if either one is closed.
- **NOT:** an inverter. The output is the opposite of the input.

| A | B | A AND B | A OR B | NOT A | A NAND B |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | 1 | 1 |
| 0 | 1 | 0 | 1 | 1 | 1 |
| 1 | 0 | 0 | 1 | 0 | 1 |
| 1 | 1 | 1 | 1 | 0 | 0 |

The last column, NAND ("not and"), has a remarkable property: it is **universal**. Every other gate, and therefore every digital circuit ever made, can be built from NAND gates alone. A processor with billions of transistors is, logically, one simple component repeated.

Why does a book about AI and automation care? Because every automation you will ever build is a logic circuit made of data instead of voltage:

> *IF the email is urgent AND it comes from my manager, OR the subject says the server is down, THEN send an alert.*

The **trigger** is the input signal. The **filter** is a combination of gates. The **action** is the output. Drag-and-drop automation tools draw these as boxes and arrows, but underneath they are the same AND, OR and NOT.

---

## Lab 13.1: From Gates to Rules

**Objective:** Build all the basic gates from NAND alone, use them to add two binary digits, and then use the same gates as an automation rule.

```python
"""
Lab 13.1: From Gates to Rules
Building logic from NAND, then routing email with it
"""

nand_count = 0

def NAND(a, b):
    """The only primitive. Everything below is built from it."""
    global nand_count
    nand_count += 1
    return 0 if (a and b) else 1

def NOT(a):
    return NAND(a, a)

def AND(a, b):
    return NOT(NAND(a, b))

def OR(a, b):
    return NAND(NOT(a), NOT(b))

def XOR(a, b):
    # True if exactly one input is on
    return AND(OR(a, b), NAND(a, b))

# 1. Truth tables
print(" A B | AND  OR  XOR  NAND")
for a in (0, 1):
    for b in (0, 1):
        print(f" {a} {b} |  {AND(a, b)}    {OR(a, b)}    {XOR(a, b)}    {NAND(a, b)}")

# 2. Arithmetic from logic: the half adder
#    Adding two bits gives a sum bit and a carry bit
print("\n A + B = carry sum")
for a in (0, 1):
    for b in (0, 1):
        print(f" {a} + {b} =   {AND(a, b)}    {XOR(a, b)}")

# 3. The same gates as an automation rule
def should_alert(email):
    """IF (urgent AND from the manager) OR server is down THEN alert."""
    urgent = int("urgent" in email["subject"].lower())
    from_manager = int(email["sender"] == "manager@example.com")
    server_down = int("server down" in email["body"].lower())
    return OR(AND(urgent, from_manager), server_down)

inbox = [
    {"sender": "manager@example.com", "subject": "URGENT: budget", "body": "Call me."},
    {"sender": "newsletter@example.com", "subject": "Urgent sale!", "body": "50% off."},
    {"sender": "monitor@example.com", "subject": "Status", "body": "Server down in rack 4."},
    {"sender": "manager@example.com", "subject": "Lunch?", "body": "Friday at noon."},
]

print("\nRouting the inbox:")
nand_count = 0
for email in inbox:
    decision = "ALERT " if should_alert(email) else "ignore"
    print(f"  {decision} <- {email['sender']:24s} {email['subject']}")
print(f"\nNAND gates evaluated to route 4 emails: {nand_count}")
```

### Analyzing the Results

```
 A B | AND  OR  XOR  NAND          A + B = carry sum
 0 0 |  0    0    0    1           0 + 0 =   0    0
 0 1 |  0    1    1    1           0 + 1 =   0    1
 1 0 |  0    1    1    1           1 + 0 =   0    1
 1 1 |  1    1    0    0           1 + 1 =   1    0

Routing the inbox:
  ALERT  <- manager@example.com      URGENT: budget
  ignore <- newsletter@example.com   Urgent sale!
  ALERT  <- monitor@example.com      Status
  ignore <- manager@example.com      Lunch?

NAND gates evaluated to route 4 emails: 20
```

1. **One component is enough:** NOT, AND, OR and XOR were all defined by calling NAND, and their truth tables come out right. Nothing else was needed.

2. **Arithmetic is logic:** The half adder computes $1 + 1 = 10$ in binary (carry 1, sum 0) with an AND and an XOR. Chain such adders and you can add numbers of any size. Every calculation in this book, including the training of neural networks, is ultimately performed this way.

3. **The rule is a circuit:** The newsletter shouts "Urgent" but is not from the manager, so the AND gate blocks it. The monitoring message is neither urgent nor from the manager, but the OR gate lets it through because the server is down. The manager's lunch invitation passes no gate at all.

4. **Decisions cost almost nothing:** Routing four emails took 20 NAND evaluations, five per email. A rule like this is fast, cheap, and gives the same answer every time, which are three things an LLM is not. A sound automation uses gates for everything that can be stated as a rule and saves the language model for what cannot, such as judging whether a message *sounds* urgent when the word never appears.

5. **Garbage in, logic out:** The gates are perfect. The weak points are the three lines that turn messy text into clean 0s and 1s. In practice, most of the work in automation is at that boundary between the analog world and the digital rule.

---

## The Circuit Board: The API Economy

Imagine the internet not as a cloud, but as a giant circuit board.

- Google Sheets is a chip.
- Slack is a chip.
- An LLM provider is a chip.

These chips have pins called APIs (Application Programming Interfaces). To build an automation, we wire the "Output Pin" of the mail service to the "Input Pin" of the language model.

A chip's datasheet tells an engineer which pin does what and what voltage it expects. An API's documentation does the same job: it lists the **endpoints** (the addresses you can call), the data each one expects, and what it sends back. You do not need to know how the chip works inside. You need to respect the contract at its pins.

---

## The Signal: JSON (JavaScript Object Notation)

In a copper wire, electrons flow. In an Automation wire, JSON flows. JSON is a text format that represents data as key-value pairs.

```json
{
  "sender": "boss@company.com",
  "subject": "Urgent",
  "body": "Fix the server.",
  "priority": 1,
  "attachments": [],
  "read": false
}
```

This is the "packet" of energy that travels through our wires. The whole format fits in a paragraph. A JSON value is one of: an **object** (keys and values in curly braces), an **array** (an ordered list in square brackets), a **string** in double quotes, a **number**, `true`, `false`, or `null`. Objects and arrays can be nested inside each other to any depth. That is all. Most modern web APIs speak it, although you will still meet older formats such as XML.

JSON is text, so it must be converted at each end of the wire. In Python, `json.dumps()` turns a dictionary into a JSON string (serialization) and `json.loads()` turns the string back into a dictionary.

**WARNING: Measure before you connect.**

An engineer checks a signal with a multimeter before wiring it to a delicate component. Do the same with data. A payload from another system may be missing a key, or carry a string where you expected a number. Validate the shape of every incoming packet before acting on it, as you did for LLM output in Chapter 9.

---

## The Connector: HTTP

HTTP is the protocol that carries the packets. Every exchange has the same two halves.

A **request** consists of:
- a **method** (the verb: what you want to do),
- a **URL** (the address of the pin),
- **headers** (metadata, such as the format of the data and your credentials),
- an optional **body** (the JSON payload).

A **response** consists of a **status code**, headers, and usually a body.

### The Methods

Think of the HTTP verbs as the different signals we can send to a pin.

| Method | Purpose | Analogy | Safe to repeat? |
| --- | --- | --- | --- |
| **GET** | Read data. "Give me the rows in this spreadsheet." | Measuring voltage with a multimeter | Yes |
| **POST** | Create data or trigger an action. "Send this message." | Pressing a button that dispenses a ticket | **No** |
| **PUT** | Replace data. "Set this customer's status to 'Active'." | Setting a dial to a position | Yes |
| **PATCH** | Modify part of the data. | Nudging a dial | Depends on the API |
| **DELETE** | Destroy data. | Cutting a wire | Yes |

The last column is the most important idea in this chapter. An operation is **idempotent** if doing it twice has the same effect as doing it once. Setting a dial to 5 is idempotent: set it again and it is still at 5. Pressing a ticket button is not: press twice, get two tickets. The HTTP standard defines GET, PUT and DELETE as idempotent and POST as not.

Networks fail. Sooner or later a request will time out and you will not know whether it arrived. If the operation is idempotent, you can simply send it again. If it is not, a blind retry may send the message twice or charge the customer twice. We will build the remedy, the idempotency key, in Chapter 14.

### The Status Codes

The first digit of the status code tells you who is responsible for what happens next.

- **2xx: Success.** 200 OK, 201 Created, 204 No Content.
- **3xx: Redirection.** The resource is elsewhere.
- **4xx: Your fault.** 400 Bad Request, 401 Unauthorized, 404 Not Found, 429 Too Many Requests. Sending the identical request again will usually fail again (429 is the exception: wait, then retry).
- **5xx: The server's fault.** 500 Internal Server Error, 503 Service Unavailable. Often temporary, so retrying later makes sense.

---

## Lab 13.2: The Hand-Wired Request

**Objective:** Speak HTTP and JSON by hand to a live API, and observe the difference between idempotent and non-idempotent methods.

Before we use drag-and-drop tools (like Zapier), we must understand the physics. So that the lab works without any account or internet connection, we first build a tiny API server of our own with Python's standard library, run it on this computer, and then use the `requests` library to "shake hands" with it.

```python
"""
Lab 13.2: The Hand-Wired Request
Speaking HTTP and JSON to an API, by hand
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import requests

# 1. The Chip: a tiny API server with an in-memory database
posts = {}
next_id = [1]

class PostsAPI(BaseHTTPRequestHandler):
    def reply(self, status, body=None):
        data = json.dumps(body).encode() if body is not None else b""
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def read_json(self):
        length = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(length))

    def post_id(self):
        # "/posts/3" -> 3      "/posts" -> None
        parts = self.path.strip("/").split("/")
        return int(parts[1]) if len(parts) == 2 else None

    def do_GET(self):
        pid = self.post_id()
        if pid is None:
            self.reply(200, list(posts.values()))
        elif pid in posts:
            self.reply(200, posts[pid])
        else:
            self.reply(404, {"error": "Not Found"})

    def do_POST(self):
        try:
            new_post = self.read_json()
        except json.JSONDecodeError:
            return self.reply(400, {"error": "Body is not valid JSON"})
        new_post["id"] = next_id[0]
        posts[next_id[0]] = new_post
        next_id[0] += 1
        self.reply(201, new_post)

    def do_PUT(self):
        pid = self.post_id()
        if pid not in posts:
            return self.reply(404, {"error": "Not Found"})
        posts[pid] = {**self.read_json(), "id": pid}
        self.reply(200, posts[pid])

    def do_DELETE(self):
        pid = self.post_id()
        if pid not in posts:
            return self.reply(404, {"error": "Not Found"})
        del posts[pid]
        self.reply(204)

    def log_message(self, *args):
        pass                                    # keep the console quiet

server = HTTPServer(("127.0.0.1", 0), PostsAPI)   # port 0: use any free port
threading.Thread(target=server.serve_forever, daemon=True).start()

# 2. The Target (The Endpoint)
url = f"http://127.0.0.1:{server.server_port}/posts"

# 3. The Payload (The Electron Packet)
payload = {
    "title": "The Physics of AI",
    "body": "Automation is just moving JSON from A to B.",
    "userId": 1
}

# 4. The Headers (The Protocol): we must tell the server we are speaking JSON
headers = {"Content-Type": "application/json; charset=UTF-8"}

def show(label, response):
    print(f"{label:34s} -> {response.status_code} {response.text}")

# 5. The Action and the Observation
show("POST /posts", requests.post(url, data=json.dumps(payload), headers=headers))
show("POST /posts (same request again)", requests.post(url, data=json.dumps(payload), headers=headers))
print(f"Posts stored on the server: {len(requests.get(url).json())}\n")

update = {"title": "The Physics of AI, 2nd edition", "body": "Still JSON.", "userId": 1}
show("PUT /posts/1", requests.put(f"{url}/1", json=update))
show("PUT /posts/1 (same request again)", requests.put(f"{url}/1", json=update))
print(f"Posts stored on the server: {len(requests.get(url).json())}\n")

show("DELETE /posts/2", requests.delete(f"{url}/2"))
show("DELETE /posts/2 (again)", requests.delete(f"{url}/2"))
show("GET /posts/99", requests.get(f"{url}/99"))
show("POST /posts with a broken body", requests.post(url, data="{title: oops", headers=headers))

server.shutdown()
```

Once this works, point the same client at a server on the real internet. The public testing API `jsonplaceholder` mimics a database and needs no key:

```python
import requests
import json

# 1. The Target (The Endpoint)
url = "https://jsonplaceholder.typicode.com/posts"

# 2. The Payload (The Electron Packet)
# We want to create a new blog post via API
payload = {
    "title": "The Physics of AI",
    "body": "Automation is just moving JSON from A to B.",
    "userId": 1
}

# 3. The Headers (The Protocol)
# We must tell the server we are speaking JSON
headers = {
    "Content-Type": "application/json; charset=UTF-8"
}

print(f"Connecting to {url}...")

# 4. The Action (POST Request)
response = requests.post(url, data=json.dumps(payload), headers=headers, timeout=10)

# 5. The Observation (Status Code)
# 201 means "Created" (Success)
# 404 means "Not Found"
# 500 means "Server Fire"
print(f"Status Code: {response.status_code}")

# 6. The Feedback
print("Server Response:")
print(response.text)
```

### Analyzing the Circuit

The local server run prints (bodies shortened):

```plaintext
POST /posts                        -> 201 {"title": "The Physics of AI", ..., "id": 1}
POST /posts (same request again)   -> 201 {"title": "The Physics of AI", ..., "id": 2}
Posts stored on the server: 2

PUT /posts/1                       -> 200 {"title": "The Physics of AI, 2nd edition", ..., "id": 1}
PUT /posts/1 (same request again)  -> 200 {"title": "The Physics of AI, 2nd edition", ..., "id": 1}
Posts stored on the server: 2

DELETE /posts/2                    -> 204
DELETE /posts/2 (again)            -> 404 {"error": "Not Found"}
GET /posts/99                      -> 404 {"error": "Not Found"}
POST /posts with a broken body     -> 400 {"error": "Body is not valid JSON"}
```

1. **Status 201 is the green light:** The electrons flowed, the server accepted the packet, and it did work. It echoes back our data with a new field, `"id": 1`: the server has assigned a database ID to our creation.

2. **POST is not idempotent:** Sending the identical request again produced a second post with `"id": 2`. If that second request had been a retry after a timeout, we would now have a duplicate. With a message or a payment instead of a blog post, that is a real incident.

3. **PUT is idempotent:** The same update sent twice leaves the server in the same state, with still only two posts stored. A PUT can be retried without fear.

4. **DELETE is idempotent in effect:** The second DELETE returns 404, a different status code, but the state of the server is the same after one call or two: the post is gone. Idempotency is a statement about the effect on the server, not about the response.

5. **The status code tells you whose move it is:** 404 and 400 are in the 4xx family: the request was wrong and repeating it unchanged will not help. The server did not crash on the broken body; it answered 400 and carried on, which is how a well-behaved chip treats a bad signal.

The second script sends the same POST across the internet. At the time of writing it returns status 201 and echoes the payload with `"id": 101`. (That service only pretends to store the data, so repeating the request gives 101 every time. Do not conclude from this that POST is idempotent.)

---

## The Interrupt: Webhooks

Standard automation is Polling.

- **You:** "Do I have mail?"
- **Server:** "No."
- **You (1 min later):** "Do I have mail?"
- **Server:** "No."

This is wasteful. Almost every request carries no information, and when mail does arrive you learn of it up to a minute late.

Computer hardware solved this problem decades ago. A processor does not ask the keyboard a thousand times a second whether a key was pressed. The keyboard raises an **interrupt**: a signal on a dedicated line that says "something happened, come and look."

A Webhook is an Interrupt Signal for the web. You tell the server: "Don't make me ask. When you get mail, you call me." You register a URL of your own, and when an event happens (for example, a payment succeeds), the server sends an HTTP POST with a JSON packet to that URL. This is Event-Driven Architecture.

Being called by the outside world brings three responsibilities:

- **Verify the caller.** Your webhook URL is a public door. Anyone who learns it can send a fake "payment succeeded" packet. Reputable services sign each delivery with a secret that only you and they know, and you must check the signature before believing the content (Exercise 13.4).
- **Expect duplicates.** If the sender does not receive your acknowledgment, it sends the event again. The same event can arrive twice, so your handler must be idempotent.
- **Answer quickly.** Acknowledge receipt at once and do slow work afterward. A sender that waits too long will assume failure and retry.

---

## Rate Limits: Fuses, Capacitors, and Backoff

APIs are not infinite energy sources. A server can handle only so many requests per second, and it protects itself the way a circuit does: with a fuse. Send too many requests and you receive **429 Too Many Requests**, often with a `Retry-After` header saying how long to wait.

Many rate limiters work like a **capacitor**. Picture a bucket that holds at most $C$ tokens and is refilled at a steady rate of $r$ tokens per second. Each request spends one token. If the bucket is empty, the request is refused.

- A client that has been quiet finds a full bucket and may send a **burst** of up to $C$ requests at once.
- Over the long run nobody can exceed $r$ requests per second.

This is exactly a capacitor charged through a resistor: it can deliver a brief surge, but its sustained output is limited by the charging current. The design is called a **token bucket**.

What should a client do when it is refused? The obvious answer, "try again immediately," is the worst one: the server is refusing because it is busy, and the retry adds to the load. The standard answer is **exponential backoff**: wait 1 second, then 2, then 4, then 8, doubling each time.

But backoff has a subtle flaw, and it is one you have already studied. If a hundred clients are refused at the same moment and all wait exactly 1 second, they all return at the same moment. Then they all wait 2 seconds and collide again. The clients have become synchronized, like the oscillators of Lab 12.1, and synchronized load arrives in spikes that the bucket cannot absorb. The cure is to break the symmetry with randomness: each client waits a *random* time up to the backoff limit. This is called **jitter**.

---

## Lab 13.3: The Thundering Herd

**Objective:** Simulate a hundred clients hitting a rate-limited server at the same instant, and compare three retry strategies.

The server uses a token bucket with a capacity of 5 and a refill rate of 5 tokens per second. At $t = 0$ (think of a scheduled job at midnight, or a service coming back after an outage) 100 clients each need one successful request.

```python
"""
Lab 13.3: The Thundering Herd
Rate limits, exponential backoff, and jitter
"""
import random
import matplotlib.pyplot as plt

CAPACITY = 5.0       # token bucket size (the capacitor)
REFILL = 5.0         # tokens added per second (the charging current)
CLIENTS = 100
DT = 0.1             # simulation time step in seconds

def simulate(strategy, seed=0, horizon=3000.0):
    rng = random.Random(seed)
    tokens = CAPACITY
    next_try = [0.0] * CLIENTS          # when each client will next call
    failures = [0] * CLIENTS
    done = [False] * CLIENTS
    load = []                           # requests arriving in each time step
    t, total_requests = 0.0, 0

    while t < horizon and not all(done):
        if t > 0:
            tokens = min(CAPACITY, tokens + REFILL * DT)
        arriving = [c for c in range(CLIENTS) if not done[c] and next_try[c] <= t + 1e-9]
        rng.shuffle(arriving)
        for c in arriving:
            total_requests += 1
            if tokens >= 1.0:
                tokens -= 1.0           # 200 OK
                done[c] = True
            else:                       # 429 Too Many Requests
                failures[c] += 1
                if strategy == "Fixed 1 s retry":
                    wait = 1.0
                elif strategy == "Exponential backoff":
                    wait = min(60.0, 2.0 ** (failures[c] - 1))
                else:                   # exponential backoff with full jitter
                    wait = rng.uniform(0.0, min(60.0, 2.0 ** failures[c]))
                next_try[c] = t + max(wait, DT)
        load.append(len(arriving))
        t = round(t + DT, 10)

    return t, total_requests, load

strategies = ["Fixed 1 s retry", "Exponential backoff", "Exponential backoff + jitter"]
fig, axes = plt.subplots(1, 3, figsize=(16, 4), sharey=True)

print(f"{'Strategy':30s} all served after   requests sent   rejected (429)")
for ax, strategy in zip(axes, strategies):
    finished, total, load = simulate(strategy)
    print(f"{strategy:30s} {finished:13.1f} s   {total:13d}   {total - CLIENTS:14d}")
    shown = load[:600]                                   # first 60 seconds
    ax.bar([i * DT for i in range(len(shown))], shown, width=DT, color="firebrick")
    ax.axhline(CAPACITY, color="navy", linestyle="--", label="Bucket capacity")
    ax.set_title(strategy)
    ax.set_xlabel("Time (s)")
    ax.set_xlim(-1, 60)
    ax.grid(True, alpha=0.3)
axes[0].set_ylabel("Requests arriving per 0.1 s")
axes[0].legend(loc="upper right")

plt.tight_layout()
plt.savefig('lab13_3_thundering_herd.png', dpi=150, bbox_inches='tight')
plt.show()
```

![Output of Lab 13.3: The Thundering Herd](images/lab13_3_thundering_herd.png)

### Analyzing the Results

| Strategy | All 100 clients served after | Requests sent | Rejected with 429 |
| --- | --- | --- | --- |
| Fixed 1 s retry | 19.1 s | 1,050 | 950 |
| Exponential backoff | 843.1 s | 1,050 | 950 |
| Exponential backoff + jitter | 41.0 s | 404 | 304 |

1. **The ideal is 100 requests in about 19 seconds:** The bucket starts with 5 tokens and gains 5 per second, so serving 100 clients cannot take less than 19 seconds, and it need not take more than 100 requests. Every strategy should be judged against that.

2. **Fixed retries are fast and brutal:** The herd returns every second, in step. Five clients get through each time and everyone else is refused again. The work finishes in the minimum time, but the server had to answer 1,050 requests to serve 100, and 950 of them were wasted. If the server were struggling instead of merely rate limiting, this hammering is what would keep it down.

3. **Plain exponential backoff is the worst of both:** The clients wait longer and longer, but they wait *together*. Each wave arrives as a single spike (visible at 1, 3, 7, 15 and 31 seconds in the middle panel), finds only 5 tokens in the bucket, and 5 clients succeed. Once the waits reach the 60-second cap, the system serves 5 clients per minute. It takes 843 seconds, fourteen minutes, and still sends 1,050 requests. The bucket sat full and idle almost the whole time.

4. **Jitter breaks the synchronization:** With random waits the clients spread out, and the load in the right-hand panel hovers near the level the bucket can sustain. All clients are served in 41 seconds with 404 requests. That is twice the ideal time, but with 2.6 times fewer requests than either alternative and twenty times faster than backoff without jitter.

5. **This is Lab 12.1 again:** Identical clients with an identical rule and a shared starting signal lock into step, exactly like coupled oscillators. Synchronization was the goal there. Here it is the disease, and randomness is the medicine. When many copies of your automation run on the same schedule, add jitter to the schedule too.

---

## Authentication: The Key

Most APIs are locked. You need a Key (API Token) to open the door. This key usually goes in the Header: `Authorization: Bearer sk-123456789...`

Never share this key. It is the password to your bank account, your cloud servers, and your AI quotas. Anyone who holds it *is* you, as far as the server can tell.

Three habits prevent most accidents:

- **Keep keys out of code.** Read them from an environment variable or a secrets manager. A key typed into a script will sooner or later be committed to a repository or pasted into a chat.
- **Grant the least privilege.** If the automation only reads a spreadsheet, give its key read-only access to that spreadsheet and nothing more.
- **Rotate.** Replace keys on a schedule and immediately after any suspicion of a leak.

---

## Exercises

### Exercise 13.1: Four Gates

The XOR in Lab 13.1 uses six NAND gates. Build an XOR from exactly four, and verify its truth table. (Hint: compute `NAND(a, b)` once and reuse it.)

### Exercise 13.2: Safe to Retry?

For each operation, say whether a blind retry after a timeout is safe, and why: (a) GET the list of open orders; (b) POST a new order; (c) PUT a customer's shipping address; (d) DELETE a draft; (e) POST "add 10 units to stock"; (f) PUT "set stock to 50 units." How could you redesign (e) to make it safe?

### Exercise 13.3: Triage by Status Code

Write a function `next_step(status_code)` that returns `"done"`, `"retry later"` or `"fix the request"`, and test it on 200, 201, 204, 400, 401, 404, 429, 500 and 503.

### Exercise 13.4: Check the Signature

A webhook provider signs each delivery by computing an HMAC-SHA256 of the raw body with a shared secret and sending the result in a header. Write `sign(secret, body)` and `verify(secret, body, signature)`. Show that a genuine delivery passes and that changing a single character of the body (for example the amount) fails.

### Exercise 13.5: Sizing the Capacitor

A token bucket has a capacity of 10 and refills at 2 tokens per second. It is full when a burst of 25 requests arrives at once, and each refused request waits in a queue to be served as soon as a token appears. How many requests are served immediately? How long until the last one is served? What sustained rate can a client keep up forever?

---

## Exercise Solutions

### Solution 13.1: Four Gates

```python
def NAND(a, b):
    return 0 if (a and b) else 1

def XOR(a, b):
    shared = NAND(a, b)                          # gate 1
    return NAND(NAND(a, shared), NAND(b, shared))  # gates 2, 3 and 4

for a in (0, 1):
    for b in (0, 1):
        print(a, b, "->", XOR(a, b))
```

**Expected Result:**

The output column reads 0, 1, 1, 0: on exactly when the inputs differ. The intermediate signal `shared` is computed once and wired to two places, which is how real circuits save components.

### Solution 13.2: Safe to Retry?

(a) Safe: reading changes nothing. (b) Not safe: a second POST may create a second order. (c) Safe: the address ends up the same however many times it is set. (d) Safe: once the draft is gone, deleting it again changes nothing (the second call returns 404, which the client should treat as "already done"). (e) Not safe: two deliveries add 20 units. (f) Safe: the stock is 50 either way.

**Expected Result:**

The rule is that *absolute* operations ("set to X") are idempotent and *relative* ones ("add X") are not. To make (e) safe, either turn it into an absolute operation, or attach a unique request ID so the server can recognize and ignore a repeat. That ID is an idempotency key.

### Solution 13.3: Triage by Status Code

```python
def next_step(status_code):
    if 200 <= status_code < 300:
        return "done"
    if status_code == 429 or status_code >= 500:
        return "retry later"
    return "fix the request"

for code in [200, 201, 204, 400, 401, 404, 429, 500, 503]:
    print(code, "->", next_step(code))
```

**Expected Result:**

200, 201 and 204 give "done". 400, 401 and 404 give "fix the request": the payload is malformed, the key is wrong, or the address does not exist, and no amount of waiting will change that. 429, 500 and 503 give "retry later", with backoff and jitter. A production version would also read the `Retry-After` header when one is present, and would give up after a maximum number of attempts.

### Solution 13.4: Check the Signature

```python
import hashlib
import hmac

def sign(secret, body):
    return hmac.new(secret.encode(), body.encode(), hashlib.sha256).hexdigest()

def verify(secret, body, signature):
    # compare_digest takes the same time whether or not the strings match,
    # so an attacker cannot learn the signature one character at a time
    return hmac.compare_digest(sign(secret, body), signature)

secret = "demo-secret-do-not-use"
body = '{"event": "payment.succeeded", "amount": 100}'
signature = sign(secret, body)                  # computed by the sender

print("Genuine delivery:", verify(secret, body, signature))
tampered = body.replace("100", "900")
print("Tampered body:   ", verify(secret, tampered, signature))
print("Wrong secret:    ", verify("guess", body, signature))
```

**Expected Result:**

`True`, `False`, `False`. An attacker who intercepts or invents a delivery cannot produce a valid signature without the secret, and changing one character of the body changes the signature completely. Note that the check must use the raw body exactly as received: parsing the JSON and serializing it again can reorder keys or change spacing, and the signature will no longer match.

### Solution 13.5: Sizing the Capacitor

The bucket holds 10 tokens, so 10 requests are served immediately. The remaining 15 are served as tokens arrive at 2 per second: the last one is served after $15 / 2 = 7.5$ seconds. The sustained rate is the refill rate, 2 requests per second, whatever the capacity.

**Expected Result:**

Capacity sets the size of the burst you can absorb; the refill rate sets the long-run throughput. They are independent dials, like the capacitance and the charging current of the circuit this design imitates.

---

## Chapter Summary

In this chapter, you've learned:

1. **Every rule is a logic circuit:** Triggers, filters and actions are AND, OR and NOT applied to data, and all of them can be built from a single universal gate.

2. **APIs are pins with a contract:** A request is a method, a URL, headers and a body; a response is a status code and a body. JSON is the signal that travels between them, and it should be validated on arrival.

3. **Idempotency decides what you may retry:** GET, PUT and DELETE can be repeated safely. POST cannot, and blind retries of it create duplicates.

4. **Webhooks replace polling with interrupts:** The server calls you when something happens, which means you must verify signatures, tolerate duplicates and answer quickly.

5. **Rate limits are fuses, and synchronized retries blow them:** A token bucket allows short bursts and a fixed sustained rate. Exponential backoff with jitter spreads clients out in time so the server can recover.

**REMEMBER:** Reliable automation is less about the happy path than about the failures: the timeout, the duplicate, the refusal. Know which requests are safe to repeat, and never retry in step with everyone else.

---

## Looking Ahead

Now that we understand the raw electronics (gates, APIs and JSON), we can stop wiring things by hand. In Chapter 14, we will connect these components into complete pipelines, study how work flows and queues up inside them, and use Integration Tools (the breadboards of the internet) to build autonomous workflows without writing boilerplate code.

---

[Previous: Part V](18-part-5-circuitry.md) | [Contents](SUMMARY.md) | [Next: Chapter 14](20-chapter-14.md)
