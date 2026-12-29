# Build a Python assistant that checks its answers

**What are we building?** A program that takes a question in everyday language, finds the information it needs, uses that information to work out an answer, and lets us check how it got there.

Imagine you work for a company that keeps other companies' websites online. This message arrives from a customer.

> Our site went down last night. We reported it at 11:52 pm. We heard back at 12:11 am. Do you owe us money?

You can calculate how long they waited. Can you tell whether the company owes them money yet?

**One piece is missing.** You need the company's promise to the customer. If it promised a reply within 15 minutes, a 19-minute wait was late. If it promised 60 minutes, the same wait was on time. A confident answer based on the message alone could be wrong.

### First solve it yourself

Suppose you find these rules in the company's agreement.

* This outage was unplanned. A complete outage is called **P1**. The first reply from a person must arrive within **15 minutes**. An automated email does not count.
* If the reply is late, the customer gets a **credit**, an amount taken off the bill. The credit goes on the bill for the month the problem was reported.

Now read the record. All the times use the same clock.

| When | What happened | Does it matter? |
|---|---|---|
| March 31, 11:52 pm | The customer reported the outage. | Start the clock. The report belongs to March. |
| March 31, 11:53 pm | An automatic email confirmed receipt. | Keep waiting for a person. |
| April 1, 12:11 am | An engineer replied. | Stop the clock. |

Eight minutes passed before midnight and eleven more after it. That makes **19 minutes**. The limit was 15 minutes, so the reply was **4 minutes late**.

> **Our answer to the customer**
>
> Yes. You qualify for a credit on your March bill. A person replied after 19 minutes, four minutes past the deadline.

This is the answer our first assistant should be able to explain. Later we'll ask it to check a month of reports, where a duplicate can make the calculation wrong even when the final bill looks right.

### Why build an agent?

If every question gave us the same two numbers, a calculator would be enough. But a user might give us only a file, ask about a web page, or ask which objects appeared together in a video. The work changes with the question.

A **language model** is software that can interpret a written request and generate a reply. It can suggest what to do next. A **tool** is a specific operation our program can perform, such as opening a file or adding numbers. An **agent** is the program that brings them together. It can ask for an action, look at the result and decide whether it has enough information to answer.

| What you just did | What our program needs to do |
|---|---|
| Ask what the customer wants | Understand the question |
| Notice the missing deadline | Decide what to look for |
| Open the agreement | Use a file-reading tool |
| Compare 19 with 15 | Calculate from the actual values |
| Check whether the automatic email counts | Verify the answer against the rule |
| Write to the customer | Return a clear answer |

That sequence is the idea behind this repository, the folder containing the project. We built it for the Hugging Face Agents Course. The course uses questions from **GAIA**, a collection of problems that test how well an assistant can find and combine information. Our customer story is a fictional example you can check yourself.

We will build up to two ways of organizing that work. In one, a language model chooses the next action. In the other, Python rules guide the work and a model can write a program for the calculation. Both can run code. We will follow the same customer story through both designs.

**Start with [lesson 01](#01-was-the-reply-late).** You can read the entire course without installing anything. Each lesson takes one part of the problem. Try answering it before looking at the output, the result that appears when the code runs.

## Choose a path

**First time writing code?** Follow the numbered lessons in order. The first three use only basic Python. You can leave the optional sections closed. They connect the ideas to the larger project once you feel ready.

**Want to try it yourself?** Open the [First steps in Python notebook](../examples/00_python.ipynb). Run the 16 practice cells in order. You can change the times, test different deadlines and read a page of rules without installing this project. When you reach the end, [continue with the graph](#step-4--let-the-project-connect-them).

| Part | Lessons | What you will be able to do |
|---|---|---|
| A. Solve one small problem | [01](#01-was-the-reply-late) · [02](#02-where-a-function-begins-and-ends) · [03](#03-look-up-the-rule) | Calculate a delay, read an indented function and find the right deadline |
| B. Connect the steps | [04](#04-connect-two-steps) · [05](#05-give-the-assistant-a-question) | Follow the information from a question to an answer |
| C. See how the assistant decides | [06](#06-what-the-model-sees) · [07](#07-make-a-plan) · [08](#08-keep-track-of-evidence) · [09](#09-follow-one-incident) | Read the exact question, plan, file and decision for one incident |
| D. Check a month of records | [10](#10-check-a-whole-month) · [11](#11-run-and-replay-the-code) · [12](#12-choose-the-right-tool) | Follow a program into execution, check its rows and identify missing evidence |
| E. Test what you built | [13](#13-check-the-answer) · [14](#14-find-the-first-mistake) · [15](#15-measure-results) · [16](#16-add-a-small-tool) | Diagnose a mistake, measure success and add a tool yourself |

The example notebooks walk through [one customer request](../examples/01_incident.ipynb), [a monthly audit](../examples/02_monthly_audit.ipynb) and [the measured results](../examples/03_evaluation.ipynb). The first two use prepared replies in place of a live language model. Both run the workflow and read files. The monthly example also executes Python. The third uses totals from earlier live experiments.

<details>
<summary>Optional setup · How to run the examples on your computer</summary>

**Python** is a language for writing instructions a computer can execute. A **cell** is one box of instructions in a notebook. Run it with **Shift + Enter**. Text below it is what the computer produced. Only copy the Python boxes, leaving the expected output on the page.

Use Python 3.11 or later. You can open the practice notebook in Jupyter or paste the Python examples in order into a blank notebook. Keep the same notebook open. Later cells reuse names introduced earlier.

To use the full project, open a terminal, the window where you type commands. Start in the project folder containing `README.md` and `gaia_agent/`. These commands create a separate place for the project's software, install the packages and open JupyterLab, a program for working with notebooks. The activation command shown is for macOS or Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-notebook.txt
jupyter lab
```

Create a Python notebook in that top folder for the course examples. Run the existing notebooks from their own folders. Installing packages may use the internet. This tutorial's Python boxes work offline and need no keys. The full monthly audit notebook also needs [Docker and its Python image](python-workspace.md#set-up-local-docker). The [live examples](../examples/live.md) can incur charges.

</details>

<details>
<summary>Optional reference · Where to find each part of the project</summary>

This guide follows the implementation in the same checkout. A revision is a saved version of the code. Use the same revision for the lesson and its linked sources. The [file and class index](#source-map) groups modules and classes by responsibility. Use the [glossary](architecture/glossary.md), [entry points](#scripts-and-entry-points), [test map](#test-map) or the [debugging table](#diagnose-a-failure) for a specific question.

In the local browser edition, select a linked Python name to see its source beside the lesson. Select a diagram to enlarge it. Press Escape to return. You can finish each lesson before following any of those links.

To build that edition, use a Git checkout of this branch. From the project folder with your Python environment active, run the following commands. Open `results/tutorial.html` in your browser when the second command finishes.

```bash
python -m pip install -r requirements-review.txt
python -m scripts.tutorial
```

</details>

## 01 Was the reply late

**Goal.** Make the computer answer one part of the customer's question. How many minutes late was the human reply?

We already know the answer by hand. That makes it a good first test. We can spot a wrong result immediately.

### Write one instruction

A **program** is a set of instructions a computer follows. The language we use is **Python**. It reads these instructions from top to bottom. In the first box, `+` adds two numbers and `print(...)` asks Python to display the result inside the parentheses.

```python
print(8 + 11)
```

**What you see**

```text
19
```

The computer did the addition. We supplied the meaning of the numbers. Eight was the wait before midnight and eleven was the wait after it.

### Give the numbers names

A **variable** is a name you give a value so you can use it again. In Python the equals sign `=` means “work out the right-hand side and save the result under the name on the left.” The underscore `_` joins words in a name.

```python
before_midnight = 8
after_midnight = 11
minutes_waited = before_midnight + after_midnight

print(minutes_waited)
```

The output is still `19`. The blank line separates the calculation from the instruction to display it. It has no effect on the result.

### Test the deadline

The sign `>` asks “is the value on the left greater than the value on the right?” Python answers `True` for yes and `False` for no. The minus sign `-` subtracts one number from another.

```python
limit = 15
print(minutes_waited > limit)
print(minutes_waited - limit)
```

**What you see**

```text
True
4
```

The first line answers “was it late?” The second tells us by how much. We have automated one decision, but we are still typing in the deadline by hand.

**Try it.** If the engineer took exactly 15 minutes, should the customer receive a credit? Predict what the following box will print.

```python
print(15 > 15)
```

It prints `False`. The agreement allows a reply at the deadline. The computer only knows this because we chose `>`. A tiny change in the comparison can change the bill.

[Next · Reuse the calculation](#02-where-a-function-begins-and-ends) · [Course map](#choose-a-path)

## 02 Where a function begins and ends

**Goal.** Write the rule once and use it for several customers. Learn how to tell which lines belong together.

A **function** is a named group of instructions. First you **define** it, which teaches Python what to do. Later you **call** it, which asks Python to do it with specific values. You already called Python's built-in `print` function. Now we'll write our own.

### Read the left edge first

```python
def reply_was_late(minutes, limit):
    return minutes > limit

late = reply_was_late(19, 15)
print(late)
```

**What you see**

```text
True
```

| Line | Read it in plain language |
|---|---|
| 1 | `def` starts a definition. The name is `reply_was_late`. The two names inside parentheses are placeholders for numbers we will provide. The colon at the end tells Python a group of instructions follows. |
| 2 | Four spaces move this line to the right. It belongs to the function. `return` sends the result back to the place that called it. |
| 3 | This blank line makes the example easier to read. It does not end the function. |
| 4 | The line starts at the left edge again. **We are outside the function.** This calls it with `minutes = 19` and `limit = 15`, then saves the result under `late`. |
| 5 | Display the saved result. |

**Indentation** means the spaces before the first character on a line. Python uses those spaces to group instructions. In this course, each level is four spaces. When typing, use four spaces consistently. Most Python editors insert them when you press Tab.

### See the difference between returning and printing

```python
first_result = reply_was_late(15, 15)
second_result = reply_was_late(16, 15)

print(first_result)
print(second_result)
```

The function returns `False` on the first call and `True` on the second. Only the two `print` instructions display anything. A later program can use a returned value even if nobody prints it. This difference matters when the coding agent writes a program in lesson 11.

### Follow a decision inside a function

Text between quotes is called a **string**. The word `if` means “run the lines inside this group only when the test succeeds.” A `return` also ends the current function call immediately.

```python
def describe_reply(minutes, limit):
    if minutes > limit:
        return "Late"
    return "On time"

print(describe_reply(19, 15))
print(describe_reply(15, 15))
```

**What you see**

```text
Late
On time
```

Read the indents as three levels.

* **Left edge** — the definition starts on line 1. Lines 6 and 7 are separate calls outside the function.
* **Four spaces** — lines 2 and 4 belong to the function. Line 4 runs only if the earlier return did not happen.
* **Eight spaces** — line 3 belongs to the `if` inside the function.

**Checkpoint.** What would happen if the last two `print` lines were indented four spaces? They would belong to the function, after a return that always ends the call. Running the definition alone would display nothing.

[Next · Find the deadline](#03-look-up-the-rule) · [Course map](#choose-a-path)

## 03 Look up the rule

**Goal.** Stop assuming every customer has the same deadline. Choose the deadline that belongs to the problem they reported.

A **ticket** is a record of one reported problem, also called an **incident**. Its **priority** tells us how urgent the problem is. The agreement has two levels. `P1` means critical, with a 15-minute limit. `P2` means major, with a 60-minute limit. The same 19-minute wait can lead to different answers.

### Store a small table

A **dictionary** lets Python look up a value by a name. The name is called a **key**. Braces `{ }` enclose the pairs, a colon connects each key to its value, and a comma separates pairs. Square brackets `[ ]` ask for one value.

```python
deadlines = {"P1": 15, "P2": 60}

print(deadlines["P1"])
print(deadlines["P2"])
```

The output is `15` followed by `60`. The quotes matter because `"P1"` is text. The value `15` is a number we can use for comparisons.

### Handle a missing rule

`deadlines.get(priority)` is another way to look up a key. The dot asks this particular dictionary to use its built-in lookup function. A function attached to an object like this is called a **method**. When there is no matching entry, `get` returns `None`, Python's way of representing an absent value. The test `limit is None` asks whether that happened.

```python
def check_ticket(priority, minutes):
    limit = deadlines.get(priority)
    if limit is None:
        return "I need the missing rule"
    return describe_reply(minutes, limit)

print(check_ticket("P1", 19))
print(check_ticket("P2", 19))
print(check_ticket("P3", 19))
```

**What you see**

```text
Late
On time
I need the missing rule
```

In the first call Python finds `15` and passes it to the function from lesson 02. In the last call there is no P3 entry, so the function stops before comparing numbers. We have just taught the program to recognize when it lacks information.

### Repeat an action

A **list** holds several values in order. The word `for` starts a **loop**. Python runs its indented instructions once for each value in the list. The name `priority` temporarily holds the current value.

```python
priorities = ["P1", "P2", "P3"]

for priority in priorities:
    result = check_ticket(priority, 19)
    print(priority, result)

print("Finished")
```

**What you see**

```text
P1 Late
P2 On time
P3 I need the missing rule
Finished
```

**Checkpoint.** Why does `Finished` appear once? The last line has moved back to the left edge. If it lined up with the other `print`, it would appear three times.

We still typed the agreement into a dictionary. Next we will separate finding the rules from applying them. Later we will open a real file.

[Next · Connect two steps](#04-connect-two-steps) · [Course map](#choose-a-path)

## 04 Connect two steps

**Goal.** Read a page of rules and return only the rule we asked for. First we'll connect two functions ourselves. Then we'll let the project's own code connect the same two functions.

Imagine the agreement is on a page. One person can fetch the page without knowing which rule we want. Someone else can find the rule without knowing where the page came from. Giving each person one job lets us check where a mistake happened.

### Step 1 · Give the first function a page

We will pretend that the whole page is two lines long. We'll keep the text right here so that you can run this without a website. In a Python string, `\n` means “start a new line.”

We need a place to record what we know so far. We will use a dictionary and call it the **state**. At the beginning it only holds the page's address (`url`) and the question we are asking about it (`query`). The address `local:targets` is just a name for our pretend page.

```python
def local_page(state):
    return {"text": "P1=15 minutes\nP2=60 minutes"}

request = {"url": "local:targets", "query": "P1"}
page = local_page(request)
print(page["text"])
```

**What you see**

```text
P1=15 minutes
P2=60 minutes
```

Only line 2 is inside the function. Line 4 begins our test. `local_page` always supplies the same page. A real downloader would use the address in `state` to get the text.

### Step 2 · Find the line we want

How do we get `15 minutes` out of the first line? `split` cuts a string wherever it finds the character we choose. Python numbers the positions in the resulting list starting at zero. Position `0` contains the first piece. Position `1` contains the second.

```python
parts = "P1=15 minutes".split("=")
print(parts[0])
print(parts[1])
```

This prints `P1` and then `15 minutes`. We can now repeat that operation on each line. `splitlines()` gives us a list of lines. `==` asks whether two values are equal. A single `=` would instead assign a value to a name.

```python
def local_fact(state):
    for line in state["text"].splitlines():
        parts = line.split("=")
        if parts[0] == state["query"]:
            return {"fact": parts[1]}

    return {"fact": "NOT_FOUND"}
```

Running this cell displays nothing. We just defined the function. Read line 7 carefully. Four spaces place it **inside the function and outside the loop**. It runs only if we reach the end of the page without finding the rule. If we moved it to eight spaces, the very first wrong line would end the search. That would make P2 impossible to find.

### Step 3 · Pass the page to the second function

The first function returned a small dictionary with one new fact, the text of the page. We call this an **update**. Add the text to our request, then give that dictionary to the second function.

```python
state = {"url": request["url"], "query": request["query"]}
state["text"] = page["text"]
result = local_fact(state)

print(result["fact"])
```

The result is `15 minutes`. Try changing `state["query"]` to `"P2"` before calling `local_fact`. It should find the second line and return `60 minutes`.

### Step 4 · Let the project connect them

As the number of steps grows, we need to remember which function runs next and which values to pass along. A **graph** is a way to describe this. Each box, or **node**, does one job. Each arrow, or **edge**, shows where to go next. **LangGraph** is a Python library, a collection of reusable code, that runs those steps and applies their updates to the state.

![Two steps. Retrieve the page, then find the requested fact.](diagrams/page.svg)

Read `retrieve_webpage` as “call our first function” and `find_fact` as “call our second function.” Start and end mark the boundaries. The arrows give us the order.

**This is the first example that needs the project installed.** You can keep reading without running it. The [setup instructions](#choose-a-path) explain how to run it.

We already have a function in this project called `build_page_graph`. It connects those two boxes for us. Here is how to read the next line before typing it.

* A **module** is a Python file. Here it is `graph.py`. A **package** groups related modules. The dots in `gaia_agent.agents.basic.graph` lead through the folders `gaia_agent`, `agents` and `basic` to that file.
* `from ... import ...` makes a name from that file available in our notebook. An import lets us reuse a function someone already wrote.

```python
from gaia_agent.agents.basic.graph import build_page_graph
```

We now tell the builder which functions it should use. Writing `local_page` without parentheses hands over the function so it can be called later. Writing `local_page(request)` would run it immediately. `retrieve=` and `find_fact=` are **named arguments**. They tell the builder which job goes to which function. The arrows determine execution order.

```python
reader = build_page_graph(retrieve=local_page, find_fact=local_fact)
```

`reader` is now a working page reader. `invoke` means “run all its steps on this input and give me the finished state.”

```python
finished = reader.invoke(request)
print(finished["fact"])

missing = {"url": "local:targets", "query": "P3"}
print(reader.invoke(missing)["fact"])
```

**What you see**

```text
15 minutes
NOT_FOUND
```

### Step 5 · Watch the handoff

To see what each function contributed, use `stream`. It gives the loop one update at a time. The setting `stream_mode="updates"` asks for just the changes each step made.

```python
for update in reader.stream(request, stream_mode="updates"):
    print(update)

print("Finished reading")
```

**What you see**

```text
{'retrieve_webpage': {'text': 'P1=15 minutes\nP2=60 minutes'}}
{'find_fact': {'fact': '15 minutes'}}
Finished reading
```

The first `print` runs twice because it belongs to the loop. The second runs once because it begins at the left edge. Inside a printed dictionary Python shows the line break as `\n`.

**Checkpoint.** If the first update contains the right page but the second misses P2, which function would you test first? Check `local_fact`. There is no reason to download the page again.

<details>
<summary>Inside the project · Where the two steps are connected</summary>

Start with [`build_page_graph`](../gaia_agent/agents/basic/graph.py#L12). Find the two `add_node` calls and the three `add_edge` calls. They correspond to the boxes and arrows above. `compile()` prepares the connected steps for use. [`PageState`](../gaia_agent/agents/basic/state.py#L6) lists the names the graph can carry. In the annotations `state: PageState` names the expected input, and `-> dict` describes the return type. These notes help readers and development tools understand the code.

For a real page, the project can pass [`download`](../gaia_agent/agents/basic/page_reader.py#L21) and [`find_fact`](../gaia_agent/agents/basic/page_reader.py#L27) in place of our functions. Supplying the functions from outside is called **dependency injection**. We kept the wiring and supplied different behavior so we could test it offline.

</details>

<details>
<summary>Inside the project · How the basic agent decides to read another page</summary>

**Design problem.** A fixed sequence is enough to read a known page. A researcher may need to find a page, inspect it, and only then decide whether to look again.

**Source files in reading order** · [`BasicAgent`](../gaia_agent/agents/basic/agent.py#L44) → [`build_basic_agent_graph`](../gaia_agent/agents/basic/graph.py#L23) → [`assistant`](../gaia_agent/agents/basic/assistant.py#L10) → [`read_pages`](../gaia_agent/agents/basic/page_reader.py#L44) → [`prediction_from`](../gaia_agent/agents/basic/agent.py#L28)

![Compiled BasicAgent graph showing the assistant and tool loop](diagrams/basic.svg)

The outer graph decides whether to use the page reader. Read it from `START`. The state is now `MessagesState`. Its message channel has a **reducer**, the rule for combining old and new messages. This lets the assistant and tools contribute messages without returning the whole conversation each time.

**How a function gets its dependencies.** Open [`BasicAgent.__init__`](../gaia_agent/agents/basic/agent.py#L47). A graph node normally receives the current state. The assistant function also needs a model. The constructor uses `partial(assistant, model=self.model)` to prefill that keyword. When LangGraph later calls the node with one argument, Python supplies the bound model. It uses the same pattern to bind the page reader. This explains why tracing the function definition alone can make an argument seem to be missing.

Now step into [`BasicAgent.__call__`](../gaia_agent/agents/basic/agent.py#L97). A `HumanMessage` starts the conversation. A local `@cache` function creates a web research session lazily if this particular task needs search. A `ContextVar` carries the session factory to the tool. A `finally` block restores the previous context even after a failure.

1. The assistant sees the task and recent tool results. The model may emit a tool call.
2. LangGraph's `tools_condition` checks the last message. A requested operation sends the graph to `tools`. Without a tool call the graph can finish.
3. `read_pages` dispatches calls. A page request can run lesson 04's entire inner graph. Each tool response carries the ID of the call it answers.
4. The fixed edge from `tools` sends the findings back to the assistant. The next reply can use them.
5. The outer Python caller collects the answer and source links with `prediction_from`. [`completed`](../gaia_agent/agents/basic/messages.py#L6) rejects incomplete replies.

**See the actual wiring offline.** The visualization module supplies inert callables to the production builders. Inspect these diagrams without invoking the display graphs.

```python
from gaia_agent.visualization.graphs import workflows, topology

pictures = workflows()
for name in ("page", "basic"):
    print(name, sorted(topology(pictures[name])["nodes"]))
print(pictures["page"].get_graph().draw_mermaid())
```

Look for `__start__`, `__end__`, `retrieve_webpage` and `find_fact` on the page graph. The basic graph instead exposes `assistant` and `tools`. That is why a trace may include more work than a top-level graph suggests.

**Checkpoint.** Which part loops when a fact is missing? The outer assistant can request another action. The inner page reader always finishes after its extraction step. Try the [offline practice notebook](../notebooks/02_offline.ipynb) to vary the query.

</details>

[Next · Give the assistant a question](#05-give-the-assistant-a-question) · [Course map](#choose-a-path)

## 05 Give the assistant a question

**Goal.** Give the same question to different assistants and read their answers in the same way.

The page reader only answered “what is the deadline?” The customer asked “do I get a credit?” Someone still needs to choose a rule, compare the times and write the reply. That's the agent's job.

### What goes in and what comes out

Imagine two paper forms. We fill in the first. The assistant fills in the second.

| Form | What goes on it | Example |
|---|---|---|
| Request, called a **task** | A short identifying name, the question and optionally a file name | `incident`, the customer's question, the agreement |
| Reply, called a **prediction** | The proposed answer, any sources and extra information about the run | `March`, with a note that we have yet to check it |

Why call it a prediction? Even a confident answer can be wrong. We need a way to save what the assistant said before checking it.

In Python, a **class** is a description of a kind of thing we can create. Think of `Task` as the blank form. The particular form we create with `Task(...)` is an **object**, also called an **instance**. Each named part of the form is a **field**. A dot lets us read it.

The project already defines the two forms. We'll import them, fill them in ourselves and read them back. `metadata` is a dictionary of extra information. Here `best_effort` means the answer hasn't been verified.

```python
from gaia_agent.benchmark.course import Task
from gaia_agent.agents.contracts import Prediction

incident = Task("incident", "Which month earns a service credit?")
example = Prediction("March", metadata={"status": "best_effort"})

print(incident.task_id)
print(incident.question)
print(example.answer)
print(example.metadata["status"])
```

**What you see**

```text
incident
Which month earns a service credit?
March
best_effort
```

We typed `March` ourselves to learn how the reply form works. The agent has done no work yet. In lesson 09 we will give it the full question, the timestamps and the agreement.

### Why use the same forms?

We want to be able to change the assistant without changing how we ask a question or read the result. In this project, the shared rule is simple. Give an agent a `Task` and get a `Prediction` back. Programmers call this agreement a **contract** or **interface**. It describes how the pieces of the program communicate. The customer's agreement is a separate document that tells us who qualifies for money off.

### Who chooses the next step?

* **Basic agent.** A model can ask for a page, read the result and ask again. This is the small starting version.
* **LLM agent.** LLM means *large language model*. A model can choose the next action after each observation. Python checks which actions are allowed. The agent can also ask for a program to be written and run.
* **Code agent.** Python rules choose the next step from the current state. The model helps plan the work and can write the program. A separate step executes it. That makes the calculation easier to run again.

A **tool** performs a particular operation. A **subagent** is asked to handle part of a larger question and can take several steps to do it. Asking for a file is one operation. Asking another agent to work out the monthly total can involve reading the file, writing code and checking the result.

**Checkpoint.** You change from the LLM agent to the Code agent. Where will the proposed answer be? In the `answer` field both times. You can compare the workflows without changing the question.

<details>
<summary>Inside the project · Where both agents start a run</summary>

A **method** is a function that belongs to a class. A method named `__call__` lets us write `llm_agent(ticket)` to start the work. The method `solve` handles the steps that differ between the agents. Python calls `__init__` when it sets up each new object. A **breakpoint** is a place you can ask your editor to pause execution so you can inspect the values.

**Source files in reading order** · [`Task`](../gaia_agent/benchmark/course.py#L21) → [`Agent`](../gaia_agent/agents/contracts.py#L32) → [`Prediction`](../gaia_agent/agents/contracts.py#L14) → [`create_agent`](../gaia_agent/agents/factory.py#L49)

**Design problem.** A question must start clean. Two agents need the same task handling, clocks, files and result format, even though their decision loops differ.

**Source files in reading order** · [`__init__.py`](../gaia_agent/__init__.py) → [`agent_name`](../gaia_agent/agents/factory.py#L40) → [`create_agent`](../gaia_agent/agents/factory.py#L49) → [`BaseWorkflowAgent.__init__`](../gaia_agent/agents/runtime.py#L58) → [`BaseWorkflowAgent.__call__`](../gaia_agent/agents/runtime.py#L128)

| Name in Python | Configuration | Who chooses the next action? |
|---|---|---|
| `BasicAgent` | `basic` | A model requests tools inside a short message loop |
| `LLMAgent` | `llm` | The director can ask a model to propose the next action. Python enforces the available choices. |
| `CodeAgent` | `code` | Python routes each update. Models still interpret the task, request information and write code. |

**Follow the call.** The Basic agent has its own entry point. For the other two, put a breakpoint at the first line of `BaseWorkflowAgent.__call__`. The following is the order to step through.

| Stop | What changes | Why it matters |
|---|---|---|
| Constructor | Stores client, model settings, controls, limits and trace preferences | Constructing a live client can load configuration. The offline notebooks supply their own client. |
| Start of `__call__` | Clears `last_run`, chooses an evidence store and creates `Models` | The run gets its own usage accounting and deadline. `cache_dir` chooses a parent directory. |
| Attachment handling | Resolve `file_id`, ordered `attachments` or the course file | Only authorized inputs are visible to the run. |
| Initial state | Keep the caller’s original question, input summaries, new memory and an empty attempt history | The planner sees metadata before a reader inspects the file. |
| `self.solve(...)` | Calls the subclass, which builds its controller and invokes its graph | This is where the two designs diverge. |
| Return | Derives answer metadata, saves `last_run` and returns `Prediction` | The caller gets the result. A debugger can inspect a much richer record. |

```python
from gaia_agent.agents.factory import agent_name
from gaia_agent import LLMAgent, CodeAgent

print(agent_name("llm"))
print(LLMAgent.__call__ is CodeAgent.__call__)
print(LLMAgent.solve is CodeAgent.solve)
```

You should see `llm`, `True`, `False`. Compare [`LLMAgent.solve`](../gaia_agent/agents/llm/agent.py#L12) with [`CodeAgent.solve`](../gaia_agent/agents/code/agent.py#L12). Both use `try/finally` to clean up execution resources even if an exception interrupts the graph.

**Checkpoint.** If the same caller asks the question twice, do observations from the first run count as evidence in the second? Each invocation starts fresh. You can reuse the original CSV by passing its reference again. The caller’s store may contain other files that the new run has no permission to see.

### Reading the class definitions

Use this table when you encounter these names in the source files. You can continue to lesson 06 without memorizing them.

| Python construct | Meaning here | Where to see it |
|---|---|---|
| `@dataclass(frozen=True)` | Python writes the constructor and prevents assigning fields after creation. Nested mutable objects can still change. | [`Prediction`](../gaia_agent/agents/contracts.py#L14) |
| `field(default_factory=dict)` | Each result receives its own empty dictionary. `compare=False` excludes that field from dataclass equality. | [`Prediction`](../gaia_agent/agents/contracts.py#L14) |
| `Protocol` | An object satisfies the interface by exposing the required call shape. It can do so without inheriting from the protocol. | [`Agent`](../gaia_agent/agents/contracts.py#L32) |
| `ABC` and `@abstractmethod` | The shared runtime implements setup and cleanup responsibilities. Each investigation agent must provide `solve`. | [`BaseWorkflowAgent`](../gaia_agent/agents/runtime.py#L44) |
| `self` and `__call__` | `self` is the current instance. Calling the instance invokes that method. | [`BaseWorkflowAgent.__call__`](../gaia_agent/agents/runtime.py#L128) |
| `TypedDict` and `NotRequired` | Describe keys in an ordinary dictionary. A later node can fill a field that was absent at the start. | [`PageState`](../gaia_agent/agents/basic/state.py#L6) |
| Pydantic `BaseModel` and `Literal` | Parse values at runtime and restrict named choices. Type hints on a plain dictionary alone cannot do this. | [`Action`](../gaia_agent/agents/llm/state.py#L13) |
| `*` in a parameter list | Following arguments must be named. It makes attachment handling explicit at a call site. | [`BaseWorkflowAgent.__call__`](../gaia_agent/agents/runtime.py#L128) |

</details>

[Next · What the model sees](#06-what-the-model-sees) · [Course map](#choose-a-path)

## 06 What the model sees

**Goal.** Look at a request through the eyes of the person receiving it. What can they actually know?

Imagine asking a colleague to help. You say “First tell me what to check.” You give them the customer's message and say there's a file called `terms.txt`. Until they open it, they can't tell you whether our deadline was 15 or 60 minutes.

The same applies when the program asks a language model for help. One request for a reply is called a **model call**. A **prompt** is the text guiding the model. In this project you will see several parts of a request.

| Part | In everyday language | Shortened example |
|---|---|---|
| Instructions | What job should you do? | Plan the investigation. |
| Message | What do you already know? | An outage was reported on March 31. The agreement is attached. |
| Schema | Which boxes must your reply fill in? | Identify the goal and its success criteria. |
| Settings | How should the program make this call? | Which model to ask and how long a reply to allow. |

A **schema** is a description of the fields and values we will accept. It's like the layout of our blank form. The **result** is the filled-in form. We can check that it has a goal, but we still need to read the goal to see whether it makes sense.

### Try reading the message

Here we make a small illustration of the message with the dictionary from lesson 03. The Python word `in` checks whether a dictionary contains a key.

```python
message = {"question": incident.question, "file_name": "terms.txt"}

print(message["file_name"])
print("file_contents" in message)
```

You should see `terms.txt` and `False`. This little example uses `incident` from lesson 05. It sends nothing to a model.

**Checkpoint.** What could a planner reasonably propose at this point? It could ask to read the agreement. It has no evidence yet for a particular deadline.

A **trace** is the record of what happened during a run. In a trace, read the instructions, the message and the result for the *same* call. The whole run can include many other calls.

<details>
<summary>Inside the project · How the model request is assembled</summary>

**Design problem.** If the planner returns an unexpected field, you need to know what it was asked, what state it saw and what type the application accepted. A trace contains all three at different levels.

**Source files in reading order** · [`Director._context`](../gaia_agent/agents/director.py#L93) → [`propose_plan`](../gaia_agent/agents/planning/planner.py#L12) → [`Models.structured`](../gaia_agent/models.py#L189) → [`Models._parse`](../gaia_agent/models.py#L222) → [`_result`](../gaia_agent/models.py#L71) → [`_final_message`](../gaia_agent/models.py#L57)

Imagine pausing just before the first planner request. The controller builds an ordinary Python dictionary. `Models.structured` serializes that snapshot as JSON. The structured response schema travels alongside it. Here is a shortened map of that call.

| Trace part | Producer | Question to ask while debugging |
|---|---|---|
| Instructions | Role prompt plus applicable guidance | Was the planner told to describe a deliverable or to solve it? |
| Input message | Controller's `_context`, then `Models.structured` | What did it actually know about the attachment? |
| Response schema | [`planner_schema`](../gaia_agent/agents/planning/contracts.py#L282) | Which fields can it return on this call? |
| Request settings | [`Models._client`](../gaia_agent/models.py#L184), `_parse` and [`reasoning_options`](../gaia_agent/config.py#L177) | Which model, reasoning effort and output limit apply? |
| Result | The returned content parsed into a typed object | Did a usable response arrive? |
| Usage | Provider receipts when available | How many input, output and reasoning tokens were recorded? |
| Attempt | Experiment reporting | What happened over the entire question, including later calls? |

**Try the schema without a model.** A Pydantic class can describe what a valid answer looks like before an instance exists.

```python
from gaia_agent.agents.planning.contracts import Plan, planner_schema

print(list(Plan.model_fields))
print(list(planner_schema().model_fields))
```

The first line lists `understanding`, `output_contract` and `subgoals`. The second prints `['outcome']`. An outcome wraps either a plan or a request for information needed to define one. The next lesson shows both.

**Which budget are you seeing?** Low, Medium and High allow 50, 100 and 150 model requests, with 300, 600 and 900 seconds respectively. Count each dispatched retry. A separate counter tracks external searches. The graph also has a loop safeguard. You can inspect the configuration offline.

```python
from gaia_agent.agents.settings import AgentConfig

settings = AgentConfig.resolve(profile="medium", max_search_requests=4)
print(settings.budget.max_calls, settings.budget.timeout, settings.search.allowance)
```

The three numbers are 100, 600 and 4. A finite run protects capacity for outstanding review and selection. Persistent mode removes the overall call and time ceilings. It still checks permissions, individual timeouts, cancellation and repeated work. See [the budget code](../gaia_agent/budget.py).

Before spending a model call, the budget checks how much time remains in this stage. By default it requires five seconds, or the configured request timeout if that is shorter. You can adjust `minimum_request_seconds`. A retry delay also has to fit. If a shortened request reaches the local deadline, the trace records `local_deadline` so you can distinguish it from a provider outage.

**Which message counts?** A single request can produce several messages. Imagine a draft proposing a file read followed by a final message proposing an answer. The draft stays in the trace. It never opens the file. [`_final_message`](../gaia_agent/models.py#L57) accepts one completed assistant message at the end. Every earlier message must be labeled `commentary`. The last may have `phase="final_answer"` or omit the phase when the choice is unambiguous. For a structured decision, [`_result`](../gaia_agent/models.py#L71) also requires one text block that passes the active schema.

**What if the choice is unusable?** A malformed choice or competing final messages trigger no action. The controller can request a [fresh decision](../gaia_agent/agents/director.py#L470) within the remaining budget and recovery limits. If a required file is still unread, the new request identifies that gap. The agent must actually read the file before it can submit the answer. Follow both outcomes in [the two-agent tests](../tests/test_final_decision_flow.py).

A refusal ends that request without triggering this recovery path. An interrupted structured response can instead get a bounded retry. Each provider request consumes a call slot, even if it yields no usable decision. A public reasoning summary, when supplied, is a provider summary. The observable inputs, tool calls and outputs are what let us reproduce a failure.

**Checkpoint.** Does a trace showing four calls mean the graph had four nodes? Lesson 09 shows four calls across eight node visits. Conversely, one web operation can involve several model requests.

</details>

[Next · Make a plan](#07-make-a-plan) · [Course map](#choose-a-path)

## 07 Make a plan

**Goal.** Separate what we have to establish from how we might establish it.

Suppose a customer asks which month earns a service credit. We know the question and have the agreement’s file ID. We can define the work before we know the answer. We need to find the deadline, identify which reply counts and check which date sets the month.

### The plan used in the example

The `understanding` records the goal, the givens, the constraints and any open questions. The `output_contract` records what the customer wants back. Each subgoal has a target, dependencies and a test for success. Try constructing a small plan without a model.

```python
from gaia_agent.agents.planning.contracts import Plan

example_plan = Plan(
    understanding=dict(
        goal="Identify the billing month for an eligible credit.",
        givens=["An incident crossed midnight."],
        constraints=["Apply the supplied agreement."],
        open_questions=["Which timestamp sets the month?"],
    ),
    output_contract=dict(kind="text", requirements=["Cite the relevant clauses."]),
    subgoals=[
        dict(id="eligibility", target="Establish whether the response was late.",
             depends_on=[], success_criteria="Compare the first human reply with the deadline."),
        dict(id="month", target="Identify the month that receives the credit.",
             depends_on=["eligibility"], success_criteria="Apply the agreement's billing rule."),
    ],
)
print(example_plan.subgoals[1].depends_on)
```

You should see `['eligibility']`. Change the dependency to `["month"]` and try again. A target that needs itself cannot be scheduled. Validation also catches duplicate IDs and references to unknown subgoals. Restore the original line to continue.

### When the attachment defines the question

“Which incidents were late under this agreement?” tells us what to measure. “Answer the question on the last page” leaves the goal itself unknown. The planner can ask for the relevant passage first.

```python
from gaia_agent.agents.planning.contracts import ContextRequired

request = ContextRequired(
    missing="The question and answer instructions on the last page.",
    reason="They determine the target and output contract.",
    sources=["report.pdf"],
)
print(request.kind)
```

This prints `context_required`. The director can arrange an authorized, affordable inspection and send the relevant result back to the planner. A repeated request with no new information needs a different approach. Planning a clear task takes one planner call.

If the question already defines the task and only a source name is known, locating the source belongs in a subgoal. A request to inspect unavailable material can get one correction, provided the budget covers the rest of the workflow. A malformed planning decision shares that same correction allowance. The planner receives a short diagnostic, and the previous invalid response stays out of its input. An explicitly required task attachment must resolve before the first call. See [planner correction tests](../tests/test_planner_correction.py).

The planner's response schema limits list separators, ordering and item counts to lists, and decimal precision to decimal results. A multiline text constraint can go in `output_contract.requirements`. Python checks incompatible field combinations again when a response arrives.

The director protects enough calls to interpret the reading, propose an answer and complete the configured review and selection steps. A local text extraction can fit even when none of those calls is available to spend on a model-assisted reader. An outdated observation ID does not rule out a second, valid input. The [inspection tests](../tests/test_planning_inspection_recovery.py) exercise both agents at the exact call limit.

For a text-based PDF, the director can request a [`PlanningDocumentRead`](../gaia_agent/tools/contracts.py#L286). The parser preserves the question, table and answer instructions in the same finding. The planner can read the original wording, and oversized extracts remain available by reference. A later question about an ordinary source can still use the focused reader. Only caller-designated instructions can change what the task requires.

Compare “Answer the questions in the attached PDF” with “Summarize the attached PDF.” In the first request, the PDF supplies the assignment. In the second, its instructions are material to describe. Look for `task_instruction_sources` in the planner input and `task_instruction_source` on a direct reading. A search summary can name the very page the caller chose and still leave the assignment unread. The [source rules](architecture/glossary.md#who-can-define-the-task) apply to both agents.

<details>
<summary>Inside the project · Who owns the next decision?</summary>

**Read in order** · [Planner response](../gaia_agent/agents/planning/contracts.py) → [planning call](../gaia_agent/agents/planning/planner.py) → [requirements](../gaia_agent/agents/planning/requirements.py) → [plan recording](../gaia_agent/agents/planning/planner.py) → [inspection policy](../gaia_agent/agents/planning/policy.py).

![The planner returns a plan or asks for missing context](diagrams/planning.svg)

| Question | Owner | Example |
|---|---|---|
| What counts? | Goal and constraints | Each distinct eligible incident |
| How can we tell we checked them all? | Subgoal success criteria | Account for every row, including duplicates |
| What does the customer receive? | Output contract | Two decimal places and no currency symbol |
| Which operation is possible now? | Director and available capabilities | Inspect the supplied CSV |
| Which calculation or reader works? | Researcher or code writer | Use the actual columns and a reproducible calculation |
| Is the result supported? | Independent evaluation | Check the inventory and the cap separately |

**Missing facts.** Compare “How many units did the supplier ship last month?” with “The supplier shipped 30 units on Monday and 12 on Tuesday. How many in total?” The first question may need an outside record. The planner can put the missing quantity in `external_facts`. With search capacity and no work yet attempted, the first decision asks for evidence. A proposed lookup in commentary never runs. The second question can be solved from its givens. Neither question requires a particular publication.

**Direct URLs.** When the caller supplies a link, Python determines whether the task requires reading it. If all sources are linked, the planner returns `source_mentions=[]`. If it repeats a link as a title or a record key, Python checks the full address against the original clause and ignores the duplicate. Required links still need a reading. A download receipt alone cannot establish the contents.

**Named sources.** Suppose the customer says “Use the supplier’s winter schedule” without including a link. The planner lists the name, role and original clause in `source_mentions` on the ready response. Here the role is `required_reading`. The host checks the quoted clause and its surrounding instructions. “Who designed the supplier’s winter schedule?” makes the schedule a `subject`. Independent records can establish the designer. “You may consult the supplier’s winter schedule” makes it an `optional_lead`. For a required source, the director must obtain a reading before proposing an answer. The reviewer links that name to the observation it actually used. Optional reading suggestions and search snippets cannot supply this link. See the [source examples](../tests/test_named_sources.py).

The host can recover the spelling of a title from the caller’s clause even if the planner adds outer quotation marks or changes apostrophe style. A changed edition needs a new citation. If the user identifies a work only by description, such as “the inventory posted by the depot manager in March”, the planner leaves `name` null and quotes the description in `task_quote`. That exact wording becomes the reference to match to a reading. If budget permits, the planner gets one chance to correct an ungrounded source requirement. This uses the same retry allowance as other planning repairs. A source mentioned only by an ordinary web page cannot add an obligation.

Suppose the request compares two depots and calls their publications “the two inventories.” The planner copies that phrase once. Its `records` list has one entry for each inventory. The depot number can be a `key`, with the depot name and date as `qualifiers`. A named issuer goes into `publisher`. The identifying passage must contain the key and qualifiers. Only the publisher can appear separately in a verified credit from the same document. Python checks that the terms come from the same caller input. The reader keeps the heading and relevant facts from each inventory. Repeating the first depot’s citation still leaves the second inventory missing. See [the examples](../tests/test_multi_record_sources.py).

The [planner schema](../tests/test_multi_record_sources.py) allows two ways to specify a source. For a literal title, fill `name` and leave `records` empty. For a description, use `name=null` and list the records the caller identifies. The model and Python parser enforce the same distinction.

Suppose the caller asks for a signed inventory. The signature is a condition to check on the document. Its heading need not contain the words “signed inventory”. Keep those directions in the task constraints. Put only terms that distinguish one inventory from another in the identifying passage. Leave `qualifiers` empty if the key suffices. Cite a single continuous excerpt for identity. The value used in the answer may be elsewhere in that reading.

A planner might copy the right depot number but invent a designation. The [repair request](../tests/test_source_repair_targets.py) identifies the affected clause and field. A correction can remove the invention. It must keep the original required reading and preserve its grounded key, qualifiers and publisher together. If the number itself was invented, the planner can replace it while keeping the other supported terms. Dropping the source or making it optional leaves the task unresolved.

In Review mode, a positive verdict missing a required source link can receive one attribution correction against the same evidence. A genuine gap still requires research. In Direct and Final modes the proposal itself carries these links. Final selection can correct an answer using a matched reading. It cannot replace the value with one from an unrelated page. The [correction tests](../tests/test_source_corrections.py) exercise both agents.

Suppose one reading names the schedule and another mentions a departure time without identifying the schedule. The first can carry a `matching_titles` field. That field shows the director where the required title appears. It still has to check whether the cited reading establishes the departure time. The host can reject a mismatched citation and ask for a repair while leaving the source choice to the model. On a stalled turn with one literal title, [the retry schema](../tests/test_title_retry_schema.py) can offer just the eligible IDs. Both directors first check that all matching readings still fit in context, every required edition is represented and an alternative action remains available.

The caller might name the stations in one sentence and ask for their reports in another. The planner can keep the second sentence as the source description and use the station identifiers from the first. If a real quote fails to identify its record, the director can [request a revised plan](../tests/test_descriptor_recovery.py) and use both readings again.

Now imagine two station records under the same publisher masthead. The reader can quote the masthead separately in `publisher_quote` and keep one verbatim sentence per station. The [record identity check](../tests/test_publisher_identity.py) keeps each station label and number together. The publisher credit must come from the same reading. A hyphen in a numbered record may stand for the space in the description, while the actual quote must always match the original.

The cited IDs belong to one answer proposal. If that proposal fails, the readings remain in working memory. A later proposal must [supply its own citations](../tests/test_stale_source_matches.py), even when a program produced the new value.

The final selector can use a [file property](../tests/test_source_reading_scope.py) to correct a filename when the user asks for that property. When the user asks what the file says, the selector needs a reading of its contents. A filename, acquisition receipt, preview or unrelated attachment cannot support a correction to a value from a required file.

**Reading the request.** “If useful, search” makes a search optional. A URL may itself be the data to inspect, for example when the caller wants its hostname. A caller can also specify a label such as “Unknown” as a valid result. If the task requests product codes ordered by price, the answer contains codes and the price is the sort key. The formatter preserves the codes and their order. Checking the prices requires evidence.

**Replanning.** The original question stays in the run. Better evidence can change a subgoal or resolve a dependency. Unchanged targets retain their IDs. If a replacement uses an active ID, the host gives it a new ID and adjusts the new dependencies. Earlier findings keep their original links. Ambiguous changes leave the last valid plan available to the director. A contract change needs a documented reason grounded in the request or caller-designated instructions, or a specific unsupported assumption to remove. The revision keeps the before and after values. A source containing arbitrary instructions cannot rewrite the task.

**Checkpoint.** The customer asks for an invoice count. Where does “invoice” belong? The target says which invoices qualify. The success criteria cover completeness. The output contract says whether to print just a number.

</details>

[Next · Keep track of evidence](#08-keep-track-of-evidence) · [Course map](#choose-a-path)

## 08 Keep track of evidence

**Goal.** Open the agreement and find a sentence we can point to when someone asks why we ignored the first email.

The file is already in this repository. A **path** is the address of a file in a folder. Python's `pathlib` module contains a class called `Path` for working with these addresses. `read_text` opens the file and gives us its contents as a string. `encoding="utf-8"` tells Python how to turn the stored data into readable characters.

```python
from pathlib import Path

policy = Path("examples/service_credits/terms.txt")
terms = policy.read_text(encoding="utf-8")
print(terms)
```

In the first numbered section you'll find “Automated receipts do not stop the clock.” That's our reason to use the engineer's reply. Look in the third section for the rule about the month.

### Keep the original and the observation separate

The original agreement is an **artifact**. Reading it is an **operation**. “The reply must come from a human” is a **finding**. A failed read can change our next action without telling us what the agreement says.

```python
from gaia_agent.memory import EvidenceStore, LoadResult, WorkingMemory

store = EvidenceStore()
memory = WorkingMemory(store=store)

def load_terms():
    return LoadResult(data=policy.read_bytes(), name="terms.txt", mime="text/plain")

first = store.acquire("demo:terms", load_terms)
again = store.acquire("demo:terms", load_terms)
print(first.id == again.id)
```

The loader supplies bytes and named metadata. Here the second request can reuse a matching intact artifact. Once you know the ID, `store.read(first.id)` gives you the complete bytes directly. A registered loader can check access and normalize its source before a cache lookup. The generic read tool offers a preview. A spreadsheet reader can open the same stored bytes as a workbook.

### Workflow events and observations

The recorder links each operation to its inputs and results. The following example makes the distinction visible. We read the original and record a short excerpt as a finding.

```python
receipt = memory.recorder.record("acquire_resource", "Available", files=[first.id])
print(len(memory.events), len(memory.get_observations()))

contents = store.read(first.id).decode("utf-8")
clause = next(line for line in contents.splitlines() if "15 minutes" in line)
reading = memory.recorder.record(
    "read_file", contents, files=[first.id], source=first.id, subgoal_id="eligibility",
    findings=[dict(tool="read_file", text=clause, files=[first.id])],
)
finding = memory.get_observation(reading.id)
print(len(memory.events), finding.text)
```

The first line shows one workflow event and zero findings. The second shows two events and the clause. A step can create several findings or none. Trace diagnostics such as timing belong in the execution log. If a reader fails, the director needs the failure and the available alternatives. A reviewer needs the evidence that supports the answer.

<details>
<summary>Inside the project · Follow storage and context construction</summary>

**Read in order** · [Store](../gaia_agent/memory/store.py) → [input references](../gaia_agent/memory/inputs.py) → [execution recorder](../gaia_agent/memory/recorder.py) → [working memory](../gaia_agent/memory/working_memory.py) → [context builder](../gaia_agent/memory/context.py).

![An operation yields events and optional findings](diagrams/evidence.svg)

**When a tool produces a new file.** The processor does the extraction. An execution layer can check `lookup_derived` first. The store accepts completed bytes and records the relationship.

```python
excerpt = store.save_derived(
    first.id, "extract_clause", {"phrase": "15 minutes"},
    "clause.txt", clause.encode("utf-8"), mime="text/plain",
)
print(store.origin(excerpt.id).id == first.id)
```

**One memory per run.** The parent and its delegates share it. A correction can point to an older observation without silently changing that record. Check the original file and provenance when a finding is disputed. Raw results remain retrievable separately from the compact view.

```python
print([item.id for item in memory.observations_for_source(first.id)])
print([item.id for item in memory.observations_for_subgoal("eligibility")])
print(memory.unresolved_issues())
print(memory.context.findings("director"))
```

**Context construction.** The caller asks for a batch by ID, source or subgoal, unresolved work, changes since a checkpoint or explicit full history. The builder selects what fits the role and model, leaving space for the instructions and output. `findings` compacts repeated detail. A missing row in one request does not delete a finding. Large source text can be revisited through its reference. The agent should request the relevant portion when a summary leaves a question unresolved.

**How much fits?** Suppose two readings need about 22,000 tokens together. The director's evidence allowance starts at 16,000 and can grow to 32,000 for this request. A follow-up asking for one short finding starts small again. If the readings exceed the ceiling, the builder shares space between them and labels excerpts. Compare `included`, `shortened` and `omitted` in the [request accounting](experiments.md#evidence-context) before attributing a mistake to the model. The same process applies to both agents.

**Checkpoint.** Would a successful binary preview prove which rows in a workbook are red? It establishes that the bytes were available. A reader still needs to inspect the relevant sheet and formatting.

</details>

[Next · Follow one incident](#09-follow-one-incident) · [Course map](#choose-a-path)

## 09 Follow one incident

**Goal.** Follow the original question through a complete run. See when the agent opens the file and when it decides that March gets a credit.

Open the [incident notebook](../examples/01_incident.ipynb) and run these four cells in order. **The model replies are prepared in advance.** This makes it possible to explore the real steps for free. The program opens the file, records the observation and follows the graph. The proposal and approval come from the prepared replies. Changing a date won't make those replies adapt.

### Put the agreement where the agent can reach it

`EvidenceStore` creates the store from lesson 08. The `put` method saves a file and returns a record with its ID. Here we use `read_bytes` to keep the exact file contents. A **byte** is a small unit of stored data.

```python
from pathlib import Path
from gaia_agent.memory import EvidenceStore

files = EvidenceStore()
policy = Path("examples/service_credits/terms.txt")
agreement = files.put(policy.name, policy.read_bytes())

print(agreement.name)
```

Expect `terms.txt`. These lines only prepared the file. The LLM agent has yet to request a reading.

### Write the full question

`Task` is the request form from lesson 05. Three quotation marks let us put one string on several lines. UTC is a common clock for all the timestamps. In 24-hour time, 23:52 is 11:52 pm and 00:11 is 11 minutes past midnight.

```python
from gaia_agent.benchmark.course import Task

question = """An unplanned P1 incident opened March 31 at 23:52 UTC.
An automated receipt arrived at 23:53. An engineer replied April 1 at 00:11.
Which month earns a credit, if any? Cite the relevant clauses."""

ticket = Task("incident", question)
```

There's no printed output here. We have filled in the form. Now we can give it to the agent.

### Run the LLM agent

The project exports `LLMAgent`, the class for the model-led assistant. `incident_client` comes from our examples folder. It supplies the prepared replies. A **client** handles the requests to a model. Here it answers locally.

`with ... as client` makes that client available to the indented lines and closes it when we return to the left edge. The scripted client includes an independent evaluation, so we select `answer_mode="review"`. The normal default is `"final"`. Setting `allow_code=False` keeps the agent from running a generated program for this example. We can check the time calculation ourselves.

```python
from gaia_agent import LLMAgent
from examples.service_credits.offline import incident_client

with incident_client(agreement.id) as client:
    llm_agent = LLMAgent(client=client, allow_code=False, answer_mode="review")
    prediction = llm_agent(ticket, store=files, attachments=[dict(id=agreement.id, required=True)])

print(prediction.answer)
```

**What you see**

> March earns a credit. The first human reply took 19 minutes, over 15 (clauses 1–3).

### Check what actually happened

The variable `llm_agent` names the entire agent. Its `last_run` refers to the latest completed invocation. Ask the working memory for observations that cite this agreement.

```python
run = llm_agent.last_run
readings = run["memory"].observations_for_source(agreement.id)
for reading in readings:
    print(reading.id, reading.tool, "15 minutes" in reading.text)
print(run["calls_by_model_role"])
```

Look for `read_file` and `True`. A reader retrieved the deadline. The director proposed March after considering both the terms and the incident dates. Check its conclusion against section 3.

<details>
<summary>Inside the project · Follow the director across eight node visits</summary>

**Read in order** · [LLMAgent.solve](../gaia_agent/agents/llm/agent.py) → [build_llm_agent_graph](../gaia_agent/agents/llm/graph.py) → [LLMAgentState](../gaia_agent/agents/llm/state.py) → [shared Director](../gaia_agent/agents/director.py) → [LLMAgentController](../gaia_agent/agents/llm/controller.py).

![LLM review graph with the director at the center](diagrams/llm-review.svg)

The controller holds methods. `graph.add_node("director", controller.next_step)` registers a bound method without invoking it. After the node runs, LangGraph merges its returned fields into the state. The conditional edge reads the resulting `route`, looks up the destination and calls that node. Each specialist has a fixed edge back to the director.

| Visit | What happens in the scripted example | Handoff |
|---|---|---|
| 1. `planner` | Define the goal and its evidence needs | A plan enters state |
| 2. `director` | Request the agreement | A tool decision identifies its file ID |
| 3. `tool_executor` | Read the file | An event and a reading link to the agreement |
| 4. `director` | Propose March and cite clauses | The whole-question candidate goes to evaluation |
| 5. `answer_evaluator` | Check the proposal | Save an attempt and the evidence it used |
| 6. `director` | Select the supported answer | Pass the decision to assembly |
| 7. `answer_assembler` | Package the answer and status | No model call |
| 8. `formatter` | Apply and validate the output contract | Return the result |

`attempts` is the history of proposed answers and their assessments. The director can revisit it when work stalls. Each evaluator sees the current candidate and evidence independently.

If review asks for the effective date, repeating the answer leaves that check open. The next decision still sees it in `next_step`. The director can inspect another version of the agreement or explain why the date is inaccessible. A delegated researcher's `done` cannot end the whole run.

Suppose a reader is available and the run has no recorded operations. If the agent reports a blocker for that missing check, [both controllers](../gaia_agent/agents/director.py#L422) can ask once for a permitted check or a specific reason it cannot run. A real blocker still ends recovery. [The tests](../tests/test_review_recovery.py) also show how a verified subtotal becomes supporting evidence when the director proposes a combined answer.

### Three ways to delegate

Follow `last_operation` through the [two calculation examples](../tests/test_calculation_scope.py). A tool can compute an expression correctly even if the expression answers the wrong question. Its report gives the assigned task, value, references and any limits. The LLM director or the Code agent’s researcher checks the result against the user’s goal. A file read simply links the data. A failure explains what blocked progress. Neither creates an answer proposal.

* A **tool** receives validated arguments. File reading needs an ID and byte offset. A finish decision needs answer text.
* A **delegated researcher** can inspect several relevant sources, find new ones and return findings. Source references explain why each lead might help. The researcher reports `completed` or `blocked` with a brief explanation. Its status guides the director. Only recorded readings and results can support an answer.
* A **code delegate** can produce a reviewed computation or request additional evidence. The parent can supply it and resume the program.

Suppose the answer needs a combined total. The first calculation establishes the subtotal for one invoice. If the plan depends on other subtotals that are still missing, both agents [return to the director](../tests/test_calculation_scope.py) even when the caller labeled the calculation as a whole-question answer. The [correction check](../tests/test_calculated_corrections.py) also prevents a single input amount in the question from displacing a calculated result. Even if the director delegates the entire question, a calculator result inside that delegation remains intermediate. The researcher can continue working before handing back to the director. That finding can support a later sum. Its [calculator receipt](../tests/test_calculator_assignment.py) records the effective assignment scope even if the director requested research without a specific subgoal ID. The final selector can still use the finding to understand the full calculation. A final correction that cites only the subtotal cannot replace the proposed total. If the evaluator rejects a calculation, assigning a new version number to the same program, inputs and result leaves that objection open. Compare [a repeated calculation](../tests/test_repeat_computation.py) with [a change in scope](../tests/test_final_scope.py).

A calculator may produce 19 minutes as a useful intermediate result. The customer asked which month earns credit. When the [requested answer is a label](../tests/test_calculation_interpretation.py), both agents send the number back for interpretation even if the calculator was assigned the whole task. The director can propose a month once the records establish the connection. In Final mode a correction must cite support for the replacement. An input quantity alone cannot displace a calculated total.

The provider schema and the Python validator enforce the same rule. Use a nonblank `subgoal_id` for `scope="subgoal"`. Use `null` for `research` or `question`. A subgoal result remains intermediate even when its target happens to share words with the original question.

</details>

[Next · Check a whole month](#10-check-a-whole-month) · [Course map](#choose-a-path)

## 10 Check a whole month

**Goal.** Check a whole month's bill and see why the Code agent is useful. Can we tell whether it counted an incident twice?

The first customer's incident is the row named `INC-112` in [the March records](../examples/service_credits/incidents.csv). A **CSV** is a text file that uses commas to separate the columns in each row. This one has 13 rows of data. Each has an incident ID, priority, times and a flag saying whether the work was planned.

Here is a shortened version of our customer's row. The time after the second comma is when the ticket opened. Notice how the column names tell us which of the two replies came from a person.

```text
id,priority,opened,automatic_reply,engineer_reply,planned
INC-112,P1,Mar 31 23:52,Mar 31 23:53,Apr 1 00:11,no
```

The customer now wants the IDs that earned credits, the total before the monthly limit, and the total after it. The agreement says the bill is USD 2,400. Each late P1 earns 5% of the bill, or USD 120. A late P2 earns 2%, or USD 48. A **cap** is the most the customer can receive. Here it's 12% of the bill, or USD 288.

### Decide which rows count

Start with the ID on each row. Skip it if it already appeared. Skip incidents opened outside March and planned maintenance. Compare the first engineer reply with the correct deadline. Only late replies earn credits.

| Example row | What you find | Decision |
|---|---|---|
| INC-101 | First reply in March, opened in February | Leave it for February |
| INC-103 | Exactly 15 minutes for P1 | On time |
| INC-106 | Late during planned maintenance | Excluded by the agreement |
| INC-112 | Our 19-minute P1 | Add USD 120 |
| Second copy of INC-105 | We've counted the same incident already | Skip the duplicate |

Going through the whole file leaves INC-102 and INC-112 at USD 120 each and INC-105 and INC-110 at USD 48 each. Let's check the arithmetic. `sum` adds the numbers in a list. `min` chooses the smaller of two numbers.

```python
credits = [120, 48, 48, 120]
subtotal = sum(credits)
cap = 288

print(subtotal)
print(min(subtotal, cap))
```

You should see `336` and `288`. Our little calculation assumes the four selections are right. The full program also has to find them.

### Follow the Code agent

The [monthly audit](../examples/02_monthly_audit.ipynb) starts with a CSV and a credit policy. The [saved program](../examples/service_credits/audit.py) shows one decision per row. Add a second copy of a USD 48 credit to the list. The subtotal becomes USD 384 and the capped amount remains USD 288. Checking the final number alone would miss the error.

<details>
<summary>Inside the project · Follow one program from source to a reviewed answer</summary>

**Read in order** · [CodeAgent.solve](../gaia_agent/agents/code/agent.py) → [build_code_agent_graph](../gaia_agent/agents/code/graph.py) → [CodeAgentState](../gaia_agent/agents/code/state.py) → [CodeAgentController](../gaia_agent/agents/code/controller.py).

![Code review graph. Each work node returns to the director.](diagrams/code-review.svg)

### Read the route as a state change

The Code agent also uses `director` for the central decision. The code writer is a model. The runner is Python infrastructure. They work with separate records, so you can see which program version produced a result.

| Node | Input | Update |
|---|---|---|
| `planner` | Question and input metadata | Validated goal and criteria |
| `code_writer` | Ready task and inputs | Program source, packages and objective |
| `python_runner` | Checked source and bound inputs | Execution record and parsed output |
| `program_reviewer` | Source, input evidence and result | Audit of hardcoding or conflicting inputs |
| `researcher` | Audited result, input references and task | Focused next action or an explicit proposal for the director |
| `answer_evaluator` | Candidate, task requirements and relevant evidence | Independent assessment |
| `answer_assembler` | Selection made by the director | Answer, status and support |
| `formatter` | Selection and output contract | Validated presentation |

The director runs between these work steps and chooses whether to proceed, investigate or revise the approach. You can inspect the graph without using Docker or making a model request.

```python
from gaia_agent.visualization.graphs import topology, workflows

diagram = topology(workflows()["code-review"])
print(sorted(dst for src, dst, *_ in diagram["edges"] if src == "director"))
```

This lists possible destinations. The trace tells you which of them ran.

### When the straight path breaks

| Situation | What can happen next |
|---|---|
| A source is missing | The director arranges research or a tool operation. |
| The function is missing a return statement | Preflight reports the issue before execution. |
| The program returns `need` | Validate the request, obtain the evidence and rerun the same code with updated inputs. |
| The program returns `revise` | Send a specific problem to the code writer. |
| The reviewer finds an unsupported input | Record the issue and repair it before answer evaluation. |
| Required source access fails | Report what could not be established. A plausible guess cannot satisfy the requirement. |

### Read a failing test like a short trace

Open [the discarded-result test](../tests/test_code_agent.py). Read its last assertion first. The mocked workspace runs once. Now read the prepared replies in order. The first draft calls `answer(40 + 2)` but discards the value. The preflight check supplies the missing-return feedback to a second draft. Only the corrected program reaches execution and a program audit.

Contrast [the request and resume test](../tests/test_code_agent.py). One program first returns `need("list_artifacts")`. The host adds an observation and invokes the same source with updated inputs. The expected pattern reverses.

| Scenario | Drafts | Workspace invocations | Change that permits progress |
|---|---:|---:|---|
| Discarded return | 2 | 1 | Correct the program |
| Missing observation | 1 | 2 | Supply more data |

These tests mock the workspace. They prove the controller's decisions. The Docker replay in lesson 11 tests the actual calculation.

**Checkpoint.** Where should you look if a code writer result is visible but the execution list is empty? Read the contract check in `code_writer`, then follow `route` and `reason` through the director’s `next_step` method. No model approval can retroactively create an execution.

</details>

[Next · Run and replay the code](#11-run-and-replay-the-code) · [Course map](#choose-a-path)

## 11 Run and replay the code

**Goal.** Tell the difference between writing a calculation, running it and receiving its result.

Suppose the code writer wrote the following function. The name `subtotal` inside the function exists only while it is running. Predict what you'll see when the caller tries to print the result.

```python
def add_credits(amounts):
    subtotal = sum(amounts)

print(add_credits([120, 48, 48, 120]))
```

You see `None`. The function calculated 336 and then ended without giving the value back. The program ran, so a message saying “execution finished” would be true. The caller still has no number to work with.

```python
def add_credits(amounts):
    subtotal = sum(amounts)
    return subtotal

print(add_credits([120, 48, 48, 120]))
```

Now you see `336`. The new line belongs inside the function. Moving it to the left edge would put `return` outside any function, which Python rejects.

### Follow the returned value

The actual program must give the rest of the agent more than a bare number. It uses a helper called `answer` to package the proposed answer and facts such as the row decisions. Its last line starts with `return answer(...)`. Other helpers let it ask for missing data or request a correction.

Generated code runs in a **sandbox**, a separate, restricted place where the program can use the files it is given. Docker is the software that creates that space in the monthly example. You can inspect the [audit program](../examples/service_credits/audit.py) without installing Docker.

**Replay** means running the saved program again on the same inputs and comparing the outputs. A matching replay shows we can reproduce the result. To decide whether it is correct we still need to compare it with the original rules.

**Checkpoint.** Could a program count the same incident twice on every replay? Yes. To catch that error, compare the recorded decisions with the IDs in the file.

<details>
<summary>Inside the project · From the generated function to a replay</summary>

**Design problem.** A plausible Python program can still read the wrong data, return the wrong type or run in the wrong environment. Keep those failure modes separate.

**Source files in reading order** · [`Program`](../gaia_agent/agents/code/state.py#L17) → [`contract_issue`](../gaia_agent/agents/code/preflight.py#L20) → [`bind_inputs`](../gaia_agent/agents/code/execution.py#L161) → [`PythonWorkspace`](../gaia_agent/tools/workspace.py#L201) → [`parse_output`](../gaia_agent/agents/code/execution.py#L232) → [`Recording.replay`](../gaia_agent/agents/code/execution.py#L342)

![Host and isolated program workspace](diagrams/environment.svg)

### Three different outputs

1. **The code writer's response** is a `Program` with an objective, packages and Python source. A valid program envelope does not establish that the source works.
2. **The program's response** comes from `solve(inputs)`. The host driver supplies three helpers. `return answer(value, facts=...)` proposes a value, `return need(action, ...)` requests information and `return revise(problem)` asks for a repair. Returning a bare string breaks this interface.
3. **The user's response** can be as short as `March`. The controller and formatter handle that representation after the program returns.

**Inspect the boundary without running any generated code.** The first check parses Python syntax. The second parses the JSON interface that would cross the sandbox boundary.

```python
from gaia_agent.agents.code.preflight import contract_issue
from gaia_agent.agents.code.execution import parse_output

broken = "def solve(inputs):\n    answer(12 + 5)"
fixed = "def solve(inputs):\n    return answer(12 + 5)"
print(contract_issue(broken))
print(contract_issue(fixed) == "")
print(parse_output('{"answer":"17","facts":{"rows":2}}').facts)
```

The first diagnostic mentions a missing return. The second line is `True`. The third gives `{'rows': 2}`. An empty preflight diagnostic means the static check found no definite interface mistake. Arithmetic correctness is still open.

The [writer and program reviewer](../tests/test_program_role_scope.py) receive the same `assignment` and the original question. Suppose the question asks whether a venue has enough seats. An assignment to count available seats should return a number. The reviewer checks how that count was computed. The director can then compare the count with expected attendance. Only an assignment covering the whole question should return the final yes or no.

### From file ID to a real input

Read [the audit program](../examples/service_credits/audit.py) alongside `bind_inputs`. Follow this lookup one bracket at a time.

```text
inputs["attachment"]["id"]   → identifier of the supplied CSV
inputs["files"][identifier]  → name inside the isolated workspace
csv.DictReader(stream)       → records keyed by column header
answer(summary, facts=...)   → candidate plus the separate decision table
```

The host binds authorized artifacts, requested observations and the question to the program. Ordered attachments carry their roles and IDs. The singular `attachment` is useful in this one-file example. The workspace maps IDs to distinct filenames. Request relevant observations in a batch when several are needed.

When the caller requires Python and supplies all the data, both directors can [start an audited program](../tests/test_required_file_program.py) as soon as the task is clear. The program opens each input through `inputs["files"][item["id"]]`. If a file defines the task itself, read its instructions first. A scratch calculation can help explore the data, but it does not satisfy the program requirement.

Suppose the first execution needs a file that has yet to be downloaded. The code writer included a check for that input. On the first execution Python returns `need`. The director validates the request. The tool executor obtains the file and records its ID. On the second execution the same check finds the file and proceeds. The retry changes the inputs without requiring the writer to generate a second program.

`facts` is a dictionary produced by the running program. In this example it holds the per-ticket audit, USD 336 before the cap and USD 288 after it. The runner parses that dictionary into `Output.facts`. An evaluator still needs to check whether the tickets were treated correctly. For replay, freeze what this execution actually saw and any authorized files it used. Later discoveries belong to later executions.

[`TaskEnvironment`](../gaia_agent/agents/code/environment.py#L7) coordinates dependency requests and reset. The host can obtain allowed packages separately. The program runs in a restricted container with no network. The ordinary workspace can reuse installed libraries while invoking a fresh interpreter. [`execute_python`](../gaia_agent/tools/python_executor.py#L109) is the separate single-program runner. A missing Docker setup is an execution failure. Do not copy model-written source into the notebook kernel to work around it.

If an import fails, a successful installation can make another attempt worthwhile. The director allows one such recovery at the current evidence checkpoint. An empty install changes nothing. The original error stays open until a useful operation succeeds. See the [dependency recovery tests](../tests/test_setup_recovery.py).

### What the audit established

| Row or set | Decision | Independent check |
|---|---|---|
| INC-103 and INC-107 | On time | Exactly 15 and 60 minutes respectively |
| INC-112 | March P1 credit | 19 minutes across midnight |
| Second INC-105 | Duplicate | Same incident ID, already counted |
| Four qualifying IDs | Two P1 and two P2 credits | `2 × 120 + 2 × 48 = 336` |
| Monthly cap | USD 288 | `2400 × 0.12 = 288` |

Counting INC-105 twice would inflate the subtotal to USD 384. The cap still yields USD 288. This is a case where **checking only the final value cannot detect the bug**. In the notebook inspect `run["executions"][-1]["result"]["facts"]["audit"]`. Then run the replay cell. It compares all recorded output fields in a fresh workspace. A reproducible error can replay perfectly.

Several failing runs can describe the same problem in different words. [The repair policy](../gaia_agent/agents/code/controller.py#L566) counts consecutive failures on unchanged inputs. At the configured threshold, the standalone agent asks the researcher to reassess. A delegated program returns control to its parent.

**Checkpoint.** If you see three versions of a program and one execution, how many times did the sandbox run it? One. Inspect the other two versions for rejected contracts or interrupted work. For a live code change, add an offline test similar to [the replay tests](../tests/test_code_replay.py).

</details>

[Next · Choose the right tool](#12-choose-the-right-tool) · [Course map](#choose-a-path)

## 12 Choose the right tool

**Goal.** Choose the smallest operation that can give us the missing information.

A tool has a name, an input it can use and a result it can return. Start with the missing fact. Ask what material you need before choosing the tool.

| What is missing? | What we can give a tool | What we expect back |
|---|---|---|
| Does an automatic reply count? | The agreement's file ID | The text of the agreement |
| Which incidents appeared twice? | The full set of rows and a short Python program | A list of repeated IDs |
| What is 12% of 2,400? | A calculation | A number |
| What time appears in a photograph? | The image and a focused question | A reading of the visible time, with any uncertainty |

### Try the calculator

`*` means multiply and `/` means divide. A percentage is a number out of 100. The calculator tool takes the expression as text, so we put it in quotes. The project already provides the `calculate` function.

```python
from gaia_agent.tools.calculator import calculate

print(calculate("2400 * 12 / 100"))
```

The result is `288`. Ask what this establishes. We know the arithmetic is right for those inputs. We still need the agreement to establish why 12% applies.

**Checkpoint.** If the customer attached a file with all the terms, do we need to search the web to find a generic rule? Read the supplied agreement first. A different company's page could describe a different promise.

<details>
<summary>Inside the project · Web, document, image and video tools</summary>

**Design problem.** A search result, a page, a spreadsheet and a recording expose different kinds of evidence. A caller needs one way to request work, plus enough detail to know what each result can support.

**Source files in reading order** · [`ResearchStep`](../gaia_agent/tools/contracts.py#L213) → [`Toolbox.run`](../gaia_agent/tools/toolbox.py#L129) → [`Toolbox._dispatch`](../gaia_agent/tools/toolbox.py#L478) → [`Toolbox._provenance`](../gaia_agent/tools/toolbox.py#L411) → [`WorkingMemory.add`](../gaia_agent/memory/working_memory.py#L123)

Think of a **dispatcher** as the function that maps a typed request to an implementation. The outer `run` method performs common work such as source checks, duplicate detection and recording. A specialist receives only the data its operation needs. The [tool reference](architecture/glossary.md#tool-reference) lists the available operations.

For an Excel workbook, the reader checks the package before opening the cells. It can discard [validated printer settings](../gaia_agent/tools/documents.py#L139) without opening their binary contents. The size, compression, macro and unrelated binary checks still apply. For a Python snippet, send source code in `text`. The host checks syntax and the sandbox runs the code.

### Web research

![Web research graph from intent through coverage and a possible new round](diagrams/web.svg)

With the last search request spent, the researcher can still read pages already found and check their coverage. If no pages remain, the graph skips further query planning and the empty coverage check. The director can still request an existing observation or read a known URL. A batch limit that blocks a request before dispatch incurs no search charge. A sent request that times out counts. See the [search accounting tests](../tests/test_search_budget.py).

Imagine that a contract cites a different schedule for weekends. A useful information need is “Which response clock applied to this contract on the incident date?” A search for the provider's general homepage can return the right organization and the wrong policy.

[Query screening](../gaia_agent/benchmark/live_search.py#L161) allows a question mark inside a quoted title copied from the caller's question. A researcher can look up `"Who's Next?" publisher` if the caller supplied that title. Copied tasks, credentials and unresolved placeholders still fail screening before dispatch.

| Stage in [`WebResearch`](../gaia_agent/agents/research/graph.py#L124) | Job | Inspect when it goes wrong |
|---|---|---|
| `interpret` | Turn the gap into a target, checks, likely sources and several queries | Did it preserve date and jurisdiction? |
| `discover` | Collect screened candidates and merge duplicate links | Did a provider fail, or did the query find no relevant pages? |
| `rank` | Judge relevance to the target with a reading focus for each candidate | Did the top page address the question? |
| `read` | Fetch selected material and connect findings to passages | Is there a quotation in the fetched text that supports the finding? |
| `coverage` | Compare findings with checks and suggest fresh queries if needed | Which gap warrants another round? |

At this revision the graph permits up to two rounds, up to three queries in a round and a limited reading budget. A new round returns to discovery. Search provider requests and model calls are counted separately. A multi-query search can use model calls to define intent, rank, extract and check coverage even when an external search provider finds the URLs. Follow [`search_batch`](../gaia_agent/benchmark/live_search.py#L372), [`fuse`](../gaia_agent/benchmark/search_hits.py#L19) and [`fetch_pages`](../gaia_agent/tools/research_pages.py#L18).

**Where is the search engine selected?** Start with [`search_provider`](../gaia_agent/config.py#L27) and [`Models.search_batch`](../gaia_agent/models.py#L178). In [`search_hits`](../gaia_agent/benchmark/live_search.py#L252), follow the provider list and the fallback flag. The provider adapter in [`indexed_hits`](../gaia_agent/tools/search_providers.py#L65) can handle Tavily as well as Brave. A trace label for a planning or reading call tells you which model handled that stage. Check the search events to see which provider actually returned links.

**Required search.** “Use web search to find the registry” requires a discovery step and an inspected result. The executor links the result to the search in its provenance. The reviewer checks the cited findings. Permission to search leaves the method open.

**Recovery.** [`retrieve`](../gaia_agent/tools/retrieval.py#L60) can retry a transient read inside one logical operation. [`tools/rate_limits.py`](../gaia_agent/tools/rate_limits.py) controls pacing. [`operation_keys`](../gaia_agent/tools/failures.py#L101) identifies equivalent requests. This distinction prevents a rewritten query about the same inaccessible recording from automatically granting unlimited retries. [`check_source`](../gaia_agent/benchmark/integrity.py#L96) screens potential answer leakage. A blocked source, a missing resource and an unavailable provider have different meanings. A nested reader and its transport share at most two retries and 75 seconds of retry waits. The remaining run budget can reduce either allowance. Provider quota exhaustion stops the affected service immediately.

A reader can acquire a file and fail to interpret it. A newly available artifact ID gives the director another opportunity to choose a reader within budget. The failed read stays in the event history. Only a successful inspection can establish what the file says, and a repeated receipt for the same file adds no progress.

### Documents and calculations

For a compact caller attachment, the toolbox can return the extracted text directly. For example, when a roster and a schedule fit in one preview each, both remain visible for comparison without two extra interpretation calls. The limit applies to the UTF-8 bytes after parsing. Larger extracts, downloaded material and derivatives keep their focused reader. Delegated task instructions still follow their own direct reading rule.

* **One clause.** [`read_document`](../gaia_agent/tools/documents.py#L265) prepares bounded material for a focused reader. For a known URL compare [`select_passages`](../gaia_agent/tools/webpage.py#L202) with [`read_wikipedia`](../gaia_agent/tools/wikipedia.py#L78) when a historical revision matters.
* **A table.** [`analyze_spreadsheet`](../gaia_agent/tools/documents.py#L367) extracts rows and structure. Inspect sheet coverage and any truncation. For a payment audit, reading the actual input in Python lets you keep the decisions and arithmetic together.
* **Every qualifying unit.** [`unit_inventory`](../gaia_agent/tools/documents.py#L389) identifies the units to examine. A request to count slides that discuss a subject can require classifying each slide. Counting literal occurrences answers a different question.
* **Known operands.** [`calculate`](../gaia_agent/tools/calculator.py#L106) accepts a bounded expression. Its action schema rejects prose even though search also takes a field named `text`. The calculator still validates the expression itself. Arithmetic can be correct even if one qualifying row was missing.

```python
from gaia_agent.tools.calculator import calculate

print(calculate("2 * 120 + 2 * 48"))
print(calculate("2400 * 12 / 100"))
print(calculate("round(2.345, 2)"), calculate("round_even(2.345, 2)"))
```

You should see `336`, `288` and two different tie rules, `2.35` and `2.34`. Which one is appropriate depends on the question.

### Images and time-based media

Follow [`analyze_image`](../gaia_agent/tools/media.py#L42) into [`read_state`](../gaia_agent/tools/visual_state.py#L296) for a structured scene. A full board or diagram may need coordinates, crops, a second reading and a focused recheck. Several model requests can belong to one image tool call. For a formal problem, the code writer may build a machine state. [`bind_grid`](../gaia_agent/agents/code/capabilities.py#L164) and [`reconcile_grid`](../gaia_agent/agents/code/capabilities.py#L88) help compare the independently decoded state against recorded observations.

![Sampling, identification and programmatic measurement in video](diagrams/video.svg)

| Question | Appropriate input | What still needs checking |
|---|---|---|
| How long is the recording? | [`inspect_metadata`](../gaia_agent/tools/metadata.py#L84) | Correct source and units |
| What did a speaker say? | [`read_captions`](../gaia_agent/tools/captions.py#L146) or [`analyze_audio`](../gaia_agent/tools/media.py#L120) | Transcript quality, timing and speaker |
| What appeared at one instant? | [`sample_video`](../gaia_agent/tools/video_sampling.py#L309) and [`collect_frames`](../gaia_agent/tools/frame_data.py#L22) | Separate simultaneous presence from adjacent views |
| Which identities match across samples? | [`identify_frames`](../gaia_agent/tools/frame_identity.py#L45) | Occlusion, similar-looking classes and uncertain labels |
| What is the maximum over observations? | [`compute_frames`](../gaia_agent/agents/code/measure.py#L131) | Coverage and the requested unit of counting |

Each visual request covers one selection. Both agents use the same reader. It sends chronological batches and requires one description per sampled instant. Every image has an absolute timestamp. At a batch boundary, one neighboring image on either side provides context without creating duplicate observations. Motion can help identify an object. Visibility still needs support at that instant.

With `fps=None` and adaptive sampling, the tool uses the duration, motion, local and global changes in brightness or color, and the type of comparison to select times. An explicit rate requests a regular baseline. Resolution changes image detail. The reader schedules every selected instant without an estimated frame cap. Check the actual time gaps and any incomplete inspections due to the run budget in the [sampling report](code-agent.md#video-measurements). The host binds each reading to its timestamp. A retry can repair missing readings within this selection. The result reports the resolution, inspected and sampled counts, time gaps and observations. Unread images remain explicit gaps.

The director can use that result immediately, recall stored evidence or request a new view through the ordinary tool interface. For instance, a request with `timestamps=[1.25, 4.5]` and `detail="detail"` reads only those exact presentation times if they exist. Neither the reader nor the identity alignment step chooses a second window. Measurements align the collected descriptors using text before reviewed Python aggregates the rows.

**Following the evidence.** Each sampled instant has a stable frame ID. Each image resolution has its own JPEG artifact linked to the source video. The sampler reuses existing images and decodes missing ones in batches. For an active video observation, use `memory.frames("e1")` to see the records. Filter by `query="striped"`, `value=0` or `frame_id`. Read an image with `memory.store.read(row["image_id"])` when the ID is present. A missing description means no reading was recorded. It says nothing about what was visible.

Both agents can recall `e1/frames` or `e1/<frame_id>` through `get_evidence`. A reviewed calculation records examples of different measurements, uncertainty and sampling limits. The context builder can omit bulky details while retaining these examples and a lookup handle. `omitted_details` describes what fit in a request. `coverage` describes the source inspection. A full sample can still miss events.

When a long list of short observations exceeds the available context, the summarizer can select line numbers. Python copies those lines directly from the source, preserving their labels and wording. The final decision can reuse the same excerpts without another model request. The complete result stays available by ID.

An encoded keyframe is a decoding anchor. A visual cut is an estimated change in a scene. They can occur at different times. A batch can include many images while still producing a separate observation per timestamp. The largest observed value can be lower than the true maximum if the sample missed a brief event.

**Checkpoint.** Suppose a second pass changes which frames it revisits. Is a change in outcome enough to compare the models' recognition quality? Freeze the selected timestamps and views first. Compare observations, then compare aggregation on identical rows. This distinguishes selection error, labeling error and calculation error.

</details>

[Next · Check the answer](#13-check-the-answer) · [Course map](#choose-a-path)

## 13 Check the answer

**Goal.** Decide whether a proposed answer deserves our trust and then put it in the requested form.

A **candidate** is an answer we are considering. Suppose the agent says “April earns a credit because the human reply arrived in April.” It identified the human reply correctly. What's missing?

The agreement says to use the month the incident **opened**. That is March. The claim about the date of the reply is true, yet it supports the wrong decision.

| Who checks what? | Question to ask | In this case |
|---|---|---|
| Program reviewer, when a program ran | Did the calculation use the intended inputs? | Check the incident IDs and timestamps. |
| Answer evaluator | Does the evidence support the proposed answer? | Check the opening date against clause 3. |
| Director | Which candidate should we return with the evidence we have? | Keep the supported March answer. |
| Answer assembler | What support, status and limitations belong with the selection? | Attach the relevant clauses and review status. |
| Formatter | How did the user ask to see it? | Give `March` for a month-only request. Include clauses for the actual request. |

An agent can be asked for its best answer even when evidence is incomplete. Its **verification status** records whether the checks supported it. Keeping this status separately lets us return a short answer while still recording uncertainty.

**Try it.** Imagine the customer asked only for the month. Would reformatting `April` as `APRIL` solve the problem? We need to correct the choice of date before changing how it is displayed.

<details>
<summary>Inside the project · Review rules, final decisions and formatting</summary>

**Design problem.** A correctly executed program can use a wrong premise. A correct candidate can also be rejected because a citation is missing. To diagnose either, separate the checks.

**Source files in reading order** · [`CodeAgentController.program_reviewer`](../gaia_agent/agents/code/controller.py#L210) → [`assess`](../gaia_agent/agents/review/evaluator.py#L58) → [`checked_review`](../gaia_agent/agents/review/checks.py#L104) → [`Director._proposal`](../gaia_agent/agents/director.py#L648) → [`formatter`](../gaia_agent/agents/formatting.py#L329) → [`_answer_metadata`](../gaia_agent/agents/runtime.py#L22)

![Checks applied to a proposed answer and its supporting evidence](diagrams/verification.svg)

| Checkpoint | Input | A reason to object |
|---|---|---|
| Preflight | Python source | `solve` discards its result |
| Program audit | Source, supplied inputs and actual execution result | The program inserts the answer or substitutes a value that conflicts with an observation |
| Answer evaluation | Original question, candidate and selected evidence, plus relevant computation details | Only one location was included in a chain-wide sum |
| Local validation | Proposed assessment, observation IDs, plan and candidate | A citation points to an observation that does not exist |
| Presentation | Candidate and grounded output requirements | The user requires an integer and the result is fractional |

**Where did a fact come from?** Suppose the caller wrote “Answer the questions in the attached PDF” and the PDF says “March had four qualifying incidents.” The evaluator should cite the observation that read that line, for example `e1`. The label `given` is for words in the caller's question. Even a PDF that supplies the assignment needs an evidence citation for its facts.

If the evaluator labels a source quotation as `given`, [the citation check](../gaia_agent/agents/review/attribution.py) can correct it locally when each quotation matches a unique complete line of the same visible, already cited extraction. Look in `agent.last_run["attempts"]` for `citation_repairs` to see the original quotations and evidence ID. A number alone or a line repeated across sources needs further review. A correction updates the citation and leaves the other review checks in force.

**Who owns the retry?** A program reviewer can flag an interpretation for later scrutiny. [`InputConflict.grounded`](../gaia_agent/agents/code/state.py#L69) checks concrete substitutions. A citation issue may get one targeted repair in the evaluator. Earlier verdicts stay with the controller, which can use them to avoid repeating work. The evaluator's input is rebuilt from the current proposal and available evidence. [`repeated_objection`](../gaia_agent/agents/review/checks.py#L172) compares the candidate, relevant IDs, checks and objection. Cosmetic edits alone can leave a problem unchanged.

### Separating meaning from presentation

Imagine the traveler asks for the two-digit zone of a departure. A proposed answer of `08` has the right shape. The evaluator still needs evidence for the departure terminal. A comment that the itinerary would look better with the full address is a preference. It cannot block approval. A timetable showing a different terminal could change the zone, so a rejection should identify the reading and explain its effect.

The [review checks](../gaia_agent/agents/review/grounding.py) apply to approvals and objections. Each decisive reason gives the requirement, origin, references, justification and effect on the answer. For competing interpretations the evaluator records each reading and its consequence. If the consequences agree, the distinction cannot explain a rejection. A substantially better supported reading can justify a qualified answer. When plausible readings still yield different results, the director can ask for a check that distinguishes them. The next evaluator sees the current evidence and candidate independently.

The director also checks [grounded format constraints](../gaia_agent/agents/format_constraints.py) before paying for review. A prefix, character count, alphabet, case or date pattern can be combined with other output rules. These come from the question or an authorized task document. A rejected proposal is visible in `last_run["format_rejections"]`. The agent can fix it without repeating completed research. A guess about the format from the planner alone cannot establish a hard requirement.

Look at the [paired workflow tests](../tests/test_submission_checks.py) for both outcomes. If the timetable settles the question, inspect `prediction.metadata["semantic_status"]` and `prediction.metadata["format_status"]` separately. If the ambiguity persists or the required shape cannot be satisfied, `status="unresolved"` carries the explanation in `gaps` and leaves the answer empty. Requiring verification still prevents returning an unverified prediction.

### Three specialized checks

1. **Lists and counts.** [`complete_selection`](../gaia_agent/agents/review/selection.py#L21) checks coverage. Independent classification excludes the generated decision table as a source. If an interpretation changes a single item, inspect the rule and disputed item.
2. **Sums.** [`same_amounts`](../gaia_agent/tools/calculator.py#L97) helps compare the expression's operands with independently reconstructed source values. Two equal amounts can be two distinct transactions. Deduplicating on amount would silently alter the sum.
3. **Ranked searches.** [`assess_ranked`](../gaia_agent/agents/review/ranked.py#L62) checks the setup. [`stable_comparison`](../gaia_agent/agents/review/scores.py#L22) checks the same positive winner at three or more increasing work limits with the runner-up at most half the winner. This is a relative margin. A strong empirical lead still has different evidentiary force from a proof.

```python
from gaia_agent.agents.review.scores import stable_comparison

def trial(second):
    rows = [dict(choice="A", budget=b, score=30, runner_up=second)
            for b in (10, 20, 40)]
    return {"checks": {"score_basis": "gain over zero, higher wins",
                       "comparisons": rows}}

print(stable_comparison(trial(10), "A"), stable_comparison(trial(25), "A"))
```

Expect `True False`. The numbers are illustrative. This function can test a lead but cannot infer whether a search used the correct starting state.

### Three answer modes

Both agents default to `final`. In this mode the director gets one tool-free call to check the proposal against the question and available evidence. To follow the independent evaluator in this lesson, choose `answer_mode="review"`.

The LLM director and the Code researcher use the same [proposal](../gaia_agent/tools/contracts.py). Whoever proposes the answer uses `conclusion` to cite active observation IDs, explain what the details establish and record confidence and remaining uncertainties. The exact answer goes in `text`. While tools are available, the proposer should follow up on a gap that could change the result and explain what the new check would resolve. The director supplies the actual stop reason. An automatic tool result or audited program can supply its own evidence without an invented confidence rating.

Imagine the log records three hourly loads of 5, 19 and 12. The highest **recorded** load is 19. A fluctuation between readings would leave that answer unchanged. If the user instead needs a certified maximum and the log says certification is pending, the indispensable value is missing. Compare both outcomes in `tests/test_investigation_conclusion.py`.

One report can disagree with itself. Suppose a reader sees an arrowhead at the east end of a route but describes the route as westbound. The proposer should use the arrowhead to establish the direction. If the proposal still says west, the existing Final call can [reconcile the conflict](../gaia_agent/agents/conclusion.py). To see how that works, open the [paired tests](../tests/test_decision_consistency.py) and follow `preferred_excerpt` and `competing_excerpt` into `decision_context["correction"]`.

The two excerpts can come from distinct passages within one cited reading, from separate interpretations of the same artifact, or from a reading and a mistaken justification in the proposal. Python checks attribution and visible text. The model judges which detail resolves the conflict. Recalling a passage cannot make it a second witness. A revised inference stays unverified and carries no confidence rating from the earlier proposal.

In Final mode, `keep` preserves a valid proposal. `correct` requires support for a change. Ordinary uncertainty can qualify the answer. A missing requirement or unresolved conflict produces `unresolved` with an empty answer and a reason. If the budget expires with readings but no proposal, `synthesize` can combine quoted facts from the required inputs. Python checks the sources, quotes and format. The model remains responsible for the inference.

An [interrupted final turn](../tests/test_final_recovery.py) can use a bounded retry within the run budget. Every attempt is charged. If selection still cannot complete, the director's current, supported conclusion can survive as unverified `best_effort` only with an explicit sufficiency assessment. If the cited evidence flags uncertainty, the director must address it in `remaining_uncertainties`. Python checks that the note is present. The reasoning in the note remains a model judgment. A raw tool result, an old attempt or confidence alone cannot fill that role. Look for `selection_failure` in the prediction metadata.

When the latest report competes with an earlier finding for space, the [context builder](../gaia_agent/memory/context.py#L492) reserves room for cited readings and previously selected passages. It keeps complete readings together when they fit. The final call can reuse excerpts without asking for a new summary. The full records stay in working memory.

The evaluator works from the task and relevant evidence. A researcher choosing a convenient method cannot remove a required check. If a customer asks for a result with a particular property, the evidence must support that property. Asking to *prove* it creates a separate obligation to supply the proof. The reviewer should be able to identify the basis for either requirement.

| Mode | Director’s decision | Status |
|---|---|---|
| `review` | Prefer a supported candidate. Honor mandatory verification. | `supported` on approval or `best_effort` where permitted |
| `direct` | Take the first eligible proposal. | `unreviewed` |
| `final` | Make one logical tool-free selection call. Record the original, any correction and its basis. | `unreviewed`, `best_effort` or `unresolved` |

Suppose a three-call run uses one call to plan and one to request a local read of a named register. Only the reserved selection call remains. In Final mode the [director](../gaia_agent/agents/director.py) can use it for [a direct extraction](../gaia_agent/agents/answer_selection.py). Literal passages in the visible readings must identify each required source. If the task describes a work without naming it, the selector can supply an exact identifying passage with matching identifiers. One of those readings must contain the quoted answer. In this path missing support produces an empty answer with status `unresolved` and an explanation in metadata. A required program still needs its separate audit.

Suppose the program opens the tickets CSV directly. There may be no separate reader observation. The final request can still include [a record of the audited computation](../tests/test_selection_receipts.py) in `audited_program`. Its `opened_files` lists the input IDs the host saw the program open. A file that was merely available does not appear there. The selector receives a view of the computation sized for its context. The full input manifest stays in the execution record for replay. The selector checks the result against the task and reports a short factual basis before its choice. A passing program audit alone does not verify the answer.

For a list computed entirely from the question, a selection can remove an item from the middle. If the input gives counts of 3, 8 and 4 for North, South and East and asks for hubs below 6, the proposal `North, South, East` can become `North, East`. The selection quotes the rule and gives a basis. Python checks whole items, order and the requested format. The model is still responsible for applying the rule.

When a required source cannot be inspected or attributed, or when there is no usable answer or valid fallback, the director returns `unresolved` with an empty answer and an explanation in `metadata["gaps"]`. A strict caller requiring verification still receives an error. Provider outages remain a separate outcome.

If a complete reading leaves a required value unknown, either agent can try another permitted check. Once the available checks are exhausted, `blocked` records the missing prerequisite and its reason. The director can then stop without spending a final call guessing. A delegated researcher reports its own blocker to the parent, which can pursue another approach. See [the missing value tests](../tests/test_missing_prerequisites.py).

All three use `director → answer_assembler → formatter`. The assembler packages the selected answer without another model call. An inaccessible mandatory source blocks a fallback. Program checks still apply in all modes. If the formatter changes the approved value, check the resulting verification status again.

```python
from gaia_agent.agents.formatting import integer_count, sort_list

print(integer_count("04.00"), integer_count("4.5"))
print(sort_list("delta, Alpha, beta", "alphabetical"))
```

Expect `4 None` and `Alpha, beta, delta`. The formatter can normalize an integral count. It cannot turn a fraction into proof of a count. The planner proposes display requirements. Local code checks the wording before accepting a request to print a unit. A measurement scale and a printed symbol are different requirements.

**Checkpoint.** Can a changed answer inherit approval? Read the equality check in `formatter` and the evidence-ID match in `_answer_metadata`. Approval belongs to a specific answer on specific evidence. Inspect `prediction.metadata` alongside `prediction.answer`.

</details>

[Next · Find the first mistake](#14-find-the-first-mistake) · [Course map](#choose-a-path)

## 14 Find the first mistake

**Goal.** Work backwards from a wrong result to the first place something went wrong.

A **trace** records the steps in a run. One entry might be a model call, another a tool opening a file. Start with the customer's actual question. Find the first place where what the program did stops matching what the question required.

Suppose we see “No credit. Response time was one minute.”

1. The record says the agent subtracted 23:52 from 23:53. The arithmetic is correct.
2. The chosen end time is an automated receipt. That's where the decision went wrong.
3. Check what the agent saw. If the file reader returned only the title, inspect the read. If the full response rule was available, inspect the choice of timestamp.

### Look inside the run from lesson 09

The variable `run` still holds that run's record if you kept the notebook open. Otherwise run the four Python cells in lesson 09 first. `calls` counts model requests, and `entries` holds observations. `verified` records the result of the checks.

```python
print(run["calls"])

for item in run["memory"].entries:
    print(item.id, item.tool)

print(prediction.metadata["verified"])
```

**What you see**

```text
4
e1 read_file
True
```

The line inside the loop ran once because there was one observation. The final line runs once regardless of how many observations there are.

**Checkpoint.** Does `True` prove that a live model will answer the question correctly? Here even the approval was prepared in advance. The trace shows that the workflow carried the approval through to the result.

<details>
<summary>Inside the project · Read the trace and diagnose failures</summary>

**Design problem.** A surprising final answer tells you where the run ended. Your job is to find the earliest point at which the work stopped matching the question.

**Source files in reading order** · [`run_graph`](../gaia_agent/tracing/graph.py#L34) → [`LLMLog`](../gaia_agent/tracing/llm_io.py#L96) → [`receipt`](../gaia_agent/tracing/expenses.py#L85) → [`TrialTrace`](../scripts/trial_trace.py#L63) → [trace guide](traced-experiments.md)

First look at the whole attempt. Note the answer, status, tool failures and budget. Then select one event and inspect the input, schema and result for that event. A graph node can run without a model call. A tool can invoke multiple specialists. Use its event type and parent, rather than assuming timeline row 6 is graph step 6.

**Inspect lesson 09's run object.** This does not start another run.

```python
print("Actions", run["steps"], "Model turns", run["calls"])
for item in run["memory"].entries:
    print(item.id, item.tool, "usable", item.evidence)
for attempt in run["attempts"]:
    print("Cited", attempt["assessment"]["supporting_evidence"])
    print("Available", attempt["evidence_ids"])
print("Verified", prediction.metadata["verified"])
```

Expect two actions, four simulated model turns, one usable observation `e1`, and a matching citation. `attempts` holds submitted candidates and assessments inside a run. In experiment reports, an **attempt** instead means one complete question run. `last_run` is replaced on the next call.

### Budget and recovery

Start with the failed operation and the resources it used. A temporary outage can justify a bounded retry with backoff. Each external dispatch counts. Switching from an unreadable workbook preview to a spreadsheet reader is a new strategy. Repeating an unchanged successful lookup can reuse the result. A denied permission blocks the affected action. Exhausting the run's search allowance leaves other capabilities available, while a provider quota outage can make a benchmark attempt unscorable.

The director counts distinct active findings. If two searches return the identical reading from the same material, working memory keeps both records and flags the repeat. Reassigning that reading to a new subgoal adds no independent support. Different sources or new material can advance the count.

A stalled director gets an opportunity to reassess progress and choose another approach. Persistent execution uses bounded graph windows with shared state. Cancellation and a lasting inability to progress still matter. The configured profile controls the available work independently of model reasoning effort.

Suppose the answer evaluator rejects a delivery date because the record lacks a timestamp. The agent can correct its answer or inspect another record. If it resubmits the same date with unchanged support, the next recovery request excludes submission. Both agents can look for another source, change the approach or explain why the check is `blocked`. The director still enforces mandatory review and source requirements. A new reading can bring the same date back for independent review. Simply giving the plan a new number cannot. Follow the [paired recovery tests](../tests/test_review_recovery.py) to see both paths.

### Diagnose a failure

| Symptom | First comparison | Where to follow it |
|---|---|---|
| Planner proposes the answer too early | Original wording vs `understanding` and `output_contract` | [`Plan`](../gaia_agent/agents/planning/contracts.py#L86) |
| Same lookup repeats | Original failure ID, resource key, requested window or offset | [`operation_keys`](../gaia_agent/tools/failures.py#L101) and [`Toolbox._check_repeat`](../gaia_agent/tools/toolbox.py#L117) |
| A download succeeded but review lacks support | Receipt vs reader observation vs complete coverage | [`needs_observation`](../gaia_agent/agents/review/evidence.py#L95) |
| A visible program never ran | Draft review, `reason` and `executions` | [`contract_issue`](../gaia_agent/agents/code/preflight.py#L20) and [`Director.next_step`](../gaia_agent/agents/director.py#L319) |
| Python ran but returned nothing useful | Last return branch, stdout, result schema | [`parse_output`](../gaia_agent/agents/code/execution.py#L232) |
| A tool looked successful but produced a problem | Inspect the structured result for a request or repair message | [`Output`](../gaia_agent/agents/code/state.py#L110) |
| Program approved, answer rejected | Which inputs were checked and which claim remains unsupported? | [`review_candidate`](../gaia_agent/agents/review/checks.py#L65) |
| Correct candidate changed at the end | Compare the last attempt, decision context, selected answer and formatting | [`decide`](../gaia_agent/agents/answer_selection.py#L474) |
| Many calls, little progress | Split calls by role, retries, observations and executions | [`Models.available`](../gaia_agent/models.py#L181) and [`repeated_objection`](../gaia_agent/agents/review/checks.py#L172) |

**Checkpoint.** Open [the monthly audit](../examples/02_monthly_audit.ipynb). The answer, the program result and replay agree. Which field exposes the repeated incident entry? Look in `facts["audit"]` for the second INC-105. The program decision on that row is `duplicate`. An answer-only trace would hide it.

</details>

[Next · Measure results](#15-measure-results) · [Course map](#choose-a-path)

## 15 Measure results

**Goal.** Find out how often the agents answered correctly, and whether their own checks caught mistakes.

A **benchmark** is a collection of questions with a consistent way to judge the answers. Each expected answer is a **reference**. Keep the references separate while the agents work. After each agent has committed to an answer, compare it with the reference.

In one earlier experiment, each agent answered the same 13 questions it hadn't seen during development. A set kept aside this way is called a **holdout**. There were 26 attempts because two agents each answered 13 questions.

| What happened | Approved | No approval | Total |
|---|---:|---:|---:|
| Matched the reference | 9 | 10 | 19 |
| Missed the reference | 1 | 6 | 7 |
| Total | 10 | 16 | 26 |

**How to read one cell.** The 10 in the first row means ten correct answers had no approval. Some attempts never reached the reviewer. Look at the 1 in the second row too. One approved answer was wrong. The [evaluation notebook](../examples/03_evaluation.ipynb) shows the comparison.

These are historical results from an earlier version of this project. The two agents shared questions. We have 13 examples of different problems here, so one additional correct answer is a small difference.

**Checkpoint.** Which number measures how many answers were correct? Use 19. The number of approvals, 10, answers a different question.

<details>
<summary>Inside the project · Reconstruct the measured results</summary>

**Design problem.** A demo explains mechanics. An experiment asks whether an agent answered correctly across a fixed set of tasks. Keep the two claims separate.

**Source files in reading order** · [`Question`](../gaia_agent/benchmark/datasets.py#L42) → [`Dataset`](../gaia_agent/benchmark/datasets.py#L50) → [`evaluate`](../gaia_agent/benchmark/evaluation.py#L39) → [`scripts/run_trials.py`](../scripts/run_trials.py) → [`scripts/score_trials.py`](../scripts/score_trials.py) → [the saved comparison](../examples/03_evaluation.ipynb)

![Inputs, isolated attempts, sealed predictions and separate scoring](diagrams/evaluation.svg)

### Start with the bundled data

```python
from gaia_agent.benchmark.datasets import load_dataset

demo = load_dataset("synthetic")
for question in demo:
    print(question.task_id, question.question)
    print("Attachments", [file.name for file in question.attachments])
    assert not hasattr(question, "answer")
```

You should see a delivery question with `deliveries.csv` and a question that can be answered without an attachment. Inspect [the synthetic question records](../datasets/synthetic/questions.jsonl). The local dataset uses a `Question` with attachment paths. The course interface uses a `Task` with an optional filename. They express related concepts but are different classes. [`Dataset.reference`](../gaia_agent/benchmark/datasets.py#L76) is a separate scoring operation.

### Read the experiment as a sequence

1. **Choose a comparison.** Freeze code revision, model, reasoning level, agent, answer mode, source provider, budgets and task IDs. A *cohort* is the group of questions selected for a measurement.
2. **Isolate attempts.** Use clean processes, evidence and workspaces. Reusing the same question permits a paired comparison. Reusing another agent's findings would test a different pipeline.
3. **Record the prediction.** Capture errors, answer, review status, call counts and usage. Preserve the prediction before looking up the reference.
4. **Seal and score.** Protect the recorded predictions from further edits and compare by task ID. Here exact match ignores case and surrounding whitespace. It can still penalize a different answer format.
5. **Diagnose.** Separate provider outages from incorrect answers. Count wrong approvals and correct answers without approval. Use held-out questions only for a first estimate of transfer.

### Reconstruct a real result

These are the [published local results](review-log.md#021--course-regression-and-one-time-holdout) from the earlier frozen revision `7a0803f`. Both agents used Luna, low reasoning, answer review and Tavily. The tutorial is based on a later source revision. No fresh benchmark run is implied.

| Set | LLM exact | Code exact | LLM / Code calls |
|---|---:|---:|---:|
| Familiar course questions | 14/20 | 19/20 | 231 / 254 |
| Previously unseen holdout | 9/13 | 10/13 | 202 / 213 |

The separate 20 development questions informed changes. The course set is useful for regression checks. The 13 holdout questions have now been used. The one-question gap on them is too small to conclude one architecture generally wins. Across all 66 attempts, the 900 model calls had USD 1.0321 in recorded cost. Four calls lacked receipts. Search and local compute are excluded.

**Checkpoint.** Of 26 holdout attempts, 19 matched the reference. Review approved ten attempts, including one wrong answer. How many correct answers lacked approval?

<details>
<summary>Check the calculation</summary>

Nine approvals matched. Subtract nine from nineteen to get **ten correct answers without approval**. This group includes attempts that did not reach review. Read [example 03](../examples/03_evaluation.ipynb) to see all four cells of the table.

</details>

For a local entry point, start with [`run_question`](../gaia_agent/benchmark/notebook.py#L18) or [`evaluate.py`](../evaluate.py). Read [`app.py`](../app.py) for the hosted interface. [`score`](../gaia_agent/benchmark/evaluation.py#L72) is an external submission path. Nothing in this lesson needs to submit answers.

</details>

[Next · Add a small tool](#16-add-a-small-tool) · [Course map](#choose-a-path)

## 16 Add a small tool

**Goal.** Build a tool you can test by yourself. It should count the lines in a note, ignoring empty lines and lines containing only spaces.

First predict the result. Our note will say “report received”, then have an empty line, then “engineer replied”. It has two nonempty lines. We can write the same steps we would use by hand.

* Start the count at zero.
* Use `splitlines()` from lesson 04 to look at one line at a time.
* `strip()` removes spaces at the beginning and end. `!=` means “is different from.” If any text remains, add one.
* Once the loop ends, return the count.

```python
def count_notes(text):
    total = 0

    for line in text.splitlines():
        if line.strip() != "":
            total = total + 1

    return total

print(count_notes("report received\n\nengineer replied"))
print(count_notes("   "))
```

**What you see**

```text
2
0
```

**Checkpoint.** Why is `return total` indented by four spaces? It belongs to the function but must wait until the entire loop has finished. Moving it inside the loop would stop the count after the first line.

You have written the calculation. To make it available to the agent, we also have to give it a name, tell the agent what input it accepts and connect it to the file store. The optional exercise below shows those changes in a separate copy of the project.

<details>
<summary>Inside the project · Add the tool in a practice copy of the project</summary>

**Goal.** Add a small read-only tool that counts nonblank lines in a stored UTF-8 text file. This is a lab for a scratch checkout. The shipped agent does not expose `count_lines`. The exercise deliberately avoids a model, a network connection and benchmark-specific shortcuts.

**Source files in reading order** · [`tools/contracts.py`](../gaia_agent/tools/contracts.py) → [`CapabilityRegistry.schema`](../gaia_agent/tools/capabilities.py#L204) → [`Toolbox._dispatch`](../gaia_agent/tools/toolbox.py#L478) → [`operation_keys`](../gaia_agent/tools/failures.py#L101) → [`WorkingMemory.add`](../gaia_agent/memory/working_memory.py#L123)

### A. Define the smallest contract

The caller supplies a file ID. Return a decimal string, the source file ID and no URL. A line containing only whitespace is blank. Reject non-text input and files larger than 64 KiB before reading. This small limit is a choice for the exercise. The tool counts lines. It cannot answer how many records meet a business rule.

```python
from gaia_agent.tools.failures import ToolFailure

def count_lines(store, file_id):
    """Count nonblank lines in a small UTF-8 artifact already in this store."""
    file = store.get(file_id)
    if file.size > 65536:
        raise ToolFailure("size_limit", "Choose a smaller text file.")
    try:
        text = store.read(file.id).decode("utf-8")
    except UnicodeDecodeError:
        raise ToolFailure("invalid_input", "Expected UTF-8 text.") from None
    if "\x00" in text:
        raise ToolFailure("invalid_input", "Expected text without NUL bytes.")
    return str(sum(bool(line.strip()) for line in text.splitlines())), [file.id], []
```

This is ordinary, hand-written tool code. It can run locally. Calling `store.get` requires an existing artifact. It never interprets a user-supplied path or fetches a URL. The UTF-8 and NUL checks define a narrow text convention. They cannot detect every binary format.

### B. Test behavior before routing

```python
from gaia_agent.memory import EvidenceStore

lab = EvidenceStore()
for raw, expected in [(b"one\n\ntwo\n", "2"), (b" \r\n\t", "0"), (b"x\nx", "2")]:
    sample = lab.put("notes.txt", raw)
    assert count_lines(lab, sample.id) == (expected, [sample.id], [])

for raw, expected in [(b"\xff", "invalid_input"), (b"x" * 65537, "size_limit")]:
    sample = lab.put("bad-input", raw)
    try:
        count_lines(lab, sample.id)
    except ToolFailure as failure:
        assert failure.code == expected
    else:
        raise AssertionError("Expected the tool to reject this input")
print("Five input checks passed")
```

**Why three successful cases?** Ordinary lines test the intended use. Blank-only input should produce a genuine zero. Repeated lines must count twice. A set of lines would silently lose one of them.

### C. Register a capability for one run

Use the function from part A. A capability declares the input shape and a handler. The handler receives the validated step and the run's working memory. A new run has a fresh registry.

```python
from gaia_agent.memory import EvidenceStore, WorkingMemory
from gaia_agent.tools.capabilities import Capability
from gaia_agent.tools.contracts import ResearchStep, StrictInput
from gaia_agent.tools.toolbox import Toolbox

class CountLinesInput(StrictInput):
    source: str

store = EvidenceStore()
file = store.put("list.txt", b"alpha\n\nbeta")
box = Toolbox(store, models=None, allow_code=False)
memory = WorkingMemory(store=store)

def read_line_count(action, memory):
    return count_lines(memory.store, action.source)

box.capabilities.register(Capability(
    name="count_lines", description="Count nonblank lines in a small UTF-8 artifact.",
    inputs=CountLinesInput, handler=read_line_count,
))
schema = box.capabilities.schema(ResearchStep)
step = schema.model_validate({"step": {"action": "count_lines", "source": file.id}})
item = box.run(step, memory)
assert item.text == "2" and file.id in item.files
print(item.id, item.tool, item.text)
```

Expect `e1 count_lines 2`. Try passing an extra argument or removing the source. The schema catches the mismatch. To make this operation available to every run, register it in the application-owned catalog and add dispatch and permission tests. Tools for different file types can coexist. A generic finish action never needs parameters for every available reader.

</details>

### Finish here

Go back to the customer’s message at the top. You can now explain why the automatic email does not settle the question, where the 15-minute rule came from, how to check the 19-minute wait with Python, and why checking only a monthly total can miss a mistake.

**Your turn.** Change the problem. A P2 incident opened at 11:30 pm on March 31. An engineer replied at 12:30 am. Which rule would you look up, what would you compare, and would you give a credit?

<details>
<summary>Check your answer</summary>

An hour passed. P2 allows 60 minutes. A reply exactly at the deadline is on time, so no credit is due. Try `check_ticket("P2", 60)` from lesson 03 and check that it returns `"On time"`.

</details>

**Ready to read the source?** Try explaining the project without looking at the graphs. Start from `agent(task)` and answer these questions.

* Which method creates the state, and which method chooses the graph?
* Where does the source become a file, an observation and finally a claim?
* Did Python execute, or did a model only return code?
* Which check approved the program, and which check supported the answer?
* How would you distinguish a correct result, a reproducible result and an approved result?

If you can follow one new question from the public interface to its last observation and back to the prediction, you have completed the main course. Use the reference sections below while changing code.

[Course map](#choose-a-path) · [Source map](#source-map) · [Debugging table](#diagnose-a-failure)

## Source map

**How to navigate.** Use Find with the class name you see in the debugger. The section tells you which package owns it. The file link opens the module and each class or function link points at the declaration on this revision. Names can move as the code evolves. The lesson links lead back to the explanation of the handoff.

The tables include package exports and the modules that own each definition. A dash in the function column usually means the file defines classes, constants, private helpers or imports. The tables link to public functions and methods. The lessons also link to selected internal functions.

[Public interface](#public-interface) · [Basic graph](#basic-graph) · [Shared runtime](#shared-runtime) · [Planning and decisions](#planning-and-decisions) · [Evidence and dispatch](#evidence-and-dispatch) · [LLM workflow](#llm-workflow) · [Code workflow](#code-workflow) · [Workspace and dependencies](#workspace-and-dependencies) · [Search and documents](#search-and-documents) · [Images and recordings](#images-and-recordings) · [Assessment and presentation](#assessment-and-presentation) · [Tracing and drawing](#tracing-and-drawing) · [Benchmark adapters](#benchmark-adapters)

### Public interface

[Lesson 05](#05-give-the-assistant-a-question) · [Source map](#source-map)

| Python file | Why you open it | Module functions |
|---|---|---|
| [`__init__.py`](../gaia_agent/__init__.py) | Public course entry points. Importing the package makes no API calls. | — |
| [`agents/__init__.py`](../gaia_agent/agents/__init__.py) | Solvers with the same Task to Prediction interface and independent graphs. | — |
| [`agents/contracts.py`](../gaia_agent/agents/contracts.py) | Public task interface and shared types for assessment and prediction. | [`extract_answer`](../gaia_agent/agents/contracts.py#L22) · [`question_contains`](../gaia_agent/agents/contracts.py#L38) |
| [`agents/factory.py`](../gaia_agent/agents/factory.py) | Register agent builders, aliases, supported options and hosted availability. | [`register_agent`](../gaia_agent/agents/factory.py#L30) · [`agent_name`](../gaia_agent/agents/factory.py#L40) · [`create_agent`](../gaia_agent/agents/factory.py#L49) · [`_basic`](../gaia_agent/agents/factory.py#L70) |
| [`benchmark/course.py`](../gaia_agent/benchmark/course.py) | Client for the Hugging Face Agents Course Unit 4 GAIA subset. | [`_check_id`](../gaia_agent/benchmark/course.py#L29) · [`get_questions`](../gaia_agent/benchmark/course.py#L35) · [`get_reference_answer`](../gaia_agent/benchmark/course.py#L66) · [`get_file`](../gaia_agent/benchmark/course.py#L84) · [`_validation_file`](../gaia_agent/benchmark/course.py#L96) · [`submit_answers`](../gaia_agent/benchmark/course.py#L129) · [`prepare_task_inputs`](../gaia_agent/benchmark/course.py#L161) |

| Class in this group | Responsibility and methods to follow |
|---|---|
| [`contracts.Prediction`](../gaia_agent/agents/contracts.py#L14) | Carry a display answer, source links and diagnostics across the public API boundary. |
| [`contracts.Agent`](../gaia_agent/agents/contracts.py#L32) | Describe the callable interface accepted by the benchmark runner. · [`__call__`](../gaia_agent/agents/contracts.py#L35) |
| [`contracts.FactCheck`](../gaia_agent/agents/contracts.py#L44) | Attach a basis and references to one input used in an assessment. |
| [`contracts.Assessment`](../gaia_agent/agents/contracts.py#L100) | Record support, cited observations, unresolved gaps and a possible next check for one candidate. · [`for_evidence`](../gaia_agent/agents/contracts.py#L144) |
| [`factory.AgentBuilder`](../gaia_agent/agents/factory.py#L15) | Read the declared fields and their defaults. |
| [`course.Task`](../gaia_agent/benchmark/course.py#L21) | Hold the public question ID, wording and optional filename supplied to an agent. |


### Basic graph

[Lesson 04](#04-connect-two-steps) · [Source map](#source-map)

| Python file | Why you open it | Module functions |
|---|---|---|
| [`agents/basic/__init__.py`](../gaia_agent/agents/basic/__init__.py) | The introductory LangGraph agent. | — |
| [`agents/basic/agent.py`](../gaia_agent/agents/basic/agent.py) | Bind the model, reader and search functions with partial. The outer caller converts the last messages to a prediction. | [`prediction_from`](../gaia_agent/agents/basic/agent.py#L28) |
| [`agents/basic/graph.py`](../gaia_agent/agents/basic/graph.py) | Graph wiring for the two-step page reader and the Basic agent assistant loop. | [`build_page_graph`](../gaia_agent/agents/basic/graph.py#L12) · [`build_basic_agent_graph`](../gaia_agent/agents/basic/graph.py#L23) |
| [`agents/basic/state.py`](../gaia_agent/agents/basic/state.py) | The main loop uses LangGraph's MessagesState. The page graph needs four fields. | — |
| [`agents/basic/assistant.py`](../gaia_agent/agents/basic/assistant.py) | The main assistant sees the task, previous messages and concise tool results. | [`assistant`](../gaia_agent/agents/basic/assistant.py#L10) |
| [`agents/basic/messages.py`](../gaia_agent/agents/basic/messages.py) | LangGraph node functions and the output check shared by both model calls. | [`completed`](../gaia_agent/agents/basic/messages.py#L6) |
| [`agents/basic/page_reader.py`](../gaia_agent/agents/basic/page_reader.py) | Retrieve one page, extract evidence, and pass findings back to the main graph. | [`download`](../gaia_agent/agents/basic/page_reader.py#L21) · [`find_fact`](../gaia_agent/agents/basic/page_reader.py#L27) · [`read_pages`](../gaia_agent/agents/basic/page_reader.py#L44) |
| [`prompts/__init__.py`](../gaia_agent/prompts/__init__.py) | Shared instructions and prompts for page and media readers. | — |
| [`agents/basic/prompts.py`](../gaia_agent/agents/basic/prompts.py) | Combine the Basic agent instructions with the shared answer rules. | — |
| [`prompts/page_reader.py`](../gaia_agent/prompts/page_reader.py) | Ground each finding in the text of one retrieved page. | — |

| Class in this group | Responsibility and methods to follow |
|---|---|
| [`agent.BasicAgent`](../gaia_agent/agents/basic/agent.py#L44) | Bind the assistant and reader dependencies once. Call the outer graph for each task. · [`__init__`](../gaia_agent/agents/basic/agent.py#L47) · [`ask_page`](../gaia_agent/agents/basic/agent.py#L92) · [`__call__`](../gaia_agent/agents/basic/agent.py#L97) |
| [`state.PageState`](../gaia_agent/agents/basic/state.py#L6) | Carry a URL and query through retrieval, then hold extracted text and the selected fact. |


### Shared runtime

[Lesson 05](#05-give-the-assistant-a-question) · [Source map](#source-map)

| Python file | Why you open it | Module functions |
|---|---|---|
| [`agents/runtime.py`](../gaia_agent/agents/runtime.py) | Construct the run, invoke the subclass and attach review metadata to the final prediction. | [`_answer_metadata`](../gaia_agent/agents/runtime.py#L22) |
| [`config.py`](../gaia_agent/config.py) | Local project paths and model defaults shared by the notebook, CLI and app. | [`search_provider`](../gaia_agent/config.py#L27) · [`load_config`](../gaia_agent/config.py#L36) · [`_project_settings`](../gaia_agent/config.py#L49) · [`brave_key`](../gaia_agent/config.py#L58) · [`tavily_key`](../gaia_agent/config.py#L63) · [`_search_key`](../gaia_agent/config.py#L68) · [`search_credentials`](../gaia_agent/config.py#L81) · [`project_key`](../gaia_agent/config.py#L88) · [`batch_key`](../gaia_agent/config.py#L110) · [`model_name`](../gaia_agent/config.py#L135) · [`create_client`](../gaia_agent/config.py#L140) · [`reasoning_options`](../gaia_agent/config.py#L177) |
| [`models.py`](../gaia_agent/models.py) | Turn a state snapshot into a bounded SDK call. Reject incomplete results, parse responses and record usage by role. | [`_reader_input`](../gaia_agent/models.py#L29) · [`image_count`](../gaia_agent/models.py#L43) · [`_final_message`](../gaia_agent/models.py#L57) · [`_result`](../gaia_agent/models.py#L71) · [`_usage`](../gaia_agent/models.py#L98) · [`model_errors`](../gaia_agent/models.py#L111) |
| [`prompts/shared.py`](../gaia_agent/prompts/shared.py) | Compose source-handling, acquisition and verification instructions shared across workflows. | — · [`selection_instructions`](../gaia_agent/prompts/shared.py#L276) |
| [`budget.py`](../gaia_agent/budget.py) | One physical-request ledger per question, shared with every delegate. | [`required_calls`](../gaia_agent/budget.py#L61) · [`search_accounting`](../gaia_agent/budget.py#L181) · [`admit_search`](../gaia_agent/budget.py#L190) |
| [`agents/settings.py`](../gaia_agent/agents/settings.py) | Merge experiment and invocation settings before constructing services. | — |
| [`agents/workflow.py`](../gaia_agent/agents/workflow.py) | State shared by the directors and execution windows that preserve it. | [`invoke_workflow`](../gaia_agent/agents/workflow.py#L144) · [`window_boundary`](../gaia_agent/agents/workflow.py#L161) |
| [`agents/director.py`](../gaia_agent/agents/director.py) | Common run policy for model-directed and Python-directed workflows. |  |
| [`agents/delegation.py`](../gaia_agent/agents/delegation.py) | Assignment boundaries shared by researchers, tools and delegated programs. | [`delegation_sources`](../gaia_agent/agents/delegation.py#L18) · [`_same_target`](../gaia_agent/agents/delegation.py#L31) · [`assignment_for`](../gaia_agent/agents/delegation.py#L35) · [`audited_answer`](../gaia_agent/agents/delegation.py#L61) · [`eligible_candidate`](../gaia_agent/agents/delegation.py#L109) · [`delegated_result`](../gaia_agent/agents/delegation.py#L196) |

| Class in this group | Responsibility and methods to follow |
|---|---|
| [`runtime.BaseWorkflowAgent`](../gaia_agent/agents/runtime.py#L44) | Prepare one run and turn its final graph state into a prediction for either main agent. · [`__init__`](../gaia_agent/agents/runtime.py#L58) · [`_new_run`](../gaia_agent/agents/runtime.py#L93) · [`__call__`](../gaia_agent/agents/runtime.py#L128) · [`solve`](../gaia_agent/agents/runtime.py#L167) |
| [`models.InvalidModelDecision`](../gaia_agent/models.py#L49) | A completed response lacks one valid structured choice. Action selection can recover within the run limits. |
| [`models.Models`](../gaia_agent/models.py#L116) | Own the request budget, role overrides, SDK interaction, usage accounting and isolated reader requests. · [`__init__`](../gaia_agent/models.py#L119) · [`max_calls`](../gaia_agent/models.py#L143) · [`max_calls`](../gaia_agent/models.py#L143) · [`calls`](../gaia_agent/models.py#L147) · [`calls_by_role`](../gaia_agent/models.py#L151) · [`final_used`](../gaia_agent/models.py#L155) · [`deadline`](../gaia_agent/models.py#L163) · [`deadline`](../gaia_agent/models.py#L163) · [`reserve_seconds`](../gaia_agent/models.py#L167) · [`time_left`](../gaia_agent/models.py#L170) · [`research_event`](../gaia_agent/models.py#L175) · [`search_batch`](../gaia_agent/models.py#L178) · [`available`](../gaia_agent/models.py#L181) · [`_client`](../gaia_agent/models.py#L184) · [`structured`](../gaia_agent/models.py#L189) · [`wait_on_overload`](../gaia_agent/models.py#L207) · [`_parse`](../gaia_agent/models.py#L222) · [`ask`](../gaia_agent/models.py#L309) · [`frame_guide`](../gaia_agent/models.py#L315) · [`read_frames`](../gaia_agent/models.py#L324) · [`identify_frames`](../gaia_agent/models.py#L343) · [`describe_frames`](../gaia_agent/models.py#L335) · [`troubleshoot`](../gaia_agent/models.py#L364) · [`search`](../gaia_agent/models.py#L378) · [`_hosted_search`](../gaia_agent/models.py#L381) · [`transcriber`](../gaia_agent/models.py#L417) |
| [`budget.BudgetExhausted`](../gaia_agent/budget.py#L13) | The operation cannot start without using a protected resource. |
| [`budget.RunCancelled`](../gaia_agent/budget.py#L17) | Caller cancellation is terminal, including in persistent mode. |
| [`budget.BudgetProfile`](../gaia_agent/budget.py#L21) | None means no overall ceiling. Bounds on individual operations still apply. · [`check_guards`](../gaia_agent/budget.py#L39) · [`recursion_limit`](../gaia_agent/budget.py#L47) |
| [`budget.RunBudget`](../gaia_agent/budget.py#L68) | Atomic admission, separate discovery allowance, stage reserves and cancellation. · [`__init__`](../gaia_agent/budget.py#L71) · [`check_cancelled`](../gaia_agent/budget.py#L91) · [`remaining_model_calls`](../gaia_agent/budget.py#L95) · [`remaining_search_requests`](../gaia_agent/budget.py#L98) · [`remaining_time_seconds`](../gaia_agent/budget.py#L104) · [`reserve_required_calls`](../gaia_agent/budget.py#L111) · [`can_start_operation`](../gaia_agent/budget.py#L121) · [`charge_model_request`](../gaia_agent/budget.py#L141) · [`charge_search_request`](../gaia_agent/budget.py#L154) · [`progress`](../gaia_agent/budget.py#L171) |
| [`settings.Settings`](../gaia_agent/agents/settings.py#L14) | Read the declared fields and their defaults. |
| [`settings.ModelConfig`](../gaia_agent/agents/settings.py#L59) | Read the declared fields and their defaults. · [`check_models`](../gaia_agent/agents/settings.py#L77) |
| [`settings.SearchConfig`](../gaia_agent/agents/settings.py#L96) | Read the declared fields and their defaults. · [`check_provider`](../gaia_agent/agents/settings.py#L103) |
| [`settings.ExecutionPolicy`](../gaia_agent/agents/settings.py#L108) | Read the declared fields and their defaults. · [`check_review`](../gaia_agent/agents/settings.py#L116) |
| [`settings.AgentConfig`](../gaia_agent/agents/settings.py#L122) | Read the declared fields and their defaults. · [`apply_profile`](../gaia_agent/agents/settings.py#L132) · [`check_minimum`](../gaia_agent/agents/settings.py#L147) · [`_overrides`](../gaia_agent/agents/settings.py#L154) · [`resolve`](../gaia_agent/agents/settings.py#L168) · [`effective`](../gaia_agent/agents/settings.py#L220) |
| [`workflow.InputArtifact`](../gaia_agent/agents/workflow.py#L14) | One position in the caller's authorized inputs. Derivation is a separate relation. |
| [`workflow.TaskUnderstanding`](../gaia_agent/agents/workflow.py#L32) | Read the declared fields and their defaults. |
| [`workflow.PlannedSubgoal`](../gaia_agent/agents/workflow.py#L39) | Read the declared fields and their defaults. |
| [`workflow.RecordedPlan`](../gaia_agent/agents/workflow.py#L46) | Serialized Plan after validation and contract correction by the planner node. |
| [`workflow.InspectionRequest`](../gaia_agent/agents/workflow.py#L54) | What the planner lacks. The director controls how to acquire it. |
| [`workflow.WorkflowState`](../gaia_agent/agents/workflow.py#L63) | See the shared fields and which node supplies each one. |
| [`Director`](../gaia_agent/agents/director.py#L30) | Services are bound once to a run. Every node returns only changed fields. · [`__init__`](../gaia_agent/agents/director.py#L33) · [`_show`](../gaia_agent/agents/director.py#L48) · [`_progress`](../gaia_agent/agents/director.py#L52) · [`_needs_observation`](../gaia_agent/agents/director.py#L61) · [`_initial_external_facts`](../gaia_agent/agents/director.py#L77) · [`_context`](../gaia_agent/agents/director.py#L93) · [`planner`](../gaia_agent/agents/director.py#L206) · [`_planned`](../gaia_agent/agents/director.py#L272) · [`_tool_call_reserve`](../gaia_agent/agents/director.py#L288) · [`_inspection`](../gaia_agent/agents/director.py#L297) · [`next_step`](../gaia_agent/agents/director.py#L319) · [`_candidate`](../gaia_agent/agents/director.py#L346) · [`_prior_review`](../gaia_agent/agents/director.py#L353) · [`_verified`](../gaia_agent/agents/director.py#L356) · [`_pending_format_repair`](../gaia_agent/agents/director.py#L363) · [`_allow_blocked`](../gaia_agent/agents/director.py#L370) · [`_review_guidance`](../gaia_agent/agents/director.py#L400) · [`_stalls_after_tool`](../gaia_agent/agents/director.py#L418) · [`_recovery_feedback`](../gaia_agent/agents/director.py#L434) · [`_computation_settings`](../gaia_agent/agents/director.py#L456) · [`_source_blocker`](../gaia_agent/agents/director.py#L465) · [`_decision_feedback`](../gaia_agent/agents/director.py#L482) · [`_bind_sources`](../gaia_agent/agents/director.py#L491) · [`_check_source_bindings`](../gaia_agent/agents/director.py#L496) · [`_required_program_answers`](../gaia_agent/agents/director.py#L522) · [`_selected`](../gaia_agent/agents/director.py#L571) · [`_unmet_requirement`](../gaia_agent/agents/director.py#L586) · [`_unresolved`](../gaia_agent/agents/director.py#L593) · [`_explicit_format_issue`](../gaia_agent/agents/director.py#L600) · [`_reject_format`](../gaia_agent/agents/director.py#L605) · [`_select_with_audit`](../gaia_agent/agents/director.py#L616) · [`_proposal`](../gaia_agent/agents/director.py#L648) · [`_finish_from_readings`](../gaia_agent/agents/director.py#L677) · [`_decide`](../gaia_agent/agents/director.py#L692) · [`_decision_history`](../gaia_agent/agents/director.py#L746) · [`answer_assembler`](../gaia_agent/agents/director.py#L749) · [`_audited_program_results`](../gaia_agent/agents/director.py#L528) · [`_program_receipt`](../gaia_agent/agents/director.py#L555) |
| [`delegation.DelegatedResult`](../gaia_agent/agents/delegation.py#L169) | An audited computation, parent-authorized input request or explicit blocker. |


### Planning and decisions

[Lesson 07](#07-make-a-plan) · [Source map](#source-map)

| Python file | Why you open it | Module functions |
|---|---|---|
| [`agents/planning/__init__.py`](../gaia_agent/agents/planning/__init__.py) | Follow public plan validation, recording and execution-policy imports. | — |
| [`agents/planning/contracts.py`](../gaia_agent/agents/planning/contracts.py) | Start with Plan and ContextRequired. Inspect both variants of PlannerResponse. | [`_output_variants`](../gaia_agent/agents/planning/contracts.py#L27) · [`planner_schema`](../gaia_agent/agents/planning/contracts.py#L282) |
| [`agents/planning/planner.py`](../gaia_agent/agents/planning/planner.py) | Separate the model call, context request and validation of revisions. | [`propose_plan`](../gaia_agent/agents/planning/planner.py#L12) · [`request_context`](../gaia_agent/agents/planning/planner.py#L24) · [`record_plan`](../gaia_agent/agents/planning/planner.py#L36) |
| [`agents/planning/policy.py`](../gaia_agent/agents/planning/policy.py) | Ground quoted requirements and schedule the next evidence operation. | [`_decision_method`](../gaia_agent/agents/planning/policy.py#L18) · [`_resolve_tools`](../gaia_agent/agents/planning/policy.py#L35) · [`_ground_source`](../gaia_agent/agents/planning/policy.py#L59) · [`_plan_selection`](../gaia_agent/agents/planning/policy.py#L75) · [`inventory_update`](../gaia_agent/agents/planning/policy.py#L102) · [`method_ready`](../gaia_agent/agents/planning/policy.py#L128) · [`mandatory_computation`](../gaia_agent/agents/planning/policy.py#L148) · [`calculator_step`](../gaia_agent/agents/planning/policy.py#L155) · [`initial_lookup`](../gaia_agent/agents/planning/policy.py#L168) · [`execution_plan`](../gaia_agent/agents/planning/policy.py#L215) · [`_recorded_settings`](../gaia_agent/agents/planning/policy.py#L239) · [`_discover_method`](../gaia_agent/agents/planning/policy.py#L267) · [`configure_task`](../gaia_agent/agents/planning/policy.py#L302) · [`planning_inspection`](../gaia_agent/agents/planning/policy.py#L370) · [`_supplied_program_ready`](../gaia_agent/agents/planning/policy.py#L113) |
| [`agents/planning/prompts.py`](../gaia_agent/agents/planning/prompts.py) | Use available capabilities to explain feasibility while keeping choices in the director. | [`planner_instructions`](../gaia_agent/agents/planning/prompts.py#L7) |
| [`agents/planning/record_identity.py`](../gaia_agent/agents/planning/record_identity.py) | Check titles, record labels and publisher credits against original excerpts. | [`literal_phrase`](../gaia_agent/agents/planning/record_identity.py#L14) · [`title_pattern`](../gaia_agent/agents/planning/record_identity.py#L19) · [`possessives`](../gaia_agent/agents/planning/record_identity.py#L36) · [`reading_titles`](../gaia_agent/agents/planning/record_identity.py#L41) · [`source_title_in`](../gaia_agent/agents/planning/record_identity.py#L48) · [`identifier_in`](../gaia_agent/agents/planning/record_identity.py#L78) · [`quoted_passage`](../gaia_agent/agents/planning/record_identity.py#L96) · [`matching_groups`](../gaia_agent/agents/planning/record_identity.py#L112) · [`identifies_work`](../gaia_agent/agents/planning/record_identity.py#L153) |
| [`agents/planning/requirements.py`](../gaia_agent/agents/planning/requirements.py) | Stable obligations derived from the request and designated task instructions. | [`instruction_sources`](../gaia_agent/agents/planning/requirements.py#L47) · [`_quote`](../gaia_agent/agents/planning/requirements.py#L75) · [`_reference_context`](../gaia_agent/agents/planning/requirements.py#L101) · [`_required_reference`](../gaia_agent/agents/planning/requirements.py#L114) · [`_required_attachment`](../gaia_agent/agents/planning/requirements.py#L131) · [`_required_search`](../gaia_agent/agents/planning/requirements.py#L154) · [`_requires_program`](../gaia_agent/agents/planning/requirements.py#L182) · [`_title_occurrences`](../gaia_agent/agents/planning/requirements.py#L318) · [`_repeats_locators`](../gaia_agent/agents/planning/requirements.py#L360) · [`_resolve_sources`](../gaia_agent/agents/planning/requirements.py#L375) · [`annotate_titles`](../gaia_agent/agents/planning/requirements.py#L218) · [`identifies_source`](../gaia_agent/agents/planning/requirements.py#L236) · [`identifies_readings`](../gaia_agent/agents/planning/requirements.py#L241) · [`missing_record_details`](../gaia_agent/agents/planning/requirements.py#L273) · [`check_mentions`](../gaia_agent/agents/planning/requirements.py#L414) · [`task_requirements`](../gaia_agent/agents/planning/requirements.py#L539) · [`refresh_requirements`](../gaia_agent/agents/planning/requirements.py#L621) · [`opened_input_ids`](../gaia_agent/agents/planning/requirements.py#L629) · [`external_observation`](../gaia_agent/agents/planning/requirements.py#L645) · [`unresolved_sources`](../gaia_agent/agents/planning/requirements.py#L665) · [`source_repair_targets`](../gaia_agent/agents/planning/requirements.py#L435) · [`keeps_required_records`](../gaia_agent/agents/planning/requirements.py#L472) |
| [`agents/planning/revisions.py`](../gaia_agent/agents/planning/revisions.py) | Audit contract corrections and retain the identity of unchanged subgoals. | [`stable_ids`](../gaia_agent/agents/planning/revisions.py#L12) · [`_supports`](../gaia_agent/agents/planning/revisions.py#L49) · [`correction_decision`](../gaia_agent/agents/planning/revisions.py#L73) |
| [`agents/planning/methods.py`](../gaia_agent/agents/planning/methods.py) | Environment probes and computation strategies selected during execution. | — |
| [`agents/planning/archive.py`](../gaia_agent/agents/planning/archive.py) | Decode pre-migration planner recordings without advertising their fields to a model. | [`lookup_schema`](../gaia_agent/agents/planning/archive.py#L44) |

| Class in this group | Responsibility and methods to follow |
|---|---|
| [`contracts._Record`](../gaia_agent/agents/planning/contracts.py#L14) | Read the declared fields and their defaults. |
| [`contracts.Understanding`](../gaia_agent/agents/planning/contracts.py#L18) | Keep the goal, givens, constraints and open questions together. |
| [`contracts.OutputContract`](../gaia_agent/agents/planning/contracts.py#L55) | Only explicit presentation requirements. Null and empty fields leave choices open. · [`consistent`](../gaia_agent/agents/planning/contracts.py#L69) |
| [`contracts.Subgoal`](../gaia_agent/agents/planning/contracts.py#L77) | Identify one target, dependencies by stable ID and success criteria. |
| [`contracts.Plan`](../gaia_agent/agents/planning/contracts.py#L86) | Define the task with understanding, output contract and subgoals. · [`read_recording`](../gaia_agent/agents/planning/contracts.py#L96) · [`validate_dependencies`](../gaia_agent/agents/planning/contracts.py#L120) |
| [`contracts.ContractCorrection`](../gaia_agent/agents/planning/contracts.py#L135) | Justification for a change, separate from the proposed revised contract. |
| [`contracts.RecordIdentity`](../gaia_agent/agents/planning/contracts.py#L144) | Preserve the identifying terms and publisher separately during checks. · [`record_terms`](../gaia_agent/agents/planning/contracts.py#L156) |
| [`contracts.DescribedRecord`](../gaia_agent/agents/planning/contracts.py#L166) | Give each required record a key, qualifiers and optional publisher. · [`identity`](../gaia_agent/agents/planning/contracts.py#L181) |
| [`contracts.SourceMention`](../gaia_agent/agents/planning/contracts.py#L201) | Classify a work as the subject, an optional lead or a required reading and quote the original clause. · [`import_recording`](../gaia_agent/agents/planning/contracts.py#L215) · [`distinct_records`](../gaia_agent/agents/planning/contracts.py#L231) · [`identifier_groups`](../gaia_agent/agents/planning/contracts.py#L226) |
| [`contracts.PlanReady`](../gaia_agent/agents/planning/contracts.py#L240) | Read the declared fields and their defaults. |
| [`contracts.ContextRequired`](../gaia_agent/agents/planning/contracts.py#L255) | Read the declared fields and their defaults. |
| [`contracts.PlannerResponse`](../gaia_agent/agents/planning/contracts.py#L262) | Accept a context request or a validated plan. · [`import_recording`](../gaia_agent/agents/planning/contracts.py#L269) |
| [`requirements.TaskRequirements`](../gaia_agent/agents/planning/requirements.py#L18) | The host preserves task requirements independently of the research method. |
| [`methods.Capability`](../gaia_agent/agents/planning/methods.py#L8) | Request a workspace check. A name alone never establishes availability. |
| [`methods.Method`](../gaia_agent/agents/planning/methods.py#L17) | Separate the evidence needed to describe a problem from the work to solve it. |
| [`methods.ProofMethod`](../gaia_agent/agents/planning/methods.py#L36) | Only free-form answers can include a separate derivation or certificate. |
| [`methods.SolverTools`](../gaia_agent/agents/planning/methods.py#L44) | Keep package identifiers separate from the names Python can use. |
| [`archive.Term`](../gaia_agent/agents/planning/archive.py#L11) | A definition in context. A missing meaning flags a concept to clarify. |
| [`archive.Understanding`](../gaia_agent/agents/planning/archive.py#L18) | Keep the goal, givens, constraints and open questions together. |
| [`archive.Subgoal`](../gaia_agent/agents/planning/archive.py#L29) | Identify one target, dependencies by stable ID and success criteria. |
| [`archive.FirstLookup`](../gaia_agent/agents/planning/archive.py#L38) | Planning can schedule a read. Only a controller may authorize a workspace action. |
| [`archive.RecordedPlan`](../gaia_agent/agents/planning/archive.py#L57) | Interpret the question before choosing how much work to do next. · [`lookup_only`](../gaia_agent/agents/planning/archive.py#L88) |
| [`archive.SolverStep`](../gaia_agent/agents/planning/archive.py#L101) | A mandatory computation that must produce a checked result. |
| [`archive.ScriptOutput`](../gaia_agent/agents/planning/archive.py#L109) | Only for an explicit request for the output of the supplied Python attachment. |
| [`archive.MeasurementStep`](../gaia_agent/agents/planning/archive.py#L116) | An observation across instants, followed by a reviewed aggregation. |
| [`archive.CountForm`](../gaia_agent/agents/planning/archive.py#L123) | Render one nonnegative integer. |
| [`archive.RequestedForm`](../gaia_agent/agents/planning/archive.py#L134) | Describe only presentation constraints the user requested. |
| [`archive.RecordedResponse`](../gaia_agent/agents/planning/archive.py#L142) | Accept the compact request schema and normalize to the existing graph state. · [`unpack`](../gaia_agent/agents/planning/archive.py#L158) · [`presentation`](../gaia_agent/agents/planning/archive.py#L176) |


### Evidence and dispatch

[Lesson 08](#08-keep-track-of-evidence) · [Source map](#source-map)

| Python file | Why you open it | Module functions |
|---|---|---|
| [`memory/__init__.py`](../gaia_agent/memory/__init__.py) | One private file store per investigation, shared by its specialist tools. | — |
| [`memory/store.py`](../gaia_agent/memory/store.py) | Validate artifacts, reuse intact bytes and preserve source and transformation history. | [`_digest`](../gaia_agent/memory/store.py#L22) · [`_source_key`](../gaia_agent/memory/store.py#L27) |
| [`memory/working_memory.py`](../gaia_agent/memory/working_memory.py) | Retain events and observations for one invocation and retrieve them in batches. | [`_offset`](../gaia_agent/memory/working_memory.py#L12) |
| [`memory/citations.py`](../gaia_agent/memory/citations.py) | Locate exact quotations inside one reader passage and keep the offsets for review. | [`anchor`](../gaia_agent/memory/citations.py#L61) · [`reader_spans`](../gaia_agent/memory/citations.py#L106) · [`literal_texts`](../gaia_agent/memory/citations.py#L122) |
| [`memory/context.py`](../gaia_agent/memory/context.py) | Select evidence for a request using the role, sources, goals and model capacity. | [`plan_for_step`](../gaia_agent/memory/context.py#L107) · [`findings`](../gaia_agent/memory/context.py#L118) · [`_table`](../gaia_agent/memory/context.py#L151) · [`review_input`](../gaia_agent/memory/context.py#L164) · [`verdicts`](../gaia_agent/memory/context.py#L201) |
| [`tools/__init__.py`](../gaia_agent/tools/__init__.py) | Acquisition, metadata, isolated search, readers and sandboxed computation. | — |
| [`tools/contracts.py`](../gaia_agent/tools/contracts.py) | Declare operation shapes, assignments, source references and scoped proposals. | [`source_url`](../gaia_agent/tools/contracts.py#L12) · [`identity_schema`](../gaia_agent/tools/contracts.py#L154) · [`operation_role`](../gaia_agent/tools/contracts.py#L303) · [`read_only`](../gaia_agent/tools/contracts.py#L311) |
| [`tools/storage.py`](../gaia_agent/tools/storage.py) | Expose the universal file service as small, independently callable LangChain tools. | [`transform`](../gaia_agent/tools/storage.py#L14) · [`store_tools`](../gaia_agent/tools/storage.py#L27) |
| [`tools/toolbox.py`](../gaia_agent/tools/toolbox.py) | Start at run, follow _dispatch to the specialist and _provenance to the record returned to memory. | [`_page_key`](../gaia_agent/tools/toolbox.py#L44) · [`_check_page_format`](../gaia_agent/tools/toolbox.py#L55) |
| [`tools/failures.py`](../gaia_agent/tools/failures.py) | Small, safe error reports for agents. Keep private diagnostics out of prompts. | [`describe`](../gaia_agent/tools/failures.py#L52) · [`source_key`](../gaia_agent/tools/failures.py#L76) · [`video_window`](../gaia_agent/tools/failures.py#L91) · [`operation_keys`](../gaia_agent/tools/failures.py#L101) |
| [`tools/retrieval.py`](../gaia_agent/tools/retrieval.py) | Retry an interrupted read inside one logical tool call, before duplicate detection records it. | [`_retry_scope`](../gaia_agent/tools/retrieval.py#L21) · [`current_attempt`](../gaia_agent/tools/retrieval.py#L33) · [`reserve_retry`](../gaia_agent/tools/retrieval.py#L38) · [`model_quota_code`](../gaia_agent/tools/retrieval.py#L50) · [`retrieve`](../gaia_agent/tools/retrieval.py#L60) |
| [`tools/rate_limits.py`](../gaia_agent/tools/rate_limits.py) | Pace HTTP GETs across notebook calls and isolated benchmark workers. | [`managed`](../gaia_agent/tools/rate_limits.py#L30) · [`within`](../gaia_agent/tools/rate_limits.py#L36) · [`_service`](../gaia_agent/tools/rate_limits.py#L46) · [`_reserve`](../gaia_agent/tools/rate_limits.py#L51) · [`wait`](../gaia_agent/tools/rate_limits.py#L79) · [`retry_after`](../gaia_agent/tools/rate_limits.py#L96) · [`api_cooldown`](../gaia_agent/tools/rate_limits.py#L112) · [`note`](../gaia_agent/tools/rate_limits.py#L122) |
| [`prompts/readers.py`](../gaia_agent/prompts/readers.py) | Instructions for isolated tools, independent of the calling agent. | — |
| [`memory/records.py`](../gaia_agent/memory/records.py) | Decision-relevant events, task findings and explicit outcomes of operations. | [`audited_subgoal`](../gaia_agent/memory/records.py#L44) |
| [`memory/recorder.py`](../gaia_agent/memory/recorder.py) | Record each operation once, before the next workflow step chooses a route. | — |
| [`memory/authority.py`](../gaia_agent/memory/authority.py) | Resolve delegated instructions from the caller's original question and inputs. | [`delegated_sources`](../gaia_agent/memory/authority.py#L181) · [`task_sources`](../gaia_agent/memory/authority.py#L224) |
| [`memory/inputs.py`](../gaia_agent/memory/inputs.py) | Normalize caller-authorized inputs once, before planning or dispatch. | [`_reference`](../gaia_agent/memory/inputs.py#L33) · [`prepare_inputs`](../gaia_agent/memory/inputs.py#L48) |
| [`memory/loaders.py`](../gaia_agent/memory/loaders.py) | Resolve and authorize a source before the evidence catalog is consulted. | [`_identity`](../gaia_agent/memory/loaders.py#L34) · [`_allow`](../gaia_agent/memory/loaders.py#L38) · [`_normalize_url`](../gaia_agent/memory/loaders.py#L66) · [`_public_url`](../gaia_agent/memory/loaders.py#L72) · [`_download`](../gaia_agent/memory/loaders.py#L92) · [`local_files`](../gaia_agent/memory/loaders.py#L106) |
| [`memory/settings.py`](../gaia_agent/memory/settings.py) | Model request budgets, separate from the lifetime of stored evidence. | — |
| [`memory/tokens.py`](../gaia_agent/memory/tokens.py) | Count text with offline vocabularies and identify fallback estimates. | [`counting_method`](../gaia_agent/memory/tokens.py#L13) · [`token_count`](../gaia_agent/memory/tokens.py#L34) |
| [`memory/summaries.py`](../gaia_agent/memory/summaries.py) | Extractive summaries tied to original evidence. | [`extract_ranges`](../gaia_agent/memory/summaries.py#L48) · [`excerpt`](../gaia_agent/memory/summaries.py#L88) |
| [`tools/capabilities.py`](../gaia_agent/tools/capabilities.py) | One per-run catalog for role schemas, permission checks and evidence dispatch. | [`_inputs`](../gaia_agent/tools/capabilities.py#L33) · [`_envelope`](../gaia_agent/tools/capabilities.py#L92) · [`validate_evidence_request`](../gaia_agent/tools/capabilities.py#L244) · [`operation_candidate`](../gaia_agent/tools/capabilities.py#L252) |

| Class in this group | Responsibility and methods to follow |
|---|---|
| [`store.Artifact`](../gaia_agent/memory/store.py#L35) | Identify an immutable file version and its relationship to its source or parent. · [`summary`](../gaia_agent/memory/store.py#L49) |
| [`store.EvidenceStore`](../gaia_agent/memory/store.py#L58) | Index file versions, sources and derived products in SQLite and keep their bytes available by ID. · [`__init__`](../gaia_agent/memory/store.py#L67) · [`authorized`](../gaia_agent/memory/store.py#L101) · [`resolve_name`](../gaia_agent/memory/store.py#L128) · [`source_kind`](../gaia_agent/memory/store.py#L138) · [`_source_policy`](../gaia_agent/memory/store.py#L147) · [`_lineage`](../gaia_agent/memory/store.py#L154) · [`get`](../gaia_agent/memory/store.py#L173) · [`origin`](../gaia_agent/memory/store.py#L177) · [`list_artifacts`](../gaia_agent/memory/store.py#L181) · [`read`](../gaia_agent/memory/store.py#L201) · [`save_result`](../gaia_agent/memory/store.py#L212) · [`put`](../gaia_agent/memory/store.py#L217) · [`_save`](../gaia_agent/memory/store.py#L224) · [`_cached`](../gaia_agent/memory/store.py#L254) · [`_operation_lock`](../gaia_agent/memory/store.py#L265) · [`_resolve`](../gaia_agent/memory/store.py#L270) · [`cached_source`](../gaia_agent/memory/store.py#L282) · [`acquire`](../gaia_agent/memory/store.py#L288) · [`_derivation`](../gaia_agent/memory/store.py#L315) · [`transformation_lock`](../gaia_agent/memory/store.py#L324) · [`lookup_derived`](../gaia_agent/memory/store.py#L329) · [`save_derived`](../gaia_agent/memory/store.py#L335) |
| [`working_memory.WorkingMemory`](../gaia_agent/memory/working_memory.py#L26) | Keep a queryable record of events and observations over a single invocation. · [`__init__`](../gaia_agent/memory/working_memory.py#L29) · [`store_result`](../gaia_agent/memory/working_memory.py#L41) · [`next_id`](../gaia_agent/memory/working_memory.py#L45) · [`record_event`](../gaia_agent/memory/working_memory.py#L49) · [`add_observation`](../gaia_agent/memory/working_memory.py#L78) · [`_invalidate`](../gaia_agent/memory/working_memory.py#L105) · [`reject_observation`](../gaia_agent/memory/working_memory.py#L116) · [`add`](../gaia_agent/memory/working_memory.py#L123) · [`get`](../gaia_agent/memory/working_memory.py#L128) · [`get_observation`](../gaia_agent/memory/working_memory.py#L136) · [`get_observations`](../gaia_agent/memory/working_memory.py#L142) · [`observations_for_subgoal`](../gaia_agent/memory/working_memory.py#L154) · [`observations_for_source`](../gaia_agent/memory/working_memory.py#L157) · [`unresolved_issues`](../gaia_agent/memory/working_memory.py#L160) · [`changes_since`](../gaia_agent/memory/working_memory.py#L165) · [`_finding_key`](../gaia_agent/memory/working_memory.py#L174) · [`evidence_counts`](../gaia_agent/memory/working_memory.py#L181) · [`progress`](../gaia_agent/memory/working_memory.py#L196) · [`full_history`](../gaia_agent/memory/working_memory.py#L206) · [`search`](../gaia_agent/memory/working_memory.py#L224) · [`excerpt`](../gaia_agent/memory/working_memory.py#L236) · [`transcript`](../gaia_agent/memory/working_memory.py#L246) · [`view`](../gaia_agent/memory/working_memory.py#L250) |
| [`context.EvidenceRows`](../gaia_agent/memory/context.py#L11) | Carry usage details alongside the rows without sending those details to the model. |
| [`context.ContextBuilder`](../gaia_agent/memory/context.py#L214) | Project just the authorized records relevant to one role and assignment. · [`__init__`](../gaia_agent/memory/context.py#L217) · [`row`](../gaia_agent/memory/context.py#L224) · [`_select`](../gaia_agent/memory/context.py#L261) · [`_model`](../gaia_agent/memory/context.py#L292) · [`_shorten`](../gaia_agent/memory/context.py#L309) · [`page`](../gaia_agent/memory/context.py#L562) · [`rows`](../gaia_agent/memory/context.py#L610) · [`findings`](../gaia_agent/memory/context.py#L613) · [`evidence_budget`](../gaia_agent/memory/context.py#L387) · [`_rank`](../gaia_agent/memory/context.py#L439) · [`_allocate`](../gaia_agent/memory/context.py#L470) · [`_competing_readings`](../gaia_agent/memory/context.py#L492) · [`operation_view`](../gaia_agent/memory/context.py#L413) |
| [`contracts.PageEvidence`](../gaia_agent/tools/contracts.py#L23) | Specify the source and optional revision cutoff to which the answer is bound. |
| [`contracts.VideoOptions`](../gaia_agent/tools/contracts.py#L36) | Specify which part and modality of a recording to inspect and how to sample it. |
| [`contracts.FrameSequence`](../gaia_agent/tools/contracts.py#L59) | Mark target images, temporal context and possible scene changes. |
| [`description_schema`](../gaia_agent/tools/contracts.py#L75) | Bind a required description to each labeled image in a batch. |
| [`contracts.FrameReading`](../gaia_agent/tools/contracts.py#L81) | Bind one local visual observation to its batch position. |
| [`contracts.FrameBatch`](../gaia_agent/tools/contracts.py#L90) | Collect a row per image, preserving empty and uncertain samples. |
| [`contracts.CandidateType`](../gaia_agent/tools/contracts.py#L96) | Record a possible type suggested by source material and the cues worth checking. |
| [`contracts.VisualGuide`](../gaia_agent/tools/contracts.py#L104) | Give the visual reader a vocabulary to test without claiming presence in any frame. |
| [`contracts.Identity`](../gaia_agent/tools/contracts.py#L110) | Name a single identity at the requested level of grouping. |
| [`contracts.IdentityCatalog`](../gaia_agent/tools/contracts.py#L119) | Keep valid identities and explicit exclusions consistent across frames. · [`unique`](../gaia_agent/tools/contracts.py#L124) |
| [`contracts.VisualClass`](../gaia_agent/tools/contracts.py#L142) | Link a recorded descriptor to its identity decision. |
| [`contracts.VisualClasses`](../gaia_agent/tools/contracts.py#L148) | Account for the disposition of each descriptor before aggregation. |
| [`contracts.ToolResult`](../gaia_agent/tools/contracts.py#L205) | Validate text, file references and public URLs before creating an observation. |
| [`contracts.ResearchStep`](../gaia_agent/tools/contracts.py#L213) | Describe available research operations for schema construction and older recordings. · [`with_question`](../gaia_agent/tools/contracts.py#L229) |
| [`contracts.PlanningDocumentRead`](../gaia_agent/tools/contracts.py#L286) | Host-only request to extract source text before a task is fully defined. |
| [`contracts.WorkspaceStep`](../gaia_agent/tools/contracts.py#L295) | Extend the choices with environment management for callers allowed to change the workspace. |
| [`contracts.StrictInput`](../gaia_agent/tools/contracts.py#L323) | External action arguments reject undeclared fields and non-finite numbers. |
| [`contracts.Assignment`](../gaia_agent/tools/contracts.py#L343) | A director's target. Only question scope can supply a submission candidate. · [`check_subgoal_id`](../gaia_agent/tools/contracts.py#L352) |
| [`contracts.ScopedCandidate`](../gaia_agent/tools/contracts.py#L358) | A capability's claim, pending director validation and any required review. |
| [`contracts.SourceReference`](../gaia_agent/tools/contracts.py#L399) | A pointer with its factual relevance, without an interpretation of the answer. |
| [`contracts.FrameTask`](../gaia_agent/tools/contracts.py#L406) | Video measurement settings travel with the video request only. |
| [`contracts.NextStep`](../gaia_agent/tools/contracts.py#L415) | Single strict action envelope. A role-specific subclass binds the allowed variants. · [`from_recording`](../gaia_agent/tools/contracts.py#L428) · [`action`](../gaia_agent/tools/contracts.py#L452) · [`text`](../gaia_agent/tools/contracts.py#L460) · [`text`](../gaia_agent/tools/contracts.py#L460) · [`source`](../gaia_agent/tools/contracts.py#L468) · [`source`](../gaia_agent/tools/contracts.py#L468) · [`__getattr__`](../gaia_agent/tools/contracts.py#L471) · [`model_copy`](../gaia_agent/tools/contracts.py#L481) · [`with_question`](../gaia_agent/tools/contracts.py#L487) |
| [`toolbox.Toolbox`](../gaia_agent/tools/toolbox.py#L76) | Dispatch typed actions, screen sources, avoid duplicates and store the results of a task. · [`__init__`](../gaia_agent/tools/toolbox.py#L79) · [`related_ids`](../gaia_agent/tools/toolbox.py#L113) · [`_check_repeat`](../gaia_agent/tools/toolbox.py#L117) · [`_check_reader`](../gaia_agent/tools/toolbox.py#L123) · [`run`](../gaia_agent/tools/toolbox.py#L129) · [`_trace_result`](../gaia_agent/tools/toolbox.py#L316) · [`_research`](../gaia_agent/tools/toolbox.py#L337) · [`_measure`](../gaia_agent/tools/toolbox.py#L361) · [`_task_document`](../gaia_agent/tools/toolbox.py#L406) · [`_provenance`](../gaia_agent/tools/toolbox.py#L411) · [`_dispatch`](../gaia_agent/tools/toolbox.py#L478) · [`_media`](../gaia_agent/tools/toolbox.py#L566) · [`_read`](../gaia_agent/tools/toolbox.py#L607) · [`_python`](../gaia_agent/tools/toolbox.py#L649) |
| [`failures.ToolUnavailable`](../gaia_agent/tools/failures.py#L11) | Terminate the affected attempt when a service cannot supply a usable response. · [`__init__`](../gaia_agent/tools/failures.py#L19) |
| [`failures.ToolFailure`](../gaia_agent/tools/failures.py#L25) | Carry a safe error code, retryability and possible alternatives back to routing code. · [`__init__`](../gaia_agent/tools/failures.py#L33) · [`report`](../gaia_agent/tools/failures.py#L43) |
| [`failures.ResourceKey`](../gaia_agent/tools/failures.py#L68) | Identify the underlying file or variant shared by operations with different wording. |
| [`records.WorkflowEvent`](../gaia_agent/memory/records.py#L15) | An operation affecting the workflow, whether or not it produced evidence. |
| [`records._RecordedText`](../gaia_agent/memory/records.py#L34) | Hold only a catalog reference when the result exceeds one retrieval page. · [`text`](../gaia_agent/memory/records.py#L38) |
| [`records.Observation`](../gaia_agent/memory/records.py#L57) | Link an active or superseded finding to events, evidence, coverage and uncertainty. · [`evidence`](../gaia_agent/memory/records.py#L78) |
| [`records.OperationResult`](../gaia_agent/memory/records.py#L87) | What a single call actually returned, independent of subsequent memory updates. · [`files`](../gaia_agent/memory/records.py#L111) · [`failed`](../gaia_agent/memory/records.py#L115) · [`error`](../gaia_agent/memory/records.py#L119) · [`evidence`](../gaia_agent/memory/records.py#L123) |
| [`recorder.ExecutionRecorder`](../gaia_agent/memory/recorder.py#L17) | Shared by the parent run, delegated work, planning inspections and corrections. · [`__init__`](../gaia_agent/memory/recorder.py#L20) · [`record`](../gaia_agent/memory/recorder.py#L24) · [`assign_candidate`](../gaia_agent/memory/recorder.py#L93) |
| [`inputs.ArtifactReference`](../gaia_agent/memory/inputs.py#L14) | One position in the caller's ordered list. Authoritative premises remain scoped. · [`__post_init__`](../gaia_agent/memory/inputs.py#L23) |
| [`loaders.LoadResult`](../gaia_agent/memory/loaders.py#L15) | All acquisition handlers return bytes and optional file metadata. · [`__post_init__`](../gaia_agent/memory/loaders.py#L23) |
| [`loaders.SourceLoader`](../gaia_agent/memory/loaders.py#L43) | A trusted handler. Change its nonsecret version when acquisition semantics change. · [`resolve`](../gaia_agent/memory/loaders.py#L53) |
| [`loaders.LoaderRegistry`](../gaia_agent/memory/loaders.py#L121) | A per-application registry. More specific handlers precede the default. · [`__init__`](../gaia_agent/memory/loaders.py#L124) · [`register`](../gaia_agent/memory/loaders.py#L131) · [`_handler`](../gaia_agent/memory/loaders.py#L134) · [`policy`](../gaia_agent/memory/loaders.py#L138) · [`bind_override`](../gaia_agent/memory/loaders.py#L143) · [`recheck`](../gaia_agent/memory/loaders.py#L149) · [`resolve`](../gaia_agent/memory/loaders.py#L171) |
| [`settings.ContextConfig`](../gaia_agent/memory/settings.py#L19) | Token allocations for evidence, constrained by remaining model capacity. · [`__post_init__`](../gaia_agent/memory/settings.py#L31) · [`target`](../gaia_agent/memory/settings.py#L52) · [`capacity`](../gaia_agent/memory/settings.py#L43) |
| [`summaries.ContextPage`](../gaia_agent/memory/summaries.py#L12) | Bounded evidence and the continuation for remaining records of this query. |
| [`summaries.Excerpts`](../gaia_agent/memory/summaries.py#L22) | Select verbatim passages from longer prose. |
| [`summaries.LineSelection`](../gaia_agent/memory/summaries.py#L26) | Identify source rows to copy into a compact evidence view. |
| [`capabilities.Capability`](../gaia_agent/tools/capabilities.py#L19) | Registered by trusted application code. Availability is checked again on dispatch. |
| [`capabilities.CapabilityRegistry`](../gaia_agent/tools/capabilities.py#L127) | Bind the application permissions and default reader dispatcher to this run. · [`__init__`](../gaia_agent/tools/capabilities.py#L130) · [`register`](../gaia_agent/tools/capabilities.py#L146) · [`available`](../gaia_agent/tools/capabilities.py#L152) · [`choices`](../gaia_agent/tools/capabilities.py#L164) · [`_permitted_inputs`](../gaia_agent/tools/capabilities.py#L175) · [`catalog`](../gaia_agent/tools/capabilities.py#L183) · [`schema`](../gaia_agent/tools/capabilities.py#L204) · [`authorize`](../gaia_agent/tools/capabilities.py#L227) |


### LLM workflow

[Lesson 09](#09-follow-one-incident) · [Source map](#source-map)

| Python file | Why you open it | Module functions |
|---|---|---|
| [`agents/llm/__init__.py`](../gaia_agent/agents/llm/__init__.py) | Model-directed research and answer selection. | — |
| [`agents/llm/agent.py`](../gaia_agent/agents/llm/agent.py) | Language-driven search and independent assessment. | — |
| [`agents/llm/graph.py`](../gaia_agent/agents/llm/graph.py) | Connect methods to nodes and read the director's route. | [`build_llm_agent_graph`](../gaia_agent/agents/llm/graph.py#L10) |
| [`agents/llm/state.py`](../gaia_agent/agents/llm/state.py) | Typed interfaces between planning, action selection and independent assessment. | — |
| [`agents/llm/controller.py`](../gaia_agent/agents/llm/controller.py) | Follow one decision from the director to a tool, delegate, review or selection. | — |
| [`agents/llm/prompts.py`](../gaia_agent/agents/llm/prompts.py) | Instructions for planning, exploration and candidate selection. | — |

| Class in this group | Responsibility and methods to follow |
|---|---|
| [`agent.LLMAgent`](../gaia_agent/agents/llm/agent.py#L9) | Run the LLM graph and retain any delegated program history for inspection. · [`solve`](../gaia_agent/agents/llm/agent.py#L12) |
| [`state.Action`](../gaia_agent/agents/llm/state.py#L13) | Provide the set of action labels used to construct the director’s current schema. |
| [`state.Lookup`](../gaia_agent/agents/llm/state.py#L19) | Restrict the next choice when evidence is required before proposing a candidate. |
| [`state.EvidenceAction`](../gaia_agent/agents/llm/state.py#L25) | Offer recovery actions after an unsupported repetition. |
| [`state.LLMAgentState`](../gaia_agent/agents/llm/state.py#L31) | Extend the shared workflow with decisions and pending delegated work. |
| [`controller.LLMAgentController`](../gaia_agent/agents/llm/controller.py#L21) | Choose a permitted action and handle scoped delegation or independent evaluation. · [`__init__`](../gaia_agent/agents/llm/controller.py#L26) · [`_select`](../gaia_agent/agents/llm/controller.py#L32) · [`_choose`](../gaia_agent/agents/llm/controller.py#L36) · [`_direct`](../gaia_agent/agents/llm/controller.py#L79) · [`_offer`](../gaia_agent/agents/llm/controller.py#L135) · [`_compute`](../gaia_agent/agents/llm/controller.py#L157) · [`_skip`](../gaia_agent/agents/llm/controller.py#L164) · [`tool_executor`](../gaia_agent/agents/llm/controller.py#L169) · [`_ensure_code_controller`](../gaia_agent/agents/llm/controller.py#L195) · [`code_delegate`](../gaia_agent/agents/llm/controller.py#L223) · [`delegated_researcher`](../gaia_agent/agents/llm/controller.py#L259) · [`answer_evaluator`](../gaia_agent/agents/llm/controller.py#L319) |


### Code workflow

[Lesson 10](#10-check-a-whole-month) · [Source map](#source-map)

| Python file | Why you open it | Module functions |
|---|---|---|
| [`agents/code/__init__.py`](../gaia_agent/agents/code/__init__.py) | Generate and run Python programs in a disposable, offline workspace. | — |
| [`agents/code/agent.py`](../gaia_agent/agents/code/agent.py) | Run a Python-directed investigation with disposable, task-local dependencies. | [`replay`](../gaia_agent/agents/code/agent.py#L27) |
| [`agents/code/graph.py`](../gaia_agent/agents/code/graph.py) | Compare standalone routing with a delegated program that returns to the parent. | [`build_code_agent_graph`](../gaia_agent/agents/code/graph.py#L10) |
| [`agents/code/state.py`](../gaia_agent/agents/code/state.py) | Distinguish a generated program from its output and the shared state. | [`_literals`](../gaia_agent/agents/code/state.py#L49) |
| [`agents/code/controller.py`](../gaia_agent/agents/code/controller.py) | Read the director's conditions and then inspect the specialist method for each outcome. | — |
| [`agents/code/preflight.py`](../gaia_agent/agents/code/preflight.py) | Detect syntax, signature and return mistakes using Python’s syntax tree, without evaluating the draft. | [`_plain_result`](../gaia_agent/agents/code/preflight.py#L6) · [`contract_issue`](../gaia_agent/agents/code/preflight.py#L20) |
| [`agents/code/prompts.py`](../gaia_agent/agents/code/prompts.py) | Teach the code writer its Python interface and give each reviewer one job. | [`code_writer_instructions`](../gaia_agent/agents/code/prompts.py#L106) |
| [`agents/code/measure.py`](../gaia_agent/agents/code/measure.py) | Generate and check the measurement over frame observations, then preserve what is needed for replay. | [`_inputs`](../gaia_agent/agents/code/measure.py#L100) · [`_run`](../gaia_agent/agents/code/measure.py#L105) · [`compute_frames`](../gaia_agent/agents/code/measure.py#L131) · [`replay_frames`](../gaia_agent/agents/code/measure.py#L204) |

| Class in this group | Responsibility and methods to follow |
|---|---|
| [`agent.CodeAgent`](../gaia_agent/agents/code/agent.py#L9) | Own a fresh controller and workspace for a single task. Expose drafts, executions and replay data. · [`solve`](../gaia_agent/agents/code/agent.py#L12) |
| [`state.Program`](../gaia_agent/agents/code/state.py#L17) | Keep source, package requirements, stage and response to a prior objection together. |
| [`state.GridProgram`](../gaia_agent/agents/code/state.py#L29) | Extend a program with a public state type for an independently written decoder. |
| [`state.StateReader`](../gaia_agent/agents/code/state.py#L36) | Supply the inverse mapping used to check a program's reconstructed state. |
| [`state.ProgramReview`](../gaia_agent/agents/code/state.py#L42) | Store an approval flag and issues on a specific program version. |
| [`state.InputConflict`](../gaia_agent/agents/code/state.py#L62) | Ground an alleged mismatch in a literal from the original question or an observation and another in the program. · [`grounded`](../gaia_agent/agents/code/state.py#L69) |
| [`state.ExecutionAudit`](../gaia_agent/agents/code/state.py#L92) | Report a hardcoded answer or contradicted input, or let the result advance with an optional concern. |
| [`state.Request`](../gaia_agent/agents/code/state.py#L100) | Carry one typed evidence request out of the sandbox for the host to consider. |
| [`state.Output`](../gaia_agent/agents/code/state.py#L110) | Represent one answer, request or repair with associated evidence and facts. |
| [`state.Collect`](../gaia_agent/agents/code/state.py#L121) | Restrict the researcher's available choices while an observation is still required. |
| [`state.Research`](../gaia_agent/agents/code/state.py#L128) | Allow acquisition, computation, replanning or a direct candidate when the route permits it. |
| [`state.EvidenceAction`](../gaia_agent/agents/code/state.py#L135) | Keep the researcher focused on the unresolved review check after a repeated submission. |
| [`state.CodeAgentState`](../gaia_agent/agents/code/state.py#L141) | Extend the shared workflow with program versions, bindings and execution outcomes. |
| [`controller.CodeAgentController`](../gaia_agent/agents/code/controller.py#L35) | Route research, program generation, execution, review and selection. · [`__init__`](../gaia_agent/agents/code/controller.py#L40) · [`researcher`](../gaia_agent/agents/code/controller.py#L58) · [`code_writer`](../gaia_agent/agents/code/controller.py#L118) · [`program_reviewer`](../gaia_agent/agents/code/controller.py#L210) · [`audit_note`](../gaia_agent/agents/code/controller.py#L262) · [`_selection`](../gaia_agent/agents/code/controller.py#L270) · [`python_runner`](../gaia_agent/agents/code/controller.py#L309) · [`tool_executor`](../gaia_agent/agents/code/controller.py#L370) · [`answer_evaluator`](../gaia_agent/agents/code/controller.py#L397) · [`_stop`](../gaia_agent/agents/code/controller.py#L439) · [`_decision_history`](../gaia_agent/agents/code/controller.py#L444) · [`_route`](../gaia_agent/agents/code/controller.py#L448) · [`_request_input`](../gaia_agent/agents/code/controller.py#L460) · [`_direct`](../gaia_agent/agents/code/controller.py#L482) · [`_skip`](../gaia_agent/agents/code/controller.py#L568) · [`_repair`](../gaia_agent/agents/code/controller.py#L575) |
| [`measure.FrameProgram`](../gaia_agent/agents/code/measure.py#L18) | Carry Python for measuring individual observations and combining the measurements. |
| [`measure.FrameVerdict`](../gaia_agent/agents/code/measure.py#L25) | Check the measurement contract across five separate requirements before accepting the aggregation. · [`as_review`](../gaia_agent/agents/code/measure.py#L39) |
| [`measure._Result`](../gaia_agent/agents/code/measure.py#L46) | Validate the measured value, keeping zero valid and rejecting empty or nonfinite results. |


### Workspace and dependencies

[Lesson 11](#11-run-and-replay-the-code) · [Source map](#source-map)

| Python file | Why you open it | Module functions |
|---|---|---|
| [`agents/code/capabilities.py`](../gaia_agent/agents/code/capabilities.py) | Resolve a planner's requests inside the same disposable workspace as solve(). | [`discover`](../gaia_agent/agents/code/capabilities.py#L15) · [`solver_inputs`](../gaia_agent/agents/code/capabilities.py#L51) · [`review_grid`](../gaia_agent/agents/code/capabilities.py#L81) · [`reconcile_grid`](../gaia_agent/agents/code/capabilities.py#L88) · [`bind_grid`](../gaia_agent/agents/code/capabilities.py#L164) · [`solver_path`](../gaia_agent/agents/code/capabilities.py#L185) |
| [`agents/code/environment.py`](../gaia_agent/agents/code/environment.py) | Share task-local setup between direct Python, the code writer and offline replay. | — |
| [`agents/code/execution.py`](../gaia_agent/agents/code/execution.py) | Bind task files to Python, validate the result and freeze the run for replay. | [`package_key`](../gaia_agent/agents/code/execution.py#L47) · [`_manifest`](../gaia_agent/agents/code/execution.py#L57) · [`_goals`](../gaia_agent/agents/code/execution.py#L61) · [`_operation`](../gaia_agent/agents/code/execution.py#L79) · [`_eligible`](../gaia_agent/agents/code/execution.py#L87) · [`_program_input`](../gaia_agent/agents/code/execution.py#L114) · [`code_writer_rows`](../gaia_agent/agents/code/execution.py#L130) · [`_scope`](../gaia_agent/agents/code/execution.py#L137) · [`_input_refs`](../gaia_agent/agents/code/execution.py#L148) · [`bind_inputs`](../gaia_agent/agents/code/execution.py#L161) · [`parse_output`](../gaia_agent/agents/code/execution.py#L232) |
| [`tools/workspace.py`](../gaia_agent/tools/workspace.py) | One disposable Python environment per question, shared across code steps. | [`_remove`](../gaia_agent/tools/workspace.py#L150) · [`_start`](../gaia_agent/tools/workspace.py#L158) · [`_requirements`](../gaia_agent/tools/workspace.py#L180) · [`_probe_request`](../gaia_agent/tools/workspace.py#L190) |
| [`tools/python_executor.py`](../gaia_agent/tools/python_executor.py) | Run one Python program in a disposable, offline local Docker container. | [`_payload`](../gaia_agent/tools/python_executor.py#L48) · [`_exchange`](../gaia_agent/tools/python_executor.py#L69) · [`execute_python`](../gaia_agent/tools/python_executor.py#L109) |
| [`tools/sandbox_packages.py`](../gaia_agent/tools/sandbox_packages.py) | Prepare reviewed Python wheels for offline use inside disposable containers. | [`_wheel`](../gaia_agent/tools/sandbox_packages.py#L26) · [`wheels`](../gaia_agent/tools/sandbox_packages.py#L53) |
| [`tools/native_packages.py`](../gaia_agent/tools/native_packages.py) | Trusted setup scripts for native tools in the disposable Python workspace. | — |
| [`tools/calculator.py`](../gaia_agent/tools/calculator.py) | Small exact calculator for arithmetic on known facts, with no executable input. | [`_round_half_away`](../gaia_agent/tools/calculator.py#L32) · [`_value`](../gaia_agent/tools/calculator.py#L41) · [`_parse`](../gaia_agent/tools/calculator.py#L62) · [`sum_terms`](../gaia_agent/tools/calculator.py#L78) · [`same_amounts`](../gaia_agent/tools/calculator.py#L97) · [`calculate`](../gaia_agent/tools/calculator.py#L106) |

| Class in this group | Responsibility and methods to follow |
|---|---|
| [`environment.TaskEnvironment`](../gaia_agent/agents/code/environment.py#L7) | Coordinate setup, remember installed versions and distinguish code reruns across resets. · [`__init__`](../gaia_agent/agents/code/environment.py#L10) · [`snippet_key`](../gaia_agent/agents/code/environment.py#L17) · [`reset`](../gaia_agent/agents/code/environment.py#L21) · [`remember`](../gaia_agent/agents/code/environment.py#L29) · [`install`](../gaia_agent/agents/code/environment.py#L33) · [`manage`](../gaia_agent/agents/code/environment.py#L45) · [`run`](../gaia_agent/agents/code/environment.py#L60) |
| [`execution.Recording`](../gaia_agent/agents/code/execution.py#L266) | Freeze input bytes, source, packages and outcomes so another interpreter can compare executions. · [`reset`](../gaia_agent/agents/code/execution.py#L276) · [`_execute`](../gaia_agent/agents/code/execution.py#L282) · [`run`](../gaia_agent/agents/code/execution.py#L308) · [`available_files`](../gaia_agent/agents/code/execution.py#L337) · [`replay`](../gaia_agent/agents/code/execution.py#L342) |
| [`workspace.PythonWorkspace`](../gaia_agent/tools/workspace.py#L201) | Manage the lifetime of the restricted interpreter container and installed dependencies. · [`__init__`](../gaia_agent/tools/workspace.py#L208) · [`close`](../gaia_agent/tools/workspace.py#L215) · [`_execute`](../gaia_agent/tools/workspace.py#L223) · [`probe`](../gaia_agent/tools/workspace.py#L251) · [`inspect`](../gaia_agent/tools/workspace.py#L255) · [`install`](../gaia_agent/tools/workspace.py#L261) · [`run`](../gaia_agent/tools/workspace.py#L287) |


### Search and documents

[Lesson 12](#12-choose-the-right-tool) · [Source map](#source-map)

| Python file | Why you open it | Module functions |
|---|---|---|
| [`agents/research/__init__.py`](../gaia_agent/agents/research/__init__.py) | One task-local web research workflow shared by all agents. | — |
| [`agents/research/graph.py`](../gaia_agent/agents/research/graph.py) | Follow interpret, discover, rank, read and coverage. Only the coverage branch can start a second round. | [`_start`](../gaia_agent/agents/research/graph.py#L64) · [`_verified_spans`](../gaia_agent/agents/research/graph.py#L68) · [`_verified_rows`](../gaia_agent/agents/research/graph.py#L120) |
| [`agents/research/prompts.py`](../gaia_agent/agents/research/prompts.py) | Public decisions for a research task. Source types and search terms come from the model. | — |
| [`benchmark/integrity.py`](../gaia_agent/benchmark/integrity.py) | Reject likely benchmark answer sources before they become agent evidence. | [`_decode`](../gaia_agent/benchmark/integrity.py#L41) · [`_words`](../gaia_agent/benchmark/integrity.py#L51) · [`_leaks`](../gaia_agent/benchmark/integrity.py#L66) · [`check_source`](../gaia_agent/benchmark/integrity.py#L96) · [`_check_text`](../gaia_agent/benchmark/integrity.py#L107) · [`check_query`](../gaia_agent/benchmark/integrity.py#L115) · [`check_search`](../gaia_agent/benchmark/integrity.py#L123) |
| [`benchmark/live_search.py`](../gaia_agent/benchmark/live_search.py) | Stateless, model-independent search shared by the agents and matched runs. | [`_get`](../gaia_agent/benchmark/live_search.py#L44) · [`_duckduckgo`](../gaia_agent/benchmark/live_search.py#L49) · [`_bing`](../gaia_agent/benchmark/live_search.py#L64) · [`_terms`](../gaia_agent/benchmark/live_search.py#L72) · [`in_scope`](../gaia_agent/benchmark/live_search.py#L77) · [`_mediawiki_terms`](../gaia_agent/benchmark/live_search.py#L92) · [`_mediawiki`](../gaia_agent/benchmark/live_search.py#L107) · [`_wikipedia`](../gaia_agent/benchmark/live_search.py#L119) · [`_words`](../gaia_agent/benchmark/live_search.py#L130) · [`_outside_titles`](../gaia_agent/benchmark/live_search.py#L135) · [`publisher_index`](../gaia_agent/benchmark/live_search.py#L142) · [`validate_query`](../gaia_agent/benchmark/live_search.py#L161) · [`_denial`](../gaia_agent/benchmark/live_search.py#L183) · [`_collect`](../gaia_agent/benchmark/live_search.py#L210) · [`search_hits`](../gaia_agent/benchmark/live_search.py#L252) · [`search`](../gaia_agent/benchmark/live_search.py#L336) · [`citation_hits`](../gaia_agent/benchmark/live_search.py#L346) · [`search_batch`](../gaia_agent/benchmark/live_search.py#L372) |
| [`benchmark/search.py`](../gaia_agent/benchmark/search.py) | Screen hosted web searches before a response can enter either graph. | [`checked_citations`](../gaia_agent/benchmark/search.py#L9) |
| [`benchmark/search_hits.py`](../gaia_agent/benchmark/search_hits.py) | Merge screened search lists without treating retrieval order as evidence. | [`fuse`](../gaia_agent/benchmark/search_hits.py#L19) |
| [`tools/search.py`](../gaia_agent/tools/search.py) | Expose the configured search service as a screened tool for the basic graph. | [`_findings`](../gaia_agent/tools/search.py#L11) · [`search_tool`](../gaia_agent/tools/search.py#L32) |
| [`tools/search_providers.py`](../gaia_agent/tools/search_providers.py) | Send a bounded search request to Brave or Tavily and record usage. | [`_quota_wait`](../gaia_agent/tools/search_providers.py#L21) · [`_failure_code`](../gaia_agent/tools/search_providers.py#L42) · [`indexed_hits`](../gaia_agent/tools/search_providers.py#L65) |
| [`tools/research_pages.py`](../gaia_agent/tools/research_pages.py) | Fetch ranked public sources concurrently, then prepare one screened reader input at a time. | [`fetch_pages`](../gaia_agent/tools/research_pages.py#L18) · [`page_excerpt`](../gaia_agent/tools/research_pages.py#L69) |
| [`tools/webpage.py`](../gaia_agent/tools/webpage.py) | Bounded public HTTP downloads and readable page text for the graph's reader. | [`_connection`](../gaia_agent/tools/webpage.py#L27) · [`_read_bytes`](../gaia_agent/tools/webpage.py#L69) · [`_readable`](../gaia_agent/tools/webpage.py#L154) · [`extract_page_text`](../gaia_agent/tools/webpage.py#L179) · [`page_text`](../gaia_agent/tools/webpage.py#L188) · [`_terms`](../gaia_agent/tools/webpage.py#L196) · [`select_passages`](../gaia_agent/tools/webpage.py#L202) · [`_public_link`](../gaia_agent/tools/webpage.py#L258) · [`related_links`](../gaia_agent/tools/webpage.py#L284) · [`download`](../gaia_agent/tools/webpage.py#L311) · [`fetch_page`](../gaia_agent/tools/webpage.py#L364) · [`retrieve_webpage`](../gaia_agent/tools/webpage.py#L373) |
| [`tools/wikipedia.py`](../gaia_agent/tools/wikipedia.py) | Read a dated Wikipedia revision using its own wikitext and an immutable permalink. | [`_article`](../gaia_agent/tools/wikipedia.py#L16) · [`_revision`](../gaia_agent/tools/wikipedia.py#L30) · [`read_wikipedia`](../gaia_agent/tools/wikipedia.py#L78) |
| [`tools/documents.py`](../gaia_agent/tools/documents.py) | Extract bounded evidence once per file, then ask a separate reader a question. | [`file_suffix`](../gaia_agent/tools/documents.py#L32) · [`_answer`](../gaia_agent/tools/documents.py#L41) · [`_extract_text`](../gaia_agent/tools/documents.py#L48) · [`_pdf`](../gaia_agent/tools/documents.py#L73) · [`_index`](../gaia_agent/tools/documents.py#L99) · [`_validate_printer_manifest`](../gaia_agent/tools/documents.py#L112) · [`_check_printer_settings`](../gaia_agent/tools/documents.py#L139) · [`_check_archive`](../gaia_agent/tools/documents.py#L179) · [`_slides`](../gaia_agent/tools/documents.py#L206) · [`_office_text`](../gaia_agent/tools/documents.py#L225) · [`_office`](../gaia_agent/tools/documents.py#L249) · [`read_document`](../gaia_agent/tools/documents.py#L265) · [`_color`](../gaia_agent/tools/documents.py#L277) · [`_style`](../gaia_agent/tools/documents.py#L283) · [`_table`](../gaia_agent/tools/documents.py#L301) · [`_xlsx`](../gaia_agent/tools/documents.py#L337) · [`analyze_spreadsheet`](../gaia_agent/tools/documents.py#L367) · [`_spreadsheet_text`](../gaia_agent/tools/documents.py#L374) · [`unit_inventory`](../gaia_agent/tools/documents.py#L389) |
| [`tools/sources.py`](../gaia_agent/tools/sources.py) | Fetch one public asset. Keep signed playback and caption links out of the store. | [`_runtimes`](../gaia_agent/tools/sources.py#L35) · [`_video_id`](../gaia_agent/tools/sources.py#L43) · [`_diagnostic`](../gaia_agent/tools/sources.py#L65) · [`_retry_once`](../gaia_agent/tools/sources.py#L90) · [`_youtube_output`](../gaia_agent/tools/sources.py#L102) · [`_recording`](../gaia_agent/tools/sources.py#L153) · [`fetch_youtube`](../gaia_agent/tools/sources.py#L188) · [`fetch_url`](../gaia_agent/tools/sources.py#L219) |
| [`search_service.py`](../gaia_agent/search_service.py) | Per-run discovery orchestration. Providers receive only screened public queries. | [`_credentials`](../gaia_agent/search_service.py#L14) |

| Class in this group | Responsibility and methods to follow |
|---|---|
| [`graph.Page`](../gaia_agent/agents/research/graph.py#L28) | Connect extracted text with the source URL and exact stored file. |
| [`graph.Result`](../gaia_agent/agents/research/graph.py#L38) | Return findings, leads and possible candidate separately from control guidance. |
| [`graph.State`](../gaia_agent/agents/research/graph.py#L46) | Hold one investigation's goals, queries, candidates, opened pages and gaps. |
| [`graph.WebResearch`](../gaia_agent/agents/research/graph.py#L124) | Build and run the five-stage search loop within the task's budget and store. · [`can_offer`](../gaia_agent/agents/research/graph.py#L130) · [`__init__`](../gaia_agent/agents/research/graph.py#L134) · [`_event`](../gaia_agent/agents/research/graph.py#L149) · [`run`](../gaia_agent/agents/research/graph.py#L154) · [`_fresh`](../gaia_agent/agents/research/graph.py#L179) · [`interpret`](../gaia_agent/agents/research/graph.py#L195) · [`discover`](../gaia_agent/agents/research/graph.py#L209) · [`rank`](../gaia_agent/agents/research/graph.py#L242) · [`_read_one`](../gaia_agent/agents/research/graph.py#L258) · [`read`](../gaia_agent/agents/research/graph.py#L271) · [`coverage`](../gaia_agent/agents/research/graph.py#L342) |
| [`prompts.Query`](../gaia_agent/agents/research/prompts.py#L8) | Pair search text with the purpose it serves. |
| [`prompts.Intent`](../gaia_agent/agents/research/prompts.py#L13) | Set the target, independent checks, desired record types and complementary queries. |
| [`prompts.Decision`](../gaia_agent/agents/research/prompts.py#L20) | Assign one numbered search result a relevance score, reason and reading focus. |
| [`prompts.Ranking`](../gaia_agent/agents/research/prompts.py#L27) | Collect decisions for the returned candidates. |
| [`prompts.Finding`](../gaia_agent/agents/research/prompts.py#L31) | Bind a factual claim to a supporting quotation. |
| [`prompts.Reading`](../gaia_agent/agents/research/prompts.py#L38) | Return a page's extracted findings together with its limitations. |
| [`prompts.Support`](../gaia_agent/agents/research/prompts.py#L49) | Connect a single check to source numbers or a quoted premise and identify any remaining gap. |
| [`prompts.Coverage`](../gaia_agent/agents/research/prompts.py#L65) | Summarize all checks, an optional answer and useful next queries. |
| [`integrity.SourceViolation`](../gaia_agent/benchmark/integrity.py#L10) | Flag a source or query that risks exposing benchmark answers. · [`__init__`](../gaia_agent/benchmark/integrity.py#L13) |
| [`live_search._Access`](../gaia_agent/benchmark/live_search.py#L190) | Share denied-source decisions among related queries for this question. · [`__init__`](../gaia_agent/benchmark/live_search.py#L193) · [`allowed`](../gaia_agent/benchmark/live_search.py#L200) |
| [`search_hits.Hit`](../gaia_agent/benchmark/search_hits.py#L9) | Preserve a search result's original position before screening and fusion. |
| [`webpage._PageReader`](../gaia_agent/tools/webpage.py#L87) | Extract readable page text and score optional links incrementally. · [`__init__`](../gaia_agent/tools/webpage.py#L94) · [`handle_starttag`](../gaia_agent/tools/webpage.py#L104) · [`handle_endtag`](../gaia_agent/tools/webpage.py#L123) · [`handle_data`](../gaia_agent/tools/webpage.py#L135) |
| [`documents._ReadError`](../gaia_agent/tools/documents.py#L28) | Convey a safe extraction failure without arbitrary parser output. |
| [`search_service.SearchService`](../gaia_agent/search_service.py#L19) | Bind policy and a fresh cache to the question's existing resources. · [`__init__`](../gaia_agent/search_service.py#L22) · [`search_batch`](../gaia_agent/search_service.py#L29) · [`_check_quota`](../gaia_agent/search_service.py#L47) · [`search`](../gaia_agent/search_service.py#L51) · [`_batch`](../gaia_agent/search_service.py#L64) · [`_search`](../gaia_agent/search_service.py#L96) · [`_openai_search`](../gaia_agent/search_service.py#L134) |


### Images and recordings

[Lesson 12](#12-choose-the-right-tool) · [Source map](#source-map)

| Python file | Why you open it | Module functions |
|---|---|---|
| [`tools/media.py`](../gaia_agent/tools/media.py) | Question-focused readers. Cache reusable inputs, then ask afresh for each query. | [`_preview`](../gaia_agent/tools/media.py#L25) · [`analyze_image`](../gaia_agent/tools/media.py#L42) · [`_run`](../gaia_agent/tools/media.py#L53) · [`_transcript`](../gaia_agent/tools/media.py#L91) · [`analyze_audio`](../gaia_agent/tools/media.py#L120) · [`probe_media`](../gaia_agent/tools/media.py#L128) · [`_sample`](../gaia_agent/tools/media.py#L158) · [`_frames`](../gaia_agent/tools/media.py#L177) · [`_cached_frames`](../gaia_agent/tools/media.py#L207) · [`_frame_notes`](../gaia_agent/tools/media.py#L220) · [`_window`](../gaia_agent/tools/media.py#L233) · [`extract_frames`](../gaia_agent/tools/media.py#L258) · [`analyze_video`](../gaia_agent/tools/media.py#L273) |
| [`tools/metadata.py`](../gaia_agent/tools/metadata.py) | Inspect source facts without a model call, transcription or frame extraction. | [`_publisher_loader`](../gaia_agent/tools/metadata.py#L23) · [`_naming_hint`](../gaia_agent/tools/metadata.py#L29) · [`_youtube_metadata`](../gaia_agent/tools/metadata.py#L38) · [`publisher_context`](../gaia_agent/tools/metadata.py#L70) · [`inspect_metadata`](../gaia_agent/tools/metadata.py#L84) |
| [`tools/visual_state.py`](../gaia_agent/tools/visual_state.py) | Transcribe solver inputs from pictures without asking a reader to solve the task. | [`_boundaries`](../gaia_agent/tools/visual_state.py#L54) · [`_grid`](../gaia_agent/tools/visual_state.py#L78) · [`_layout`](../gaia_agent/tools/visual_state.py#L88) · [`_centered_symbol`](../gaia_agent/tools/visual_state.py#L104) · [`_cell_images`](../gaia_agent/tools/visual_state.py#L134) · [`_repeated_backgrounds`](../gaia_agent/tools/visual_state.py#L148) · [`_png`](../gaia_agent/tools/visual_state.py#L171) · [`_tiles`](../gaia_agent/tools/visual_state.py#L177) · [`_inventory`](../gaia_agent/tools/visual_state.py#L190) · [`_validate_icons`](../gaia_agent/tools/visual_state.py#L218) · [`positions`](../gaia_agent/tools/visual_state.py#L253) · [`recheck_cell`](../gaia_agent/tools/visual_state.py#L261) · [`read_state`](../gaia_agent/tools/visual_state.py#L296) |
| [`tools/tracks.py`](../gaia_agent/tools/tracks.py) | Reuse a recording or its individual tracks without storing signed playback URLs. | [`youtube_url`](../gaia_agent/tools/tracks.py#L9) · [`acquire_tracks`](../gaia_agent/tools/tracks.py#L18) |
| [`tools/_youtube.py`](../gaia_agent/tools/_youtube.py) | Private downloader worker for a single recording. Works in a host-supplied empty directory. | [`_public_socket`](../gaia_agent/tools/_youtube.py#L21) · [`_check_playback`](../gaia_agent/tools/_youtube.py#L32) · [`_check_response`](../gaia_agent/tools/_youtube.py#L40) · [`_format`](../gaia_agent/tools/_youtube.py#L71) · [`download`](../gaia_agent/tools/_youtube.py#L86) |
| [`tools/captions.py`](../gaia_agent/tools/captions.py) | Read public YouTube caption cues without downloading or inspecting the video. | [`_track`](../gaia_agent/tools/captions.py#L19) · [`_check_url`](../gaia_agent/tools/captions.py#L39) · [`_cues`](../gaia_agent/tools/captions.py#L52) · [`_screen`](../gaia_agent/tools/captions.py#L78) · [`_load`](../gaia_agent/tools/captions.py#L85) · [`caption_url`](../gaia_agent/tools/captions.py#L114) · [`_acquire`](../gaia_agent/tools/captions.py#L122) · [`read_captions`](../gaia_agent/tools/captions.py#L146) |
| [`tools/storyboard.py`](../gaia_agent/tools/storyboard.py) | Use public video preview sheets as sparse visual evidence, independently of playback. | [`_check_url`](../gaia_agent/tools/storyboard.py#L25) · [`_usable`](../gaia_agent/tools/storyboard.py#L36) · [`_sheet`](../gaia_agent/tools/storyboard.py#L54) · [`_load`](../gaia_agent/tools/storyboard.py#L76) · [`read_storyboard`](../gaia_agent/tools/storyboard.py#L119) |
| [`tools/video.py`](../gaia_agent/tools/video.py) | Inspect one caller-selected view and report coverage. | [`read_batches`](../gaia_agent/tools/video.py#L78) · [`speech_context`](../gaia_agent/tools/video.py#L163) · [`analyze_video`](../gaia_agent/tools/video.py#L173) |
| [`tools/video_sampling.py`](../gaia_agent/tools/video_sampling.py) | Survey local brightness and color changes, then expose timestamped views. | [`_scan`](../gaia_agent/tools/video_sampling.py#L104) · [`_timeline`](../gaia_agent/tools/video_sampling.py#L136) · [`_spread`](../gaia_agent/tools/video_sampling.py#L154) · [`_automatic_rate`](../gaia_agent/tools/video_sampling.py#L188) · [`_choose`](../gaia_agent/tools/video_sampling.py#L202) · [`_sample_images`](../gaia_agent/tools/video_sampling.py#L280) · [`sample_video`](../gaia_agent/tools/video_sampling.py#L309) |
| [`tools/contact_sheets.py`](../gaia_agent/tools/contact_sheets.py) | Pack local FFmpeg samples into timestamped JPEGs for contact sheet previews. | [`sheet_labels`](../gaia_agent/tools/contact_sheets.py#L13) · [`contact_sheets`](../gaia_agent/tools/contact_sheets.py#L22) |
| [`tools/frame_data.py`](../gaia_agent/tools/frame_data.py) | Collect a row per selected instant. The planner and generated Python define its meaning. | [`_views`](../gaia_agent/tools/frame_data.py#L14) · [`collect_frames`](../gaia_agent/tools/frame_data.py#L22) |
| [`tools/frame_identity.py`](../gaia_agent/tools/frame_identity.py) | Reconcile visual descriptions across a clip without changing when they were seen. | [`original_rows`](../gaia_agent/tools/frame_identity.py#L7) · [`_examples`](../gaia_agent/tools/frame_identity.py#L24) · [`identify_frames`](../gaia_agent/tools/frame_identity.py#L45) |

| Class in this group | Responsibility and methods to follow |
|---|---|
| [`visual_state.Layout`](../gaia_agent/tools/visual_state.py#L15) | Map displayed axes and image coordinates to labeled positions, including reversed axes. |
| [`_youtube._PlaybackRH`](../gaia_agent/tools/_youtube.py#L49) | Apply the playback redirect policy to downloader requests. · [`_create_instance`](../gaia_agent/tools/_youtube.py#L52) |
| [`_youtube._Downloader`](../gaia_agent/tools/_youtube.py#L58) | Select the checked request handler for extraction and media transfer. · [`build_request_director`](../gaia_agent/tools/_youtube.py#L61) · [`dl`](../gaia_agent/tools/_youtube.py#L64) |
| [`video.VideoProgress`](../gaia_agent/tools/video.py#L21) | Keep validated observations for resuming an interrupted video investigation. · [`read`](../gaia_agent/tools/video.py#L46) |
| [`video_sampling.VideoSample`](../gaia_agent/tools/video_sampling.py#L33) | Hold the sampled views and their coverage measurements for a request. · [`labels`](../gaia_agent/tools/video_sampling.py#L50) |


### Assessment and presentation

[Lesson 13](#13-check-the-answer) · [Source map](#source-map)

| Python file | Why you open it | Module functions |
|---|---|---|
| [`agents/review/__init__.py`](../gaia_agent/agents/review/__init__.py) | Deterministic checks applied after an independent assessment by either agent. | — |
| [`agents/review/evaluator.py`](../gaia_agent/agents/review/evaluator.py) | Choose the review path and repair an attribution error at most once. | [`assess`](../gaia_agent/agents/review/evaluator.py#L58) · [`_assess`](../gaia_agent/agents/review/evaluator.py#L85) |
| [`agents/review/attribution.py`](../gaia_agent/agents/review/attribution.py) | Check whether a question quotation belongs to one cited observation and retain the original attribution. | [`DocumentCitation`](../gaia_agent/agents/review/attribution.py#L9) · [`check_given`](../gaia_agent/agents/review/attribution.py#L33) |
| [`agents/review/checks.py`](../gaia_agent/agents/review/checks.py) | Compare the proposed verdict with the original question, supporting IDs, required method and planned answer form. | [`_check_facts`](../gaia_agent/agents/review/checks.py#L13) · [`show_facts`](../gaia_agent/agents/review/checks.py#L54) · [`review_candidate`](../gaia_agent/agents/review/checks.py#L65) · [`checked_review`](../gaia_agent/agents/review/checks.py#L104) · [`repeated_objection`](../gaia_agent/agents/review/checks.py#L172) |
| [`agents/review/evidence.py`](../gaia_agent/agents/review/evidence.py) | Bind proposed values to source observations, coverage and execution receipts. | [`_measured_answer`](../gaia_agent/agents/review/evidence.py#L11) · [`frame_candidate`](../gaia_agent/agents/review/evidence.py#L19) · [`research_candidate`](../gaia_agent/agents/review/evidence.py#L26) · [`_calculated_answer`](../gaia_agent/agents/review/evidence.py#L47) · [`_measurement_gap`](../gaia_agent/agents/review/evidence.py#L56) · [`_observed`](../gaia_agent/agents/review/evidence.py#L87) · [`needs_observation`](../gaia_agent/agents/review/evidence.py#L95) · [`_supplied_file`](../gaia_agent/agents/review/evidence.py#L110) · [`_inspection_gap`](../gaia_agent/agents/review/evidence.py#L122) · [`_method_gap`](../gaia_agent/agents/review/evidence.py#L145) · [`_valid_calculation`](../gaia_agent/agents/review/evidence.py#L191) · [`_calculation`](../gaia_agent/agents/review/evidence.py#L205) · [`_source_sum`](../gaia_agent/agents/review/evidence.py#L214) |
| [`agents/review/ranked.py`](../gaia_agent/agents/review/ranked.py) | Independently check inputs and score direction for a ranked search. | [`_ranked_setup`](../gaia_agent/agents/review/ranked.py#L37) · [`assess_ranked`](../gaia_agent/agents/review/ranked.py#L62) |
| [`agents/review/scores.py`](../gaia_agent/agents/review/scores.py) | Check one bounded comparison without relying on a particular score unit. | [`_comparison_rows`](../gaia_agent/agents/review/scores.py#L5) · [`stable_comparison`](../gaia_agent/agents/review/scores.py#L22) |
| [`agents/review/selection.py`](../gaia_agent/agents/review/selection.py) | Reconstruct classifications independently and account for repeated items. | [`complete_selection`](../gaia_agent/agents/review/selection.py#L21) · [`_members`](../gaia_agent/agents/review/selection.py#L48) · [`disputed_items`](../gaia_agent/agents/review/selection.py#L55) · [`independent_inputs`](../gaia_agent/agents/review/selection.py#L67) · [`_selection_review`](../gaia_agent/agents/review/selection.py#L98) |
| [`agents/answer_selection.py`](../gaia_agent/agents/answer_selection.py) | Validate the selected answer and bind a correction to its evidence or requirement. | [`final_input`](../gaia_agent/agents/answer_selection.py#L31) · [`reading_input`](../gaia_agent/agents/answer_selection.py#L110) · [`select_reading`](../gaia_agent/agents/answer_selection.py#L125) · [`decision_input`](../gaia_agent/agents/answer_selection.py#L173) · [`_intermediate_computation`](../gaia_agent/agents/answer_selection.py#L266) · [`anchor`](../gaia_agent/memory/citations.py#L61) · [`_quoted_value`](../gaia_agent/agents/answer_selection.py#L289) · [`_selection_plan`](../gaia_agent/agents/answer_selection.py#L295) · [`_filter_supplied_items`](../gaia_agent/agents/answer_selection.py#L310) · [`_correction`](../gaia_agent/agents/answer_selection.py#L329) · [`_candidate`](../gaia_agent/agents/answer_selection.py#L391) · [`_rank`](../gaia_agent/agents/answer_selection.py#L399) · [`decide`](../gaia_agent/agents/answer_selection.py#L474) · [`_selection_row`](../gaia_agent/agents/answer_selection.py#L159) |
| [`agents/formatting.py`](../gaia_agent/agents/formatting.py) | Apply question-specific output constraints before review and verify the selected text at the end. | [`_display_request`](../gaia_agent/agents/formatting.py#L40) · [`grounded_format`](../gaia_agent/agents/formatting.py#L66) · [`_number`](../gaia_agent/agents/formatting.py#L93) · [`_list`](../gaia_agent/agents/formatting.py#L122) · [`sort_list`](../gaia_agent/agents/formatting.py#L144) · [`integer_count`](../gaia_agent/agents/formatting.py#L151) · [`with_format_quotes`](../gaia_agent/agents/formatting.py#L160) · [`_format_constraints`](../gaia_agent/agents/formatting.py#L166) · [`has_strict_format`](../gaia_agent/agents/formatting.py#L173) · [`_display_spec`](../gaia_agent/agents/formatting.py#L182) · [`presentation`](../gaia_agent/agents/formatting.py#L189) · [`planned_answer`](../gaia_agent/agents/formatting.py#L198) · [`_render_settings`](../gaia_agent/agents/formatting.py#L206) · [`_delimiter`](../gaia_agent/agents/formatting.py#L221) · [`list_delimiter`](../gaia_agent/agents/formatting.py#L228) · [`_render`](../gaia_agent/agents/formatting.py#L234) · [`_render_item`](../gaia_agent/agents/formatting.py#L247) · [`_scalar`](../gaia_agent/agents/formatting.py#L261) · [`output_issue`](../gaia_agent/agents/formatting.py#L313) · [`formatter`](../gaia_agent/agents/formatting.py#L329) · [`format_candidate`](../gaia_agent/agents/formatting.py#L349) · [`is_non_answer`](../gaia_agent/agents/formatting.py#L427) · [`_safe_unit_label`](../gaia_agent/agents/formatting.py#L80) |
| [`agents/review/snapshots.py`](../gaia_agent/agents/review/snapshots.py) | Bind an independent assessment to a precise candidate, evidence and execution. | [`_execution_proof`](../gaia_agent/agents/review/snapshots.py#L65) · [`applicable_checks`](../gaia_agent/agents/review/snapshots.py#L74) · [`ranked_only`](../gaia_agent/agents/review/snapshots.py#L113) · [`_program_version`](../gaia_agent/agents/review/snapshots.py#L119) · [`_review_scope`](../gaia_agent/agents/review/snapshots.py#L123) · [`_project_execution`](../gaia_agent/agents/review/snapshots.py#L169) · [`make_snapshot`](../gaia_agent/agents/review/snapshots.py#L183) · [`answer_attempt`](../gaia_agent/agents/review/snapshots.py#L246) · [`prior_review`](../gaia_agent/agents/review/snapshots.py#L277) |
| [`agents/review/obligations.py`](../gaia_agent/agents/review/obligations.py) | Compose task requirements with additional checks imposed by the recorded work. | [`review_policy`](../gaia_agent/agents/review/obligations.py#L15) · [`reviewer_input`](../gaia_agent/agents/review/obligations.py#L38) · [`semantic_schema`](../gaia_agent/agents/review/obligations.py#L53) · [`_gap`](../gaia_agent/agents/review/obligations.py#L83) · [`verify_obligations`](../gaia_agent/agents/review/obligations.py#L102) |

| Class in this group | Responsibility and methods to follow |
|---|---|
| [`ranked.GridSetup`](../gaia_agent/agents/review/ranked.py#L29) | Check the actor, legality and score orientation after a grid readback has been compared. |
| [`ranked.SearchSetup`](../gaia_agent/agents/review/ranked.py#L33) | Require a general ranked search to check that the problem state matches the task as well. |
| [`selection.Classification`](../gaia_agent/agents/review/selection.py#L13) | Record inclusion and a basis for a single original item. |
| [`selection.Recheck`](../gaia_agent/agents/review/selection.py#L42) | Request fresh judgments on disputed items only. |
| [`selection.CountAudit`](../gaia_agent/agents/review/selection.py#L73) | Collect independent item decisions for a count without showing the candidate. |
| [`selection.SelectionAudit`](../gaia_agent/agents/review/selection.py#L80) | Extend the count audit to the list's names and ordering. |
| [`answer_selection.NoConcreteAnswer`](../gaia_agent/agents/answer_selection.py#L27) | Signal that the last selection has no usable value. |
| [`answer_selection.ReadingSelection`](../gaia_agent/agents/answer_selection.py#L100) | Bind a directly quoted value to the named material during the protected final call. |
| [`answer_selection.Selection`](../gaia_agent/agents/answer_selection.py#L59) | Record the decision, one answer, a supporting reference and quotation when needed, and a public basis. |
| [`formatting.OutputFormat`](../gaia_agent/agents/formatting.py#L15) | Describe the required representation, including precision, unit display or list separators. |
| [`snapshots.ReviewSnapshot`](../gaia_agent/agents/review/snapshots.py#L16) | The host freezes these inputs before review and records the actual view and citations. |
| [`snapshots.AnswerAttempt`](../gaia_agent/agents/review/snapshots.py#L45) | The director retains this audit record. Earlier assessments never enter a new review. |


### Tracing and drawing

[Lesson 14](#14-find-the-first-mistake) · [Source map](#source-map)

| Python file | Why you open it | Module functions |
|---|---|---|
| [`tracing/__init__.py`](../gaia_agent/tracing/__init__.py) | Optional views of an agent run. | — |
| [`tracing/graph.py`](../gaia_agent/tracing/graph.py) | Show LangGraph's visible steps while keeping the final answer separate. | [`visible_steps`](../gaia_agent/tracing/graph.py#L8) · [`run_graph`](../gaia_agent/tracing/graph.py#L34) |
| [`tracing/llm_io.py`](../gaia_agent/tracing/llm_io.py) | Inspect the notebook's OpenAI Responses exchanges without changing the model inputs. | [`_public`](../gaia_agent/tracing/llm_io.py#L29) · [`_details`](../gaia_agent/tracing/llm_io.py#L55) · [`_show`](../gaia_agent/tracing/llm_io.py#L71) |
| [`tracing/expenses.py`](../gaia_agent/tracing/expenses.py) | Append one private usage receipt per local OpenAI call. Never log request bodies. | [`append`](../gaia_agent/tracing/expenses.py#L38) · [`_cache_write_cost`](../gaia_agent/tracing/expenses.py#L64) · [`receipt`](../gaia_agent/tracing/expenses.py#L85) · [`_failure`](../gaia_agent/tracing/expenses.py#L122) · [`on_response`](../gaia_agent/tracing/expenses.py#L142) · [`transcription`](../gaia_agent/tracing/expenses.py#L161) · [`summary`](../gaia_agent/tracing/expenses.py#L178) |
| [`visualization/__init__.py`](../gaia_agent/visualization/__init__.py) | Offline graph inspection. Importing the agent never starts a renderer. | — |
| [`visualization/graphs.py`](../gaia_agent/visualization/graphs.py) | Inspect real LangGraph builders without instantiating models or invoking tools. | [`_disabled`](../gaia_agent/visualization/graphs.py#L13) · [`workflows`](../gaia_agent/visualization/graphs.py#L24) · [`topology`](../gaia_agent/visualization/graphs.py#L35) · [`_style`](../gaia_agent/visualization/graphs.py#L43) · [`render`](../gaia_agent/visualization/graphs.py#L57) · [`draw`](../gaia_agent/visualization/graphs.py#L89) |
| [`tracing/execution.py`](../gaia_agent/tracing/execution.py) | Private per-operation diagnostics, never included in the reasoning context. | — |

| Class in this group | Responsibility and methods to follow |
|---|---|
| [`llm_io.LLMLog`](../gaia_agent/tracing/llm_io.py#L96) | Collect the input and result of each HTTP attempt for an opt-in notebook trace. · [`__init__`](../gaia_agent/tracing/llm_io.py#L99) · [`http_client`](../gaia_agent/tracing/llm_io.py#L106) · [`show_usage`](../gaia_agent/tracing/llm_io.py#L110) · [`_record`](../gaia_agent/tracing/llm_io.py#L134) · [`_request`](../gaia_agent/tracing/llm_io.py#L143) · [`_response`](../gaia_agent/tracing/llm_io.py#L155) |
| [`graphs._Nodes`](../gaia_agent/visualization/graphs.py#L17) | Provide display-only callables to real graph builders without constructing live agents. · [`__getattr__`](../gaia_agent/visualization/graphs.py#L20) |
| [`execution.ExecutionTrace`](../gaia_agent/tracing/execution.py#L7) | Timing and retry counts associated with one recorded workflow operation. |


### Benchmark adapters

[Lesson 15](#15-measure-results) · [Source map](#source-map)

| Python file | Why you open it | Module functions |
|---|---|---|
| [`benchmark/__init__.py`](../gaia_agent/benchmark/__init__.py) | Support the Agents Course GAIA benchmark. | — |
| [`benchmark/attachments.py`](../gaia_agent/benchmark/attachments.py) | Adapt a course attachment for the Basic agent’s model input. The investigation agents use a separate evidence store. | [`attachment_input`](../gaia_agent/benchmark/attachments.py#L12) |
| [`benchmark/datasets.py`](../gaia_agent/benchmark/datasets.py) | Read local question inputs. Only the explicit reference and scoring APIs open labels. | [`checksum`](../gaia_agent/benchmark/datasets.py#L14) · [`records`](../gaia_agent/benchmark/datasets.py#L20) · [`child`](../gaia_agent/benchmark/datasets.py#L28) · [`load_dataset`](../gaia_agent/benchmark/datasets.py#L85) · [`predictions`](../gaia_agent/benchmark/datasets.py#L94) · [`verify`](../gaia_agent/benchmark/datasets.py#L102) |
| [`benchmark/evaluation.py`](../gaia_agent/benchmark/evaluation.py) | Run GAIA tasks, save each run locally and submit reviewed answers for scoring. | [`evaluate`](../gaia_agent/benchmark/evaluation.py#L39) · [`save_results`](../gaia_agent/benchmark/evaluation.py#L62) · [`score`](../gaia_agent/benchmark/evaluation.py#L72) |
| [`benchmark/compare.py`](../gaia_agent/benchmark/compare.py) | Compare both investigation agents with native reasoning off and on (low). | [`_safe`](../gaia_agent/benchmark/compare.py#L37) · [`_outage`](../gaia_agent/benchmark/compare.py#L48) · [`_run`](../gaia_agent/benchmark/compare.py#L56) · [`_load`](../gaia_agent/benchmark/compare.py#L101) · [`_save`](../gaia_agent/benchmark/compare.py#L116) · [`_show`](../gaia_agent/benchmark/compare.py#L125) · [`_headings`](../gaia_agent/benchmark/compare.py#L130) · [`report`](../gaia_agent/benchmark/compare.py#L137) · [`compare`](../gaia_agent/benchmark/compare.py#L167) · [`main`](../gaia_agent/benchmark/compare.py#L241) |
| [`benchmark/notebook.py`](../gaia_agent/benchmark/notebook.py) | Run one GAIA question and display a local comparison without submitting a score. | [`run_question`](../gaia_agent/benchmark/notebook.py#L18) |
| [`benchmark/trial_models.py`](../gaia_agent/benchmark/trial_models.py) | Model adapters for matched trials. Both backends get the same task and tools. | [`_contract`](../gaia_agent/benchmark/trial_models.py#L30) · [`_chat_content`](../gaia_agent/benchmark/trial_models.py#L56) |

| Class in this group | Responsibility and methods to follow |
|---|---|
| [`datasets.Question`](../gaia_agent/benchmark/datasets.py#L42) | Represent an input from a local split with verified attachment paths and no label. |
| [`datasets.Dataset`](../gaia_agent/benchmark/datasets.py#L50) | Load the question list and isolate reference lookup behind an explicit method. · [`__init__`](../gaia_agent/benchmark/datasets.py#L53) · [`__getitem__`](../gaia_agent/benchmark/datasets.py#L70) · [`__len__`](../gaia_agent/benchmark/datasets.py#L73) · [`reference`](../gaia_agent/benchmark/datasets.py#L76) |
| [`evaluation.Result`](../gaia_agent/benchmark/evaluation.py#L23) | Keep answer, sources or an error for one question in an evaluation. · [`tool_unavailable`](../gaia_agent/benchmark/evaluation.py#L34) |
| [`trial_models.Trial`](../gaia_agent/benchmark/trial_models.py#L67) | Isolate the inputs and configuration of one model trial. · [`__init__`](../gaia_agent/benchmark/trial_models.py#L70) · [`with_options`](../gaia_agent/benchmark/trial_models.py#L82) · [`server`](../gaia_agent/benchmark/trial_models.py#L87) · [`meter`](../gaia_agent/benchmark/trial_models.py#L108) · [`record_local`](../gaia_agent/benchmark/trial_models.py#L133) |
| [`trial_models.TrialSearchService`](../gaia_agent/benchmark/trial_models.py#L152) | Use only the trial's authorized index credentials across every model transport. · [`__init__`](../gaia_agent/benchmark/trial_models.py#L155) · [`_options`](../gaia_agent/benchmark/trial_models.py#L159) · [`_search`](../gaia_agent/benchmark/trial_models.py#L163) · [`_batch`](../gaia_agent/benchmark/trial_models.py#L167) |
| [`trial_models.TrialModels`](../gaia_agent/benchmark/trial_models.py#L174) | Adapt the model transport for a comparison while preserving the agent workflow. · [`__init__`](../gaia_agent/benchmark/trial_models.py#L177) · [`transcriber`](../gaia_agent/benchmark/trial_models.py#L183) · [`_parse`](../gaia_agent/benchmark/trial_models.py#L198) |


## Scripts and entry points

These links open the code for inspection. Running a command can make paid calls, publish results, or process gated data. Read the module and choose the offline examples when exploring. The command-line and hosted entry points sit outside the installable package.

### Calling the agents

| Python file | Why you open it | Module functions |
|---|---|---|
| [`app.py`](../app.py) | Gradio entry point for local development and Hugging Face Spaces. | [`check_access`](../app.py#L18) · [`review_row`](../app.py#L24) · [`run`](../app.py#L34) · [`submit`](../app.py#L78) · [`build_demo`](../app.py#L91) |
| [`evaluate.py`](../evaluate.py) | Run individual GAIA tasks locally or submit a reviewed batch for scoring. | [`main`](../evaluate.py#L17) |
| [`download_youtube.py`](../download_youtube.py) | Export a public YouTube video, MP3 or timestamped JPEGs without a model call. | [`main`](../download_youtube.py#L87) |
| [`examples/service_credits/offline.py`](../examples/service_credits/offline.py) | Scripted model turns for two fictional incidents-and-credits walkthroughs. | [`incident_client`](../examples/service_credits/offline.py#L52) · [`audit_client`](../examples/service_credits/offline.py#L62) |
| [`examples/service_credits/audit.py`](../examples/service_credits/audit.py) | Example code writer output. The workspace provides the answer helper. | [`solve`](../examples/service_credits/audit.py#L4) |

### Preparing and measuring

| Python file | Why you open it | Module functions |
|---|---|---|
| [`scripts/prepare_gaia.py`](../scripts/prepare_gaia.py) | Stage disjoint GAIA cohorts and seal predictions before scoring. | [`digest`](../scripts/prepare_gaia.py#L27) · [`fingerprint`](../scripts/prepare_gaia.py#L31) · [`split`](../scripts/prepare_gaia.py#L36) · [`download`](../scripts/prepare_gaia.py#L50) · [`metadata`](../scripts/prepare_gaia.py#L70) · [`write`](../scripts/prepare_gaia.py#L77) · [`agent_digest`](../scripts/prepare_gaia.py#L81) · [`prepare`](../scripts/prepare_gaia.py#L88) · [`course`](../scripts/prepare_gaia.py#L135) · [`final`](../scripts/prepare_gaia.py#L161) · [`repeat`](../scripts/prepare_gaia.py#L186) · [`prediction_hashes`](../scripts/prepare_gaia.py#L223) · [`seal`](../scripts/prepare_gaia.py#L244) · [`main`](../scripts/prepare_gaia.py#L295) |
| [`scripts/prepare_course_experiment.py`](../scripts/prepare_course_experiment.py) | Start a named Luna vs Mini experiment from the local course manifest. | [`prepare`](../scripts/prepare_course_experiment.py#L27) |
| [`scripts/check_native.py`](../scripts/check_native.py) | Run one GPT configuration with the normal agent tools and a clean store per task. | [`fingerprint`](../scripts/check_native.py#L27) · [`worker`](../scripts/check_native.py#L44) · [`launch`](../scripts/check_native.py#L103) · [`score`](../scripts/check_native.py#L134) · [`main`](../scripts/check_native.py#L153) |
| [`scripts/check_search.py`](../scripts/check_search.py) | Check one search service without running an agent or loading GAIA questions. | [`main`](../scripts/check_search.py#L23) |
| [`scripts/run_trials.py`](../scripts/run_trials.py) | Run a matched set of GAIA tasks, one disposable process per prediction. | [`recorded_answer_mode`](../scripts/run_trials.py#L41) · [`read_inputs`](../scripts/run_trials.py#L81) · [`measures`](../scripts/run_trials.py#L140) · [`frame_audit`](../scripts/run_trials.py#L177) · [`frame_batch`](../scripts/run_trials.py#L223) · [`worker`](../scripts/run_trials.py#L234) · [`launch`](../scripts/run_trials.py#L383) · [`search_conditions`](../scripts/run_trials.py#L477) · [`feature_settings`](../scripts/run_trials.py#L539) · [`check_test_profile`](../scripts/run_trials.py#L553) · [`main`](../scripts/run_trials.py#L582) |
| [`scripts/trial_trace.py`](../scripts/trial_trace.py) | Private, opt-in trial diagnostics. No network calls, telemetry client or benchmark labels. | [`sanitize`](../scripts/trial_trace.py#L30) · [`save_trace`](../scripts/trial_trace.py#L52) |
| [`scripts/score_trials.py`](../scripts/score_trials.py) | Score frozen predictions without calling a model or modifying the input files. | [`model_names`](../scripts/score_trials.py#L36) · [`token_cost`](../scripts/score_trials.py#L43) · [`costs`](../scripts/score_trials.py#L62) · [`references`](../scripts/score_trials.py#L88) · [`read_attempts`](../scripts/score_trials.py#L134) · [`combined_tokens`](../scripts/score_trials.py#L228) · [`summarize`](../scripts/score_trials.py#L233) · [`cell`](../scripts/score_trials.py#L272) · [`write_csv`](../scripts/score_trials.py#L281) · [`paired_results`](../scripts/score_trials.py#L290) · [`markdown`](../scripts/score_trials.py#L319) · [`score`](../scripts/score_trials.py#L413) |
| [`scripts/score_course_experiment.py`](../scripts/score_course_experiment.py) | Seal a complete, traced comparison on the original 20 GAIA course questions. | [`pin`](../scripts/score_course_experiment.py#L30) · [`trace_hashes`](../scripts/score_course_experiment.py#L39) · [`seal`](../scripts/score_course_experiment.py#L59) · [`archive`](../scripts/score_course_experiment.py#L90) · [`score`](../scripts/score_course_experiment.py#L110) |

| Class in this group | Responsibility and methods to follow |
|---|---|
| [`trial_trace.TrialTrace`](../scripts/trial_trace.py#L63) | Record the chronology of a trial, including model calls inside tools. · [`request`](../scripts/trial_trace.py#L87) · [`response`](../scripts/trial_trace.py#L101) · [`bind`](../scripts/trial_trace.py#L130) · [`export`](../scripts/trial_trace.py#L167) |

### Inspecting and exporting

| Python file | Why you open it | Module functions |
|---|---|---|
| [`scripts/draw_workflows.py`](../scripts/draw_workflows.py) | Generate inspectable workflow sources with the real builders and local dot. | [`historical`](../scripts/draw_workflows.py#L12) · [`main`](../scripts/draw_workflows.py#L56) |
| [`scripts/workflow_comparison.py`](../scripts/workflow_comparison.py) | Compare synthetic tasks across two revisions. Run without options for an offline preview. | [`fixture`](../scripts/workflow_comparison.py#L61) · [`launch`](../scripts/workflow_comparison.py#L299) · [`score`](../scripts/workflow_comparison.py#L276) |
| [`scripts/comparison_limits.py`](../scripts/comparison_limits.py) | Reserve a maximum charge before dispatch and reconcile each receipt. | [`Ledger`](../scripts/comparison_limits.py#L77) · [`MeteredTransport`](../scripts/comparison_limits.py#L225) |
| [`scripts/profile_workflow.py`](../scripts/profile_workflow.py) | Measure request payloads from a fixed set of offline LangGraph scenarios. | [`offline`](../scripts/profile_workflow.py#L43) · [`main`](../scripts/profile_workflow.py#L51) |
| [`scripts/question_report.py`](../scripts/question_report.py) | Build a self-contained question explorer for a scored course comparison. | [`check`](../scripts/question_report.py#L33) · [`obj`](../scripts/question_report.py#L38) · [`rows`](../scripts/question_report.py#L42) · [`clean_cell`](../scripts/question_report.py#L47) · [`checked_json`](../scripts/question_report.py#L52) · [`number`](../scripts/question_report.py#L59) · [`near`](../scripts/question_report.py#L65) · [`brief`](../scripts/question_report.py#L80) · [`timeline`](../scripts/question_report.py#L86) · [`pack`](../scripts/question_report.py#L115) · [`collect`](../scripts/question_report.py#L152) · [`build`](../scripts/question_report.py#L229) |
| [`scripts/trace_report.py`](../scripts/trace_report.py) | Build a standalone private dashboard from an experiment, even while trials run. | [`issue_index`](../scripts/trace_report.py#L38) · [`collect`](../scripts/trace_report.py#L150) · [`compare_repeat`](../scripts/trace_report.py#L184) · [`build`](../scripts/trace_report.py#L236) |
| [`scripts/langfuse_trials.py`](../scripts/langfuse_trials.py) | Export a named local experiment to the configured Langfuse project. | [`client_for`](../scripts/langfuse_trials.py#L26) · [`project_id`](../scripts/langfuse_trials.py#L45) · [`request`](../scripts/langfuse_trials.py#L54) · [`compact`](../scripts/langfuse_trials.py#L67) · [`identifier`](../scripts/langfuse_trials.py#L72) · [`attributes`](../scripts/langfuse_trials.py#L76) · [`time_range`](../scripts/langfuse_trials.py#L86) · [`spans`](../scripts/langfuse_trials.py#L91) · [`send`](../scripts/langfuse_trials.py#L172) · [`save`](../scripts/langfuse_trials.py#L184) · [`pages`](../scripts/langfuse_trials.py#L190) · [`verify`](../scripts/langfuse_trials.py#L201) · [`send_scores`](../scripts/langfuse_trials.py#L239) · [`export`](../scripts/langfuse_trials.py#L259) · [`main`](../scripts/langfuse_trials.py#L316) |
| [`scripts/walkthrough.py`](../scripts/walkthrough.py) | Assemble the private, file:// compatible case study and run explorer offline. | [`excerpts`](../scripts/walkthrough.py#L50) · [`graphs`](../scripts/walkthrough.py#L60) · [`history`](../scripts/walkthrough.py#L70) · [`article`](../scripts/walkthrough.py#L95) · [`main`](../scripts/walkthrough.py#L104) |
| [`scripts/local_data.py`](../scripts/local_data.py) | Assemble and verify a local evaluation library from previous runs. Never fetch labels. | [`put`](../scripts/local_data.py#L24) · [`lines`](../scripts/local_data.py#L29) · [`check_lock`](../scripts/local_data.py#L35) · [`stage_questions`](../scripts/local_data.py#L43) · [`index_attempts`](../scripts/local_data.py#L93) · [`build`](../scripts/local_data.py#L131) · [`summarize`](../scripts/local_data.py#L151) · [`main`](../scripts/local_data.py#L171) |
| [`scripts/private_archive.py`](../scripts/private_archive.py) | Transfer the local evaluation library between authorized machines. | [`key_file`](../scripts/private_archive.py#L33) · [`crypt`](../scripts/private_archive.py#L50) · [`build_tar`](../scripts/private_archive.py#L64) · [`unpack`](../scripts/private_archive.py#L80) · [`package`](../scripts/private_archive.py#L105) · [`restore`](../scripts/private_archive.py#L122) · [`main`](../scripts/private_archive.py#L145) |
| [`scripts/submission.py`](../scripts/submission.py) | Offline release preparation. No networking, model calls, login or submission. | [`stage_test`](../scripts/submission.py#L26) · [`prediction`](../scripts/submission.py#L59) · [`export_test`](../scripts/submission.py#L79) · [`git`](../scripts/submission.py#L99) · [`space_header`](../scripts/submission.py#L103) · [`source_zip`](../scripts/submission.py#L118) · [`course`](../scripts/submission.py#L145) · [`main`](../scripts/submission.py#L177) |

## Test map

Use the relevant row to find a worked example of both success and failure. Start by reading the assertion, find the synthetic input, and only then follow the production method. [The shared search fixture](../tests/search_fixture.py) supplies offline search turns. The [development guide](release.md#review-locally) explains the test environment.

| Return to | Behavior | Test modules in `tests/` |
|---|---|---|
| [Lesson 05](#05-give-the-assistant-a-question) | Public interface | [`factory`](../tests/test_factory.py) · [`course`](../tests/test_course.py) · [`basic_agent`](../tests/test_basic_agent.py) |
| [Lesson 04](#04-connect-two-steps) | Basic loop | [`basic_research`](../tests/test_basic_research.py) · [`webpage`](../tests/test_webpage.py) |
| [Lesson 06](#06-what-the-model-sees) | Model settings, valid decisions and recovery | [`project_key`](../tests/test_project_key.py) · [`model_recovery`](../tests/test_model_recovery.py) · [`final_decision_flow`](../tests/test_final_decision_flow.py) · [`llm_io`](../tests/test_llm_io.py) |
| [Lesson 07](#07-make-a-plan) | Plans and allowed actions | [`instruction_authority`](../tests/test_instruction_authority.py) · [`instruction_flows`](../tests/test_instruction_flows.py) · [`action_selection`](../tests/test_action_selection.py) · [`capability_graph`](../tests/test_capability_graph.py) · [`media_planning`](../tests/test_media_planning.py) |
| [Lesson 08](#08-keep-track-of-evidence) | Files, retries and memory | [`store`](../tests/test_store.py) · [`tool_reuse`](../tests/test_tool_reuse.py) · [`retrieval`](../tests/test_retrieval.py) · [`rate_limits`](../tests/test_rate_limits.py) · [`sources`](../tests/test_sources.py) · [`context`](../tests/test_context.py) · [`memory_efficiency`](../tests/test_memory_efficiency.py) · [`adaptive_context`](../tests/test_adaptive_context.py) |
| [Lesson 09](#09-follow-one-incident) | LLM actions and decisions | [`llm_agent`](../tests/test_llm_agent.py) · [`review_recovery`](../tests/test_review_recovery.py) · [`offline_improvements`](../tests/test_offline_improvements.py) |
| [Lesson 10](#10-check-a-whole-month) | Drafts, inputs and execution | [`code_agent`](../tests/test_code_agent.py) · [`hybrid_inputs`](../tests/test_hybrid_inputs.py) · [`calculation`](../tests/test_calculation.py) · [`calculator`](../tests/test_calculator.py) · [`measure`](../tests/test_measure.py) |
| [Lesson 11](#11-run-and-replay-the-code) | Isolation and replay | [`instruction_boundaries`](../tests/test_instruction_boundaries.py) · [`code_replay`](../tests/test_code_replay.py) · [`python_executor`](../tests/test_python_executor.py) · [`workspace`](../tests/test_workspace.py) |
| [Lesson 12](#12-choose-the-right-tool) | Web access and source checks | [`brave`](../tests/test_brave.py) · [`live_search`](../tests/test_live_search.py) · [`search_query_screening`](../tests/test_search_query_screening.py) · [`search_hits`](../tests/test_search_hits.py) · [`integrity`](../tests/test_integrity.py) · [`research_pages`](../tests/test_research_pages.py) · [`page_passages`](../tests/test_page_passages.py) · [`web_research`](../tests/test_web_research.py) · [`wikipedia`](../tests/test_wikipedia.py) |
| [Lesson 12](#12-choose-the-right-tool) | File readers | [`documents`](../tests/test_documents.py) · [`office_documents`](../tests/test_office_documents.py) · [`office_printer_settings`](../tests/test_office_printer_settings.py) |
| [Lesson 12](#12-choose-the-right-tool) | Visual and audio observations | [`media`](../tests/test_media.py) · [`visual_state`](../tests/test_visual_state.py) · [`grid_search`](../tests/test_grid_search.py) · [`captions`](../tests/test_captions.py) · [`metadata`](../tests/test_metadata.py) · [`download_youtube`](../tests/test_download_youtube.py) · [`tracks`](../tests/test_tracks.py) |
| [Lesson 12](#12-choose-the-right-tool) | Video sampling and identity | [`contact_sheets`](../tests/test_contact_sheets.py) · [`frame_data`](../tests/test_frame_data.py) · [`frame_graph`](../tests/test_frame_graph.py) · [`frame_identity`](../tests/test_frame_identity.py) · [`storyboard`](../tests/test_storyboard.py) · [`video_analysis`](../tests/test_video_analysis.py) · [`video_reader`](../tests/test_video_reader.py) · [`video_resume`](../tests/test_video_resume.py) · [`video_sampling`](../tests/test_video_sampling.py) |
| [Lesson 13](#13-check-the-answer) | Evidence and review | [`attribution_repair`](../tests/test_attribution_repair.py) · [`fact_review`](../tests/test_fact_review.py) · [`method_review`](../tests/test_method_review.py) · [`review_snapshots`](../tests/test_review_snapshots.py) · [`ranked_review`](../tests/test_ranked_review.py) · [`review_contracts`](../tests/test_review_contracts.py) · [`selection_audit`](../tests/test_selection_audit.py) · [`count_inventory`](../tests/test_count_inventory.py) |
| [Lesson 13](#13-check-the-answer) | Formatting | [`answer_formatting`](../tests/test_answer_formatting.py) · [`yes_no_answers`](../tests/test_yes_no_answers.py) · [`ordering`](../tests/test_ordering.py) · [`unit_requests`](../tests/test_unit_requests.py) · [`output_paths`](../tests/test_output_paths.py) |
| [Lesson 14](#14-find-the-first-mistake) | Tracing, reports and cost | [`expenses`](../tests/test_expenses.py) · [`langfuse_trials`](../tests/test_langfuse_trials.py) · [`trial_trace`](../tests/test_trial_trace.py) · [`trace_report`](../tests/test_trace_report.py) · [`question_report`](../tests/test_question_report.py) |
| [Lesson 15](#15-measure-results) | Evaluation and packaging | [`app`](../tests/test_app.py) · [`notebook`](../tests/test_notebook.py) · [`evaluate`](../tests/test_evaluate.py) · [`prepare_gaia`](../tests/test_prepare_gaia.py) · [`private_release`](../tests/test_private_release.py) · [`check_native`](../tests/test_check_native.py) · [`trials`](../tests/test_trials.py) · [`compare`](../tests/test_compare.py) · [`score_course_experiment`](../tests/test_score_course_experiment.py) · [`score_trials`](../tests/test_score_trials.py) |

[Start over](#choose-a-path) · [First executable example](#01-was-the-reply-late) · [Final lab](#16-add-a-small-tool) · [Project README](../README.md)
