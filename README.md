# Job Scheduler (Reinforcement Learning)

A resource-constrained task scheduler using **Afterstate TD($\lambda$)** reinforcement learning with a two-layer neural network state-value approximator $V(s')$.

## How the Algorithm Works

The solver frames the **Resource-Constrained Project Scheduling Problem (RCPSP)** as an iterative-repair reinforcement learning task: instead of building a schedule from scratch, the agent starts from a precedence-valid (but resource-violating) schedule and learns which task shifts produce the highest-value resulting schedules (lowest final makespan/cost).

### 1. Initial State & Expanded Repair Actions
1. **Precedence-only baseline:** At the start of each episode, the solver builds a sparse precedence DAG, verifies acyclicity via Kahn's topological sort, computes bitset transitive reachability, and schedules every task at its earliest precedence-feasible start time, ignoring resource capacities.
2. **Conflict detection:** At each step, the solver locates the earliest time unit where any resource exceeds capacity and collects all active tasks consuming an over-allocated resource there.
3. **Candidate shift moves:** For each conflicting task, up to four classes of deduplicated candidate moves are generated:
   - **Earliest feasible backward shift** — nearest earlier resource-feasible slot respecting all predecessors.
   - **Earliest feasible forward shift** — nearest later resource-feasible slot (excluding the task's transitive successors, which are rescheduled).
   - **Second distinct forward gap** — next resource-feasible slot past the first open forward window.
   - **Shift past conflicting peers** — placing the task immediately after the finish time of up to three earliest-finishing peers active at the conflict tick.
4. **Transition:** Shifting the selected task updates its start time, reschedules its transitive successors in topological order to their earliest feasible times, and compacts any completely idle time gaps in $O(N + T)$. The episode terminates once no resource violations remain (or `--maxsteps` is reached).

### 2. Incremental Afterstate Lookahead $V(s')$ & Neural Network
Because `move_task()` and slack compaction are deterministic, the solver evaluates every candidate move via **exact incremental afterstate lookahead**:

- Only tasks whose start times actually change are delta-applied to the reusable resource-usage profile and bitsets (and undone afterward in reverse order), computing exact post-compaction schedule features without running full scans or `delete_slack()` per candidate.
- Each state $s$ is represented by a **12-dimensional normalized feature vector** (plus bias):
  1. Mean, variance, and total ratio of normalized free resource capacity (`x[0..2]`).
  2. Fraction of violated ticks, normalized earliest-violation position, and normalized schedule cost (`x[3..5]`).
  3. Makespan expansion ratio relative to the precedence-only lower bound (`x[6]`).
  4. Violation span across the schedule, mean overload severity per violated `(tick, resource)`, fraction of overloaded `(tick, resource)` cells, normalized total excess demand, and earliest-conflict severity (`x[7..11]`).

A two-layer feedforward network (**12 inputs + bias → 30 sigmoid hidden units + bias → 1 linear output**) estimates $V(s)$, the expected future return from state $s$. Terminal (conflict-free) afterstates are scored directly with their exact terminal reward $-\text{Cost}(s')$.

### 3. Rewards & Afterstate TD($\lambda$) Training
- **Reward signal:** Each intermediate (still infeasible) step receives a small penalty of `-0.001`. Reaching a valid, conflict-free schedule ends the episode with terminal reward `-Cost`, where `Cost` is the schedule's total resource-usage metric divided by the initial schedule's usage (proportional to makespan for valid schedules). Maximizing cumulative reward therefore minimizes final makespan and repair steps.
- **Exploration vs. exploitation:** In `--train` mode, the agent uses $\varepsilon$-greedy action selection with random probability `beta1`, annealed by `delta1` each step down to `0.05`. In `--test` mode, exploration is disabled (`beta1 = 0`) and the agent follows the learned greedy policy deterministically.
- **Off-policy TD($\lambda$) with eligibility traces:** At each step, all candidate afterstates $s'_a$ are scored once:

```math
V^*(s_t) = \max_{a \in A(s_t)} \begin{cases}
-\text{Cost}(s'_a) & \text{if } s'_a \text{ is conflict-free} \\
-0.001 + \gamma V(s'_a) & \text{otherwise}
\end{cases}
```

The temporal-difference error $\delta_t = V^*(s_t) - V(s_t)$ (clipped to `[-1, 1]`) updates the network along decaying eligibility traces ($\gamma \lambda$) with learning rates `--alpha` (hidden layer) and `--beta` (output layer). Following Watkins's off-policy cutoff, eligibility traces are reset at the start of every episode and whenever an exploratory (non-greedy) move is selected.

## Building

```bash
make
```

To clean build artifacts:

```bash
make clean
```

## Quick Start

### 1. Train the neural network and save weights

```bash
./jobscheduler --train --maxep 2000 --maxsteps 5000 --save weights.txt -f examples/example.txt
```

Add `--stats` to print per-epoch cost, SSE, and step counts at the end of training.

### 2. Test the trained network

```bash
./jobscheduler --test --load weights.txt --maxep 1 --best --text --graph -f examples/example_small.txt
```

In `--test` mode, the scheduler follows the deterministic greedy policy (no random exploration or weight updates), so `--maxep 1` is sufficient for a given input file.

### 3. Export schedule charts (PlantUML & Gnuplot)

```bash
./jobscheduler --test --load weights.txt --maxep 1 \
  --export-puml schedule.puml \
  --export-gnuplot schedule.gp \
  -f examples/example_small.txt
```

Render the exported files to images:

```bash
# PlantUML (Gantt chart with precedence dependency arrows)
plantuml -tsvg schedule.puml

# Gnuplot (Gantt chart + dependency arrows + resource utilization panel -> schedule.svg)
gnuplot schedule.gp
```

## Command-Line Options

Long options accept either double-dash (`--option`) or single-dash (`-option`) syntax. Run `./jobscheduler --help` to display built-in usage details.

### Input / Model I/O
| Option | Description |
| --- | --- |
| `-f`, `--file <file>` | Input scheduling problem file (required) |
| `--load <file>` | Load neural network weights from file |
| `--save <file>` | Save neural network weights to file after run |
| `--export-puml <file>` | Export best/final schedule as PlantUML Gantt (`.puml`) |
| `--export-gnuplot <file>` | Export best/final schedule as self-contained Gnuplot script (`.gp`) |

### Execution Modes
| Option | Description |
| --- | --- |
| `--train` | Training mode (updates weights with $\varepsilon$-greedy exploration) |
| `--test` | Testing mode (deterministic greedy policy, no weight updates) |

### Algorithm Parameters
| Option | Default | Description |
| --- | --- | --- |
| `--maxep <int>` | `2000` | Number of episodes/epochs |
| `--maxsteps <int>` | `5000` | Maximum steps per episode |
| `--alpha <float>` | `0.01` | Hidden layer learning rate |
| `--beta <float>` | `0.01` | Output layer learning rate |
| `--gamma <float>` | `1.0` | Discount factor |
| `--lambda <float>` | `0.86` | Eligibility trace decay |
| `--beta1 <float>` | `1.0` | Initial random action probability |
| `--delta1 <float>` | `0.0004` | Per-step `beta1` decay decrement |

### Output & Display
| Option | Description |
| --- | --- |
| `--text` | Show schedule as a task start/duration table |
| `--graph` | Show an ASCII Gantt chart of the schedule |
| `--action` | Display the schedule after each shift action |
| `--best` | Display the final schedule when an episode finishes |
| `--info` | Display the time-constraint matrix before running |
| `--stats` | Display per-epoch cost, SSE, and step statistics |
| `-v`, `--verbose` | Enable verbose diagnostic output (constraints and violation lists) |
| `-h`, `--help` | Show help message and exit |

## Input File Format

See [`examples/example.txt`](examples/example.txt) for a sample instance (blank lines and `#` comments are ignored):

1. Header line: `<Ntasks> <Nres>`
2. Next `Ntasks` non-empty lines (one per task `i = 0 .. Ntasks-1`): `<duration> [pred_1 pred_2 ...]` where each `pred_k` is a 0-based index of a task that must finish before task `i` can start (omit predecessors if task `i` has none).
3. Next `Nres` non-empty lines (one per resource `r = 0 .. Nres-1`): `<capacity> <demand[r][0]> ... <demand[r][Ntasks-1]>`.
