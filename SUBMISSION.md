# HW7 submission — Blackjack

## AI-use declaration

Microsoft Copilot (GPT-5) was used to review the code, assist with debugging, and improve the structure and wording of the report. All algorithms, calculations, implementation decisions, testing, and the final presented code were reviewed and completed by me.

## Setup and reproduction

Record dependency versions, installation steps and exact commands for the
paper replay, training and frozen-policy evaluation.

### Dependency Versions

- Python 3.13.15
- Gymnasium 1.4.0
- pandas 3.1.2

### Installation

```bash
pip install gymnasium pandas
```

### Part C: Paper Replay

```bash
py part_c.py
```

Outputs are saved in:

```text
outputs/paper-replay/
```

### Part D: Generate Fixed-Policy Games

```bash
py part_d_generate_games.py
```

Outputs are saved in:

```text
outputs/game-logs/
```

### Part D: Fixed-Policy Evaluation

Model-Based:

```bash
py part_d_model_based.py
```

Monte Carlo:

```bash
py part_d_monte_carlo.py
```

TD(0):

```bash
py part_d_td0.py
```

Outputs are saved in:

```text
outputs/fixed-policy/
```

### Part D: Q-Learning Training

```bash
py part_d_q_learning_train.py
```

Outputs are saved in:

```text
outputs/q-learning/
```

### Part D: Frozen Policy Evaluation

```bash
py part_d_q_learning_evaluate.py
```

Outputs are saved in:

```text
outputs/q-learning/evaluation/
```

## Part A — Count states and actions

Here: Part A-B.pdf
Included:

Blackjack state and action analysis
Durak state and action analysis
Tic-Tac-Toe state and action analysis
Nim state and action analysis
Comparison table

## Part B — Paper calculations

Here: Part A-B.pdf
Included:

Model-Based Learning calculations
Every-Visit Monte Carlo calculations
TD(0) calculations
Q-Learning calculations
Original paper calculations were completed before implementation.

## Part C — Reproduce the calculations

Link the fixed-history replay output in outputs/paper-replay/.

Replay command:python part_c.py

Replay outputs:
``` text
outputs/paper-replay/
├── model_based.txt
├── monte_carlo.txt
├── td0.txt
├── qlearning.txt
└── comparison.csv
```

### Comparison

| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |
|----------|----------|----------|----------:|----------:|----------:|----------|
| Model-Based | V(A) | Sweep 1 | -0.333333 | -0.333333 | 0 | Exact match |
| Model-Based | V(A) | Sweep 2 | -0.333333 | -0.333333 | 0 | Exact match |
| Monte Carlo | V(A) | Final estimate | -0.333333 | -0.333333 | 0 | Exact match |
| TD(0) | V(A) | Pass 1 | -0.080000 | -0.080000 | 0 | Exact match |
| TD(0) | V(B) | Pass 1 | -0.010000 | -0.010000 | 0 | Exact match |
| TD(0) | V(A) | Pass 2 | -0.140030 | -0.140030 | 0 | Exact match |
| TD(0) | V(B) | Pass 2 | -0.018100 | -0.018100 | 0 | Exact match |
| Q-Learning | Q(A, hit) | Pass 1 | -0.080000 | -0.080000 | 0 | Exact match |
| Q-Learning | Q(B, stick) | Pass 1 | -0.010000 | -0.010000 | 0 | Exact match |
| Q-Learning | Q(A, hit) | Pass 2 | -0.139220 | -0.139220 | 0 | Exact match |
| Q-Learning | Q(B, stick) | Pass 2 | -0.018100 | -0.018100 | 0 | Exact match |

All program outputs matched the paper calculations exactly. No discrepancies were observed.

## Part D — Simulated games

### Fixed-policy value estimates

Link the shared logs, checkpoint value tables and visit counts. Explain
missing states and differences among model-based, Monte Carlo and TD estimates.

### Comparison of Selected States (Seed 11, 10,000 Games, Usable Ace = 0)

| State | Visits | Model-Based | Monte Carlo | TD(0) |
|---------|---------:|---------:|---------:|---------:|
| (20,10,0) | 606 | 0.416 | 0.416 | 0.439 |
| (21,10,0) | 316 | 0.889 | 0.889 | 0.715 |
| (18,10,0) | 415 | -0.759 | -0.737 | -0.943 |
| (12,10,0) | 370 | -0.564 | -0.616 | -0.434 |
| (4,1,0) | 2 | -0.698 | -1.000 | -0.088 |
| (4,6,0) | 1 | -0.693 | -1.000 | 0.000 |

### Discussion

Frequently visited states produced similar estimates across all methods. For example, state `(20,10,0)` was visited 606 times and all three methods produced values around 0.42. This suggests that with sufficient experience the estimates become more stable.

For state `(21,10,0)`, Model-Based and Monte Carlo produced nearly identical estimates (0.889), while TD(0) produced a lower value (0.715). This difference is expected because TD(0) uses bootstrapping and updates values incrementally with a fixed learning rate.

The largest differences appeared in rarely visited states. States `(4,1,0)` and `(4,6,0)` were observed only one or two times, resulting in substantial variation between methods. With very limited experience, value estimates are highly sensitive to individual outcomes.

### Conclusion

After 10,000 games, Model-Based evaluation and Monte Carlo produced very similar estimates for frequently visited states. TD(0) generally learned comparable values but sometimes differed because it relies on bootstrap updates. Rarely visited states continued to show larger discrepancies due to insufficient data. Overall, increasing the number of observed games improved estimate stability and reduced variance for commonly visited states.

### Q-learning and Baseline Evaluation

| Training Seed | Policy / Epsilon | Evaluation Seed | Wins | Losses | Draws | Cut-offs | Mean Reward |
|--------------|-----------------|----------------|------:|--------:|------:|----------:|------------:|
| 11 | Baseline | 1011 | 2962 | 6462 | 576 | 0 | -0.3500 |
| 11 | Q-Learning (ε=0.2) | 1011 | 4218 | 4870 | 912 | 0 | -0.0652 |
| 11 | Q-Learning (ε=0.0) | 1011 | 4136 | 4895 | 969 | 0 | -0.0759 |
| 22 | Baseline | 1022 | 2935 | 6481 | 584 | 0 | -0.3546 |
| 22 | Q-Learning (ε=0.2) | 1022 | 4234 | 4893 | 873 | 0 | -0.0659 |
| 22 | Q-Learning (ε=0.0) | 1022 | 4173 | 4918 | 909 | 0 | -0.0745 |
| 33 | Baseline | 1033 | 2950 | 6496 | 554 | 0 | -0.3546 |
| 33 | Q-Learning (ε=0.2) | 1033 | 4084 | 5021 | 895 | 0 | -0.0937 |
| 33 | Q-Learning (ε=0.0) | 1033 | 4216 | 4902 | 882 | 0 | -0.0686 |

### Discussion

Q-learning significantly outperformed the baseline policy for all evaluation seeds. Mean reward improved from about -0.35 for the baseline to approximately -0.07 for the learned policies.

The usable-ace flag affected decisions because it reduced bust risk. Exploration (ε = 0.2) increased state-action coverage and usually produced slightly better performance than ε = 0.0.

Results were consistent across different seeds and showed that the learned policies were robust.

### Conclusion

Q-learning successfully learned a stronger policy than the baseline, achieving higher win rates and better mean rewards across all evaluation seeds.

### Plots and Learned Policies

Outputs saved in `outputs/q-learning/`:

- Training reward curves
- Q-tables
- Greedy hit/stick policy tables
- State-action visit counts
- Evaluation summaries

Results are reported separately for usable-ace and no-usable-ace states.

### Explain Your Results

Model-Based, Monte Carlo, and TD(0) were used for prediction, while Q-learning was used for control.

Terminal states use a continuation value of zero. The usable-ace flag influenced action selection, and exploration (ε = 0.2) improved state-action coverage.

Q-learning clearly improved on the baseline policy, increasing win rates and improving mean reward from about -0.35 to about -0.07.