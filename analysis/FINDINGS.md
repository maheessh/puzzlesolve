# BlueDot Puzzle #1 — Findings

**Layer L = post-ReLU of hidden 2** (`m.layers[:6]`, 64-dim activations). All probes
trained on `train.jsonl` activations, evaluated on held-out `test.jsonl`.

## Task 1 — The non-linear feature is `country`

Per-feature linear vs. nonlinear probe on the layer-L activations (`analysis/probe.py`):

| feature   | model acc | **linear AUC** | MLP AUC | gap |
|-----------|----------:|---------------:|--------:|----:|
| number    | 0.976 | 0.997 | 0.997 | 0.00 |
| question  | 1.000 | 1.000 | 1.000 | 0.00 |
| color     | 0.973 | 0.997 | 0.998 | 0.00 |
| food      | 0.986 | 0.996 | 0.996 | 0.00 |
| sentiment | 0.982 | 0.995 | 0.996 | 0.00 |
| **country** | **0.964** | **0.487** | **0.993** | **0.51** |
| person    | 0.999 | 1.000 | 1.000 | 0.00 |
| body_part | 0.979 | 0.999 | 0.999 | 0.00 |

Seven features are perfectly linearly decodable (AUC ≥ 0.995). **`country` is at
chance for a linear probe (AUC 0.487)** yet the model itself is 96.4% accurate and a
nonlinear probe recovers AUC 0.993. → **F = country.**

## Task 2 — How `country` is represented: a `food`-gated linear direction (XOR-like)

**Step 1: the signal is in the second moment, not the mean.**
The class centroids coincide: `||mean(country=1) − mean(country=0)|| ≈ 0.08` in
standardized space (both ≈ origin). So no linear (first-moment) direction can
separate the classes — exactly why the linear probe sits at chance. A quadratic
probe / QDA recovers it (AUC 0.992–0.993), so the code is genuinely degree-2.

**Step 2: the degree-2 term is an interaction with `food`.**
Fitting `country ~ [x, g·x]` (linear + one gated-linear term) for each candidate
gate g (`analysis/interaction.py`):

| gate g | AUC | | gate g | AUC |
|---|---:|---|---|---:|
| **food** | **0.972** | | number | 0.628 |
| sentiment | 0.901 | | question | 0.608 |
| color | 0.572 | | person | 0.538 |
| body_part | 0.571 | | (linear only) | 0.487 |

Gating by `food` alone lifts country from chance (0.487) to 0.972 — matching the
model's own accuracy. Gating by *all* features together adds almost nothing (0.984).
**`food` is the gate.**

**Step 3: direct visualization of the sign flip** (`analysis/figure.py`,
`food_gated_country.png`). Fit one country axis `w` on the food=0 subset, then project
*both* food subgroups onto that same `w`:
- **food=0:** country=1 and country=0 are cleanly separated along `w`.
- **food=1:** along the *same* `w`, the two classes separate again **but on the
  opposite side** — the order is flipped.

The country direction fit within food=0 vs within food=1 has cosine **−0.985**
(≈ exact negation). Within-subgroup linear probes hit AUC **0.974 (food=0)** and
**0.967 (food=1)**.

### The structure, stated plainly
`country` is encoded as a linear direction whose **sign/meaning is multiplied by the
`food` bit** — a multiplicative (XOR-like) interaction `≈ food_sign · (x·w)`.
Because the food=0 and food=1 copies point in opposite directions, they cancel in the
global mean (linear probe → chance), but conditioning on `food` makes `country`
cleanly linear. This is why it reads out as a quadratic/second-moment code (QDA 0.993)
rather than a single direction.

## Reproduce
```
python analysis/extract.py       # cache embeddings + layer activations
python analysis/probe.py         # Task 1: linear vs nonlinear per feature
python analysis/interaction.py   # Task 2: identify the gate (food)
python analysis/figure.py        # Task 2: sign-flip figure
```
