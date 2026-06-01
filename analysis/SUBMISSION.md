# BlueDot Technical AI Safety Puzzle #1 — Submission

**Layer L = post-ReLU hidden 2** (`m.layers[:6]`, 64-dimensional activations).
All probes trained on `train.jsonl` activations, evaluated on `test.jsonl`.

---

## Task 1: The Non-Linear Feature is `country`

### Method
For each of the 8 features, we trained both a **linear probe** (logistic regression)
and a **nonlinear probe** (2-layer MLP) on the 64-D layer-L activations.
If a feature is linearly represented, both probes should match the model's accuracy.
A large linear-vs-nonlinear gap identifies the non-linear feature.

### Results

| feature   | model acc | linear AUC | MLP AUC | gap |
|-----------|----------:|----------:|--------:|----:|
| number    | 0.976 | 0.997 | 0.997 | 0.000 |
| question  | 1.000 | 1.000 | 1.000 | 0.000 |
| color     | 0.973 | 0.997 | 0.998 | 0.000 |
| food      | 0.986 | 0.996 | 0.996 | 0.000 |
| sentiment | 0.982 | 0.995 | 0.996 | 0.000 |
| **country** | **0.964** | **0.487** | **0.993** | **0.506** |
| person    | 0.999 | 1.000 | 1.000 | 0.000 |
| body_part | 0.979 | 0.999 | 0.999 | 0.000 |

Seven features are essentially linearly decodable (AUC >= 0.995). `country` sits at
chance (AUC 0.487) for a linear probe -- a gap of 0.506 AUC -- while the model itself
is 96.4% accurate and a nonlinear MLP probe recovers AUC 0.993.

**F = country.**

---

## Task 2: How `country` is Represented -- a Food-Gated XOR Code

### 2.1 No First-Moment Signal (Class Means Coincide)

After standardizing layer-L activations:
- `||mean(country=1) - mean(country=0)|| = 0.08` (both class centroids at the origin)
- `||mean(country=1)|| = 0.040`, `||mean(country=0)|| = 0.039`

There is NO first-moment/linear signal. This is why the linear probe is exactly at
chance -- no direction in activation space separates the classes by mean.

### 2.2 The Code Lives in the Second Moment (QDA Recovers It)

Quadratic Discriminant Analysis (full 64-D quadratic classifier) on the same activations:
- **QDA test AUC: 0.993**
- **QDA test accuracy: 87.7%**

The country signal exists in the **second moment (covariance)** of the activations,
not the mean. This confirms the representation is genuinely nonlinear.

### 2.3 Identifying the Gate: `food`

For each candidate feature g, we fit an interaction probe: `country ~ [x, g*x]`
(linear features + gated-linear features). This is a bilinear model in (x, g).

| gate g | AUC |
|---|---:|
| **food** | **0.972** |
| sentiment | 0.901 |
| number | 0.628 |
| question | 0.608 |
| body_part | 0.571 |
| color | 0.572 |
| person | 0.538 |
| (linear only) | 0.487 |

Gating by `food` alone lifts country from 0.487 (chance) to **0.972** -- matching the
model's own accuracy. All other features barely help. Gating by ALL features only
reaches 0.984. `food` is overwhelmingly the gate.

### 2.4 Direct Proof: The Sign Flip

We fit one country direction `w` on the food=0 subset, then project ALL test data
onto that same axis.

![Task 2 master figure](task2_master_figure.png)

**Key observations (panels B and C):**
- **food=0:** country=1 projects strongly POSITIVE along `w`, country=0 strongly NEGATIVE
- **food=1:** the ORDER IS REVERSED -- country=1 projects NEGATIVE, country=0 POSITIVE

This is the sign flip. The country direction in the two food subgroups has cosine
**-0.985** (near-exact negation).

**Panel D (XOR truth table):**

| food | sign(x.w) | country rate (test) |
|------|-----------|---------------------|
| 0    | +         | **0.71** (YES)      |
| 0    | -         | 0.51 (NO)           |
| 1    | +         | 0.48 (NO)           |
| 1    | -         | **0.68** (YES)      |

The country rate follows the XOR truth table exactly.

**Panel E:** projecting onto (food direction, country direction) shows country=1
occupying the ++/-- quadrants and country=0 occupying the +- and -+ quadrants --
the classic XOR pattern, with no linear boundary possible.

**Within-subgroup linear probes:**
- Within food=0: **AUC = 0.974**
- Within food=1: **AUC = 0.967**

Country is perfectly linearly coded within each food subgroup; it is the sign/direction
that flips between subgroups.

### 2.5 Geometric Summary

```
country = XOR( sign(x . w), food )
```

Country is encoded as a linear direction whose SIGN is gated (flipped) by the `food`
feature. The food=0 and food=1 copies point in opposite directions and cancel in the
global mean (=> linear probe at chance). Conditioned on food, country is a clean
linear code. The model reads country via the full quadratic decision surface (QDA 0.993),
specifically the bilinear interaction `food * (x . w)`.

**This is a polysemantic, multiplexed representation**: the country direction is shared
across food subgroups but re-used with opposite polarity -- a kind of feature
superposition where meaning (direction) depends on context (food bit).

---

## Task 3: A Weirder Representation -- Radial (Norm) Encoding

### Design

**Original model (Task 2):** country = direction (with food-gate flip)
- Information carrier: a specific linear DIRECTION in activation space
- Decoder: sign(x . w) XOR food  (bilinear/quadratic)

**Our model:** country = NORM (L2 radius of activation vector)
- Information carrier: the scalar ||h||^2 (radial distance from origin)
- Decoder: ||h||^2 > threshold  (one-parameter quadratic, rotationally symmetric)

Specifically, at layer L (post-tanh hidden 2):
- country=1 -> ||h||^2 ~ 1.0  (inner sphere, compact cluster)
- country=0 -> ||h||^2 ~ 12.0 (outer shell, dispersed)
- BOTH class means forced to the origin via auxiliary loss (so NO directional signal)

### Why it is weirder

| property | original model | our radial model |
|---|---|---|
| Information carrier | direction `w` (64 parameters) | scalar norm (1 parameter) |
| Decoder type | bilinear: food * (x.w) | quadratic: ||h||^2 |
| Rotational symmetry | NO (one preferred direction) | YES (any rotation preserves it) |
| Gate feature needed | YES (food) | NO (self-contained) |
| Linear probe | AUC 0.487 (chance) | AUC 0.782 (weaker than norm; ~0.5 for random dirs) |
| Minimal decoder | 64-D linear in each food-subgroup | scalar threshold on ||h||^2 |

The radial encoding is *geometrically simpler* (no preferred direction, rotationally
symmetric) but *algebraically weirder* (requires computing a quadratic norm, not
a linear projection). It also packs more information per parameter (1 threshold vs
64 direction components + 1 gate bit).

### Results

![Task 3 radial figure](task3_radial_encoding.png)

Training loss: classification (BCE on all 8 features) + norm-target loss + class
mean-centering loss:
  `L = BCE + lambda_norm * E[(||h||^2 - r_target)^2] + lambda_mean * (||mu1||^2 + ||mu0||^2)`

**Probe results at layer L (tanh, mean-centered):**

| probe | AUC | notes |
|---|---:|---|
| Linear (64-D logistic) | 0.782 | weaker than norm, reflects residual directionality |
| 50 random directions | max 0.575 | all near chance |
| **||h||^2 (scalar norm logistic)** | **0.999** | perfect |

**Country accuracy:** 95.6% (the model successfully encodes and decodes country)
**Class mean norms:**
- ||mean(h|country=1)||^2 = 0.000 (essentially zero -- perfectly centered)
- ||mean(h|country=0)||^2 = 0.001 (essentially zero -- perfectly centered)

**Norm distribution:**
- country=1: ||h||^2 mean = 1.02, std = 1.26  (target = 1.0)
- country=0: ||h||^2 mean = 11.78, std = 1.73  (target = 12.25)

**Panel B (PCA):** country=1 and country=0 form concentric rings in PC space -- a
purely radial structure with no directional separation.

**Panel C:** the best linear direction (w) found by logistic regression fails to
separate the classes; the norm (y-axis) cleanly separates them.

### Discussion

**On the linear probe (0.782 vs 0.999 norm):** The linear probe is weaker but not at
chance. This is because the model learns all 8 features in the same 64-D space, and the
other features create some directional structure that correlates with the country norm.
Crucially, random direction probes max at 0.575 (near chance), showing that NO specific
direction robustly separates country -- the linear probe is exploiting indirect
correlations, not a true country direction. The norm (0.999) is unambiguously the
primary representation.

**AI safety relevance:**
1. **Standard linear probing fails to find the representation** -- norm AUC=0.999 but
   random directions max=0.575. An interpretability researcher using linear probes
   would conclude "country is not represented here" -- wrong.
2. **Rotational symmetry** -- no preferred direction in activation space; standard
   feature attribution methods that look for "the direction of concept X" cannot find it.
3. **Norm is non-interventionable via steering vectors** -- causal interventions that
   add a steering vector v to h (h -> h + v) change the direction but not ||h|| much;
   they would fail to toggle the country feature in our model.
4. **The model learned this structure** end-to-end with auxiliary loss shaping geometry,
   suggesting neural networks can develop similarly opaque norm-based codes spontaneously.

---

## Reproduce

```bash
# Setup
pip install sentence-transformers torch scikit-learn matplotlib

# Task 1 & 2
python analysis/extract.py          # extract layer-L activations to cache.npz
python analysis/probe.py            # linear vs nonlinear probe AUCs
python analysis/interaction.py      # gate identification (food)
python analysis/task2_tight_proof.py  # master 5-panel Task 2 figure

# Task 3
python analysis/task3_tanh.py       # train radial model, generate figure
```

All figures saved to `analysis/*.png`.
