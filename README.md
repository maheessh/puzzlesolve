# BlueDot Technical AI Safety Puzzle #1 — Solution

> **Prize submission** for the [BlueDot Technical AI Safety Puzzle](https://github.com/SamDower/bluedot-tais-puzzle).  
> Layer L = post-ReLU hidden 2 (`m.layers[:6]`, 64-dimensional activations).

---

## 🏆 Results at a Glance

| Task | Finding |
|------|---------|
| **Task 1** | Non-linear feature = **`country`** (linear probe AUC **0.487** vs MLP **0.993**) |
| **Task 2** | Encoded as **food-gated XOR**: `country = XOR(sign(x·w), food)` |
| **Task 3** | Trained a **radial (norm) encoding**: country=1 on inner sphere, country=0 on outer shell |

---

## Task 1 — The Non-Linear Feature is `country`

We trained a **linear probe** (logistic regression) and a **nonlinear probe** (2-layer MLP) on the 64-D layer-L activations for each of the 8 features.

| feature | model acc | linear AUC | MLP AUC | **gap** |
|---------|----------:|----------:|--------:|--------:|
| number | 0.976 | 0.997 | 0.997 | 0.000 |
| question | 1.000 | 1.000 | 1.000 | 0.000 |
| color | 0.973 | 0.997 | 0.998 | 0.000 |
| food | 0.986 | 0.996 | 0.996 | 0.000 |
| sentiment | 0.982 | 0.995 | 0.996 | 0.000 |
| **country** | **0.964** | **0.487** | **0.993** | **0.506** |
| person | 0.999 | 1.000 | 1.000 | 0.000 |
| body_part | 0.979 | 0.999 | 0.999 | 0.000 |

Seven features are linearly decodable (AUC ≥ 0.995). **`country` sits at chance (0.487) for a linear probe** — a 0.506 AUC gap — while the model itself is 96.4% accurate and a nonlinear probe recovers 0.993.

**→ F = `country`**

---

## Task 2 — How `country` is Represented

### The Structure: `country = XOR(sign(x · w), food)`

**Step 1 — Class means coincide (no first-moment code):**
- `‖mean(country=1) − mean(country=0)‖ = 0.08` (both centroids at the origin)
- No direction in activation space separates the classes by mean → linear probe at chance

**Step 2 — Quadratic code (QDA recovers it):**
- QDA test AUC: **0.993** → the signal lives in the second moment (covariance)

**Step 3 — Gate identification (food):**
- Fitting `country ~ [x, g·x]` for each candidate gate g:

| gate | AUC |
|------|----:|
| **food** | **0.972** |
| sentiment | 0.901 |
| number | 0.628 |
| (linear only) | 0.487 |

Gating by `food` alone lifts country from chance (0.487) to **0.972** — matching the model's accuracy. All other features barely help. **→ `food` is the gate.**

### Master Evidence Figure

![Task 2 master figure](analysis/task2_master_figure.png)

**Reading the figure:**
- **A** — Bar chart: country alone is at chance; all others ≥ 0.97
- **B** — food=0 subgroup: country=1 is on the **positive** side of direction `w`
- **C** — food=1 subgroup: **REVERSED** — country=1 is now on the **negative** side (sign flip!)
- **D** — XOR truth table heatmap: country rate follows the XOR pattern exactly
- **E** — 2D scatter in (food direction, country direction) space: country=1 occupies the (+,+) and (−,−) quadrants — no linear boundary possible

**Cosine of country direction between food subgroups:**
```
cos(w_food=0 , w_food=1) = −0.985   (near-exact negation)
```

**Within-subgroup linear probes:**
- food=0: AUC = **0.974**
- food=1: AUC = **0.967**

### Sign-Flip Visualization

![Sign flip: direction w reverses with food](analysis/food_gated_country.png)

The same axis `w` (fit on food=0 data) is projected for both subgroups. Left panel: country=1 strongly positive. Right panel: country=1 strongly **negative** — the polarity of the country direction is gated by the food bit.

### XOR Structure in 2D

![XOR structure scatter](analysis/xor_structure.png)

Projecting onto the food direction (x-axis) and the country direction (y-axis) reveals the classic XOR pattern: country=1 (blue) in the (++, −−) quadrants, country=0 (red) in the (+−, −+) quadrants.

### Summary

```
country = XOR( sign(x · w) , food )
```

Country is encoded as a **linear direction whose sign is gated (flipped) by the `food` feature**. The two copies (food=0 and food=1) point in opposite directions and cancel globally (linear → chance), but conditioning on food makes country a clean linear code. This is a **multiplexed, polysemantic representation**: the same direction is re-used with opposite polarity in each food context.

---

## Task 3 — A Weirder Representation: Radial (Norm) Encoding

### Design

| property | original model | our radial model |
|----------|---------------|-----------------|
| Information carrier | direction `w` (64 parameters) | scalar norm ‖h‖² (1 parameter) |
| Decoder | `food · sign(x·w)` (bilinear) | `‖h‖² > τ` (quadratic, rotationally symmetric) |
| Preferred direction? | YES (one specific axis) | NO (rotationally symmetric) |
| Gate feature needed? | YES (food) | NO (self-contained) |
| Steering-vector interventions | would toggle country | would NOT (norm unchanged) |

At layer L (tanh activations, mean-centered per class):
- **country=1 → ‖h‖² ≈ 1.0** (inner sphere)
- **country=0 → ‖h‖² ≈ 11.8** (outer shell)
- Both class means forced to the origin: ‖μ₁‖² = 0.000, ‖μ₀‖² = 0.001

### Results

![Task 3 radial encoding](analysis/task3_radial_encoding.png)

**Reading the figure:**
- **A** — Norm histogram: country=1 (blue) concentrates near ‖h‖² ≈ 1, country=0 (red) near ‖h‖² ≈ 12 — clean separation
- **B** — PCA of layer-L activations: **concentric rings** with no directional separation
- **C** — Best linear direction (x-axis) fails; norm (y-axis) cleanly separates

### Probe Results

| probe | AUC |
|-------|----:|
| Linear (64-D logistic) | 0.782 |
| 50 random directions (max) | 0.575 |
| **‖h‖² (scalar norm logistic)** | **0.999** |

- **Country accuracy: 95.6%** (the model is accurate)
- Class means: ‖μ₁‖² = 0.000, ‖μ₀‖² = 0.001 (essentially at the origin)

The linear probe at 0.782 reflects residual directionality from learning 7 other features in the same 64-D space. Random directions max at 0.575 — no specific direction robustly separates country. **The norm (0.999) is unambiguously the primary carrier.**

### AI Safety Implications

1. **Linear probing fails silently** — an interpretability researcher using standard linear probes would conclude "country is not represented here", missing the norm-based code entirely
2. **No interpretable direction** — there is no "country direction" in activation space; feature attribution methods that rely on this concept cannot find it
3. **Steering vector interventions would fail** — adding a vector `v` to `h` changes direction but barely changes `‖h‖²`; it cannot toggle the country feature
4. **Models can learn this spontaneously** — we induced this with an auxiliary loss, but it raises the question of whether norm-based codes emerge naturally in large models

### Training Loss

```
L = BCE(all 8 features) 
  + λ_norm · E[(‖h‖² − r_target)²]          # push toward target radius
  + λ_mean · (‖μ₁‖² + ‖μ₀‖²)               # force both class means to origin
```

Using a **tanh** activation at layer L (vs ReLU in the original) to allow symmetric, zero-mean distributions on each class.

---

## Reproduce

```bash
# Install
pip install sentence-transformers torch scikit-learn matplotlib

# Task 1 & 2: Extract activations, run probes, generate figures
python analysis/extract.py            # cache embeddings + layer activations
python analysis/probe.py              # linear vs nonlinear probe per feature
python analysis/interaction.py        # gate identification (food)
python analysis/task2_tight_proof.py  # 5-panel Task 2 master figure

# Task 3: Train radial model and generate figure
python analysis/task3_tanh.py         # train radial model (400 epochs)
```

All figures saved to `analysis/*.png`.

---

## Repository Structure

```
.
├── model.pt                    # Original puzzle model weights
├── feature_names.json          # Feature index mapping
├── data/
│   ├── train.jsonl             # 7000 training examples
│   └── test.jsonl              # 1500 test examples
└── analysis/
    ├── extract.py              # Extract layer-L activations to cache.npz
    ├── probe.py                # Linear vs nonlinear probes (Task 1)
    ├── interaction.py          # Gate identification (Task 2)
    ├── task2_tight_proof.py    # Master Task 2 figure
    ├── task3_tanh.py           # Task 3: radial norm encoding
    ├── SUBMISSION.md           # Full write-up
    ├── task2_master_figure.png # ← KEY FIGURE: Task 2 proof
    ├── task3_radial_encoding.png  # ← KEY FIGURE: Task 3
    ├── food_gated_country.png  # Sign-flip visualization
    └── xor_structure.png       # 2D XOR scatter
```
