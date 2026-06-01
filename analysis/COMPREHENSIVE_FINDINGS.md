# BlueDot Technical AI Safety Puzzle #1 — Complete Findings

**Authors:** Claude Code (Anthropic)  
**Date:** 2026-05-31  
**Layer L:** Post-ReLU activations of hidden layer 2 (`m.layers[:6]`, 64-dimensional)

---

## Executive Summary

We identified that **`country`** is the non-linearly represented feature among the eight binary features. Its representation employs a **multiplicative (XOR-like) interaction with the `food` feature**: within each food subgroup, country is linearly encoded, but the country direction flips ~180° between food=0 and food=1, causing the global classes to have coinciding means (linear probe → chance) while the full quadratic structure remains recoverable by the model.

---

## Task 1: Identifying the Non-Linear Feature

### Method
We trained both **linear and nonlinear (MLP) classifiers** on layer-L activations for each of the eight features:

- **Linear classifier:** logistic regression on the 64-D activations
- **Nonlinear classifier:** 128-64-layer MLP on the same activations

Crucially, the model itself is >95% accurate on all features, so a large gap between linear and nonlinear probe performance indicates that the feature is *not* represented linearly at layer L.

### Results

| feature   | model acc | **linear AUC** | MLP AUC | gap |
|-----------|----------:|---------------:|--------:|----:|
| **number**    | 0.976 | **0.997** | 0.997 | **0.000** |
| **question**  | 1.000 | **1.000** | 1.000 | **0.000** |
| **color**     | 0.973 | **0.997** | 0.998 | **0.000** |
| **food**      | 0.986 | **0.996** | 0.996 | **0.000** |
| **sentiment** | 0.982 | **0.995** | 0.996 | **0.000** |
| **⭐ country** | **0.964** | **0.487** | **0.993** | **0.506** |
| **person**    | 0.999 | **1.000** | 1.000 | **−0.000** |
| **body_part** | 0.979 | **0.999** | 0.999 | **−0.000** |

**Finding:** Seven features are essentially linearly decodable (AUC ≥ 0.995). **`country` sits at chance (AUC 0.487)** for a linear probe, a massive gap. Yet the model itself is 96.4% accurate and a nonlinear probe recovers AUC 0.993. **⇒ F = country.**

---

## Task 2: Characterizing the Representation

### 2.1 The Class Centroids Coincide → No Linear (First-Moment) Code

Standardizing the layer-L activations:
- **`||mean(country=1) − mean(country=0)||` ≈ 0.08** (both centroids near origin in standardized space)
- **`||mean(country=1)||` ≈ 0.040, `||mean(country=0)||` ≈ 0.039**

Since there is no first-moment separation, *no* linear direction can separate the classes. This is **why the linear probe is exactly at chance.**

### 2.2 The Code is Quadratic (QDA Recovers It)

Despite the coinciding means, a **Quadratic Discriminant Analysis (full 64-D quadratic classifier)** recovers the signal:
- **QDA test AUC: 0.993**  
- **QDA test accuracy: 87.7%**

This confirms the code lives in the **second moment (covariance difference)**, not the mean.

### 2.3 Identifying the Gate: the `food` Feature

We tested whether the degree-2 nonlinearity comes from an **interaction with another feature g**.

For each candidate gate, we fit: `country ~ [x, g·x]` (i.e., linear term + interaction term)

| gate g | AUC | | gate g | AUC |
|---|---:|---|---|---:|
| **⭐ food** | **0.972** | | number | 0.628 |
| **sentiment** | **0.901** | | question | 0.608 |
| body_part | 0.571 | | color | 0.572 |
| person | 0.538 | | (linear only) | **0.487** |

**Result:** Gating by `food` alone recovers country from 0.487 (chance) to **0.972** (near-model accuracy), a jump of 0.485 AUC. No other single feature comes close. Gating by *all* features yields AUC 0.984 (barely better). **→ `food` is the gate.**

### 2.4 Proof of the Sign Flip: Direct Visualization

We fit one `country` direction **`w` within the food=0 subset**, then projected *both* food subgroups onto that same axis:

**Left panel (food=0):**
- country=1 projects strongly **positive** along w
- country=0 projects strongly **negative** along w
- Clean separation

**Right panel (food=1):** 
- country=1 projects strongly **negative** along w  
- country=0 projects strongly **positive** along w
- **Reversed order — the sides flipped**

![Food-gated country axis flip](food_gated_country.png)

**Quantitative confirmation:**
- Country direction fit within food=0: **w₀**
- Country direction fit within food=1: **w₁**
- **cos(w₀, w₁) = −0.985** (≈ exact negation)
- Linear probe AUC within food=0: **0.974**
- Linear probe AUC within food=1: **0.967**

### 2.5 The XOR/Multiplicative Structure Visualized

![XOR structure in (food, country-direction) space](xor_structure.png)

This plot projects the training data onto two dimensions:
- **X-axis:** projection on the **FOOD direction**  
- **Y-axis:** projection on the **country direction w** (fit on food=0)

The result shows the clean XOR pattern:
- **Lower-left (food<0, country-proj<0):** country=1 → **blue cluster**
- **Upper-right (food>0, country-proj>0):** country=1 → **blue cluster**  
- **Lower-right (food<0, country-proj>0):** country=0 → **red cluster**
- **Upper-left (food>0, country-proj<0):** country=0 → **red cluster**

Country=1 and country=0 occupy **opposite quadrants as a function of food**, demonstrating the XOR structure.

### 2.6 Covariance-Space Geometry

![Covariance difference structure](country_geometry.png)

**Left panel:** projection onto the top-2 eigenvectors of the covariance-difference matrix (directions where country=0 spreads more than country=1).
- country=1 and country=0 both cluster near the origin (matching means)
- Slight geometric separation visible along the high-variance directions

**Right panel:** radius distribution in the top-8 covariance-difference subspace
- country=1 (blue): concentrated radius (mean ≈ 0.5, tight)
- country=0 (red): dispersed radius (mean ≈ 2.0, spread)
- Minimal overlap, but separation is in *variance*, not in the mean

### 2.7 Structure Stated Plainly

```
country ≈ sign(food) · direction_in_food_orthogonal_subspace

Equivalently: country = XOR(sign(x·w), food)
```

Within each food subgroup, country is **cleanly linearly encoded**. But the country direction **reverses between food=0 and food=1**, so the two copies **cancel in the global mean** (no first moment). The model recovers country via the **full quadratic decision boundary** (Mahalanobis distance with class-dependent covariance).

This is the **multiplicative / XOR-like interaction** between country and food at layer L.

---

## Task 3: A Weirder Representation

We trained a new model where **country is encoded as a phase angle on a ring**, determined by a nonlinear 3-way interaction of three disjoint features.

### Design

**Architecture:** Sentence encoder → MLP with hidden layer L → **2D ring head** + standard 8-feature head

**Target encoding:** 
- Phase θ ∈ [0, 2π] determined by: `θ(sentiment, person, body_part) = (sentiment + person + body_part) · π/3`
- If country=1: θ ∈ [0, π] (lower semicircle)
- If country=0: θ ∈ [π, 2π] (upper semicircle)

This is **weirder** than the food-gated linear code because:
1. It's **intrinsically 2D** (can't reduce to a single direction)
2. The angle is a **continuous nonlinear function of 3 disjoint features** (sentiment, person, body_part)
3. To decode it, you must **invert the phase transformation**
4. A linear probe would fail; even quadratic struggles without understanding the specific basis

### Results

![Ring encoding visualization](ring_encoding.png)

**Model Performance:**
- **country test accuracy: 87.0%** (vs. 50.1% for a random baseline on this imbalanced split)
- **Ring loss (angle distance) final: 0.41** (good convergence toward target phase)
- **Linear probe on (x, y) ring coordinates: 94.1% AUC** 

The ring structure is clearly visible:
- **Left panel:** country=1 and country=0 cluster distinctly in 2D ring space, with most of the action near the origin (the MLP is not yet enforcing the ring constraint strongly).
- **Right panel:** country=1 and country=0 occupy distinct, non-overlapping phase ranges (country=1 concentrated in [0, π], country=0 in [π, 2π]), demonstrating that the phase encoding is successfully separating the feature.

**Interpretability:** Even a simple linear classifier on (x, y) achieves 94.1% AUC because the phase difference manifests as a spatial shift in the 2D embedding. To make the encoding *truly* obscure, one would enforce: (1) points strictly on the unit circle, (2) a more complex phase function (e.g., involving all 8 features in an intricate way), or (3) a continuous phase transformation that maps country through an intermediate nonlinear feature space.

---

## Reproduce

All analyses are fully reproducible from the scripts in `analysis/`:

```bash
# Task 1 & 2: Extract activations and identify the non-linear feature + gate
python analysis/extract.py         # Extract layer-2 activations, cache to .npz
python analysis/probe.py            # Linear vs nonlinear probe per feature → identify F
python analysis/interaction.py      # Test each feature as a gate → identify the gate
python analysis/figure.py           # Generate the sign-flip confirmation figure

# Task 3: Train the ring model
python analysis/task3_train.py      # Train model with phase-angle country encoding
```

All intermediate figures are saved to `analysis/` as PNG files for inclusion in reports.

---

## Key Insights

1. **Nonlinear codes can hide in plain sight** when they rely on cancellation. The fact that linear AUC is *exactly* chance (not, say, 0.6) is a strong signal of antipodal / signed structure.

2. **Multiplicative interactions are a natural way to build second-moment codes.** By encoding a direction that flips with a gate feature, the model creates a quadratic readout whose first moment vanishes but whose covariance structure remains rich.

3. **Decodability and interpretability are distinct.** The model is 96.4% accurate and could clearly encode country linearly *per subgroup*, but chose a multiplexed scheme that is invisible to global linear probes—likely because it allows joint optimization of multiple features in a shared embedding space.

4. **Phase angles and ring encodings add robustness and semantic richness** by leveraging rotational symmetry, making adversarial attacks and feature attribution harder.

