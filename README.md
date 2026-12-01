# 🧠 ESODA-FNN — Evolving Self-Organizing Direction-Aware Fuzzy Neural Network

**Automatic architecture selection · Evolving fuzzy rules · Interpretable online learning**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB) ![Version](https://img.shields.io/badge/Version-0.1.0-138577) [![Paper](https://img.shields.io/badge/Applied%20Soft%20Computing-2021-00629B)](https://doi.org/10.1016/j.asoc.2021.107829) ![Streamlit](https://img.shields.io/badge/Playground-Streamlit-FF4B4B)

Welcome! This repository presents an **educational Python reconstruction** of ESODA-FNN, an evolving neuro-fuzzy classifier that selects a logical neuron and an output activation from data, discovers fuzzy rules through SODA, regularizes the initial structure through Bolasso, and adapts its parameters recursively.

> **Published paper:** Paulo Vitor de Campos Souza, Edwin Lughofer, Augusto Junio Guimaraes. *An interpretable evolving fuzzy neural network based on self-organized direction-aware data partitioning and fuzzy logic neurons*. Applied Soft Computing, 112 (2021), 107829.  
> 📄 **[Read the original paper](https://doi.org/10.1016/j.asoc.2021.107829)** · Open access.

**Scientific scope:** this release illustrates the algorithm on reproducible synthetic streams. It does not reproduce the original experimental tables or claim numerical equivalence with the historical MATLAB framework. See [method and reconstruction boundaries](docs/METHOD.md).

---

## 🚀 Quick Start

From the extracted repository directory (or after cloning the published repository):

```bash
python -m pip install -r requirements.txt
python demo.py --dataset rings --out results/rings
```

Launch the interactive playground:

```bash
python -m pip install -r requirements-playground.txt
python -m streamlit run app.py
```

---

## 📂 Repository Structure

```text
ESODA-FNN/
├── esoda_fnn.py                  # Main online binary classifier
├── soda.py                       # Unweighted evolving SODA and DA-plane statistics
├── operators.py                  # AND, OR, UNI and NULL neurons
├── activations.py                # Six output activations and decision conventions
├── learning.py                   # Lasso-LARS / Bolasso, pseudoinverse and RLS
├── interpretability.py           # Gaussian intersection and rule change
├── demo.py                       # Seeded synthetic streams and experiment runner
├── plots.py                      # Architecture and interpretability visualizations
├── app.py                        # Interactive Streamlit playground
├── docs/
│   └── METHOD.md                 # Equation map, implementation choices and limitations
├── tests/
│   └── test_core.py              # Numerical and behavioral tests
├── example_output/
│   ├── rings/                    # Concentric rings experiment
│   ├── corners/                  # XOR-like corner experiment
│   ├── moons/                    # Two crescent-shaped classes
│   └── summary.csv               # All main runs and additional audit configurations
├── requirements.txt              # Core dependencies
├── requirements-playground.txt   # Optional application dependencies
├── CITATION.cff                  # Citation metadata
├── .gitignore
└── README.md
```

## 🧩 How ESODA-FNN Works

The architecture follows the three-layer organization in Figure 2 and the training flow in Figure 4 of the original article.

```mermaid
flowchart TD
    A[Initial labeled data] --> B[Unweighted SODA]
    B --> C[Gaussian membership functions]
    C --> D[4 candidate logical neuron types]
    E[6 candidate output activations] --> F[Stochastic architecture selection]
    D --> F
    F --> G[Offline Bolasso consensus]
    G --> H[Pseudoinverse consequent learning]
    H --> I[Selected ESODA-FNN architecture]
    J[New unlabeled sample] --> I
    I --> K[Prediction and local explanation]
    K --> L[Reveal target]
    L --> M[Evolve SODA and update RLS]
    M --> I
    M --> N[Rule change and lifecycle diagnostics]
```

The four logical neuron types are **AND, OR, UNI (uninorm) and NULL (nullnorm)**. The six output activations are linear, sigmoid, RAF, ReLU, Leaky ReLU, and ELU. This gives 24 potential pairs. The default samples 20 pairs with replacement; only sampled pairs are eligible. The architecture is selected during warm-up, then held fixed during stream learning. Newly created clouds can introduce new neurons of the selected type.

## 🎲 Architecture selection

![Architecture search matrix](example_output/rings/architecture_grid.png)

The matrix shows training accuracy of all possible pairs as diagnostics and the number of times each pair was actually sampled. Amber outlines the winner; an unsampled pair is not eligible. Ties are resolved by first sampled occurrence.

![Candidate boundaries](example_output/rings/candidate_boundaries.png)

The four fuzzy neuron types can produce different decision regions on exactly the same SODA geometry. Candidate boundaries are those of the latent linear score before Bolasso.

![Four fuzzy neuron responses](example_output/rings/neuron_surfaces.png)

The four operators differ in how they combine memberships and random antecedent weights.

### Important output-layer convention

The historical MATLAB uses a single output aggregation followed by activation. A literal sign on sigmoid or a positive RAF cannot distinguish both classes; ReLU has zero outputs. The default `centered` decision convention uses the equivalent latent-score sign, while `--decision sign` exposes the literal post-activation sign behavior. With centered decisions, the six activations have equivalent classification boundaries for fixed coefficients. **The selected output activation need not be uniquely optimal.** The notebook-style outputs and full CSV grid make this transparent. [Details](docs/METHOD.md#output-decision-ambiguity).

## 🌊 Educational experiments

Each stream has 700 observations: 200 initial training observations and 500 evaluated in test-then-train order. The examples rotate/translate the class geometry gradually; the static model is the identical initialized model with updates disabled. Seeds, parameters and audit results are retained.

| Dataset | Selected pair (sampled) | Frozen accuracy | Evolving accuracy | Final rolling accuracy (75) |
|---|---|---:|---:|---:|
| Rings | AND + RAF | 81.0% | 90.0% | 97.3% |
| Corners | NULL + Linear | 70.6% | 80.6% | 78.7% |
| Moons | OR + Leaky ReLU | 80.4% | 82.4% | 93.3% |

All rows use seed 42, gamma 6, 20 stochastic draws, 16 bootstrap replications, 60% consensus, centered decisions and forgetting factor 0.99. Different selected fuzzy neurons illustrate architecture dependence on data; the activation labels reflect sampled ties. These are single-seed educational examples, not evidence of universal superiority.

![Prequential accuracy](example_output/rings/accuracy.png)

### SODA and Bolasso

![SODA rule geometry](example_output/rings/soda_geometry.png)

Unlike EFNN-NullUni (2022), this earlier model uses unweighted SODA and random antecedent weights, not incremental LOFO feature importance.

![Bolasso consensus](example_output/rings/bolasso.png)

In the rings example, SODA discovers 15 initial clouds; Bolasso retains 14 logical neurons. The rule structure continues to evolve. The unregularized audit retains 15 initially and achieves 90.4% online accuracy compared with 90.0% with Bolasso. The regularizer is not claimed to always improve accuracy.

![Rule count](example_output/rings/rule_count.png)

## 🔍 Interpretability in Evolution

### Gaussian membership functions

![Membership changes](example_output/rings/memberships.png)

### Geometric rule changes

![Degree of rule change](example_output/rings/rule_change.png)

The implementation follows Eqs. 47–50: the degree of change is one minus the minimum dimension-wise Gaussian intersection similarity. A stable center can yield zero change despite altered width; births and retirements are separately logged. This is a geometric inspection signal, not an automatic proof of concept drift.

### Consequent evolution

![Consequent trajectories](example_output/rings/persistent_rules.png)

Rule IDs are retained when a focal plane persists. Signed coefficients can change during adaptation. They are not calibrated probabilities.

### Human-readable fuzzy rules

```python
print(model.show_rules(names=['sensor_A', 'sensor_B']))
```

See the [actual exported IF–THEN rules](example_output/rings/final_rules.txt). All rule weights and Gaussian parameters are recorded. The random weights are not LOFO estimates or causal feature importance.

### Local prediction explanation

![Local explanation](example_output/rings/local_explanation.png)

The bias and individual products of activation and consequent weight exactly reconstruct the **latent linear score**. The selected nonlinear activation is then applied; its output is not claimed to be an additive decomposition. CSV exports retain every term, even when a figure displays only the largest contributions.

## ⚙️ How to Run

Python 3.10+ and NumPy, scikit-learn, Matplotlib are required. Streamlit is optional. A virtual environment is recommended:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell (instead):
# .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Other demonstrations:

```bash
python demo.py --dataset corners --out results/corners
python demo.py --dataset moons --out results/moons
python demo.py --dataset rings --drift abrupt --gamma 6 --out results/abrupt
python demo.py --dataset rings --search exhaustive --out results/full_grid
python demo.py --dataset rings --decision sign --out results/sign_audit
python demo.py --dataset rings --forgetting 0.09 --out results/psi_audit
python demo.py --dataset rings --no-bolasso --out results/no_bolasso
```

| Option | Default | Description |
|---|---|---|
| `--dataset` | rings | rings, corners, moons |
| `--drift` | gradual | static, abrupt, gradual |
| `--n`, `--warmup` | 700, 200 | Total samples and initialization size |
| `--gamma` | 6 | SODA granularity |
| `--seed` | 42 | Reproducible stream and candidate parameters |
| `--search` | random | Random trials or exhaustive grid |
| `--decision` | centered | Centered thresholds or sign audit |
| `--forgetting` | 0.99 | RLS forgetting factor |
| `--no-bolasso` | off | Disable offline neuron pruning |
| `--out` | results | Output directory |

## 🐍 Python API

```python
from esoda_fnn import ESODAFNN
from demo import make_stream

X, y, _, _ = make_stream(dataset='rings', seed=42)
model = ESODAFNN(gamma=6, n_trials=20, bootstrap=16, consensus=0.6)
model.fit(X[:200], y[:200])   # Both signed classes must occur during warm-up
print(model.architecture)

for x_t, y_t in zip(X[200:], y[200:]):
    prediction = model.predict_one(x_t)
    explanation = model.explain_one(x_t)
    model.learn_one(x_t, y_t)  # Test-then-train

print(model.show_rules())
print(model.snapshot())
```

For user data, standardize using **only the warm-up** mean and standard deviation and reuse that transformation for online data. Targets must be encoded as -1/+1. The example generator already performs this preprocessing.

To compare a fixed architecture:

```python
model = ESODAFNN(architecture=('UNI', 'linear'))
```

## 🖥️ Architecture & Interpretability Playground

```bash
python -m pip install -r requirements-playground.txt
python -m streamlit run app.py
```

The application offers dataset, drift, granularity, seed, RLS forgetting, architecture-search mode, decision convention, Bolasso toggle and a fixed-architecture option. Tabs cover architecture search, performance, SODA & Bolasso, fuzzy rule evolution, local explanations and CSV downloads. The Python core and figure generation were executed; Streamlit was syntax-checked but could not be run in the reconstruction environment (optional dependency unavailable).

## 🧪 Validation and scientific boundaries

```bash
python -m unittest discover -s tests -v
```

Fourteen automated tests cover operator properties, SODA statistics, Bolasso, RLS, rule identity/resize, fixed-seed consistency, test-then-train ordering, and exact latent score reconstruction.

- This is an educational reconstruction, not original experimental code.
- The default RLS factor 0.99 differs from the paper's 0.09. In the retained rings audit, 0.09 achieved 78.8% with 497 numerical covariance clipping events; no clipping occurred at 0.99. These are one-stream results, not a general tuning recommendation.
- DA-plane representatives approximate online density and cloud dispersion. The search, regularization grid, lifecycle and numerical safeguards are fully documented in [METHOD.md](docs/METHOD.md).
- The selected architecture is frozen after initialization. This model does not continuously switch logical neuron types during the stream.
- Classification is binary; no multiclass extension is presented as part of this model.

## 📚 Citation

```bibtex
@article{Souza2021ESODAFNN,
  title   = {An interpretable evolving fuzzy neural network based on self-organized direction-aware data partitioning and fuzzy logic neurons},
  author  = {de Campos Souza, Paulo Vitor and Lughofer, Edwin and Guimaraes, Augusto Junio},
  journal = {Applied Soft Computing},
  volume  = {112},
  pages   = {107829},
  year    = {2021},
  doi     = {10.1016/j.asoc.2021.107829}
}
```

## 👨‍🔬 Authors of the original article

**Paulo Vitor de Campos Souza**, **Edwin Lughofer**, and **Augusto Junio Guimaraes**. See the [original article](https://doi.org/10.1016/j.asoc.2021.107829) for the original affiliations and acknowledgments.

## 📜 License

Software license to be defined by the authors. The original paper is open access under CC BY 4.0; this is separate from the license of this software.

---

**Learning the architecture from data. Making evolving fuzzy knowledge inspectable.**
