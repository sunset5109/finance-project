# Financial Contagion Modeling — Conversation Export

Exported from the Cursor agent session that scaffolded and validated a Python research project for interbank financial contagion.

---

## Prompt 1 — Project skeleton

**Request:** Set up a Python research project for financial contagion modeling with:

- `src/contagion/__init__.py`
- `tests/`, `notebooks/`, `data/` (gitignored)
- `requirements.txt` with pinned versions
- `README.md` with a one-paragraph description
- venv + install numpy, scipy, pandas, matplotlib, pytest, networkx
- Trivial import test; no modeling logic yet

**Outcome:** Scaffold created on branch `cursor/contagion-project-skeleton-084d`. Pinned deps: `numpy==2.5.1`, `scipy==1.18.0`, `pandas==3.0.3`, `matplotlib==3.11.1`, `pytest==9.1.1`, `networkx==3.6.1`. Smoke test passed.

**PR:** [https://github.com/sunset5109/finance-project/pull/1](https://github.com/sunset5109/finance-project/pull/1)

---



## Prompt 2 — Network topologies

**Request:** In `src/contagion/network.py`, implement:

- `complete_graph(N)`, `star_graph(N)`, `erdos_renyi(N, p)`, `core_periphery(N, n_core)`, `scale_free(N, m)` (Barabási–Albert via NetworkX)
- `generate_lgd_matrix(A, mean, std)` — positive LGD where `A=1`, zero elsewhere
- Tests: shape, symmetry, no self-loops, `L` zero where `A` zero

**Outcome:** All topologies return symmetric boolean `N×N` adjacency (no self-loops). LGD uses truncated-normal draws on edges. Tests passed.

**PR:** [https://github.com/sunset5109/finance-project/pull/2](https://github.com/sunset5109/finance-project/pull/2)

---



## Prompt 3 — Reserve diffusion (no jumps)

**Request:** In `src/contagion/dynamics.py`, Euler–Maruyama for

 dX_t^i = \mu^idt + \sigma^idW_t^i - \sum_j a_{ij}l_{ij}dN_t^j 

with jump term left at zero. Signature `simulate_reserves(A, L, mu, sigma, X0, dt, T)`. Vectorize over banks. Test MC mean/variance vs X_0+\mu t and \sigma^2 t.

**Outcome:** Path shape `(n_steps+1, N)`. Monte Carlo moments matched theory. 25 tests passed.

**PR:** [https://github.com/sunset5109/finance-project/pull/3](https://github.com/sunset5109/finance-project/pull/3)

---



## Prompt 4 — Defaults and contagion

**Request:** In `src/contagion/default.py`:

- Default on first X_t^i \le 0
- On default of j at step k, apply a_{ij} l_{ij} at step k+1 (lagged)
- Track \tau^i and cumulative default counts
- `simulate_contagion(...)` → paths, default times, counts
- Test on N=5 complete graph that contagion losses are visible

**Outcome:** Lagged contagion via `(A * L) @ dN`. Integration test vs zero-LGD control with same seeds. 28 tests passed.

**PR:** [https://github.com/sunset5109/finance-project/pull/4](https://github.com/sunset5109/finance-project/pull/4)

---



## Prompt 5 — Analytical vs MC validation (`SR(T)`)

**Request:** In `notebooks/validation.ipynb`:

- Derive closed/semi-closed \mathrm{SR}(T)=\mathbb{P}(D_T\ge k) for complete graph, homogeneous params
- MC (≥1000 paths) with `simulate_contagion`
- Plot empirical vs analytical over a range of T; diagnose mismatches

**Initial results:**

- **k=1:** Exact formula \mathrm{SR}_1(T)=1-(1-p_0(T))^N from BM hitting times — matches MC within Euler discrete-barrier bias
- **k=3:** “RM-cascade approx” was far above MC (~0.95 vs ~0.55 at T=2)

**Later diagnosis (see Prompt 8):** the k\ge 2 binomial RM formula was the **wrong event**, not MC noise.

**PR:** [https://github.com/sunset5109/finance-project/pull/5](https://github.com/sunset5109/finance-project/pull/5)

---



## Prompt 6 — Synthetic CDS spreads

**Request:** In `src/contagion/cds.py`:

 S_t^i = h^i(X_t^i,\bar X_t,\lambda_t^i)+\varepsilon_t^i 

with \lambda_t^i=e^{-\alpha X_t^i}(1+\beta n_t^i) (n_t^i = defaulted neighbors), monotonic h, configurable Gaussian noise. Test + plot on Prompt 4’s N=5 example.

**Outcome:**

 h^i=\kappa\lambda_t^i\exp\bigl(-\delta(X_t^i-\bar X_t)\bigr) 

Tests confirmed spreads rise as reserves fall and after connected defaults. Plot: `notebooks/cds_paths_n5.png`.

**PR:** [https://github.com/sunset5109/finance-project/pull/6](https://github.com/sunset5109/finance-project/pull/6)

---



## Prompt 7 — Absorbing defaults

**Request:** Once \tau^i is recorded, freeze X_t^i (don’t keep evolving). Confirm vectorization. New absorption test. Regenerate N=5 plot. Confirm Prompt 5 actually ran.

**Choice:** Freeze at the **realized hitting value** X_{\tau^i}^i (may be slightly negative from Euler overshoot), not clamp at 0 — keeps path continuity at \tau, preserves overshoot, matches discrete absorbing BM.

**Implementation:** `paths[k+1] = np.where(solvent, proposed, paths[k])` — still vectorized over banks.

**Prompt 5 status:** Yes, `validation.ipynb` had executed; k=1 matched with barrier bias; k\ge 2 gap was later shown to be a bad approx (not a simulator bug). Absorption does not change default times/counts.

**PR:** [https://github.com/sunset5109/finance-project/pull/7](https://github.com/sunset5109/finance-project/pull/7)

---



## Prompt 8 — Fix / diagnose k=3 RM-cascade gap

**Request:** The ~40-point gap (T=2: approx ≈0.95 vs MC ≈0.55) is not MC noise. Show the formula, diagnose the break, fix or admit MC is ground truth for k\ge 2.

### Formula that was coded (wrong)

#  \mathrm{SR}_k^{\mathrm{wrong}}

\mathbb{P}(\mathrm{Bin}(N,p_k)\ge k), \quad p_k=\mathbb{P}(M\le(k-1)\ell) 

i.e. M_{(k)}\le(k-1)\ell alone.

### Where it breaks

The correct RM cascade event is the **full chain**

#  D_T^{\mathrm{RM}}\ge k

\bigcap_{j=1}^kM_{(j)}\le(j-1)\ell, 

not just the k-th order statistic. Paths with M_{(3)}\le 2\ell but M_{(1)}>0 were counted even though no fundamental default occurs.

**Red flag:** wrong formula is not monotone in k (`SR₂` 0.80 > `SR₁` 0.73).

**Not the cause:** absorbing-state fix, CDS intensity, or “too much default correlation.”

### Numbers at notebook params (T=2)


| k   | Wrong binomial | Correct RM (multinomial) | MC `simulate_contagion` |
| --- | -------------- | ------------------------ | ----------------------- |
| 1   | 0.733          | 0.733                    | 0.700                   |
| 2   | 0.804          | 0.664                    | 0.586                   |
| 3   | 0.949          | 0.656                    | 0.551                   |
| 4   | 0.999          | 0.656                    | 0.542                   |




### Binding verdict

- **k=1:** keep exact hitting formula
- **k\ge 2:** **Monte Carlo from** `simulate_contagion` **is ground truth** for particle filters / regret bounds — not the broken binomial approx, and not the corrected RM idealization either (~10pt residual model mismatch from lag / discrete monitoring)

**PR:** [https://github.com/sunset5109/finance-project/pull/8](https://github.com/sunset5109/finance-project/pull/8)

---



## Repo layout (end state)

```
src/contagion/
  __init__.py
  network.py      # topologies + LGD
  dynamics.py     # pure diffusion EM
  default.py      # defaults, lagged contagion, absorption
  cds.py          # synthetic CDS spreads
tests/
  test_imports.py
  test_network.py
  test_dynamics.py
  test_default.py
  test_cds.py
notebooks/
  validation.ipynb
  validation_sr_comparison.png
  cds_paths_n5.png
requirements.txt
pyproject.toml
README.md
.gitignore
```

---



## Key modeling equations

**Reserves (complete graph, homogeneous LGD \ell):**

 dX_t^i = \mudt + \sigmadW_t^i - \ell\sum_{j\neq i}dN_t^j 

with N^j jumping once at first passage \tau^j=\inft:X_t^j\le 0, losses applied one Euler step later, and X absorbed at the hitting state after \tau^i.

**Systemic risk:**

 \mathrm{SR}(T)=\mathbb{P}(D_T\ge k),\qquad D_T=i:\tau^i\le T 

**CDS:**

 \lambda_t^i=e^{-\alpha X_t^i}(1+\beta n_t^i), \qquad S_t^i=\kappa\lambda_t^i\exp\bigl(-\delta(X_t^i-\bar X_t)\bigr)+\varepsilon_t^i 

---



## Pull requests


| #   | Title                                                 |
| --- | ----------------------------------------------------- |
| 1   | Scaffold financial contagion research project         |
| 2   | Add interbank network topologies and LGD matrices     |
| 3   | Add Euler-Maruyama reserve diffusion (no jumps yet)   |
| 4   | Add default detection and lagged contagion losses     |
| 5   | Validate systemic risk SR(T) on complete graphs       |
| 6   | Add synthetic CDS spreads from reserves and contagion |
| 7   | Absorb defaulted bank reserves after first passage    |
| 8   | Diagnose broken k≥2 RM-cascade SR approximation       |


Repo: [https://github.com/sunset5109/finance-project](https://github.com/sunset5109/finance-project)