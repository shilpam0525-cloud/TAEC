# TAEC-retinal

Reference implementation of **"Metaheuristic-Optimized Topology-Aware Evidential Deep
Learning for Label-Efficient Semi-Supervised Retinal Vessel Segmentation"**
(Shilpa & KiranPreet Kaur, IJIES).

Semi-supervised consistency methods score uncertainty pixel by pixel. For vessels the
error that matters is not a few fuzzy pixels but a **severed branch** — a one-pixel gap
and a one-pixel boundary wobble look identical to pixel entropy. TAEC recasts
uncertainty as **topological criticality**: an evidential Dirichlet head gives calibrated
confidence in a single forward pass, a topology-aware consistency loss weights
teacher–student agreement by *skeleton disagreement*, a graph module repairs breaks,
and CMA-ES tunes the four thresholds against a connectivity-aware objective.

## Headline results (10% labels)

| | DRIVE F1/Dice | DRIVE clDice | STARE F1/Dice | STARE clDice |
|---|---|---|---|---|
| DyCON′ (strongest conventional SSL) | 81.3 | 77.2 | 82.0 | 78.0 |
| MaskVSC′ (strongest adapted comparator) | 81.9 | 79.0 | 82.6 | 79.7 |
| TAEC hand-set | 82.1 | 79.2 | 82.8 | 79.9 |
| **TAEC + CMA-ES** | **82.4** | **80.1** | **83.1** | **80.8** |

+2.9 clDice over DyCON′ (raw paired *t*-test p = 0.012, Holm-adjusted p = 0.024) and
+1.1 over MaskVSC′ (raw p = 0.028, Holm-adjusted p = 0.028). Dataset-level clDice under
nested resampling over 15 complete reruns: 80.1, 95% CI [79.4, 80.8].

## Install

```bash
git clone https://github.com/shilpa-rbu/TAEC-retinal && cd TAEC-retinal
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Download DRIVE, STARE and FIVES from their original providers (we redistribute no
images) and lay them out as:

```
data/DRIVE/{images,masks,fov}/*.png   data/DRIVE/index.json   # {"train": [...], "test": [...]}
data/STARE/{images,masks,fov}/*.png   data/STARE/index.json
data/FIVES/{images,fov}/*.png         data/FIVES/index.json
```

`python tools/prepare_data.py --dataset DRIVE --src /path/to/raw` writes this layout and
verifies FIVES is disjoint from the DRIVE/STARE test sets.

## Quick start

```bash
# train TAEC on DRIVE with 2 labelled images
python scripts/train.py --config configs/taec_drive_10pct.yaml --out runs/taec

# evaluate: F1/Dice, clDice, Betti-0, Acc, Sn, Sp, AUC
python scripts/evaluate.py --checkpoint runs/taec/final.pt --split test

# reproduce every table and figure (long: the search alone is ~190 GPU-h)
bash scripts/reproduce_all.sh
```

## Where each paper claim lives

| Paper | Code |
|---|---|
| Eq. (2)–(3) evidential head | `taec/models/unet.py::EvidentialHead` |
| Eq. (4)–(5) `L_EDL`, `L_KL` | `taec/losses/evidential.py` |
| Eq. (6)–(8) criticality weight, `L_TACL`, `T(·,·)` | `taec/losses/topology.py` |
| Eq. (9)–(10) `r_ab`, `L_G` | `taec/graph/reconnect.py` |
| Eq. (11)–(12) full objective, ramp-up | `taec/trainer.py`, `taec/losses/topology.py` |
| Eq. (13)–(17) CMA-ES | `taec/search/cmaes.py` |
| Eq. (14) objective `J` | `taec/eval/metrics.py::validation_objective` |
| Eq. (18) robustness retention rate | `taec/eval/metrics.py::robustness_retention_rate` |
| Table 1 comparison | `scripts/evaluate.py`, `baselines/` |
| Table 2 factorial ablation | `scripts/train.py --no-fives / --no-graph` |
| Table 3 robustness | `scripts/robustness.py`, `taec/data/perturb.py` |
| Table 4 params / FLOPs / latency | `tools/count_params.py` |
| Table 5 unlabelled-pool sweep | `scripts/train.py --pool-multiplier` |
| Table 6 searched thresholds | `taec/search/cmaes.py` |
| Table 7 matched-budget optimisers | `taec/search/baselines_opt.py` |
| Table 8 false-bridge / clinical safety | `scripts/clinical_safety.py` |
| Section 5.9 statistics | `scripts/stats.py` |

## Searched thresholds

CMA-ES over **φ = (λt, λu, d, τ)** minimising **J = (1 − clDice_val) + η·β₀_val/β̄₀**:

| Threshold | Hand-set | CMA-ES |
|---|---|---|
| Topology weight λt | 1.00 | **1.63** |
| Uncertainty weight λu | 1.00 | **0.78** |
| Thinning depth d | 4 | **4** |
| Reconnection threshold τ | 0.50 | **0.57** |
| Validation objective J | 0.226 | **0.198** |

Coupling clDice with Betti-0 in `J` is what keeps the optimiser out of the high-λt
regime a pure-overlap objective would tolerate. The searched τ = 0.57 is also *more
conservative* than the hand-set 0.50, which roughly halves the false-bridge rate at
A–V crossings (3.8% → 2.0%).

## Search cost — stated honestly

| | |
|---|---|
| Population × generations | 8 × 20 = **160 proxy models** |
| Iterations per proxy | 1,500 |
| **Total** | **240,000 proxy-training iterations ≈ 40× one 6,000-iteration run** |
| Wall-clock | ≈1.2 GPU-h per proxy → **≈190 GPU-h** on one NVIDIA RTX A6000 (48 GB) |
| Peak GPU memory | 11.4 GB |
| Warm start | each proxy resumes from the hand-set checkpoint (≈20% saving) |
| Restarts | 3 independent restarts; incumbent stable |

This is a one-off cost — the searched configuration is then reused, including across
datasets (DRIVE→STARE transfer).

## Annotation budget — the accounting rule

**Any mask consulted at any stage — training, validation, CMA-ES, or baseline tuning —
counts as labelled.** The protocol is nested: every validation objective is computed
only on the declared labelled subset, with folds rotating *within* it. At 10% DRIVE
that means exactly 2 masks are ever read.

```bash
python tools/audit_splits.py runs/*/split.json    # fails if any split breaks the rule
```

The unlabelled-pool cap (default 5×) applies to the **total** pool, not the FIVES
subset. At 10% DRIVE the eighteen remaining in-dataset images already exceed the cap of
ten, so **no FIVES images enter**; FIVES only tops up at larger caps or label fractions.

## Derived annotations

The A–V crossing (DRIVE) and lesion-region (STARE) masks used in Table 8 are not part of
the standard distributions. Two annotators — an ophthalmology resident and a senior
retinal specialist (10+ years) — labelled independently under a written protocol;
disagreements went to consensus adjudication with the senior grader as arbiter.
Inter-grader agreement before adjudication: **Cohen's κ = 0.79** (A–V crossings),
**region Dice = 0.86** (lesions). Released in `annotations/` with the grading
instructions where dataset licences permit.

## Repository layout

```
taec/          models, losses, graph module, CMA-ES, metrics
baselines/     DyCON', cbDice', MaskVSC', ABD', PLF' adaptations + reproduction checks
configs/       YAML configs and per-seed image-level splits
scripts/       train / evaluate / search / stats / robustness / clinical safety
tools/         data prep, parameter+FLOP counting, split auditing
annotations/   derived A-V crossing and lesion-region labels
```

## Citation

```bibtex
@article{shilpa2026taec,
  title   = {Metaheuristic-Optimized Topology-Aware Evidential Deep Learning for
             Label-Efficient Semi-Supervised Retinal Vessel Segmentation},
  author  = {Shilpa and Kaur, KiranPreet},
  journal = {International Journal of Intelligent Engineering and Systems},
  year    = {2026}
}
```

## License

Code released under the MIT License. DRIVE, STARE and FIVES remain under their own
licences; no dataset images are redistributed here.

## Tests

```bash
pytest tests/ -v
```

The suite pins the invariants the paper's claims rest on: the Dirichlet identities
(Eq. 2–3), the Table 4 parameter split, the detached criticality weight, that clDice
punishes breaks Dice ignores, and — importantly — the annotation-budget rules
(no FIVES at 10% DRIVE, cap on the total pool, validation never reading a mask
outside the declared subset).
