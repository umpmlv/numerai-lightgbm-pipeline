# numerai-lightgbm-pipeline

An honest, end-to-end machine-learning pipeline for the
[Numerai](https://numer.ai) tournament: download the obfuscated stock-market
dataset, train a LightGBM regressor, validate it the way Numerai actually scores
(per-era), and ship it to production via **Model Upload** so it auto-submits
every round.

The goal of this repo is to show the *engineering* of a real ML pipeline —
data, modelling, validation discipline, and automated production submission —
with metrics reported honestly rather than cherry-picked.

---

## What it is

Numerai runs a weekly tournament on an obfuscated, market-neutral dataset
(~2,748 anonymised features, a low-signal target). You train a model offline,
upload a pickled `predict()` function, and Numerai re-runs it in its own cloud
every round. This project is a clean, runnable baseline of that loop.

## How it works

```
download (numerapi) ──▶ train (LightGBM) ──▶ validate (per-era CORR) ──▶ predict() ──▶ upload (Model Upload)
```

- **download** — pulls `features.json` and the `train` / `validation` / `live`
  parquet splits for a chosen data version. The dataset is licensed and large,
  so it is never committed (it lands in a git-ignored `data/`).
- **train** — fits LightGBM on the chosen feature set, with a time-based
  holdout for validation.
- **validate** — mean of **per-era** rank correlations (see *Approach*).
- **predict()** — the function uploaded to Numerai; ranks model scores into
  `[0, 1]`.
- **upload** — `model_upload` registers the pickle so Numerai auto-submits
  every round; no local machine needs to stay online.

## Approach

- **Features:** uses a named Numerai feature set (`small` / `medium` / `all`);
  the default is `all` (~2,748 features).
- **Model:** `LightGBMRegressor` — a deliberately regularised baseline:
  `n_estimators=2000`, `learning_rate=0.01`, `max_depth=5`, `num_leaves=31`,
  `colsample_bytree=0.1`. Many shallow trees, slow learning, heavy column
  subsampling — because the target is extremely noisy and easy to overfit.
- **Target:** Numerai's primary 20-day target.
- **Validation scheme:** **era / time-based**, not random. An era is a single
  point in time; rows inside an era are correlated, so the holdout is the *most
  recent* eras and the score is the **mean of per-era correlations**. Pooling
  all rows into one number would leak cross-era structure and look better than
  live performance — this repo avoids that on purpose.

## Results (honest)

On data version `v5.2`, training on every 4th era (memory saver) and holding
out the **last 15 eras**:

| metric | value |
|---|---|
| mean per-era validation CORR | **≈ 0.0285** |
| std across eras | ≈ 0.0101 |

These numbers are intentionally modest. Numerai's target is near-random by
design; production models live in the **~0.02–0.03 CORR** range, and anything
dramatically higher on validation usually means overfitting. No leaderboard
rank, payout, or return is claimed here — only the measured validation metric.

## Project layout

```
numerai-lightgbm-pipeline/
├── run.py                     # CLI: download | train | submit | all
├── numerai_pipeline/
│   ├── config.py              # config from env (.env), no hardcoded secrets
│   ├── data.py                # numerapi download + feature-set loading
│   ├── model.py               # LightGBM definition + baseline params
│   ├── validate.py            # per-era correlation metric
│   ├── train.py               # fit + validate + package predict()
│   └── submit.py              # Model Upload (auto-submit) / CSV submit
├── requirements.txt
├── .env.example               # template for credentials (copy to .env)
└── .gitignore                 # excludes data, pickles, logs, secrets
```

## Reproduce

```bash
# 1. install
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. credentials — create an API key at https://numer.ai/account
cp .env.example .env
#   then edit .env: NUMERAI_PUBLIC_ID, NUMERAI_SECRET_KEY, NUMERAI_MODEL_ID

# 3. run the pipeline
python run.py download      # pull features + train/validation/live
python run.py train         # fit LightGBM, validate, pickle predict()
python run.py submit        # Model Upload (auto-submits every round)
# or simply:
python run.py all
```

Useful flags: `--era-step` (era subsampling for memory), `--holdout-eras`
(validation window).

## Beyond the baseline

A production iteration explored the standard Numerai levers for raising
**Meta-Model Contribution (MMC)** / originality rather than raw accuracy — for
example multi-target ensembling and per-era feature neutralisation. Numerai
rewards being *different* from the crowd, so the exact production configuration
is kept private. The baseline here is a faithful, runnable representation of the
underlying engineering.

## What this demonstrates

- A complete **end-to-end ML pipeline**: data → model → validation →
  automated production submission.
- Working with a **large, high-dimensional feature set** under memory limits.
- **Validation discipline** that matches how the system actually scores
  (era-aware, time-based, no leakage).
- **Production automation** via Model Upload (the model runs unattended in the
  cloud every round).
- Clean, typed, documented Python with a small package + CLI.

---

## References

- Numerai — <https://numer.ai>
- Numerai docs — <https://docs.numer.ai>
- `numerapi` — <https://github.com/uuazed/numerapi>
