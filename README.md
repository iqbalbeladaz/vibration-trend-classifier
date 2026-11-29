# Vibration Trend Classifier

[![Vibration Trend Classification and Onset Estimation bounty](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/iqbalbeladaz/vibration-trend-classifier/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/iqbalbeladaz/vibration-trend-classifier/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

An entry for the [Vibration Trend Classification and Onset Estimation bounty on make.fun](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08): read an irregularly sampled vibration series, classify its underlying trend, and estimate when its baseline first changed.

## What it does

`main.py` (Python 3.13, standard library only, fully deterministic) reads one JSON line per case from `MAKEFUN_INPUT_DIR` (default `/input`) and writes one JSON line per case to `MAKEFUN_OUTPUT_DIR` (default `/output`), using the same stem. Input keys are `timestamps` and `values`; output keys are `label` and `onset_time`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, `insufficient_data`.

## Method

1. **Floor split** — low readings logged during inactive periods are separated from active readings with an Otsu split on log-values, only when the split is a wide gap with a much lower mean.
2. **Glitch removal** — isolated sensor glitches (a single reading far from both neighbours) are dropped from level estimation, but still count as timestamps where the kit rules require it.
3. **Rules A/B** — fewer than 15 active readings, or an active span under 14 days, means `insufficient_data`.
4. **Baseline** — the median of the first 10 days; departures are measured in log space against it, with a noise-adaptive threshold (median absolute deviation).
5. **Departure scan** — the first sustained upward departure is found; its post-onset behaviour decides between `step_stable`, `sustained_rise`, and `spike_recovery`, checking for a persistent plateau, a rise that continues to the end, or an elevation that recovers toward the earlier baseline.
6. **Rule C** — a clear upward departure only at the very end that cannot be confirmed (too few post-onset readings or too short a span) means `insufficient_data`; otherwise the series is `no_change`.

Onset is the time the baseline first departs, estimated in log space and allowed to fall in a sampling gap.

## Verification

- All 8 public dev examples pass: every label matches the reference answer, and every estimated onset is within the checker's 4-day tolerance of the reference onset (largest deviation 2.7 days on dev-1).
- Deterministic: two runs over the same inputs write byte-identical outputs.
- Runs well inside the 1.2 s per-case time cap (the whole 8-case dev set finishes in a fraction of a second).

## Run it

```sh
MAKEFUN_INPUT_DIR=/path/to/inputs MAKEFUN_OUTPUT_DIR=/path/to/outputs python3 main.py
```
