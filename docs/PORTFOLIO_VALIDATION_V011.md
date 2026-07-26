# PEPE Quant Lab v0.11 Portfolio Validation

This patch validates the frozen v0.10 research shortlist without reopening model selection on the already inspected 206-day interval.

## Frozen tracks

- `post_spike_reversal`, six-week profile, 240-minute horizon, 40% portfolio weight.
- `flow_absorption_reversal`, fortnight profile, 240-minute horizon, 35% portfolio weight.
- `slow_mean_reversion`, monthly profile, 1440-minute horizon, 25% portfolio weight.
- `basis_reversion`, six-week profile, 720-minute horizon, shadow only and zero portfolio weight.

## Methodology

1. Read physical Parquet files with `pyarrow.ParquetFile` to avoid Hive partition inference conflicts.
2. Prefer monthly layout over overlapping legacy objects.
3. Report physical rows, unique timestamps, duplicate rows, conflicting OHLCV timestamps, missing minutes and largest gap.
4. Stop when overlapping objects contain conflicting OHLCV values unless explicitly overridden.
5. Recalculate all frozen-trade returns from canonical PEPE, BTC, ETH and DOGE minute prices.
6. Apply regime gates sequentially. A fold may only use earlier completed folds for gate selection.
7. Reserve the first two folds for gate calibration; they do not enter the gated OOS decision.
8. Run cross-asset placebo checks using identical timestamps and directions.
9. Simulate one shared PEPE exposure rather than adding independent trade PnLs.
10. Charge costs only when actual portfolio exposure changes.
11. Evaluate maker/maker, maker/taker, taker/taker and stressed execution assumptions.
12. Calculate marginal contribution of each core track.

## Installation

Extract the patch ZIP, open PowerShell in its extracted folder and run:

```powershell
powershell -ExecutionPolicy Bypass `
  -File .\install_v011_patch.ps1 `
  -ProjectRoot "C:\dev\pepe-quant-lab-v080"
```

The installer copies only the new v0.11 files. It does not touch `.env`, `.venv`, `lab-data`, Cloud.ru objects or the v0.10 results.

## Run

```powershell
powershell -ExecutionPolicy Bypass `
  -File "C:\dev\pepe-quant-lab-v080\scripts\run_portfolio_validation_v011.ps1"
```

Default source lab:

```text
C:\dev\pepe-quant-lab-v080\lab-data\labs\multiscale-cloud-common-v010
```

Default output:

```text
C:\dev\pepe-quant-lab-v080\lab-data\labs\portfolio-validation-v011
```

## Outputs

- `data-integrity.csv/json`
- `frozen-track-selection.json`
- `frozen-trades-recomputed.csv`
- `regime-gate-walkforward.csv`
- `regime-gated-trades.csv`
- `cross-asset-placebo.csv`
- `strategy-daily-correlation.csv`
- `execution-sensitivity.csv`
- `portfolio-equity-*.csv`
- `portfolio-marginal-contribution.csv`
- `candidate-decision.json`
- `frozen-strategies-v011.json`
- `portfolio-validation-manifest.json`

## Decision labels

- `research_only`: no execution scenario is sufficiently robust.
- `shadow_candidate`: maker/taker result is positive with acceptable monthly consistency and at least one positive marginal strategy.
- `paper_candidate`: maker/taker and taker/taker remain positive, monthly consistency is at least 60%, and at least two tracks add positive marginal value.

No decision produced by this patch authorises real-money execution, leverage or risk increases. The 206-day interval is already inspected research data, not a final untouched holdout.
