from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from pepe_quant.research import portfolio_validation_v011 as base

VERSION = "0.11.2"
MINUTE_MS = base.MINUTE_MS


def _max_relative_bps(group: pd.DataFrame, columns: Sequence[str]) -> float:
    maximum = 0.0
    for column in columns:
        values = pd.to_numeric(group[column], errors="coerce").dropna().to_numpy(float)
        if len(values) < 2:
            continue
        denominator = max(float(np.nanmedian(np.abs(values))), 1e-18)
        maximum = max(maximum, float((np.nanmax(values) - np.nanmin(values)) / denominator * 10_000.0))
    return maximum


def load_canonical_kline(history_root: Path, symbol: str) -> tuple[pd.DataFrame, base.IntegrityStats]:
    root = history_root / "exchange=bybit" / "category=linear" / f"symbol={symbol}" / "dataset=kline"
    files = sorted(root.rglob("*.parquet")) if root.exists() else []
    frames: list[pd.DataFrame] = []
    read_errors: list[str] = []
    physical_rows = 0
    for path in files:
        try:
            frame = base._read_kline(path)
            physical_rows += len(frame)
            frames.append(frame)
        except Exception as exc:  # noqa: BLE001
            read_errors.append(f"{path}: {type(exc).__name__}: {exc}")
    if not frames:
        stats = base.IntegrityStats(symbol, len(files), physical_rows, 0, 0, 0, 0, 0, None, None, "failed", tuple(read_errors[:10] or ["No readable files"]))
        return pd.DataFrame(), stats

    combined = pd.concat(frames, ignore_index=True).sort_values(["timestamp_ms", "priority", "source_path"], kind="mergesort")
    duplicate_rows = int(combined.duplicated("timestamp_ms", keep="first").sum())
    latest_timestamp = int(combined["timestamp_ms"].max())
    hard_conflicts = 0
    benign_conflicts = 0
    detail_samples: list[str] = []
    price_columns = ["open", "high", "low", "close"]
    flow_columns = ["volume", "turnover"]
    duplicated = combined[combined.duplicated("timestamp_ms", keep=False)]

    for timestamp, group in duplicated.groupby("timestamp_ms", sort=False):
        if len(group[price_columns + flow_columns].round(12).drop_duplicates()) <= 1:
            continue
        price_delta_bps = _max_relative_bps(group, price_columns)
        flow_delta_bps = _max_relative_bps(group, flow_columns)
        priorities = set(pd.to_numeric(group["priority"], errors="coerce").dropna().astype(int).tolist())
        mutable_tail = int(timestamp) >= latest_timestamp - 2 * MINUTE_MS
        monthly_legacy_overlap = priorities == {0, 1}
        same_prices = price_delta_bps <= 0.01
        tiny_price_difference = price_delta_bps <= 0.10
        if same_prices or mutable_tail or (monthly_legacy_overlap and tiny_price_difference):
            benign_conflicts += 1
            category = "volume_refresh" if same_prices else ("mutable_tail" if mutable_tail else "rounding_overlap")
            if len(detail_samples) < 20:
                detail_samples.append(
                    f"BENIGN {category} timestamp_ms={int(timestamp)} price_delta_bps={price_delta_bps:.8f} flow_delta_bps={flow_delta_bps:.4f}"
                )
        else:
            hard_conflicts += 1
            if len(detail_samples) < 20:
                detail_samples.append(
                    f"HARD timestamp_ms={int(timestamp)} price_delta_bps={price_delta_bps:.8f} flow_delta_bps={flow_delta_bps:.4f}"
                )

    canonical = combined.drop_duplicates("timestamp_ms", keep="first").sort_values("timestamp_ms").reset_index(drop=True)
    timestamps = canonical["timestamp_ms"].to_numpy(np.int64)
    gaps = np.diff(timestamps) // MINUTE_MS if len(timestamps) > 1 else np.array([], dtype=np.int64)
    missing = int(np.maximum(gaps - 1, 0).sum()) if len(gaps) else 0
    largest = int(gaps.max()) if len(gaps) else 0
    status = "failed" if hard_conflicts else ("warning" if benign_conflicts or read_errors or missing else "ok")
    notes = read_errors + [f"benign_conflicts={benign_conflicts}"] + detail_samples
    stats = base.IntegrityStats(
        symbol=symbol,
        physical_files=len(files),
        physical_rows=physical_rows,
        unique_rows=len(canonical),
        duplicate_rows=duplicate_rows,
        conflicting_duplicate_timestamps=hard_conflicts,
        missing_minutes=missing,
        largest_gap_minutes=largest,
        start_timestamp_ms=int(timestamps[0]) if len(timestamps) else None,
        end_timestamp_ms=int(timestamps[-1]) if len(timestamps) else None,
        status=status,
        error_samples=tuple(notes[:25]),
    )
    return canonical, stats


def recompute_returns(trades: pd.DataFrame, markets: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    out = trades.copy()
    availability_columns: list[str] = []
    for symbol, market in markets.items():
        entry = base._prices(market, out["entry_timestamp_ms"])
        exit_ = base._prices(market, out["exit_timestamp_ms"])
        available = entry.notna() & exit_.notna()
        availability_column = f"{symbol.lower()}_prices_available"
        out[availability_column] = available
        availability_columns.append(availability_column)
        gross = out["direction"].to_numpy(float) * (exit_.to_numpy() / entry.to_numpy() - 1.0) * 10_000.0
        out[f"{symbol.lower()}_gross_bps"] = gross
        out[f"{symbol.lower()}_net_bps"] = gross - base.BASE_COST_BPS
    out["net_bps"] = out["1000pepeusdt_net_bps"]
    before = len(out)
    out = out[out[availability_columns].all(axis=1)].copy()
    dropped = before - len(out)
    print(f"[availability] retained={len(out)} dropped_missing_entry_or_exit={dropped}")
    out["availability_filter_dropped_total"] = dropped
    return out


def minute_frame(kline: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    frame = kline[(kline["timestamp_ms"] >= start) & (kline["timestamp_ms"] <= end)][["timestamp_ms", "close"]].drop_duplicates("timestamp_ms").sort_values("timestamp_ms")
    index = np.arange(start, end + MINUTE_MS, MINUTE_MS, dtype=np.int64)
    frame = frame.set_index("timestamp_ms").reindex(index)
    frame.index.name = "timestamp_ms"
    frame["price_available"] = frame["close"].notna()
    current_and_previous = frame["price_available"] & frame["price_available"].shift(1, fill_value=False)
    raw_return = np.log(frame["close"]).diff() * 10_000.0
    frame["return_bps"] = raw_return.where(current_and_previous, 0.0).fillna(0.0)
    return frame.reset_index()


def simulate(trades: pd.DataFrame, kline: pd.DataFrame, scenario: Mapping[str, Any], seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    fills, dropped = base._scenario_trades(trades[trades["track_weight"] > 0].copy(), scenario, seed)
    if fills.empty:
        raise RuntimeError(f"No fills for {scenario['name']}")
    minute = minute_frame(kline, int(fills["entry_timestamp_ms"].min()), int(fills["exit_timestamp_ms"].max()))
    index = minute["timestamp_ms"].to_numpy(np.int64)
    desired = np.zeros(len(index))
    for track in base.FROZEN_TRACKS:
        if track["weight"] <= 0:
            continue
        subset = fills[fills["strategy"].eq(track["strategy"]) & fills["horizon_minutes"].eq(track["horizon_minutes"])]
        desired += base._target(index, subset, float(track["weight"]))
    desired = np.clip(desired, -1.0, 1.0)
    available = minute["price_available"].to_numpy(bool)
    safe_available = available & np.r_[False, available[:-1]]
    desired = np.where(safe_available, desired, 0.0)
    exposure = np.zeros(len(desired))
    for i in range(1, len(desired)):
        exposure[i] = desired[i] if abs(desired[i] - exposure[i - 1]) >= 0.05 else exposure[i - 1]
        if not safe_available[i]:
            exposure[i] = 0.0
    turnover = np.abs(np.diff(np.r_[0.0, exposure]))
    volatility = minute["return_bps"].rolling(60, min_periods=10).std().fillna(0.0).to_numpy()
    cost = turnover * float(scenario["roundtrip_cost_bps"]) / 2.0 + turnover * volatility * 0.05 * float(scenario["slippage_multiplier"])
    gross = np.r_[0.0, exposure[:-1]] * minute["return_bps"].to_numpy()
    net = gross - cost
    equity = minute.copy()
    equity["target_exposure"] = desired
    equity["exposure"] = exposure
    equity["turnover"] = turnover
    equity["gross_pnl_bps"] = gross
    equity["cost_bps"] = cost
    equity["net_pnl_bps"] = net
    equity["cumulative_net_bps"] = equity["net_pnl_bps"].cumsum()
    equity["drawdown_bps"] = equity["cumulative_net_bps"] - equity["cumulative_net_bps"].cummax()
    time = pd.to_datetime(equity["timestamp_ms"], unit="ms", utc=True)
    daily = pd.Series(net, index=time).resample("1D").sum()
    monthly = pd.Series(net, index=time).resample("MS").sum()
    metrics = {
        "scenario": scenario["name"],
        "fills": int(len(fills)),
        "dropped_trades": dropped,
        "gross_total_bps": float(gross.sum()),
        "cost_total_bps": float(cost.sum()),
        "net_total_bps": float(net.sum()),
        "maximum_drawdown_bps": float(equity["drawdown_bps"].min()),
        "positive_day_ratio": float((daily > 0).mean()),
        "positive_month_ratio": float((monthly > 0).mean()),
        "mean_absolute_exposure": float(np.abs(exposure).mean()),
        "maximum_absolute_exposure": float(np.abs(exposure).max()),
        "turnover": float(turnover.sum()),
        "unavailable_minutes": int((~available).sum()),
        "unavailable_minute_ratio": float((~available).mean()),
        "gap_forced_flatten_turnover": float(turnover[~safe_available].sum()),
    }
    return equity, metrics


def _gap_ratio(stats: base.IntegrityStats) -> float:
    if stats.start_timestamp_ms is None or stats.end_timestamp_ms is None:
        return 1.0
    expected = int((stats.end_timestamp_ms - stats.start_timestamp_ms) // MINUTE_MS) + 1
    return float(stats.missing_minutes / expected) if expected > 0 else 1.0


def run(project_root: Path, lab_root: Path, history_root: Path, output_root: Path, seed: int, allow_conflicts: bool) -> dict[str, Any]:
    base.VERSION = VERSION
    base.load_canonical_kline = load_canonical_kline
    base.recompute_returns = recompute_returns
    base._minute_frame = minute_frame
    base.simulate = simulate
    manifest = base.run(project_root, lab_root, history_root, output_root, seed, allow_conflicts)
    integrity = manifest.get("integrity", [])
    max_gap_ratio = max((_gap_ratio(base.IntegrityStats(**item)) for item in integrity), default=1.0)
    decision_path = output_root / "candidate-decision.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    decision["maximum_missing_minute_ratio"] = max_gap_ratio
    decision["gap_policy"] = "Trades without entry/exit prices are removed. Portfolio exposure is forced to zero before and during every missing-minute segment."
    decision["benign_duplicate_policy"] = "Volume refreshes, mutable final candles and <=0.10 bps monthly/legacy rounding overlaps are canonicalised to monthly data. Material OHLC conflicts still abort."
    if max_gap_ratio > 0.01:
        decision["status"] = "research_only"
        decision["integrity_pass"] = False
        decision["integrity_limitation"] = f"Missing-minute ratio is {max_gap_ratio:.2%}, above the 1% shadow/paper threshold. Results remain usable for diagnosis only."
    decision_path.write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest["version"] = VERSION
    manifest["decision"] = decision
    manifest["integrity_policy"] = {
        "hard_ohlc_conflicts": "abort unless explicitly overridden",
        "benign_refresh_overlaps": "canonicalise with monthly source priority",
        "missing_price_trade": "drop and report",
        "missing_minute_portfolio": "force exposure to zero",
        "maximum_gap_ratio_for_shadow_or_paper": 0.01,
    }
    (output_root / "portfolio-validation-manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=True), encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    args = base.parse_args(argv)
    project = args.project_root.resolve()
    lab = (args.lab_root or project / "lab-data" / "labs" / "multiscale-cloud-common-v010").resolve()
    history = (args.history_root or project / "lab-data" / "historical").resolve()
    output = (args.output_root or project / "lab-data" / "labs" / "portfolio-validation-v011").resolve()
    print(f"PEPE Quant Lab v{VERSION} Portfolio Validation")
    manifest = run(project, lab, history, output, args.seed, args.allow_conflicting_duplicates)
    print(json.dumps(manifest["decision"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
