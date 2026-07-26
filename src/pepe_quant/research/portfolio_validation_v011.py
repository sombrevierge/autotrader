from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

VERSION = "0.11.0"
MINUTE_MS = 60_000
BASE_COST_BPS = 13.0

FROZEN_TRACKS = (
    {"strategy": "post_spike_reversal", "profile": "six_week", "horizon_minutes": 240, "family": "event", "weight": 0.40, "role": "core"},
    {"strategy": "flow_absorption_reversal", "profile": "fortnight", "horizon_minutes": 240, "family": "trade_flow", "weight": 0.35, "role": "core"},
    {"strategy": "slow_mean_reversion", "profile": "monthly", "horizon_minutes": 1440, "family": "swing", "weight": 0.25, "role": "core"},
    {"strategy": "basis_reversion", "profile": "six_week", "horizon_minutes": 720, "family": "derivatives", "weight": 0.0, "role": "shadow"},
)

EXECUTION_SCENARIOS = (
    {"name": "maker_maker", "roundtrip_cost_bps": 4.0, "fill_probability": 0.65, "entry_delay_minutes": 2, "slippage_multiplier": 0.50},
    {"name": "maker_taker", "roundtrip_cost_bps": 8.0, "fill_probability": 0.85, "entry_delay_minutes": 1, "slippage_multiplier": 0.80},
    {"name": "taker_taker", "roundtrip_cost_bps": 13.0, "fill_probability": 1.00, "entry_delay_minutes": 0, "slippage_multiplier": 1.00},
    {"name": "stressed", "roundtrip_cost_bps": 20.0, "fill_probability": 0.80, "entry_delay_minutes": 3, "slippage_multiplier": 1.50},
)


@dataclass(frozen=True)
class IntegrityStats:
    symbol: str
    physical_files: int
    physical_rows: int
    unique_rows: int
    duplicate_rows: int
    conflicting_duplicate_timestamps: int
    missing_minutes: int
    largest_gap_minutes: int
    start_timestamp_ms: int | None
    end_timestamp_ms: int | None
    status: str
    error_samples: tuple[str, ...]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=True), encoding="utf-8")


def _col(frame: pd.DataFrame, names: Sequence[str], required: bool = False) -> str | None:
    lower = {str(c).lower(): str(c) for c in frame.columns}
    for name in names:
        if name.lower() in lower:
            return lower[name.lower()]
    if required:
        raise KeyError(f"Required column missing. Tried: {', '.join(names)}")
    return None


def _timestamp_ms(values: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(values):
        return (pd.to_datetime(values, utc=True, errors="coerce").astype("int64") // 1_000_000).astype("Int64")
    numeric = pd.to_numeric(values, errors="coerce")
    finite = numeric[np.isfinite(numeric)]
    if not finite.empty:
        median = float(finite.abs().median())
        if median < 20_000_000_000:
            numeric *= 1000.0
        elif median > 20_000_000_000_000:
            numeric /= 1000.0
        return numeric.round().astype("Int64")
    return (pd.to_datetime(values, utc=True, errors="coerce").astype("int64") // 1_000_000).astype("Int64")


def _monthly(path: Path) -> bool:
    return bool(re.search(r"/year=\d{4}/month=\d{2}/data\.parquet$", path.as_posix()))


def _read_kline(path: Path) -> pd.DataFrame:
    frame = pq.ParquetFile(path).read().to_pandas()
    ts = _col(frame, ("timestamp_ms", "start_time", "open_time", "timestamp", "time", "ts_ms", "ts"), True)
    result = pd.DataFrame({"timestamp_ms": _timestamp_ms(frame[ts])})
    aliases = {
        "open": ("open", "open_price", "o"),
        "high": ("high", "high_price", "h"),
        "low": ("low", "low_price", "l"),
        "close": ("close", "close_price", "c"),
        "volume": ("volume", "v"),
        "turnover": ("turnover", "quote_volume", "quote_turnover"),
    }
    for canonical, names in aliases.items():
        source = _col(frame, names)
        result[canonical] = pd.to_numeric(frame[source], errors="coerce") if source else np.nan
    result["source_path"] = str(path)
    result["priority"] = 0 if _monthly(path) else 1
    result = result.dropna(subset=["timestamp_ms", "close"])
    result["timestamp_ms"] = result["timestamp_ms"].astype(np.int64)
    return result


def load_canonical_kline(history_root: Path, symbol: str) -> tuple[pd.DataFrame, IntegrityStats]:
    root = history_root / "exchange=bybit" / "category=linear" / f"symbol={symbol}" / "dataset=kline"
    files = sorted(root.rglob("*.parquet")) if root.exists() else []
    frames: list[pd.DataFrame] = []
    errors: list[str] = []
    physical_rows = 0
    for path in files:
        try:
            frame = _read_kline(path)
            physical_rows += len(frame)
            frames.append(frame)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{path}: {type(exc).__name__}: {exc}")
    if not frames:
        stats = IntegrityStats(symbol, len(files), physical_rows, 0, 0, 0, 0, 0, None, None, "failed", tuple(errors[:10] or ["No readable files"]))
        return pd.DataFrame(), stats

    combined = pd.concat(frames, ignore_index=True).sort_values(["timestamp_ms", "priority", "source_path"], kind="mergesort")
    duplicate_rows = int(combined.duplicated("timestamp_ms", keep="first").sum())
    conflicts = 0
    conflict_samples: list[str] = []
    value_cols = ["open", "high", "low", "close", "volume", "turnover"]
    duplicated = combined[combined.duplicated("timestamp_ms", keep=False)]
    for timestamp, group in duplicated.groupby("timestamp_ms", sort=False):
        if len(group[value_cols].round(12).drop_duplicates()) > 1:
            conflicts += 1
            if len(conflict_samples) < 10:
                conflict_samples.append(f"timestamp_ms={int(timestamp)}")
    canonical = combined.drop_duplicates("timestamp_ms", keep="first").sort_values("timestamp_ms").reset_index(drop=True)
    timestamps = canonical["timestamp_ms"].to_numpy(np.int64)
    gaps = np.diff(timestamps) // MINUTE_MS if len(timestamps) > 1 else np.array([], dtype=np.int64)
    missing = int(np.maximum(gaps - 1, 0).sum()) if len(gaps) else 0
    largest = int(gaps.max()) if len(gaps) else 0
    status = "failed" if conflicts else ("warning" if errors else "ok")
    stats = IntegrityStats(
        symbol=symbol,
        physical_files=len(files),
        physical_rows=physical_rows,
        unique_rows=len(canonical),
        duplicate_rows=duplicate_rows,
        conflicting_duplicate_timestamps=conflicts,
        missing_minutes=missing,
        largest_gap_minutes=largest,
        start_timestamp_ms=int(timestamps[0]) if len(timestamps) else None,
        end_timestamp_ms=int(timestamps[-1]) if len(timestamps) else None,
        status=status,
        error_samples=tuple((errors + conflict_samples)[:10]),
    )
    return canonical, stats


def _discover_trades(lab_root: Path) -> Path:
    paths = list(lab_root.rglob("strategy-trades.csv"))
    if not paths:
        raise FileNotFoundError(f"strategy-trades.csv not found below {lab_root}")
    paths.sort(key=lambda p: ("rule-portfolio" in p.as_posix(), p.stat().st_size), reverse=True)
    return paths[0]


def _direction(values: pd.Series) -> pd.Series:
    def parse(value: Any) -> float:
        text = str(value).strip().lower()
        if text in {"long", "buy", "1", "+1", "bull", "up"}:
            return 1.0
        if text in {"short", "sell", "-1", "bear", "down"}:
            return -1.0
        number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        return np.nan if pd.isna(number) or float(number) == 0 else (1.0 if float(number) > 0 else -1.0)
    return values.map(parse)


def load_trades(path: Path) -> pd.DataFrame:
    raw = pd.read_csv(path)
    strategy = _col(raw, ("strategy", "strategy_name", "signal_name"), True)
    profile = _col(raw, ("profile", "window_profile", "walkforward_profile"))
    horizon = _col(raw, ("horizon_minutes", "horizon", "holding_minutes"), True)
    fold = _col(raw, ("fold", "fold_id", "test_fold", "walkforward_fold"))
    entry = _col(raw, ("entry_timestamp_ms", "timestamp_ms", "entry_time", "entry_timestamp", "opened_at", "signal_timestamp_ms"), True)
    exit_ = _col(raw, ("exit_timestamp_ms", "exit_time", "exit_timestamp", "closed_at"))
    side = _col(raw, ("direction", "side", "signal", "position"), True)
    gross = _col(raw, ("gross_return_bps", "gross_bps", "gross_pnl_bps", "return_bps"))
    net = _col(raw, ("net_return_bps", "net_bps", "net_pnl_bps"))
    out = pd.DataFrame()
    out["strategy"] = raw[strategy].astype(str)
    out["profile"] = raw[profile].astype(str) if profile else "unknown"
    out["horizon_minutes"] = pd.to_numeric(raw[horizon], errors="coerce").astype("Int64")
    out["fold"] = raw[fold].astype(str) if fold else "0"
    out["entry_timestamp_ms"] = _timestamp_ms(raw[entry])
    out["exit_timestamp_ms"] = _timestamp_ms(raw[exit_]) if exit_ else out["entry_timestamp_ms"] + out["horizon_minutes"] * MINUTE_MS
    out["direction"] = _direction(raw[side])
    if gross:
        out["source_gross_bps"] = pd.to_numeric(raw[gross], errors="coerce")
    elif net:
        out["source_gross_bps"] = pd.to_numeric(raw[net], errors="coerce") + BASE_COST_BPS
    else:
        out["source_gross_bps"] = np.nan
    out["source_row"] = np.arange(len(out), dtype=np.int64)
    out = out.dropna(subset=["entry_timestamp_ms", "exit_timestamp_ms", "horizon_minutes", "direction"])
    out["entry_timestamp_ms"] = out["entry_timestamp_ms"].astype(np.int64)
    out["exit_timestamp_ms"] = out["exit_timestamp_ms"].astype(np.int64)
    out["horizon_minutes"] = out["horizon_minutes"].astype(int)
    out["direction"] = out["direction"].astype(int)
    return out.sort_values(["entry_timestamp_ms", "strategy"]).reset_index(drop=True)


def select_frozen(trades: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    parts: list[pd.DataFrame] = []
    report: list[dict[str, Any]] = []
    for track in FROZEN_TRACKS:
        mask = trades["strategy"].eq(track["strategy"]) & trades["horizon_minutes"].eq(track["horizon_minutes"])
        if trades["profile"].ne("unknown").any():
            mask &= trades["profile"].eq(track["profile"])
        part = trades.loc[mask].copy()
        part["family"] = track["family"]
        part["track_weight"] = track["weight"]
        part["track_role"] = track["role"]
        parts.append(part)
        report.append({**track, "matched_trades": int(len(part))})
    return pd.concat(parts, ignore_index=True).sort_values("entry_timestamp_ms"), report


def _prices(kline: pd.DataFrame, timestamps: pd.Series) -> pd.Series:
    left = pd.DataFrame({"timestamp_ms": timestamps.astype(np.int64), "_row": np.arange(len(timestamps))})
    right = kline[["timestamp_ms", "close"]].dropna().sort_values("timestamp_ms")
    merged = pd.merge_asof(left.sort_values("timestamp_ms"), right, on="timestamp_ms", direction="nearest", tolerance=2 * MINUTE_MS).sort_values("_row")
    return pd.Series(merged["close"].to_numpy(float), index=timestamps.index)


def recompute_returns(trades: pd.DataFrame, markets: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    out = trades.copy()
    for symbol, market in markets.items():
        entry = _prices(market, out["entry_timestamp_ms"])
        exit_ = _prices(market, out["exit_timestamp_ms"])
        gross = out["direction"].to_numpy(float) * (exit_.to_numpy() / entry.to_numpy() - 1.0) * 10_000.0
        out[f"{symbol.lower()}_gross_bps"] = gross
        out[f"{symbol.lower()}_net_bps"] = gross - BASE_COST_BPS
    out["net_bps"] = out["1000pepeusdt_net_bps"]
    return out


def regimes(markets: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    out = markets["1000PEPEUSDT"][["timestamp_ms", "close"]].rename(columns={"close": "pepe_close"}).sort_values("timestamp_ms")
    for symbol, short in (("BTCUSDT", "btc"), ("DOGEUSDT", "doge"), ("ETHUSDT", "eth")):
        right = markets[symbol][["timestamp_ms", "close"]].rename(columns={"close": f"{short}_close"}).sort_values("timestamp_ms")
        out = pd.merge_asof(out, right, on="timestamp_ms", direction="nearest", tolerance=2 * MINUTE_MS)
    close = out["pepe_close"]
    out["btc_return_24h"] = out["btc_close"].pct_change(1440)
    out["doge_return_4h"] = out["doge_close"].pct_change(240)
    out["btc_return_4h"] = out["btc_close"].pct_change(240)
    out["pepe_return_4h"] = close.pct_change(240)
    out["volatility_6h"] = np.log(close).diff().rolling(360, min_periods=120).std() * math.sqrt(360)
    fast = close.ewm(span=120, adjust=False, min_periods=120).mean()
    slow = close.ewm(span=720, adjust=False, min_periods=360).mean()
    out["trend_score_bps"] = (fast / slow - 1.0) * 10_000.0
    out["residual_4h"] = out["pepe_return_4h"] - 0.5 * out["btc_return_4h"] - 0.5 * out["doge_return_4h"]
    return out


def attach_regimes(trades: pd.DataFrame, regime_frame: pd.DataFrame) -> pd.DataFrame:
    right = regime_frame.rename(columns={"timestamp_ms": "entry_timestamp_ms"}).sort_values("entry_timestamp_ms")
    return pd.merge_asof(trades.sort_values("entry_timestamp_ms"), right, on="entry_timestamp_ms", direction="backward", tolerance=5 * MINUTE_MS)


def _fold_key(value: Any) -> tuple[int, str]:
    match = re.search(r"-?\d+", str(value))
    return (int(match.group(0)) if match else 0, str(value))


def _metrics(frame: pd.DataFrame, column: str = "net_bps") -> dict[str, float]:
    values = pd.to_numeric(frame[column], errors="coerce").dropna()
    if values.empty:
        return {"trades": 0, "mean_bps": np.nan, "total_bps": 0.0, "win_rate": np.nan, "profit_factor": np.nan}
    wins = float(values[values > 0].sum())
    losses = float(-values[values < 0].sum())
    return {"trades": int(len(values)), "mean_bps": float(values.mean()), "total_bps": float(values.sum()), "win_rate": float((values > 0).mean()), "profit_factor": wins / losses if losses else float("inf")}


def _gate_masks(frame: pd.DataFrame, calibration: pd.DataFrame) -> dict[str, pd.Series]:
    vol = float(calibration["volatility_6h"].median())
    trend = float(calibration["trend_score_bps"].abs().median())
    residual = float(calibration["residual_4h"].abs().quantile(0.65))
    return {
        "all": pd.Series(True, index=frame.index),
        "high_vol": frame["volatility_6h"] >= vol,
        "low_vol": frame["volatility_6h"] < vol,
        "range": frame["trend_score_bps"].abs() <= trend,
        "trend_up": frame["trend_score_bps"] > trend,
        "trend_down": frame["trend_score_bps"] < -trend,
        "btc_risk_on": frame["btc_return_24h"] > 0,
        "btc_risk_off": frame["btc_return_24h"] <= 0,
        "residual_extreme": frame["residual_4h"].abs() >= residual,
        "high_vol_range": (frame["volatility_6h"] >= vol) & (frame["trend_score_bps"].abs() <= trend),
    }


def sequential_gates(trades: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    kept: list[pd.DataFrame] = []
    rows: list[dict[str, Any]] = []
    for strategy, strategy_frame in trades.groupby("strategy", sort=False):
        folds = sorted(strategy_frame["fold"].unique(), key=_fold_key)
        for index, fold in enumerate(folds):
            current = strategy_frame[strategy_frame["fold"] == fold].copy()
            previous = folds[:index]
            calibration = strategy_frame[strategy_frame["fold"].isin(previous)].copy()
            selected = "all"
            score = np.nan
            if len(previous) >= 2 and len(calibration) >= 60:
                candidates: list[tuple[str, float]] = []
                for name, mask in _gate_masks(calibration, calibration).items():
                    subset = calibration.loc[mask.fillna(False)]
                    fold_means = subset.groupby("fold")["net_bps"].mean().dropna()
                    if len(subset) < 30 or len(fold_means) < 2:
                        value = -float("inf")
                    else:
                        stderr = float(fold_means.std(ddof=1) / math.sqrt(len(fold_means)))
                        value = float(fold_means.mean() - 0.75 * stderr + 0.10 * fold_means.median())
                    candidates.append((name, value))
                candidates.sort(key=lambda item: item[1], reverse=True)
                all_score = dict(candidates)["all"]
                if candidates[0][0] != "all" and np.isfinite(candidates[0][1]) and candidates[0][1] >= all_score + 1.0:
                    selected, score = candidates[0]
            mask = _gate_masks(current, calibration if not calibration.empty else current)[selected].fillna(False)
            accepted = current.loc[mask].copy()
            accepted["selected_regime_gate"] = selected
            accepted["gate_evaluable"] = len(previous) >= 2
            kept.append(accepted)
            rows.append({"strategy": strategy, "fold": fold, "selected_gate": selected, "calibration_folds": len(previous), "calibration_score": score, **{f"test_{k}": v for k, v in _metrics(accepted).items()}})
    return pd.concat(kept, ignore_index=True), pd.DataFrame(rows)


def placebo(trades: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for strategy, frame in trades.groupby("strategy", sort=False):
        for symbol in ("1000PEPEUSDT", "BTCUSDT", "ETHUSDT", "DOGEUSDT"):
            column = f"{symbol.lower()}_net_bps"
            metric = _metrics(frame.rename(columns={column: "_value"}), "_value")
            rows.append({"strategy": strategy, "asset": symbol, **metric})
    return pd.DataFrame(rows)


def _uniform(ids: pd.Series, seed: int, scenario: str) -> np.ndarray:
    values = []
    for value in ids.astype(str):
        digest = hashlib.sha256(f"{seed}|{scenario}|{value}".encode()).digest()
        values.append(int.from_bytes(digest[:8], "big") / float(2**64 - 1))
    return np.asarray(values)


def _scenario_trades(trades: pd.DataFrame, scenario: Mapping[str, Any], seed: int) -> tuple[pd.DataFrame, int]:
    ids = trades["strategy"].astype(str) + "|" + trades["fold"].astype(str) + "|" + trades["entry_timestamp_ms"].astype(str) + "|" + trades["source_row"].astype(str)
    mask = _uniform(ids, seed, str(scenario["name"])) <= float(scenario["fill_probability"])
    dropped = int((~mask).sum())
    out = trades.loc[mask].copy()
    out["entry_timestamp_ms"] += int(scenario["entry_delay_minutes"]) * MINUTE_MS
    return out[out["entry_timestamp_ms"] < out["exit_timestamp_ms"]], dropped


def _minute_frame(kline: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    frame = kline[(kline["timestamp_ms"] >= start) & (kline["timestamp_ms"] <= end)][["timestamp_ms", "close"]].drop_duplicates("timestamp_ms").sort_values("timestamp_ms")
    index = np.arange(start, end + MINUTE_MS, MINUTE_MS, dtype=np.int64)
    frame = frame.set_index("timestamp_ms").reindex(index)
    frame.index.name = "timestamp_ms"
    frame["close"] = frame["close"].ffill(limit=5)
    frame["return_bps"] = np.log(frame["close"]).diff().fillna(0.0) * 10_000.0
    return frame.reset_index()


def _target(index: np.ndarray, trades: pd.DataFrame, weight: float) -> np.ndarray:
    delta = np.zeros(len(index) + 1)
    for row in trades.itertuples(index=False):
        start = int(np.searchsorted(index, int(row.entry_timestamp_ms), side="left"))
        end = int(np.searchsorted(index, int(row.exit_timestamp_ms), side="left"))
        if start >= len(index) or start >= end:
            continue
        delta[max(start, 0)] += float(np.sign(row.direction))
        delta[min(end, len(index))] -= float(np.sign(row.direction))
    return np.sign(np.cumsum(delta[:-1])) * weight


def simulate(trades: pd.DataFrame, kline: pd.DataFrame, scenario: Mapping[str, Any], seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    fills, dropped = _scenario_trades(trades[trades["track_weight"] > 0].copy(), scenario, seed)
    if fills.empty:
        raise RuntimeError(f"No fills for {scenario['name']}")
    minute = _minute_frame(kline, int(fills["entry_timestamp_ms"].min()), int(fills["exit_timestamp_ms"].max()))
    index = minute["timestamp_ms"].to_numpy(np.int64)
    desired = np.zeros(len(index))
    for track in FROZEN_TRACKS:
        if track["weight"] <= 0:
            continue
        subset = fills[fills["strategy"].eq(track["strategy"]) & fills["horizon_minutes"].eq(track["horizon_minutes"])]
        desired += _target(index, subset, float(track["weight"]))
    desired = np.clip(desired, -1.0, 1.0)
    exposure = np.zeros(len(desired))
    for i in range(1, len(desired)):
        exposure[i] = desired[i] if abs(desired[i] - exposure[i - 1]) >= 0.05 else exposure[i - 1]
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
    }
    return equity, metrics


def marginal_contribution(trades: pd.DataFrame, kline: pd.DataFrame, seed: int) -> pd.DataFrame:
    scenario = next(item for item in EXECUTION_SCENARIOS if item["name"] == "taker_taker")
    _, full = simulate(trades, kline, scenario, seed)
    rows = []
    for track in FROZEN_TRACKS:
        if track["weight"] <= 0:
            continue
        reduced = trades[~trades["strategy"].eq(track["strategy"])]
        try:
            _, without = simulate(reduced, kline, scenario, seed)
            without_net = without["net_total_bps"]
        except RuntimeError:
            without_net = 0.0
        rows.append({"strategy": track["strategy"], "full_portfolio_net_bps": full["net_total_bps"], "portfolio_without_strategy_net_bps": without_net, "marginal_contribution_bps": full["net_total_bps"] - without_net})
    return pd.DataFrame(rows)


def run(project_root: Path, lab_root: Path, history_root: Path, output_root: Path, seed: int, allow_conflicts: bool) -> dict[str, Any]:
    output_root.mkdir(parents=True, exist_ok=True)
    symbols = ("1000PEPEUSDT", "BTCUSDT", "ETHUSDT", "DOGEUSDT")
    markets: dict[str, pd.DataFrame] = {}
    integrity: list[IntegrityStats] = []
    for symbol in symbols:
        market, stats = load_canonical_kline(history_root, symbol)
        markets[symbol] = market
        integrity.append(stats)
        print(f"[integrity] {symbol}: physical={stats.physical_rows} unique={stats.unique_rows} duplicates={stats.duplicate_rows} conflicts={stats.conflicting_duplicate_timestamps} missing={stats.missing_minutes}")
    pd.DataFrame([asdict(item) for item in integrity]).to_csv(output_root / "data-integrity.csv", index=False)
    _json(output_root / "data-integrity.json", [asdict(item) for item in integrity])
    if not allow_conflicts and any(item.conflicting_duplicate_timestamps for item in integrity):
        raise RuntimeError("Conflicting duplicate OHLCV timestamps found. Validation stopped.")
    if any(markets[symbol].empty for symbol in symbols):
        raise RuntimeError("A required market has no readable kline history")

    trades_path = _discover_trades(lab_root)
    frozen, selection = select_frozen(load_trades(trades_path))
    _json(output_root / "frozen-track-selection.json", selection)
    missing = [item["strategy"] for item in selection if item["role"] == "core" and item["matched_trades"] == 0]
    if missing:
        raise RuntimeError(f"Missing frozen core tracks: {missing}")
    recomputed = recompute_returns(frozen, markets)
    recomputed.to_csv(output_root / "frozen-trades-recomputed.csv", index=False)
    enriched = attach_regimes(recomputed, regimes(markets))
    gated, gate_report = sequential_gates(enriched)
    gate_report.to_csv(output_root / "regime-gate-walkforward.csv", index=False)
    gated.to_csv(output_root / "regime-gated-trades.csv", index=False)
    evaluable = gated[gated["gate_evaluable"].fillna(False)].copy()
    if evaluable.empty:
        evaluable = gated.copy()
    placebo(evaluable).to_csv(output_root / "cross-asset-placebo.csv", index=False)
    evaluable.assign(entry_day=pd.to_datetime(evaluable["entry_timestamp_ms"], unit="ms", utc=True).dt.floor("D")).pivot_table(index="entry_day", columns="strategy", values="net_bps", aggfunc="sum", fill_value=0.0).corr(min_periods=5).to_csv(output_root / "strategy-daily-correlation.csv")

    scenario_metrics = []
    for scenario in EXECUTION_SCENARIOS:
        equity, metrics = simulate(evaluable, markets["1000PEPEUSDT"], scenario, seed)
        equity.to_csv(output_root / f"portfolio-equity-{scenario['name']}.csv", index=False)
        scenario_metrics.append(metrics)
        print(f"[portfolio] {scenario['name']}: net={metrics['net_total_bps']:.2f}bps max_dd={metrics['maximum_drawdown_bps']:.2f}bps positive_months={metrics['positive_month_ratio']:.1%}")
    pd.DataFrame(scenario_metrics).to_csv(output_root / "execution-sensitivity.csv", index=False)
    marginal = marginal_contribution(evaluable, markets["1000PEPEUSDT"], seed)
    marginal.to_csv(output_root / "portfolio-marginal-contribution.csv", index=False)

    scenario_map = {item["scenario"]: item for item in scenario_metrics}
    maker = scenario_map["maker_taker"]
    taker = scenario_map["taker_taker"]
    positive_marginals = int((marginal["marginal_contribution_bps"] > 0).sum())
    integrity_pass = all(item.conflicting_duplicate_timestamps == 0 and item.unique_rows > 0 for item in integrity)
    paper = integrity_pass and maker["net_total_bps"] > 0 and taker["net_total_bps"] > 0 and maker["positive_month_ratio"] >= 0.60 and taker["positive_month_ratio"] >= 0.60 and positive_marginals >= 2
    shadow = integrity_pass and maker["net_total_bps"] > 0 and maker["positive_month_ratio"] >= 0.50 and positive_marginals >= 1
    decision = {"status": "paper_candidate" if paper else ("shadow_candidate" if shadow else "research_only"), "integrity_pass": integrity_pass, "positive_marginal_strategies": positive_marginals, "maker_taker_net_bps": maker["net_total_bps"], "taker_taker_net_bps": taker["net_total_bps"], "note": "No capital or leverage increase is authorised. A future untouched holdout remains mandatory."}
    _json(output_root / "candidate-decision.json", decision)

    freeze = {"created_at": _now(), "version": VERSION, "source_strategy_trades": str(trades_path), "source_strategy_trades_sha256": hashlib.sha256(trades_path.read_bytes()).hexdigest(), "data_end_timestamp_ms": min(item.end_timestamp_ms for item in integrity if item.end_timestamp_ms is not None), "tracks": list(FROZEN_TRACKS), "execution_scenarios": list(EXECUTION_SCENARIOS), "methodology_note": "The inspected 206-day interval is research data. These rules are frozen for subsequent unseen data."}
    _json(output_root / "frozen-strategies-v011.json", freeze)
    manifest = {"created_at": _now(), "version": VERSION, "project_root": str(project_root), "lab_root": str(lab_root), "history_root": str(history_root), "output_root": str(output_root), "integrity": [asdict(item) for item in integrity], "matched_tracks": selection, "input_trades": len(frozen), "evaluable_trades": len(evaluable), "scenario_metrics": scenario_metrics, "decision": decision, "outputs": sorted(path.name for path in output_root.iterdir() if path.is_file())}
    _json(output_root / "portfolio-validation-manifest.json", manifest)
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PEPE Quant Lab v0.11 portfolio validation")
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--lab-root", type=Path)
    parser.add_argument("--history-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-conflicting-duplicates", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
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
