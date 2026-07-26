from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pepe_quant.research.portfolio_validation_v011 import (
    FROZEN_TRACKS,
    _metrics,
    _target,
    select_frozen,
)


def test_frozen_tracks_are_diversified() -> None:
    core = [track for track in FROZEN_TRACKS if track["weight"] > 0]
    assert len(core) == 3
    assert len({track["family"] for track in core}) == 3
    assert abs(sum(float(track["weight"]) for track in core) - 1.0) < 1e-12


def test_select_frozen_matches_profile_horizon() -> None:
    rows = []
    for index, track in enumerate(FROZEN_TRACKS):
        rows.append(
            {
                "strategy": track["strategy"],
                "profile": track["profile"],
                "horizon_minutes": track["horizon_minutes"],
                "fold": "1",
                "entry_timestamp_ms": 1_700_000_000_000 + index * 60_000,
                "exit_timestamp_ms": 1_700_000_000_000 + (index + 10) * 60_000,
                "direction": 1,
                "source_row": index,
            }
        )
    rows.append({**rows[0], "profile": "wrong", "source_row": 100})
    selected, report = select_frozen(pd.DataFrame(rows))
    assert len(selected) == len(FROZEN_TRACKS)
    assert all(item["matched_trades"] == 1 for item in report)


def test_target_uses_shared_position_not_trade_count() -> None:
    index = np.arange(0, 11) * 60_000
    trades = pd.DataFrame(
        [
            {"entry_timestamp_ms": 60_000, "exit_timestamp_ms": 300_000, "direction": 1},
            {"entry_timestamp_ms": 120_000, "exit_timestamp_ms": 240_000, "direction": 1},
        ]
    )
    target = _target(index, trades, 0.4)
    assert target.max() == 0.4
    assert target[2] == 0.4
    assert target[5] == 0.0


def test_metrics_profit_factor() -> None:
    frame = pd.DataFrame({"net_bps": [10.0, 5.0, -3.0, -2.0]})
    metrics = _metrics(frame)
    assert metrics["trades"] == 4
    assert metrics["mean_bps"] == 2.5
    assert metrics["profit_factor"] == 3.0
