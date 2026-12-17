"""Unit tests for ColabCoder Google Drive training monitor watchdog."""

from __future__ import annotations

from datetime import datetime, timezone

from colab_coder.monitor_colab import compute_training_status, format_status_human


def test_compute_training_status_active_and_eta() -> None:
    t50 = datetime(2026, 12, 16, 17, 27, 26, tzinfo=timezone.utc)
    t100 = datetime(2026, 12, 16, 18, 1, 25, tzinfo=timezone.utc)
    now = datetime(2026, 12, 16, 18, 5, 25, tzinfo=timezone.utc)
    trainer_state = {
        "global_step": 100,
        "max_steps": 1542,
        "epoch": 0.1297,
        "log_history": [
            {"step": 5, "loss": 5.1407, "learning_rate": 1.4e-4},
            {"step": 100, "loss": 0.2412, "learning_rate": 1.38e-4},
        ],
    }
    status = compute_training_status(
        checkpoints=[(50, t50, "id50"), (100, t100, "id100")],
        trainer_state=trainer_state,
        now_utc=now,
    )
    assert status["state"] == "TRAINING"
    assert status["global_step"] == 100
    assert status["max_steps"] == 1542
    assert status["latest_loss"] == 0.2412
    assert status["first_loss"] == 5.1407
    assert 39.0 <= status["seconds_per_step"] <= 42.0
    assert status["estimated_inflight_step"] >= 105
    text = format_status_human(status)
    assert "checkpoint-100" in text and "0.2412" in text


def test_compute_training_status_stalled_and_completed() -> None:
    t50 = datetime(2026, 12, 16, 17, 0, 0, tzinfo=timezone.utc)
    now_late = datetime(2026, 12, 16, 19, 0, 0, tzinfo=timezone.utc)  # 120 mins later
    stalled = compute_training_status(
        checkpoints=[(50, t50, "id50")],
        trainer_state={"global_step": 50, "max_steps": 1542},
        now_utc=now_late,
        stall_threshold_minutes=75.0,
    )
    assert stalled["state"] == "STALLED"
    assert "CẢNH BÁO" in stalled["headline"]

    done = compute_training_status(
        checkpoints=[(1542, now_late, "id1542")],
        trainer_state={"global_step": 1542, "max_steps": 1542},
        run_summary={"status": "trained", "global_step": 1542},
        now_utc=now_late,
    )
    assert done["state"] == "COMPLETED"
    assert done["progress_pct"] == 100.0
