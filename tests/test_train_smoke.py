"""Training smoke tests.

A fast unit test mocks Ultralytics so we assert argument wiring (CPU forced,
defaults merged) without any real training. An opt-in ``slow`` test runs a genuine
1-epoch nano pass on the prepared dataset when it is available.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from acnevision.detection import train as train_mod


def test_train_detector_forces_cpu_and_merges_overrides(monkeypatch, tmp_path) -> None:
    captured: dict[str, object] = {}

    class FakeYOLO:
        def __init__(self, weights: str) -> None:
            captured["weights"] = weights

        def train(self, **kwargs):
            captured["train_kwargs"] = kwargs
            return "RESULT"

    fake_ultralytics = types.ModuleType("ultralytics")
    fake_ultralytics.YOLO = FakeYOLO
    # train_detector does `from ultralytics import YOLO` *inside* the function,
    # so swapping the module in sys.modules intercepts it with no real import.
    monkeypatch.setitem(sys.modules, "ultralytics", fake_ultralytics)

    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("names: [lesion]\nnc: 1\n")

    result = train_mod.train_detector(
        data_yaml,
        model_weights="yolo11n.pt",
        project=tmp_path / "models",
        run_name="smoke",
        epochs=1,
        imgsz=160,
    )

    assert result == "RESULT"
    assert captured["weights"] == "yolo11n.pt"
    kw = captured["train_kwargs"]
    assert kw["device"] == "cpu"  # hard CPU constraint
    assert kw["epochs"] == 1  # override applied
    assert kw["imgsz"] == 160  # override applied
    assert kw["name"] == "smoke"


@pytest.mark.slow
def test_real_tiny_training_runs(tmp_path) -> None:
    data_yaml = Path("data/processed/ACNE04/yolo/data.yaml")
    if not data_yaml.exists():
        pytest.skip("prepared YOLO dataset not available")
    train_mod.train_detector(
        data_yaml,
        model_weights="yolo11n.pt",
        project=tmp_path / "models",
        run_name="smoke",
        epochs=1,
        imgsz=160,
        batch=2,
    )
    assert (tmp_path / "models" / "smoke" / "weights" / "best.pt").exists()
