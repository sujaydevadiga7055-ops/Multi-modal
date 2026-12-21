import json
from pathlib import Path

import numpy as np
import pytest

from ml.calibration import Calibration, apply_calibration, binary_operating_point, checkpoint_digest, from_file
from ml.prepare import grouped_splits


def test_binary_boundary_can_move_decision_for_ranked_low_scores():
    scores = np.array([.000001, .000002, .000004, .000008, .000012, .000016])
    values = np.log(np.stack((1 - scores, scores), axis=1))
    boundary = binary_operating_point(values, [0, 0, 0, 1, 1, 1])
    calibration = Calibration(binary_boundary=boundary)
    decisions = []
    for score in scores:
        scores_by_class = apply_calibration({"manipulated": score, "real": 1 - score}, calibration)
        decisions.append(max(scores_by_class, key=scores_by_class.get))
    assert decisions == ["real"] * 3 + ["manipulated"] * 3


def test_old_calibration_sidecar_defaults_to_no_boundary(tmp_path):
    checkpoint = tmp_path / "state.pth"
    checkpoint.write_bytes(b"fixture")
    sidecar = tmp_path / "calibration.json"
    sidecar.write_text(json.dumps({"temperature": 2, "threshold": .7,
                                   "checkpoint_sha256": checkpoint_digest(checkpoint)}))
    assert from_file(sidecar, checkpoint) == Calibration(2, .7)
    checkpoint.write_bytes(b"another fixture")
    with pytest.raises(ValueError, match="digest"):
        from_file(sidecar, checkpoint)


def test_split_keeps_sources_across_identities_together():
    rows = [
        {"group": f"speaker-{group}", "source": f"source-{group // 2}", "label": label, "dataset": "dev"}
        for group in range(20) for label in ("real", "manipulated")
    ]
    rows.extend({"group": "new", "source": "holdout-source", "label": label, "dataset": "holdout"}
                for label in ("real", "manipulated"))
    grouped_splits(rows, {"holdout"}, 42)
    assert {row["split"] for row in rows if row["dataset"] == "dev"} == {"train", "validation"}
    assert {row["split"] for row in rows if row["dataset"] == "holdout"} == {"test"}
    for source in {row["source"] for row in rows}:
        assert len({row["split"] for row in rows if row["source"] == source}) == 1


@pytest.mark.parametrize("name", ("image", "audio", "video"))
def test_modality_notebook_code_compiles(name):
    path = Path(__file__).resolve().parents[1] / "notebooks" / f"{name}_training.ipynb"
    notebook = json.loads(path.read_text())
    assert len(notebook["cells"]) >= 6
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
