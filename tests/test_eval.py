"""The segmentation metrics on short label sequences worked out by hand."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mstcn.eval import edit_score, f_score, get_labels_start_end_time  # noqa: E402

BG = "background"


def test_segments_leave_out_background():
    labels, starts, ends = get_labels_start_end_time([BG, "a", "a", "b", BG, "b"])
    assert (labels, starts, ends) == (["a", "b", "b"], [1, 3, 5], [3, 4, 6])


def test_edit_score_counts_segments_not_frames():
    gt = ["a"] * 3 + ["c"] * 3
    assert edit_score(gt, gt) == 100
    assert edit_score(["a"] * 5 + ["c"], gt) == 100  # boundaries moved, same segments
    assert edit_score(["a", "a", "b", "b", "c", "c"], gt) == pytest.approx(200 / 3)  # one extra of three


def test_f_score_depends_on_overlap():
    gt = ["a"] * 10 + ["b"] * 10
    pred = ["a"] * 15 + ["b"] * 5  # IoU 10/15 for a, 5/10 for b
    assert f_score(gt, gt, 0.5) == (2, 0, 0)
    assert f_score(pred, gt, 0.5) == (2, 0, 0)
    assert f_score(pred, gt, 0.75) == (0, 2, 2)
