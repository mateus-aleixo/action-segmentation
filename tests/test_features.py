"""The CPU feature loader: centring and the motion cue, on a small array."""
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from train_mstcn import make_loader  # noqa: E402


def test_loader_centres_and_adds_motion():
    f = np.random.default_rng(0).standard_normal((3, 6)).astype(np.float32) + 5
    with tempfile.TemporaryDirectory() as tmp:
        np.save(Path(tmp) / "v.npy", f)
        centred = make_loader(Path(tmp), 0, center=True)("v.txt")
        motion = make_loader(Path(tmp), 2)("v.txt")
        both = make_loader(Path(tmp), 2, center=True)("v.txt")

    assert centred.shape == (3, 6)
    assert np.allclose(centred.mean(axis=1), 0, atol=1e-6)
    assert np.allclose(centred + f.mean(axis=1, keepdims=True), f)

    assert motion.shape == (6, 6)
    assert np.array_equal(motion[:3], f)
    assert np.array_equal(motion[3:, :2], f[:, :2] - f[:, :1])  # the first k frames take frame 0
    assert np.array_equal(motion[3:, 2:], f[:, 2:] - f[:, :-2])
    assert np.allclose(both[3:], motion[3:], atol=1e-6)  # centring leaves the motion cue as it was
