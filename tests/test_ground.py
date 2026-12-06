"""Synthetic checks of the ground and noise filters: a tilted plane with a box building, a tree-like
cloud and a few floating outliers."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lidarclass.ground import noise_sor, smrf  # noqa: E402


def scene(seed: int = 0):
    rng = np.random.default_rng(seed)
    n = 60_000
    x, y = rng.uniform(0, 100, n), rng.uniform(0, 100, n)
    z = 0.02 * x + rng.normal(0, 0.03, n)                          # gentle slope, 2 %
    truth = np.ones(n, bool)
    b = (x > 40) & (x < 60) & (y > 40) & (y < 60)                   # 20 x 20 m roof, 8 m high
    z[b] += 8.0; truth[b] = False
    t = (x - 20) ** 2 + (y - 80) ** 2 < 16                          # tree crown of radius 4 m
    z[t] += rng.uniform(3, 10, t.sum()); truth[t] = False
    return x, y, z, truth


def test_smrf_separates_roof_and_tree_from_ground():
    x, y, z, truth = scene()
    ground, _, _ = smrf(x, y, z, np.ones_like(truth))
    assert (ground & truth).sum() / truth.sum() > 0.97                 # ground kept
    assert (ground & ~truth).sum() / (~truth).sum() < 0.01             # roof and crown rejected


def test_smrf_only_uses_candidates():
    x, y, z, truth = scene()
    cand = np.ones_like(truth); cand[::2] = False
    ground, _, _ = smrf(x, y, z, cand)
    assert not ground[~cand].any()


def test_noise_sor_flags_floating_points():
    rng = np.random.default_rng(1)
    xyz = np.c_[rng.uniform(0, 50, (20_000, 2)), rng.normal(0, 0.05, 20_000)]
    out = np.array([[25, 25, 60], [10, 40, -30], [45, 5, 80]], float)
    flags = noise_sor(np.vstack([xyz, out]))
    assert flags[-3:].all()
    assert flags[:-3].mean() < 0.02
