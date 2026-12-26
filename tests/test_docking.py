"""Metrics are checked against cases whose correct value is known by
construction: a perfect ranking, a random one, and an inverted one."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import docking as d

PDBQT = """MODEL 1
REMARK VINA RESULT:      -9.4      0.000      0.000
ATOM      1  C   LIG A   1       1.000   0.000   0.000  0.00  0.00     0.000 C
ATOM      2  C   LIG A   1       2.000   0.000   0.000  0.00  0.00     0.000 C
ATOM      3  N   LIG A   1       3.000   0.000   0.000  0.00  0.00     0.000 N
ENDMDL
MODEL 2
REMARK VINA RESULT:      -8.1      1.900      3.200
ATOM      1  C   LIG A   1       1.000   1.000   0.000  0.00  0.00     0.000 C
ATOM      2  C   LIG A   1       2.000   1.000   0.000  0.00  0.00     0.000 C
ATOM      3  N   LIG A   1       3.000   1.000   0.000  0.00  0.00     0.000 N
ENDMDL
"""


def test_pdbqt_parsing():
    poses = d.parse_pdbqt(PDBQT)
    assert len(poses) == 2
    assert poses[0].n_atoms == 3
    assert abs(poses[0].score + 9.4) < 1e-9
    assert poses[0].elements == ["C", "C", "N"]
    assert abs(poses[0].coords[2][0] - 3.0) < 1e-9


def test_rmsd_of_a_pure_translation_equals_the_shift():
    a = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])
    b = a + np.array([0.0, 1.5, 0.0])
    assert abs(d.rmsd(a, b) - 1.5) < 1e-9


def test_rmsd_is_zero_for_identical_coordinates():
    a = np.random.default_rng(0).normal(size=(12, 3))
    assert d.rmsd(a, a) < 1e-12


def test_symmetry_correction_recovers_a_flipped_ring():
    # Four atoms; the ring flip swaps two equivalent pairs.
    a = np.array([[0.0, 1, 0], [0, -1, 0], [1, 2, 0], [1, -2, 0]])
    b = a[[1, 0, 3, 2]]                     # the flipped assignment
    assert d.rmsd(a, b) > 1.0
    corrected = d.symmetry_corrected_rmsd(a, b,
                                          equivalent_atoms=[[0, 1], [2, 3]])
    assert corrected < 1e-9


def test_a_perfect_ranking_gives_auc_of_one():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    s = np.array([-10.0, -9.5, -9.0, -7.0, -6.5, -6.0, -5.5, -5.0])
    assert abs(d.roc_auc(s, y) - 1.0) < 1e-9


def test_an_inverted_ranking_gives_auc_of_zero():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    s = np.array([-5.0, -5.5, -6.0, -9.0, -9.5, -10.0, -10.5, -11.0])
    assert abs(d.roc_auc(s, y)) < 1e-9


def test_random_scores_give_auc_near_one_half():
    rng = np.random.default_rng(3)
    y = np.zeros(4000, int)
    y[:200] = 1
    aucs = [d.roc_auc(rng.normal(size=4000), y) for _ in range(5)]
    assert abs(np.mean(aucs) - 0.5) < 0.03


def test_enrichment_of_one_means_no_better_than_chance():
    rng = np.random.default_rng(7)
    y = np.zeros(5000, int)
    y[:250] = 1
    rng.shuffle(y)
    ef = [d.enrichment_factor(rng.normal(size=5000), y, 0.05)
          for _ in range(20)]
    assert abs(np.mean(ef) - 1.0) < 0.25


def test_maximum_enrichment_when_every_top_hit_is_active():
    n, n_act = 1000, 50
    y = np.zeros(n, int)
    y[:n_act] = 1
    s = np.arange(n, dtype=float)          # actives already at the top
    # Top 1% is 10 compounds, all active -> EF = 1 / (50/1000) = 20
    assert abs(d.enrichment_factor(s, y, 0.01) - 20.0) < 1e-9


def test_bedroc_rewards_early_recognition_over_equal_auc():
    # Two rankings with similar AUC, one front-loaded.
    n = 1000
    y = np.zeros(n, int)
    y[:20] = 1
    early = np.arange(n, dtype=float)                       # all at the very top
    spread = np.arange(n, dtype=float)
    spread_labels = np.zeros(n, int)
    spread_labels[np.linspace(0, 399, 20).astype(int)] = 1  # spread over top 40%
    b_early = d.bedroc(early, y, alpha=20.0)
    b_spread = d.bedroc(spread, spread_labels, alpha=20.0)
    assert b_early > b_spread
    assert 0.0 <= b_spread <= 1.0 and 0.0 <= b_early <= 1.0


def test_clustering_separates_two_binding_modes():
    rng = np.random.default_rng(11)
    poses = []
    for i in range(6):
        base = np.zeros((10, 3)) if i < 4 else np.full((10, 3), 8.0)
        poses.append(d.Pose(f"p{i}", -9.0 + 0.1 * i,
                            base + rng.normal(0, 0.2, (10, 3))))
    clusters = d.cluster_poses(poses, cutoff=2.0)
    assert len(clusters) == 2
    assert sorted(len(c) for c in clusters) == [2, 4]


def test_consensus_reports_the_dominant_mode():
    rng = np.random.default_rng(12)
    poses = [d.Pose(f"p{i}", -9.0 + 0.05 * i,
                    rng.normal(0, 0.2, (10, 3))) for i in range(9)]
    out = d.pose_consensus(poses, cutoff=2.0)
    assert out["top_cluster_fraction"] > 0.9


def test_size_correlation_is_detected():
    rng = np.random.default_rng(5)
    ha = rng.integers(12, 45, 300).astype(float)
    scores = -0.25 * ha + rng.normal(0, 0.4, 300)      # score driven by size
    out = d.score_size_correlation(scores, ha)
    assert out["size_dominated"]
    assert out["r"] < -0.6


def test_size_correction_reorders_a_mixed_library():
    raw = [-11.0, -8.0]
    atoms = [55, 20]
    # The big compound wins on raw score and loses per atom.
    assert raw[0] < raw[1]
    assert (d.size_corrected_score(raw[0], atoms[0])
            > d.size_corrected_score(raw[1], atoms[1]))


def test_redocking_summary_counts_the_thresholds():
    r = [0.4, 0.9, 1.5, 1.9, 2.4, 3.6]
    out = d.redocking_success(r)
    assert abs(out["under_1A"] - 2 / 6) < 1e-9
    assert abs(out["under_2A"] - 4 / 6) < 1e-9
    assert abs(out["worst"] - 3.6) < 1e-9


if __name__ == "__main__":
    for fn in list(globals().values()):
        if callable(fn) and getattr(fn, "__name__", "").startswith("test_"):
            fn()
            print("pass:", fn.__name__)
