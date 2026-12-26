"""
docking.py - pose handling and the retrospective validation that decides
whether a docking protocol is worth running prospectively.

Docking software produces a score for anything you give it. The question is
never what a compound scored, it is whether the protocol can tell actives from
decoys on a set where the answer is already known. That is what this module
computes: redocking RMSD, enrichment factors, ROC AUC, and BEDROC.

Parses and writes PDBQT-style coordinate blocks; no docking engine is
required, and none is bundled.

Paul Gikonda
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np


# ----------------------------------------------------------------------------
# Poses
# ----------------------------------------------------------------------------

@dataclass
class Pose:
    """One docked conformation."""

    name: str
    score: float                       # kcal/mol, more negative is better
    coords: np.ndarray                 # (n_atoms, 3)
    elements: list[str] = field(default_factory=list)
    rank: int = 0

    @property
    def n_atoms(self) -> int:
        return len(self.coords)

    @property
    def centroid(self) -> np.ndarray:
        return self.coords.mean(axis=0)

    def heavy_atom_mask(self) -> np.ndarray:
        return np.array([e != "H" for e in self.elements], bool) \
            if self.elements else np.ones(self.n_atoms, bool)


ATOM_LINE = re.compile(r"^(ATOM|HETATM)")


def parse_pdbqt(text: str) -> list[Pose]:
    """Read poses from a PDBQT or multi-MODEL PDB block.

    Scores are taken from the `REMARK VINA RESULT:` line where present.
    """
    poses: list[Pose] = []
    coords: list[list[float]] = []
    elements: list[str] = []
    score = 0.0
    name = "pose"

    def flush():
        if coords:
            poses.append(Pose(name=f"{name}_{len(poses) + 1}", score=score,
                              coords=np.array(coords, float),
                              elements=list(elements), rank=len(poses) + 1))

    for line in text.splitlines():
        if line.startswith("MODEL"):
            coords, elements, score = [], [], 0.0
        elif "VINA RESULT" in line:
            parts = line.split()
            for p in parts:
                try:
                    score = float(p)
                    break
                except ValueError:
                    continue
        elif ATOM_LINE.match(line):
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError:
                continue
            coords.append([x, y, z])
            el = line[76:78].strip() or line[12:16].strip()[:1]
            elements.append(el.capitalize())
        elif line.startswith("ENDMDL"):
            flush()
            coords, elements, score = [], [], 0.0

    flush()
    return poses


# ----------------------------------------------------------------------------
# RMSD
# ----------------------------------------------------------------------------

def rmsd(a: np.ndarray, b: np.ndarray) -> float:
    """In-place RMSD between two coordinate sets in the same frame.

    No superposition. For redocking this is the correct comparison: the
    question is whether the pose was placed where the crystallographic ligand
    sits, not whether it has the same shape somewhere else in the box.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError(f"shapes differ: {a.shape} vs {b.shape}")
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))


def symmetry_corrected_rmsd(a: np.ndarray, b: np.ndarray,
                            equivalent_atoms: list[list[int]] | None = None
                            ) -> float:
    """RMSD minimised over permutations of topologically equivalent atoms.

    A phenyl ring flipped 180 degrees is the same pose. Scoring it as a 2 A
    error inflates failure rates in any redocking study containing symmetric
    groups, which is most of them. `equivalent_atoms` holds index groups that
    may be permuted, such as the two pairs of ortho and meta carbons.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if not equivalent_atoms:
        return rmsd(a, b)

    from itertools import permutations, product

    # Groups are permuted together, not one at a time: a ring flip moves the
    # ortho and the meta pair in the same operation, so trying each group
    # alone would never find the matching assignment.
    per_group = [list(permutations(group)) for group in equivalent_atoms]
    best = float("inf")
    for combo in product(*per_group):
        trial = b.copy()
        for group, perm in zip(equivalent_atoms, combo):
            trial[list(group)] = b[list(perm)]
        best = min(best, rmsd(a, trial))
    return float(best)


def redocking_success(rmsd_values, threshold: float = 2.0) -> dict[str, float]:
    """The standard redocking summary: fraction of targets under 2.0 A.

    2.0 A is convention, not physics. A pose at 1.9 A and one at 2.1 A are not
    meaningfully different, so the distribution is reported alongside the
    pass rate.
    """
    r = np.asarray(rmsd_values, float)
    return {"n": float(len(r)),
            "success_rate": float(np.mean(r <= threshold)),
            "median_rmsd": float(np.median(r)),
            "mean_rmsd": float(r.mean()),
            "worst": float(r.max()),
            "under_1A": float(np.mean(r <= 1.0)),
            "under_2A": float(np.mean(r <= 2.0)),
            "under_3A": float(np.mean(r <= 3.0))}


# ----------------------------------------------------------------------------
# Pose clustering
# ----------------------------------------------------------------------------

def cluster_poses(poses: list[Pose], cutoff: float = 2.0) -> list[list[int]]:
    """Group poses by pairwise RMSD, best-scoring pose seeding each cluster.

    A docking run that returns twenty poses in one cluster is more convincing
    than one returning twenty scattered poses with similar scores, and the
    score alone does not show the difference.
    """
    order = sorted(range(len(poses)), key=lambda i: poses[i].score)
    assigned: dict[int, int] = {}
    clusters: list[list[int]] = []
    for i in order:
        placed = False
        for ci, cluster in enumerate(clusters):
            seed = cluster[0]
            if poses[i].n_atoms == poses[seed].n_atoms:
                if rmsd(poses[i].coords, poses[seed].coords) <= cutoff:
                    cluster.append(i)
                    assigned[i] = ci
                    placed = True
                    break
        if not placed:
            clusters.append([i])
            assigned[i] = len(clusters) - 1
    return clusters


def pose_consensus(poses: list[Pose], cutoff: float = 2.0) -> dict[str, float]:
    """How concentrated the docking run is on one binding mode."""
    clusters = cluster_poses(poses, cutoff)
    sizes = [len(c) for c in clusters]
    top = clusters[0]
    return {"n_poses": float(len(poses)), "n_clusters": float(len(clusters)),
            "largest_cluster": float(max(sizes)),
            "top_cluster_fraction": float(len(top) / len(poses)),
            "top_cluster_best_score": float(min(poses[i].score for i in top))}


# ----------------------------------------------------------------------------
# Virtual screening validation
# ----------------------------------------------------------------------------

def enrichment_factor(scores, labels, fraction: float = 0.01) -> float:
    """EF at the top `fraction` of the ranked list.

    EF = (actives found in the top x%) / (actives expected by chance).
    EF of 1 means the protocol has done nothing.
    """
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    n = len(s)
    n_top = max(1, int(round(fraction * n)))
    order = np.argsort(s)                      # more negative is better
    found = int(y[order[:n_top]].sum())
    total = int(y.sum())
    if total == 0:
        return 0.0
    return float((found / n_top) / (total / n))


def roc_auc(scores, labels) -> float:
    """Area under the ROC curve, computed from the rank-sum statistic.

    0.5 means random. Equivalent to the probability that a randomly chosen
    active scores better than a randomly chosen decoy.
    """
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    # Better score is more negative, so rank the negated scores.
    order = np.argsort(-s)
    ranks = np.empty(len(s), float)
    ranks[order] = np.arange(1, len(s) + 1)

    # Average ranks over ties.
    for value in np.unique(s):
        mask = s == value
        if mask.sum() > 1:
            ranks[mask] = ranks[mask].mean()

    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum = float(ranks[y == 1].sum())
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def bedroc(scores, labels, alpha: float = 20.0) -> float:
    """Boltzmann-enhanced discrimination of ROC.

    ROC AUC weights the whole list equally, but nobody buys compounds from the
    bottom of it. BEDROC weights early recognition exponentially; alpha = 20
    puts roughly 80% of the weight in the top 8%.
    """
    s = np.asarray(scores, float)
    y = np.asarray(labels, int)
    n = len(s)
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == n:
        return float("nan")

    order = np.argsort(s)
    y_sorted = y[order]
    ranks = np.where(y_sorted == 1)[0] + 1

    ra = n_pos / n
    s_sum = float(np.sum(np.exp(-alpha * ranks / n)))
    rie_denom = (ra * (1 - math.exp(-alpha)) / (math.exp(alpha / n) - 1))
    rie = (s_sum / n_pos) / (rie_denom / n_pos) if rie_denom else 0.0

    factor = ra * math.sinh(alpha / 2.0) / (math.cosh(alpha / 2.0)
                                            - math.cosh(alpha / 2.0 - alpha * ra))
    offset = 1.0 / (1.0 - math.exp(alpha * (1 - ra)))
    return float(rie * factor + offset)


def validation_summary(scores, labels) -> dict[str, float]:
    """Everything needed to decide whether a protocol is worth running."""
    return {
        "n_compounds": float(len(scores)),
        "n_actives": float(np.sum(labels)),
        "ROC AUC": roc_auc(scores, labels),
        "BEDROC a=20": bedroc(scores, labels, 20.0),
        "EF 0.5%": enrichment_factor(scores, labels, 0.005),
        "EF 1%": enrichment_factor(scores, labels, 0.01),
        "EF 5%": enrichment_factor(scores, labels, 0.05),
        "EF 10%": enrichment_factor(scores, labels, 0.10),
    }


# ----------------------------------------------------------------------------
# Scoring sanity
# ----------------------------------------------------------------------------

def size_corrected_score(score: float, heavy_atoms: int) -> float:
    """Score per heavy atom.

    Nearly every empirical scoring function rewards size: more atoms make more
    contacts. Ranking a mixed-size library on raw score selects for molecular
    weight, and the top of the list fills with large greasy compounds that will
    not survive any later assay.
    """
    return score / heavy_atoms if heavy_atoms else float("nan")


def score_size_correlation(scores, heavy_atoms) -> dict[str, float]:
    """How much of the score is explained by size alone.

    If |r| is above about 0.6, the ranking is largely a molecular weight
    ranking and should be redone on the size-corrected score.
    """
    from scipy import stats
    s = np.asarray(scores, float)
    h = np.asarray(heavy_atoms, float)
    res = stats.linregress(h, s)
    return {"r": float(res.rvalue), "r2": float(res.rvalue ** 2),
            "slope_per_heavy_atom": float(res.slope),
            "size_dominated": bool(abs(res.rvalue) > 0.6)}
