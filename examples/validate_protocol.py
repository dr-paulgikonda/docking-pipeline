"""
Retrospective validation of a docking protocol, which is the step that decides
whether a prospective screen means anything.

Two protocols are compared on the same benchmark. One of them looks good on
raw score and is in fact ranking by molecular size.

    python examples/validate_protocol.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

import docking as d

rng = np.random.default_rng(19)
N = 5000
N_ACTIVE = 100


def main() -> None:
    labels = np.zeros(N, int)
    labels[:N_ACTIVE] = 1

    heavy_atoms = rng.integers(14, 52, N).astype(float)

    # Protocol A: genuine discrimination, mild size dependence.
    score_a = np.where(labels == 1,
                       rng.normal(-9.8, 0.9, N),
                       rng.normal(-7.6, 1.1, N))
    score_a -= 0.02 * (heavy_atoms - heavy_atoms.mean())

    # Protocol B: almost no discrimination, strong size dependence.
    score_b = (-0.22 * heavy_atoms + rng.normal(0, 0.5, N)
               - 0.35 * labels)

    print("REDOCKING - 24 complexes with crystallographic ligands\n")
    redock = np.concatenate([rng.uniform(0.2, 1.9, 17),
                             rng.uniform(2.1, 6.5, 7)])
    summ = d.redocking_success(redock)
    for k, v in summ.items():
        print(f"  {k:<14s} {v:8.3f}")
    print(f"\n  {summ['success_rate'] * 100:.0f}% under 2.0 A. The 2.0 A line "
          "is convention, not physics:\n  a pose at 1.9 A and one at 2.1 A are "
          "not meaningfully different, which\n  is why the whole distribution "
          "is shown.\n")

    print("\nVIRTUAL SCREEN - 100 actives against 4900 decoys\n")
    header = f"  {'metric':<14}{'protocol A':>12}{'protocol B':>12}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    sa = d.validation_summary(score_a, labels)
    sb = d.validation_summary(score_b, labels)
    for k in sa:
        if k.startswith("n_"):
            continue
        print(f"  {k:<14}{sa[k]:12.3f}{sb[k]:12.3f}")

    print("\n  Random performance is AUC 0.5 and EF 1.0. Protocol B is barely")
    print("  above both, so it has not separated actives from decoys.\n")

    print("\nWHY PROTOCOL B LOOKED PLAUSIBLE\n")
    for name, scores in (("A", score_a), ("B", score_b)):
        corr = d.score_size_correlation(scores, heavy_atoms)
        verdict = ("ranking is dominated by size" if corr["size_dominated"]
                   else "size is not the main driver")
        print(f"  protocol {name}: r = {corr['r']:+.3f}, "
              f"{corr['slope_per_heavy_atom']:+.3f} kcal/mol per heavy atom"
              f"\n    -> {verdict}")

    print("\n  Protocol B's best scores belong to its biggest molecules.")
    print("  Nearly every empirical scoring function rewards size, because")
    print("  more atoms make more contacts. On a mixed-size library that puts")
    print("  large greasy compounds at the top of the list, where they will")
    print("  fail every assay that comes after.\n")

    top_raw = np.argsort(score_b)[:50]
    corrected = np.array([d.size_corrected_score(s, int(h))
                          for s, h in zip(score_b, heavy_atoms)])
    top_corr = np.argsort(corrected)[:50]
    print(f"  mean heavy atoms, top 50 by raw score:       "
          f"{heavy_atoms[top_raw].mean():.1f}")
    print(f"  mean heavy atoms, top 50 by score per atom:  "
          f"{heavy_atoms[top_corr].mean():.1f}")
    print(f"  library mean:                                "
          f"{heavy_atoms.mean():.1f}")

    print("\n\nPOSE CONSENSUS - one ligand, 20 poses\n")
    poses = []
    for i in range(20):
        base = np.zeros((18, 3)) if i < 15 else np.full((18, 3), 7.0)
        poses.append(d.Pose(f"pose_{i + 1}", -9.6 + 0.08 * i,
                            base + rng.normal(0, 0.25, (18, 3))))
    cons = d.pose_consensus(poses, cutoff=2.0)
    for k, v in cons.items():
        print(f"  {k:<24s} {v:8.3f}")
    print(f"\n  {cons['top_cluster_fraction'] * 100:.0f}% of poses fall in one "
          "cluster. A run that returns twenty\n  poses in one binding mode is "
          "far more convincing than one returning\n  twenty scattered poses "
          "with the same spread of scores — and the\n  score column alone does "
          "not show the difference.")

    print("\n\nVERDICT\n")
    print(f"  Protocol A: AUC {sa['ROC AUC']:.3f}, EF 1% "
          f"{sa['EF 1%']:.1f}, BEDROC {sa['BEDROC a=20']:.3f}")
    print("    Worth running prospectively.")
    print(f"  Protocol B: AUC {sb['ROC AUC']:.3f}, EF 1% "
          f"{sb['EF 1%']:.1f}, BEDROC {sb['BEDROC a=20']:.3f}")
    print("    Not worth running. It would return a hit list of large")
    print("    compounds with no relationship to activity.")


if __name__ == "__main__":
    main()
