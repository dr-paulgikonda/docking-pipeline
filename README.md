# docking-pipeline

Pose handling and the retrospective validation that decides whether a docking
protocol is worth running prospectively.

Docking software produces a score for anything you give it. The question is
never what a compound scored — it is whether the protocol can separate actives
from decoys on a set where the answer is already known. This computes that:
redocking RMSD, enrichment factors, ROC AUC and BEDROC, plus the size-bias
check that catches a protocol which is quietly ranking by molecular weight.

No docking engine is required and none is bundled. Point it at the output of
whatever you already run.

## Install

```
git clone https://github.com/dr-paulgikonda/docking-pipeline
cd docking-pipeline
pip install numpy scipy
```

```
python examples/validate_protocol.py
```

The example compares two protocols on the same benchmark. One has AUC 0.935 and
EF 1% of 26. The other has AUC 0.563 — and its top 50 compounds average **50.3
heavy atoms against a library mean of 32.7**. It is ranking by size.

## The size-bias check

```python
d.score_size_correlation(scores, heavy_atoms)
# {'r': -0.981, 'slope_per_heavy_atom': -0.22, 'size_dominated': True}
d.size_corrected_score(score, heavy_atoms)
```

Nearly every empirical scoring function rewards size, because more atoms make
more contacts. On a mixed-size library, ranking on raw score selects for
molecular weight, and the top of the hit list fills with large lipophilic
compounds that fail everything downstream. If |r| exceeds about 0.6 the ranking
should be redone per heavy atom.

This is the single most common way a virtual screen produces a hit list that
looks fine and is worthless.

## Screening metrics

| Function | Reads as |
|---|---|
| `roc_auc` | probability an active outranks a decoy; 0.5 is random |
| `bedroc(alpha=20)` | the same, weighted toward the top of the list |
| `enrichment_factor(fraction)` | actives found vs actives expected by chance; 1.0 is random |
| `validation_summary` | all of the above at 0.5%, 1%, 5% and 10% |

**BEDROC exists because AUC weights the whole list equally and nobody buys
compounds from the bottom of it.** Two protocols can share an AUC while one
puts its actives in the top 1% and the other spreads them through the top 40%.
At α = 20, roughly 80% of the weight sits in the top 8%.

Enrichment is reported at several depths because EF depends strongly on where
you cut, and quoting a single EF without its fraction says nothing.

## Redocking

```python
d.rmsd(pose_coords, crystal_coords)
d.symmetry_corrected_rmsd(a, b, equivalent_atoms=[[0, 1], [2, 3]])
d.redocking_success(rmsd_values, threshold=2.0)
```

RMSD is computed **in place, without superposition**. For redocking that is the
correct comparison: the question is whether the pose sits where the
crystallographic ligand sits, not whether it has a similar shape somewhere else
in the box.

`symmetry_corrected_rmsd` minimises over permutations of topologically
equivalent atoms, applied **together** rather than group by group — a phenyl
ring flipped 180° moves its ortho and meta pairs in one operation. Scoring that
flip as a 2 Å error inflates failure rates in any benchmark containing
symmetric groups, which is most of them.

`redocking_success` reports the 2 Å pass rate and the full distribution,
because 2.0 Å is convention rather than physics: 1.9 Å and 2.1 Å are not
meaningfully different results.

## Pose consensus

```python
d.cluster_poses(poses, cutoff=2.0)
d.pose_consensus(poses, cutoff=2.0)
```

A run that returns twenty poses in one cluster is far more convincing than one
returning twenty scattered poses across the same range of scores. The score
column does not show the difference; the clustering does.

## Input

`parse_pdbqt` reads PDBQT and multi-MODEL PDB blocks, taking scores from
`REMARK VINA RESULT` lines where present.

## Tests

```
python tests/test_docking.py
```

Fifteen tests. The metrics are pinned to cases with exact known answers: a
perfect ranking gives AUC 1.0, an inverted one gives 0.0, random scores average
0.5 across repeats, random enrichment averages 1.0, and a list whose top 1% is
entirely active gives exactly the theoretical maximum EF.

## Scope

Post-processing and validation. No docking engine, no receptor preparation, no
grid-box definition — those are protocol decisions that belong to whoever knows
the target. This is what you run afterwards to find out whether the protocol
was any good.

## Licence

MIT.
