# Reconciling the heterogeneity-vs-MAE numbers

The draft carries two associations between subgroup outcome spread and
subgroup error that appear to disagree:

- `R^2 = 0.94, p = 4.3e-16` across 26 subgroups (abstract, Figure 4)
- `r = 0.24, p = 0.65` across 6 age-by-sex strata (hom-vs-het analysis)

They disagree because **they were computed on different datasets, and the
second dataset is misaligned.** This is not range restriction and not a
power problem. See `results/data_integrity_check.md`.

## The source of each number

| claim | produced by | dataset | demographics-vs-lab alignment |
|---|---|---|---|
| R^2 = 0.94 (n = 26) | `heterogeneity_deep_dive.py` -> `heterogeneity_glucose.csv` | demographics-vs-lab valid | OK |
| r = 0.24 (n = 6) | `comprehensive_feedback_implementation.py` -> `homogeneous_vs_heterogeneous_comparison.csv` | `integrated_nhanes_2011_2014.csv` | **broken** |

In `integrated_nhanes_2011_2014.csv`, `r(age, glucose) = -0.0069` and
`r(age, hba1c) = -0.0073` on n = 5488. Both should be about
+0.23 and +0.29; they are indistinguishable from zero. Meanwhile
`r(glucose, hba1c)` is intact, so the lab block is internally fine and
only its link to the demographics is destroyed. The NHANES source files
were concatenated by row position instead of joined on SEQN.

## Claim 1 stands

- n = 26 subgroups across 6 axes (Age (coarse), Age (fine), Education, Gender, Income, Race/Ethnicity)
- R^2 = 0.9391, p = 4.29e-16, slope = 0.505
- Subgroup glucose SD spans 11.3 to 56.7 mg/dL
- Subgroup glucose means span 97.4 to 128.7 mg/dL, i.e. a real age gradient

## Claim 2 does not

- n = 6 strata
- r(SD, heterogeneous MAE) = 0.240, p = 0.648
- Subgroup glucose SD spans only 26.0 to 34.2 mg/dL

That narrow SD band is the tell. When demographics are randomized with
respect to glucose, every subgroup is an independent random sample of the
same population, so every subgroup SD converges on the population SD
(about 31 mg/dL here) and no subgroup can be harder or
easier than any other. The near-zero correlation is what the broken join
forces, and the observed MAE differences across strata are noise.

This invalidates, on the current run:

- the homogeneous-vs-heterogeneous comparison and its
  `pooling_helps` / `pooling_hurts` / `not_pooling_driven` labels
- the 14-subgroup reduced core set, which is selected on subgroup SD
- the 48 pairwise KS/Wasserstein contrasts as previously computed
- every `n = 5,488` subgroup number in the draft

Claim 1 and anything else derived from the SEQN-valid datasets is
unaffected.

## Stress test: the pooling-effect correlation

Independently of the data bug, this correlation would not have supported
the weight placed on it.

Headline: r(SD, |delta|) = -0.878, p = 0.0213 (n = 6).

Leave-one-out:

| stratum dropped | r | p |
|---|---|---|
| 40-60__1.0 | -0.935 | 0.020 |
| 40-60__2.0 | -0.894 | 0.041 |
| <40__1.0 | -0.890 | 0.043 |
| <40__2.0 | -0.909 | 0.032 |
| >60__1.0 | -0.853 | 0.066 |
| >60__2.0 | -0.610 | 0.275 |

Dropping `>60__2.0` moves r from -0.878 to -0.610 (p = 0.275), so the correlation rests on that single stratum.
Two further problems:

1. `|delta|` is a folded quantity. It discards the direction that makes
   the finding interpretable (3 strata where pooling hurts, 2 where it
   helps), and folding can manufacture correlation on its own.
2. With n = 6 and one leverage point, the p-value is not meaningful.

The signed correlation is r(SD, delta) = 0.465, p = 0.353, which is not significant.

**Recommendation.** Do not report this correlation at all until the join
is fixed and the comparison is re-run. If it survives, report it
descriptively with the scatter and the leverage point visible, and keep
the p-value out of the abstract.

## What has to happen before submission

1. Rebuild the analysis dataset with an explicit SEQN join across the
   demographics, lab, body-measures and accelerometry source files, and
   assert non-zero anchors before writing it out.
2. Re-run the hom-vs-het comparison, the subgroup reduction and the
   pairwise contrasts on the rebuilt data.
3. Re-examine the headline `lifestyle MAE ~ 23, R^2 ~ 0` result. The
   accelerometry block fails its alignment anchors in **every** dataset
   currently in the repo, so that result cannot presently be
   distinguished from a model fit on randomized features. This is the
   paper's central empirical claim and it needs the rebuilt join before
   it can be stated.
