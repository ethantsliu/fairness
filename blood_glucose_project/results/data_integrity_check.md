# NHANES dataset block-alignment check

Each NHANES source file (demographics, lab, body measures, accelerometry)
is keyed by SEQN. Concatenating them by row position instead of joining
on SEQN preserves every column's marginal distribution and every
within-source correlation, while destroying all between-source
association. Nothing in the analysis code errors; the data simply stops
carrying the relationships the study is about.

A between-block mean |r| at or below 0.03 is treated as noise-level.


## `data/integrated/fixed_data/integrated_nhanes_2011_2014.csv`

- Rows: 5488, columns: 23
- **Verdict: PARTIAL**

Within-block mean |r| (structure inside each source):

| block | columns | mean &#124;r&#124; | max &#124;r&#124; |
|---|---|---|---|
| accelerometry | 7 | 0.319 | 1.000 |
| demographics | 3 | 0.009 | 0.014 |
| lab | 2 | 0.814 | 0.814 |

Between-block mean |r| (whether the join worked):

| block pair | mean &#124;r&#124; | max &#124;r&#124; | |
|---|---|---|---|
| accelerometry x body | 0.005 | 0.017 | noise-level |
| accelerometry x demographics | 0.005 | 0.014 | noise-level |
| accelerometry x lab | 0.034 | 0.082 | ok |
| body x demographics | 0.004 | 0.007 | noise-level |
| body x lab | 0.007 | 0.013 | noise-level |
| demographics x lab | 0.004 | 0.007 | noise-level |

Literature anchors:

| pair | r | n | expected | verdict |
|---|---|---|---|---|
| age ~ glucose | -0.0069 | 5488 | +, |r| >= 0.15 | FAIL |
| age ~ hba1c | -0.0073 | 5488 | +, |r| >= 0.15 | FAIL |
| glucose ~ hba1c | +0.8142 | 5488 | +, |r| >= 0.5 | pass |
| age ~ sedentary_minutes | +0.0108 | 5488 | +, |r| >= 0.08 | FAIL |
| age ~ total_activity_counts | +0.0135 | 5488 | -, |r| >= 0.08 | FAIL |

Blocks at noise level against everything they touch: **body, demographics**. These are the
misaligned sources.


## `data/integrated/dietary_analysis/enhanced_dataset_with_dietary.csv`

- Rows: 5488, columns: 23
- **Verdict: PARTIAL**

Within-block mean |r| (structure inside each source):

| block | columns | mean &#124;r&#124; | max &#124;r&#124; |
|---|---|---|---|
| accelerometry | 7 | 0.319 | 1.000 |
| demographics | 3 | 0.009 | 0.014 |
| lab | 2 | 0.814 | 0.814 |

Between-block mean |r| (whether the join worked):

| block pair | mean &#124;r&#124; | max &#124;r&#124; | |
|---|---|---|---|
| accelerometry x body | 0.005 | 0.017 | noise-level |
| accelerometry x demographics | 0.005 | 0.014 | noise-level |
| accelerometry x lab | 0.034 | 0.082 | ok |
| body x demographics | 0.004 | 0.007 | noise-level |
| body x lab | 0.007 | 0.013 | noise-level |
| demographics x lab | 0.004 | 0.007 | noise-level |

Literature anchors:

| pair | r | n | expected | verdict |
|---|---|---|---|---|
| age ~ glucose | -0.0069 | 5488 | +, |r| >= 0.15 | FAIL |
| age ~ hba1c | -0.0073 | 5488 | +, |r| >= 0.15 | FAIL |
| glucose ~ hba1c | +0.8142 | 5488 | +, |r| >= 0.5 | pass |
| age ~ sedentary_minutes | +0.0108 | 5488 | +, |r| >= 0.08 | FAIL |
| age ~ total_activity_counts | +0.0135 | 5488 | -, |r| >= 0.08 | FAIL |

Blocks at noise level against everything they touch: **body, demographics**. These are the
misaligned sources.


## `data/processed/FINAL_COMPREHENSIVE_DATASET.csv`

- Rows: 5316, columns: 28
- **Verdict: PARTIAL**

Within-block mean |r| (structure inside each source):

| block | columns | mean &#124;r&#124; | max &#124;r&#124; |
|---|---|---|---|
| accelerometry | 7 | 0.243 | 0.768 |
| demographics | 3 | 0.017 | 0.044 |
| lab | 2 | 0.815 | 0.815 |

Between-block mean |r| (whether the join worked):

| block pair | mean &#124;r&#124; | max &#124;r&#124; | |
|---|---|---|---|
| accelerometry x demographics | 0.050 | 0.166 | ok |
| accelerometry x lab | 0.029 | 0.081 | noise-level |
| demographics x lab | 0.122 | 0.294 | ok |

Literature anchors:

| pair | r | n | expected | verdict |
|---|---|---|---|---|
| age ~ glucose | +0.2379 | 5316 | +, |r| >= 0.15 | pass |
| age ~ hba1c | +0.2941 | 5316 | +, |r| >= 0.15 | pass |
| glucose ~ hba1c | +0.8150 | 5316 | +, |r| >= 0.5 | pass |
| age ~ sedentary_minutes | +0.0127 | 5316 | +, |r| >= 0.08 | FAIL |
| age ~ total_activity_counts | -0.0193 | 5316 | -, |r| >= 0.08 | FAIL |


## `data/processed/fixed_comprehensive_dataset.csv`

- Rows: 4162, columns: 22
- **Verdict: PASS**

Within-block mean |r| (structure inside each source):

| block | columns | mean &#124;r&#124; | max &#124;r&#124; |
|---|---|---|---|
| demographics | 3 | 0.018 | 0.027 |
| lab | 2 | 0.836 | 0.836 |

Between-block mean |r| (whether the join worked):

| block pair | mean &#124;r&#124; | max &#124;r&#124; | |
|---|---|---|---|
| demographics x lab | 0.112 | 0.288 | ok |

Literature anchors:

| pair | r | n | expected | verdict |
|---|---|---|---|---|
| age ~ glucose | +0.2317 | 4162 | +, |r| >= 0.15 | pass |
| age ~ hba1c | +0.2884 | 4162 | +, |r| >= 0.15 | pass |
| glucose ~ hba1c | +0.8365 | 4162 | +, |r| >= 0.5 | pass |
| age ~ sedentary_minutes | - | - | - | unavailable |
| age ~ total_activity_counts | - | - | - | unavailable |
