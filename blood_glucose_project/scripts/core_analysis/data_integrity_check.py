"""
Block-alignment integrity check for the NHANES analysis datasets.

Why this exists
---------------
NHANES is assembled from separate source files (demographics, lab, body
measures, accelerometry), each keyed by SEQN. If those sources are concatenated
by row position instead of joined on SEQN, every column keeps its own marginal
distribution and every *within-source* correlation survives, so nothing looks
obviously broken: means, SDs, histograms and model code all run fine. The only
symptom is that correlations *between* sources collapse to zero.

That is exactly the failure mode present in
`data/integrated/fixed_data/integrated_nhanes_2011_2014.csv`, which is the file
`comprehensive_feedback_implementation.py` loads by default.

The check
---------
Group the columns into source blocks. For each block compute mean |r| within
the block, and for each pair of blocks compute mean |r| between them. A healthy
join shows nonzero between-block correlation for blocks that are known to be
associated in the real population. A positional concatenation shows
within-block structure intact and between-block correlation at noise level.

We also test a small set of anchors whose sign and rough magnitude are
established in the NHANES literature (glucose rises with age, HbA1c tracks
glucose, sedentary time rises with age). An anchor that is statistically
indistinguishable from zero across thousands of participants is the signature
of a misaligned join, not a null finding.

Run:
    python scripts/core_analysis/data_integrity_check.py
"""

import os

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# Column blocks, by the NHANES source file each column comes from.
BLOCKS = {
    "demographics": ["age", "gender", "race_ethnicity", "education_level", "income_level"],
    "lab": ["glucose", "hba1c"],
    "body": ["bmi"],
    "accelerometry": [
        "total_activity_counts",
        "wear_time_minutes",
        "sedentary_minutes",
        "mvpa_minutes",
        "moderate_activity_minutes",
        "vigorous_activity_minutes",
        "light_activity_minutes",
    ],
}

# Derived columns are built from several blocks at once, so they would mask a
# misalignment. Exclude them from the diagnostic.
DERIVED_PREFIXES = ("log_", "age_activity", "bmi_mvpa", "gender_sedentary")
DERIVED_SUFFIXES = ("_ratio", "_interaction", "_level")

# (x, y, expected sign, rough |r| floor) anchors from the NHANES literature.
ANCHORS = [
    ("age", "glucose", "+", 0.15),
    ("age", "hba1c", "+", 0.15),
    ("glucose", "hba1c", "+", 0.50),
    ("age", "sedentary_minutes", "+", 0.08),
    ("age", "total_activity_counts", "-", 0.08),
]

CANDIDATE_DATASETS = [
    "data/integrated/fixed_data/integrated_nhanes_2011_2014.csv",
    "data/integrated/dietary_analysis/enhanced_dataset_with_dietary.csv",
    "data/processed/FINAL_COMPREHENSIVE_DATASET.csv",
    "data/processed/fixed_comprehensive_dataset.csv",
]

# Between-block mean |r| at or below this is treated as noise-level.
NOISE_THRESHOLD = 0.03


def _is_derived(col):
    return col.startswith(DERIVED_PREFIXES) or col.endswith(DERIVED_SUFFIXES)


def _usable(df, cols):
    """Columns present, numeric, non-constant and with enough non-null values."""
    out = []
    for c in cols:
        if c not in df.columns or _is_derived(c):
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().sum() < 30 or s.nunique(dropna=True) < 2:
            continue
        out.append(c)
    return out


def _mean_abs_r(df, cols_a, cols_b=None):
    """Mean |r| within one set, or between two sets. None if not computable."""
    if cols_b is None:
        if len(cols_a) < 2:
            return None, None
        c = df[cols_a].corr().values
        vals = c[np.triu_indices_from(c, 1)]
    else:
        if not cols_a or not cols_b:
            return None, None
        vals = df[cols_a + cols_b].corr().loc[cols_a, cols_b].values.ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return None, None
    return float(np.abs(vals).mean()), float(np.abs(vals).max())


def check_dataset(path):
    """Run the integrity check on one dataset. Returns a result dict."""
    full = path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)
    if not os.path.exists(full):
        return {"path": path, "exists": False}

    df = pd.read_csv(full)
    num = df.apply(pd.to_numeric, errors="coerce")

    present = {name: _usable(num, cols) for name, cols in BLOCKS.items()}
    present = {k: v for k, v in present.items() if v}

    within = {}
    for name, cols in present.items():
        mean_r, max_r = _mean_abs_r(num, cols)
        if mean_r is not None:
            within[name] = {"mean_abs_r": mean_r, "max_abs_r": max_r, "n_cols": len(cols)}

    between = {}
    names = sorted(present)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            mean_r, max_r = _mean_abs_r(num, present[a], present[b])
            if mean_r is not None:
                between[f"{a} x {b}"] = {"mean_abs_r": mean_r, "max_abs_r": max_r}

    anchors = []
    for x, y, sign, floor in ANCHORS:
        if x not in num.columns or y not in num.columns:
            anchors.append({"pair": f"{x} ~ {y}", "status": "unavailable"})
            continue
        s = num[[x, y]].dropna()
        if len(s) < 30 or s[x].nunique() < 2 or s[y].nunique() < 2:
            anchors.append({"pair": f"{x} ~ {y}", "status": "unavailable"})
            continue
        r = float(s.corr().iloc[0, 1])
        se = 1.0 / np.sqrt(len(s))
        ok_sign = (r > 0) if sign == "+" else (r < 0)
        passed = ok_sign and abs(r) >= floor
        anchors.append(
            {
                "pair": f"{x} ~ {y}",
                "r": r,
                "n": int(len(s)),
                "expected": f"{sign}, |r| >= {floor}",
                "z": abs(r) / se,
                "status": "pass" if passed else "FAIL",
            }
        )

    # Blocks that are noise-level against every other block are the misaligned ones.
    misaligned = set()
    for key, v in between.items():
        if v["mean_abs_r"] <= NOISE_THRESHOLD:
            a, b = key.split(" x ")
            misaligned.add(a)
            misaligned.add(b)
    # A block is only culpable if it is noise-level against everything it touches.
    culprits = []
    for name in names:
        touching = [v for k, v in between.items() if name in k.split(" x ")]
        if touching and all(t["mean_abs_r"] <= NOISE_THRESHOLD for t in touching):
            culprits.append(name)

    failed = [a for a in anchors if a["status"] == "FAIL"]
    verdict = "PASS" if not failed else ("PARTIAL" if len(failed) < len([a for a in anchors if a["status"] != "unavailable"]) else "FAIL")

    return {
        "path": path,
        "exists": True,
        "n_rows": len(df),
        "n_cols": df.shape[1],
        "within": within,
        "between": between,
        "anchors": anchors,
        "culprit_blocks": culprits,
        "verdict": verdict,
    }


def assert_aligned(path, required_blocks=("demographics", "lab")):
    """
    Guard for analysis scripts. Raises if the anchors that matter for the
    requested blocks do not hold, so a scrambled file cannot silently become a
    published figure.
    """
    res = check_dataset(path)
    if not res.get("exists"):
        raise FileNotFoundError(path)

    needed = []
    if "demographics" in required_blocks and "lab" in required_blocks:
        needed += ["age ~ glucose", "age ~ hba1c"]
    if "lab" in required_blocks:
        needed += ["glucose ~ hba1c"]
    if "demographics" in required_blocks and "accelerometry" in required_blocks:
        needed += ["age ~ sedentary_minutes", "age ~ total_activity_counts"]

    bad = [a for a in res["anchors"] if a["pair"] in needed and a["status"] == "FAIL"]
    if bad:
        detail = "; ".join(f"{a['pair']}: r={a['r']:+.4f} (expected {a['expected']})" for a in bad)
        raise ValueError(
            f"Dataset {path} fails block-alignment anchors for "
            f"{list(required_blocks)}: {detail}. The source files are very "
            f"likely concatenated by row position rather than joined on SEQN."
        )
    return res


def format_report(results):
    lines = []
    w = lines.append
    w("# NHANES dataset block-alignment check\n")
    w("Each NHANES source file (demographics, lab, body measures, accelerometry)")
    w("is keyed by SEQN. Concatenating them by row position instead of joining")
    w("on SEQN preserves every column's marginal distribution and every")
    w("within-source correlation, while destroying all between-source")
    w("association. Nothing in the analysis code errors; the data simply stops")
    w("carrying the relationships the study is about.\n")
    w(f"A between-block mean |r| at or below {NOISE_THRESHOLD} is treated as noise-level.\n")

    for res in results:
        w(f"\n## `{res['path']}`\n")
        if not res.get("exists"):
            w("File not present.\n")
            continue
        w(f"- Rows: {res['n_rows']}, columns: {res['n_cols']}")
        w(f"- **Verdict: {res['verdict']}**\n")

        w("Within-block mean |r| (structure inside each source):\n")
        w("| block | columns | mean &#124;r&#124; | max &#124;r&#124; |")
        w("|---|---|---|---|")
        for name, v in sorted(res["within"].items()):
            w(f"| {name} | {v['n_cols']} | {v['mean_abs_r']:.3f} | {v['max_abs_r']:.3f} |")
        w("")

        w("Between-block mean |r| (whether the join worked):\n")
        w("| block pair | mean &#124;r&#124; | max &#124;r&#124; | |")
        w("|---|---|---|---|")
        for name, v in sorted(res["between"].items()):
            flag = "noise-level" if v["mean_abs_r"] <= NOISE_THRESHOLD else "ok"
            w(f"| {name} | {v['mean_abs_r']:.3f} | {v['max_abs_r']:.3f} | {flag} |")
        w("")

        w("Literature anchors:\n")
        w("| pair | r | n | expected | verdict |")
        w("|---|---|---|---|---|")
        for a in res["anchors"]:
            if a["status"] == "unavailable":
                w(f"| {a['pair']} | - | - | - | unavailable |")
            else:
                w(f"| {a['pair']} | {a['r']:+.4f} | {a['n']} | {a['expected']} | {a['status']} |")
        w("")

        if res["culprit_blocks"]:
            w(f"Blocks at noise level against everything they touch: "
              f"**{', '.join(sorted(res['culprit_blocks']))}**. These are the")
            w("misaligned sources.\n")

    return "\n".join(lines)


def main():
    print("=== NHANES block-alignment check ===\n")
    results = [check_dataset(p) for p in CANDIDATE_DATASETS]

    for res in results:
        if not res.get("exists"):
            print(f"{res['path']}: not present")
            continue
        print(f"{res['path']}")
        print(f"  n = {res['n_rows']}, verdict = {res['verdict']}")
        for a in res["anchors"]:
            if a["status"] == "unavailable":
                print(f"    {a['pair']:32s} unavailable")
            else:
                print(f"    {a['pair']:32s} r = {a['r']:+.4f}  {a['status']}")
        if res["culprit_blocks"]:
            print(f"  misaligned blocks: {', '.join(sorted(res['culprit_blocks']))}")
        print()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = os.path.join(RESULTS_DIR, "data_integrity_check.md")
    with open(out, "w") as f:
        f.write(format_report(results))
    print(f"Report written to {out}")


if __name__ == "__main__":
    main()
