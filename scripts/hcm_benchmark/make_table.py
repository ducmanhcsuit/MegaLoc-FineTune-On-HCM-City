"""Collect outputs/hcm_benchmark/eval/* into benchmark tables (Markdown + CSV).

Paired differences (fine-tuned minus its zero-shot start) use a cluster bootstrap over the
1.5 km split blocks (route_block), because queries in one block are not independent.

python scripts/hcm_benchmark/make_table.py
"""

import json

import numpy as np
import pandas as pd

from common import BENCH, read_split

# run id -> (method, adaptation on HCM). Order = row order.
ROWS = {
    "anyloc_urban": ("AnyLoc", "zero-shot, vocab 'urban' (released)"),
    "anyloc_hcm": ("AnyLoc", "vocab VLAD dựng từ ảnh train HCM"),
    "anyloc_map": ("AnyLoc", "vocab VLAD dựng từ ảnh database của bản đồ (không nhãn)"),
    "cliquemining": ("CliqueMining", "zero-shot (ckpt released)"),
    "cliquemining_ft": ("CliqueMining", "fine-tune HCM (công thức CliqueMining)"),
    "megaloc": ("MegaLoc", "zero-shot (weights released)"),
    "megaloc_ft_v19": ("MegaLoc", "fine-tune HCM v19 (Kaggle: aggregator, SupCon + distill)"),
    "megaloc_ft": ("MegaLoc", "fine-tune HCM (công thức CliqueMining)"),
}
PAIRS = [("anyloc_hcm", "anyloc_urban"), ("anyloc_map", "anyloc_urban"), ("cliquemining_ft", "cliquemining"),
         ("megaloc_ft_v19", "megaloc"), ("megaloc_ft", "megaloc")]
GROUPS = {"lt30": "< 30°", "30_to_lt90": "30–90°", "ge90": "≥ 90°", "no_reference": "không có ảnh trong 25 m"}


def summary(run, stage):
    path = BENCH / "eval" / run / stage / "summary.json"
    if not path.is_file():
        return None
    return {m["heading_group"]: m for m in json.loads(path.read_text(encoding="utf-8"))["metrics"]}


def dim(run):
    path = BENCH / "descriptors" / run / "test_queries.npz"
    with np.load(path) as z:
        return z["descriptors"].shape[1]


def condition_recall(run):
    """Test R@1 (25 m) on night queries (mean_luma < 50, dataset README) / day / >= 1 year gap."""
    q = read_split("test_queries")[["image_id", "mean_luma", "min_day_gap"]]
    m = pd.read_csv(BENCH / "eval" / run / "test" / "query_metrics.csv", dtype={"query_id": str})
    m = m.merge(q, left_on="query_id", right_on="image_id")
    masks = {"night": m.mean_luma < 50, "day": m.mean_luma >= 50, "gap_ge_365d": m.min_day_gap >= 365}
    return {k: (100 * m.hit_at_1_25m[v].mean(), int(v.sum())) for k, v in masks.items()}


def bootstrap_delta(run, base, metric="hit_at_1_25m", reps=5000, seed=0):
    a = pd.read_csv(BENCH / "eval" / run / "test" / "query_metrics.csv", dtype={"query_id": str})
    b = pd.read_csv(BENCH / "eval" / base / "test" / "query_metrics.csv", dtype={"query_id": str})
    m = a.merge(b, on="query_id", suffixes=("_a", "_b"))
    assert len(m) == len(a) == len(b)
    diff = (m[f"{metric}_a"] - m[f"{metric}_b"]).to_numpy(float)
    blocks = m["route_block_a"].astype(str).to_numpy()
    uniq, inv = np.unique(blocks, return_inverse=True)
    sums, counts = np.bincount(inv, diff), np.bincount(inv)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(uniq), size=(reps, len(uniq)))
    boot = sums[draws].sum(1) / counts[draws].sum(1)
    gained, lost = int((diff > 0).sum()), int((diff < 0).sum())
    return 100 * diff.mean(), 100 * np.percentile(boot, 2.5), 100 * np.percentile(boot, 97.5), gained, lost, len(uniq)


def main():
    rows, lines = [], []
    for run, (method, adapt) in ROWS.items():
        test, val = summary(run, "test"), summary(run, "val")
        if test is None:
            continue
        a = test["all"]
        rows.append({
            "run": run, "method": method, "adaptation": adapt, "dim": dim(run),
            "val_R@1": val["all"]["recall_at_1_25m_pct"] if val else None,
            **{f"test_R@{k}": a[f"recall_at_{k}_25m_pct"] for k in (1, 5, 10)},
            "test_R@1_10m": a["recall_at_1_10m_pct"], "test_R@1_50m": a["recall_at_1_50m_pct"],
            "median_err_m": a["top1_error_median_m"],
            **{f"R@1_{g}": test[g]["recall_at_1_25m_pct"] if test.get(g, {}).get("n_queries") else None
               for g in GROUPS},
            **{f"n_{g}": test.get(g, {}).get("n_queries", 0) for g in GROUPS},
            "n_queries": a["n_queries"],
            **{f"R@1_{k}": v[0] for k, v in condition_recall(run).items()},
            **{f"n_{k}": v[1] for k, v in condition_recall(run).items()},
        })
    df = pd.DataFrame(rows)
    df.to_csv(BENCH / "benchmark_table.csv", index=False)

    f = lambda x: "–" if x is None or pd.isna(x) else f"{x:.1f}"  # noqa: E731
    lines += ["## Bảng chính (test, GPS 25 m)", "",
              "| Phương pháp | Thích nghi HCM | Dim | Val R@1 | Test R@1 | R@5 | R@10 | R@1 (10 m) | R@1 (50 m) | Sai số trung vị top-1 (m) |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['method']} | {r['adaptation']} | {r['dim']:,} | {f(r['val_R@1'])} | {f(r['test_R@1'])} | "
                     f"{f(r['test_R@5'])} | {f(r['test_R@10'])} | {f(r['test_R@1_10m'])} | {f(r['test_R@1_50m'])} | "
                     f"{f(r['median_err_m'])} |")
    if rows:
        n = rows[0]
        groups = {k: v for k, v in GROUPS.items() if n[f"n_{k}"]}  # test has no query in the empty groups
        lines += ["", "## R@1 (25 m) theo độ lệch hướng nhỏ nhất tới ảnh tham chiếu đúng", "",
                  "| Phương pháp | Thích nghi HCM | " + " | ".join(f"{v} (n={n[f'n_{k}']})" for k, v in groups.items()) + " |",
                  "|---|---|" + "---:|" * len(groups)]
        for r in rows:
            lines.append(f"| {r['method']} | {r['adaptation']} | " + " | ".join(f(r[f'R@1_{g}']) for g in groups) + " |")

    if rows:
        n = rows[0]
        lines += ["", "## R@1 (25 m) theo điều kiện chụp của query", "",
                  f"| Phương pháp | Thích nghi HCM | Ban ngày (n={n['n_day']}) | Ban đêm (n={n['n_night']}) | "
                  f"Cách DB ≥ 1 năm (n={n['n_gap_ge_365d']}) |", "|---|---|---:|---:|---:|"]
        for r in rows:
            lines.append(f"| {r['method']} | {r['adaptation']} | {f(r['R@1_day'])} | {f(r['R@1_night'])} | "
                         f"{f(r['R@1_gap_ge_365d'])} |")

    lines += ["", "## Chênh lệch ghép cặp do thích nghi (test R@1, 25 m)", "",
              "| So sánh | Δ R@1 (điểm %) | KTC 95% (bootstrap theo khối) | Query đúng thêm | Query sai thêm | Số khối |",
              "|---|---:|---:|---:|---:|---:|"]
    pair_rows = []
    for run, base in PAIRS:
        if summary(run, "test") is None or summary(base, "test") is None:
            continue
        d, lo, hi, gained, lost, nb = bootstrap_delta(run, base)
        pair_rows.append({"run": run, "base": base, "delta": d, "ci_lo": lo, "ci_hi": hi, "gained": gained,
                          "lost": lost, "blocks": nb})
        lines.append(f"| {ROWS[run][0]}: {ROWS[run][1]} − zero-shot | {d:+.1f} | [{lo:+.1f}, {hi:+.1f}] | "
                     f"{gained} | {lost} | {nb} |")
    pd.DataFrame(pair_rows).to_csv(BENCH / "benchmark_pairs.csv", index=False)
    (BENCH / "benchmark_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
