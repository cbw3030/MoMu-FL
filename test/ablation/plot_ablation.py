#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate ablation plots/tables from organized MoMu-FL results.

Reads TensorBoard event files and extracts:
  - metrics/accuracy_round_test (primary)

Outputs:
  - dissertation/picture/exp_figs/fig4_ablation_lss.pdf
  - dissertation/picture/exp_figs/fig4_ablation_qtyls.pdf
  - test/ablation/ablation_summary.csv

Run from repo root:
  python test/ablation/plot_ablation.py
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing import event_accumulator


REPO = Path(__file__).resolve().parents[2]
TEST = REPO / "test"
FIG_OUT = REPO / "dissertation" / "picture" / "exp_figs"
CSV_OUT = REPO / "test" / "ablation" / "ablation_summary.csv"

TAG_ACC_TEST = "metrics/accuracy_round_test"


@dataclass(frozen=True)
class RunSpec:
    label: str
    runs_dir: Path  # TensorBoard logdir (contains event files)


def _find_event_logdir(root: Path) -> Path:
    """
    Given a folder that is either:
      - a run dir containing events.out.tfevents.*
      - or a method runs/ folder containing one (or more) run dirs
    return a logdir suitable for TensorBoard EA.
    """
    if not root.exists():
        raise FileNotFoundError(root)

    # If the folder itself contains event files, use it.
    if any(p.is_file() and p.name.startswith("events.out.tfevents.") for p in root.iterdir()):
        return root

    # If it's a runs/ directory with children run dirs, pick the newest run dir that has events.
    cand = []
    for d in root.iterdir():
        if not d.is_dir():
            continue
        if any(p.is_file() and p.name.startswith("events.out.tfevents.") for p in d.iterdir()):
            cand.append(d)
    if not cand:
        raise FileNotFoundError(f"No event files under {root}")
    cand.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return cand[0]


def _load_scalar_series(logdir: Path, tag: str) -> tuple[list[int], list[float]]:
    ea = event_accumulator.EventAccumulator(
        str(logdir),
        size_guidance={
            event_accumulator.SCALARS: 0,  # load all
        },
    )
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    if tag not in tags:
        raise KeyError(f"Tag {tag!r} not found in {logdir}. Available: {tags[:20]}")
    evs = ea.Scalars(tag)
    steps = [int(e.step) for e in evs]
    vals = [float(e.value) for e in evs]
    return steps, vals


def _final_value(steps: list[int], vals: list[float]) -> float:
    if not vals:
        return float("nan")
    return vals[-1]


def _plot_two_p(
    title: str,
    p35: Iterable[RunSpec],
    p70: Iterable[RunSpec],
    out_pdf: Path,
) -> list[dict]:
    rows: list[dict] = []

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
    for ax, p_label, specs in zip(axes, ["p=0.35", "p=0.70"], [p35, p70]):
        for rs in specs:
            logdir = _find_event_logdir(rs.runs_dir)
            steps, vals = _load_scalar_series(logdir, TAG_ACC_TEST)
            ax.plot(steps, vals, linewidth=1.8, label=rs.label)
            rows.append(
                {
                    "scenario": title,
                    "p": p_label,
                    "variant": rs.label,
                    "logdir": str(logdir),
                    "final_acc": _final_value(steps, vals),
                }
            )
        ax.set_title(p_label)
        ax.set_xlabel("Round")
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("Test accuracy")
    axes[1].legend(loc="lower right", frameon=True)
    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, dpi=300)
    plt.close(fig)

    return rows


def main() -> None:
    FIG_OUT.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []

    # ===== label_skew_strong =====
    lss_p35 = TEST / "cmp_lss_p35"
    lss_p70 = TEST / "cmp_lss_p70"
    lss_specs_p35 = [
        RunSpec("MoMu-FL", lss_p35 / "baseline" / "momu-fl" / "runs"),
        RunSpec("w/o momentum", lss_p35 / "nomom" / "runs" / "ab_nomom_lss_p035_r80"),
        RunSpec("w/o uncertainty loss", lss_p35 / "nolu_nout" / "runs" / "ab_nolu_nout_lss_p035_r80"),
    ]
    lss_specs_p70 = [
        RunSpec("MoMu-FL", lss_p70 / "baseline" / "momu-fl" / "runs"),
        RunSpec("w/o momentum", lss_p70 / "nomom" / "runs" / "ab_nomom_lss_p070_r80"),
        RunSpec("w/o uncertainty loss", lss_p70 / "nolu_nout" / "runs" / "ab_nolu_nout_lss_p070_r80"),
    ]
    all_rows += _plot_two_p(
        "Ablation on label_skew_strong",
        lss_specs_p35,
        lss_specs_p70,
        FIG_OUT / "fig4_ablation_lss.pdf",
    )

    # ===== qty_label_skew =====
    qty_p35 = TEST / "cmp_qtyls_p35"
    qty_p70 = TEST / "cmp_qtyls_p70"
    qty_specs_p35 = [
        RunSpec("MoMu-FL", qty_p35 / "baseline" / "momu-fl" / "runs"),
        RunSpec("w/o momentum", qty_p35 / "nomom" / "runs" / "ab_nomom_qtyls_p035_r50"),
        RunSpec("w/o uncertainty loss", qty_p35 / "nolu_nout" / "runs" / "ab_nolu_nout_qtyls_p035_r50"),
    ]
    qty_specs_p70 = [
        RunSpec("MoMu-FL", qty_p70 / "baseline" / "momu-fl" / "runs"),
        RunSpec("w/o momentum", qty_p70 / "nomom" / "runs" / "ab_nomom_qtyls_p070_r50"),
        RunSpec("w/o uncertainty loss", qty_p70 / "nolu_nout" / "runs" / "ab_nolu_nout_qtyls_p070_r50"),
    ]
    all_rows += _plot_two_p(
        "Ablation on qty_label_skew",
        qty_specs_p35,
        qty_specs_p70,
        FIG_OUT / "fig4_ablation_qtyls.pdf",
    )

    # CSV summary
    CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    with CSV_OUT.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    print("Wrote figures to:", FIG_OUT)
    print("Wrote summary to:", CSV_OUT)


if __name__ == "__main__":
    main()

