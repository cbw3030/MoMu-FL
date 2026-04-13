#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Copy experiment runs/ and save/ into test/<scenario>/<method>/ for the six scenarios.

Sources (edit FED_NEW_ROOT / BASELINE_ROOT if your layout differs):
  MoMu-FL:           <MoMu-FL>/src/runs, <MoMu-FL>/src/save
  Baselines:         <Federated-Learning-PyTorch-master>/src/runs, .../save

Run from MoMu-FL root:
  python test/gather_results.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

# Project roots (this file: MoMu-FL/test/gather_results.py)
THIS = Path(__file__).resolve()
FED_NEW_ROOT = THIS.parent.parent
BASELINE_ROOT = FED_NEW_ROOT.parent / "Federated-Learning-PyTorch-master"

# (scenario_folder_name, partition_match, mmhet_token)
# partition_match: str -> must be substring; tuple -> any of (OR)
SCENARIOS: list[tuple[str, str | tuple[str, ...], str]] = [
    ("label_skew-0.35-2", "__pt_label_skew__", "mmhet_p35_mk2"),
    ("label_skew-0.70-2", "__pt_label_skew__", "mmhet_p70_mk2"),
    (
        "label_skew_strong-0.35-2",
        ("__pt_lss__", "__pt_label_skew_strong__"),
        "mmhet_p35_mk2",
    ),
    (
        "label_skew_strong-0.70-2",
        ("__pt_lss__", "__pt_label_skew_strong__"),
        "mmhet_p70_mk2",
    ),
    ("qty_label_skew-0.35-2", "__pt_qty_label_skew__", "mmhet_p35_mk2"),
    ("qty_label_skew-0.70-2", "__pt_qty_label_skew__", "mmhet_p70_mk2"),
]

# (dest_method_folder, predicate on run/save basename)
# Baselines: FedAvgM (--baseline fedavgm → bl_fedavgm), FedProx (--baseline fedprox → bl_fedprox)
def _method_specs():
    return [
        # MoMu-FL is the renamed Fed-new. Keep compatibility with old run tags.
        ("momu-fl", lambda n: ("fw_momu-fl" in n) or ("fw_momu_fl" in n) or ("fw_fed-new" in n) or ("fw_fed_new" in n)),
        ("baseline_fedavgm", lambda n: "bl_fedavgm" in n),
        ("baseline_fedprox", lambda n: "bl_fedprox" in n),
    ]


def _partition_ok(name: str, partition_match: str | tuple[str, ...]) -> bool:
    if isinstance(partition_match, str):
        return partition_match in name
    return any(p in name for p in partition_match)


def _scenario_ok(name: str, partition_match: str | tuple[str, ...], mmhet: str) -> bool:
    if "multiphase_cva" not in name:
        return False
    if not _partition_ok(name, partition_match):
        return False
    return mmhet in name


def _copy_dir(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def gather(
    test_root: Path,
    fed_runs: Path,
    fed_save: Path,
    bl_runs: Path,
    bl_save: Path,
    dry_run: bool = False,
) -> int:
    METHODS = _method_specs()
    copied = 0
    for scen, pt_m, mmhet in SCENARIOS:
        for method_folder, _pred in METHODS:
            if not dry_run:
                (test_root / scen / method_folder / "runs").mkdir(
                    parents=True, exist_ok=True
                )
                (test_root / scen / method_folder / "save").mkdir(
                    parents=True, exist_ok=True
                )
        for method_folder, pred in METHODS:
            if method_folder == "momu-fl":
                runs_src, save_src = fed_runs, fed_save
            else:
                runs_src, save_src = bl_runs, bl_save
            if not runs_src.is_dir():
                continue
            dest_base = test_root / scen / method_folder
            for item in runs_src.iterdir():
                if not item.is_dir():
                    continue
                n = item.name
                if not _scenario_ok(n, pt_m, mmhet):
                    continue
                if not pred(n):
                    continue
                dst = dest_base / "runs" / n
                print("COPY run dir:", item, "->", dst)
                if not dry_run:
                    _copy_dir(item, dst)
                copied += 1
                stem = n
                for ext in ("", ".pkl", ".pt", ".pth"):
                    sf = save_src / (stem + ext) if ext else save_src / stem
                    if sf.is_file():
                        dsf = dest_base / "save" / sf.name
                        print("COPY save:", sf, "->", dsf)
                        if not dry_run:
                            _copy_file(sf, dsf)
                        break
    return copied


def main() -> None:
    dry = "--dry-run" in sys.argv
    test_root = FED_NEW_ROOT / "test"
    fed_runs = FED_NEW_ROOT / "src" / "runs"
    fed_save = FED_NEW_ROOT / "src" / "save"
    bl_runs = BASELINE_ROOT / "src" / "runs"
    bl_save = BASELINE_ROOT / "src" / "save"

    for scen, _, _ in SCENARIOS:
        (test_root / scen).mkdir(parents=True, exist_ok=True)

    n = gather(test_root, fed_runs, fed_save, bl_runs, bl_save, dry_run=dry)
    if n == 0:
        print(
            "No matching runs found. Check that these exist and names match:\n"
            f"  {fed_runs}\n  {bl_runs}\n"
            "Partition tags: __pt_label_skew__, __pt_lss__ or __pt_label_skew_strong__, "
            "__pt_qty_label_skew__; mmhet_p35_mk2 / mmhet_p70_mk2; "
            "fw_momu-fl (momu-fl) or fw_fed-new (legacy), bl_fedavgm / bl_fedprox (baselines)."
        )
    else:
        print("Done. Copied", n, "run director(y/ies).")


if __name__ == "__main__":
    main()
