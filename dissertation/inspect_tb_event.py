#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Inspect a TensorBoard event file and print available scalar tags.

Usage:
  python inspect_tb_event.py "path\\to\\events.out.tfevents...."
"""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python inspect_tb_event.py <event_file>")
        return 2
    event_file = Path(sys.argv[1]).expanduser().resolve()
    if not event_file.is_file():
        print("Not found:", event_file)
        return 2
    try:
        from tensorboard.backend.event_processing import event_accumulator
    except Exception as ex:
        print("TensorBoard not available:", ex)
        return 1

    ea = event_accumulator.EventAccumulator(str(event_file), size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags()
    scalars = tags.get("scalars", [])
    print("Event file:", event_file)
    print("Num scalar tags:", len(scalars))
    for t in scalars:
        # Also show last step/value quickly
        try:
            s = ea.Scalars(t)
            last = s[-1]
            print(f"- {t}  (last: step={last.step}, value={last.value})")
        except Exception:
            print(f"- {t}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

