#!/usr/bin/env python3
"""Regenerate final paper outputs from bundled numerical reports, offline."""
from pathlib import Path
import argparse
import subprocess
import sys

def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "paper_outputs/regenerated")
    args = parser.parse_args()
    target = args.output.resolve()
    published = (root / "paper_outputs/published").resolve()
    if target == published or published in target.parents or target in published.parents:
        parser.error("Choose a new output directory outside the archived published outputs")
    subprocess.run([sys.executable, str(root / "paper_analysis/make_rev1_outputs.py"),
                    str(root / "reports"), str(target)], check=True)
    print(f"Generated paper outputs: {target}")

if __name__ == "__main__":
    main()
