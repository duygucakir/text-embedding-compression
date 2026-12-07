#!/usr/bin/env python3
"""Copy code and configuration into a new workspace without archived results."""
from pathlib import Path
import argparse
import shutil

def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    target = parser.parse_args().destination.resolve()
    if target == root or root in target.parents or target in root.parents:
        parser.error("Choose a separate directory outside this package")
    if target.exists():
        parser.error("Destination must not exist; nothing will be overwritten")
    target.mkdir(parents=True)
    for name in ["dc_rev", "tests", "dashboard", "configs"]:
        shutil.copytree(root / name, target / name,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name in ["experiment", "setup.sh", "Run_Complete.command", "Open_Dashboard.command",
                 "pyproject.toml", "requirements.txt", "requirements.lock.txt", ".gitignore"]:
        shutil.copy2(root / name, target / name)
    (target / "reports").mkdir()
    print(f"Created code-only run workspace: {target}")
    print("No experiments started. See the package README for setup and run commands.")

if __name__ == "__main__":
    main()
