#!/usr/bin/env python3
"""Regenerate paper outputs from separately obtained numerical reports."""
from pathlib import Path
import argparse
import subprocess
import sys

def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports', type=Path, required=True,
                        help='Directory with aggregate numerical reports (not bundled)')
    parser.add_argument('--output', type=Path, default=root / 'paper_outputs/regenerated')
    args = parser.parse_args()
    reports = args.reports.resolve()
    required = ['all_quality_results.csv', 'paired_query_tests.json',
                'timing_results.csv', 'geometry_by_configuration.csv']
    missing = [name for name in required if not (reports / name).is_file()]
    if missing:
        parser.error('Missing numerical reports: ' + ', '.join(missing))
    target = args.output.resolve()
    published = (root / 'paper_outputs/published').resolve()
    if target == published or published in target.parents or target in published.parents:
        parser.error('Choose an output directory outside the archived published outputs')
    subprocess.run([sys.executable, str(root / 'paper_analysis/make_rev1_outputs.py'),
                    str(reports), str(target)], check=True)
    print(f'Generated paper outputs: {target}')

if __name__ == '__main__':
    main()
