# Intrinsic Dimensionality and Compression Limits of Text Embeddings for Retrieval

Code and derived numerical results associated with the accepted manuscript by Duygu Cakir.
This package preserves the final revision experiment implementation and the manuscript's final table/figure generator. No experiment is started by unpacking this archive.

## Contents

- `dc_rev/`: final experiment implementation; `experiment`: command-line entry point.
- `configs/complete.json`: pinned models, datasets and experimental settings for a new run.
- `configs/published_run.json`: frozen configuration of the completed published run, including its runtime and scientific source fingerprint.
- `reports/`: aggregate metrics, paired statistical tests, geometry and controlled timing results.
- `results/<task_id>/result.json`: individual evaluation and timing summaries (13,960 files).
- `paper_analysis/make_rev1_outputs.py`: unchanged final manuscript table/figure generator.
- `paper_outputs/published/`: 13 table/number files and eight figures used in the final manuscript revision.
- `tests/`: the original core test suite.
- `docs/`: provenance, scope, verification and checksums guidance.

The main paper comparisons use **12 models × eight original datasets = 96 pairs**. The three additional datasets are reported separately. Aggregating all 132 pairs produces different summary values; see `docs/REPRODUCIBILITY.md`.

## Reproduce the paper tables and figures without downloading data or weights

Python 3.12 is recommended. This path only needs NumPy, pandas and Matplotlib:

```bash
python3 -m venv .paper-venv
.paper-venv/bin/python -m pip install numpy==2.2.6 pandas==2.3.3 matplotlib==3.10.7
.paper-venv/bin/python paper_analysis/reproduce_paper.py
```

Outputs are written to `paper_outputs/regenerated/`; the archived published outputs are preserved. The generator consumes only four bundled reports. It does not need a running dashboard, original corpora, embeddings or trained models.

## Run new experiments

Create a separate, empty run workspace so that the archived results remain intact:

```bash
python3 paper_analysis/create_run_workspace.py ../discovercomputing-new-run
cd ../discovercomputing-new-run
./setup.sh
./experiment preflight
./experiment run
```

The full run downloads datasets and model weights from their upstream sources and creates large caches, retrieval rankings and intermediate arrays. Consult the upstream terms before downloading or redistributing those resources. The preflight checks include a disk estimate. A full run is substantially more expensive than regenerating paper outputs.

`./experiment resume` resumes a run after an interruption. `./experiment dashboard` opens a local dashboard; `Open_Dashboard.command` and `Run_Complete.command` are macOS conveniences. The full environment is pinned in `requirements.lock.txt`; the recorded reference runtime is Python 3.12.14 / arm64. Timing results are specific to the measurement environment, not portable performance guarantees.

## Verify or publish this package

`checksums.sha256` covers every bundled file except the checksum file itself. On macOS/Linux:

```bash
shasum -a 256 -c checksums.sha256
```

To publish on GitHub, extract the ZIP and commit the files inside this directory. The included `.gitignore` retains the bundled numeric results while excluding newly generated corpora, model caches, embeddings, rankings and local run state. No Git history is bundled.

See `REDISTRIBUTION.md` for the packaging scope. No software license has been selected or granted by the packaging process; the author should choose one before public release. `CITATION.cff` contains the manuscript title and author; add the final DOI/publication metadata when available.
