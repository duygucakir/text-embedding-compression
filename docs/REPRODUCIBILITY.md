# Reproducibility and interpretation

## Reference run

The completed revision run contains 14,560 finished tasks: 11 preparation, 336 encoding, 156 PCA fitting, 96 HNSW construction, 10,072 evaluation, 3,888 timing and one analysis task. Evaluation and timing tasks produce the 13,960 bundled `result.json` summaries. Preparation and cache artifacts are excluded.

Frozen configuration identifier: `817e960a527ca9216007b661`.
Scientific source fingerprint: `fa0753dd56d6f2dd557bed19`.
The scientific source files and frozen configuration are copied unchanged. Runtime versions are preserved in `configs/published_run.json`. Source/runtime changes produce different cache or task identities; the loader rejects mixing a frozen configuration with a different scientific source or runtime.

## Paper subset

The eight original corpora are NFCorpus, SciFact, ArguAna, ViHealthQA, SCIDOCS, FiQA, TREC-COVID and Quora. Their 12-model comparisons form 96 pairs. MIRACL Swahili, MIRACL Indonesian and CQAdupStack Android are separate additional-corpus analyses. MIRACL uses the official dev relevance split, not an asserted test split. Raw and recommended input protocols must also be kept distinct.

For example, the paper's original-corpus PCA 95% variance summary has mean NDCG@10 retention approximately 0.9324 and retained-dimension fraction approximately 0.4902. The corresponding int8 summary has mean NDCG@10 retention approximately 0.9997. These values should not be replaced by an average over all 11 corpora. The full precision, grouping and other values are in `paper_outputs/published/tables/rev1_numbers.json` and the unchanged generator.

## Two levels of reproduction

1. Paper-output reproduction uses `all_quality_results.csv`, `paired_query_tests.json`, `timing_results.csv` and `geometry_by_configuration.csv`. The included wrapper runs the unchanged generator and writes a new output directory. This is fully offline after installing its three dependencies.
2. Recreating every experiment, per-query bootstrap and aggregate report requires downloading the original corpora and model checkpoints and executing a fresh run. The numerical summary package omits retrieval ranking archives, per-query NPZ arrays, fitted transforms and all caches. Running `dc_rev.analysis.analyse` directly on only this archive is therefore not a substitute for a full run.

Use `create_run_workspace.py` to create a clean workspace before a full rerun. `configs/complete.json` retains the experimental settings and model pins but records the current runtime at execution. The frozen `published_run.json` additionally requires the exact recorded source/runtime. Do not interpret newly measured timings on another machine as the archived machine's results.

## Manuscript identification

The accepted PDF's PCA, int8 and controlled timing tables were matched against this final revision output. The paper-output generator is from the revised manuscript folder; the experiment implementation is from `RAG/DiscoverComputing_rev1`, rather than the earlier submission folders. The accepted PDF is identified by SHA-256 in `docs/PROVENANCE.json` but is not redistributed.
