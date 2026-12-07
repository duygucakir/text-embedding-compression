# Result tables

Numerical entries are copied from the final LaTeX table fragments without recomputing or rounding them. Original `.tex` fragments and `rev1_numbers.json` are preserved in [published/tables](published/tables/). The original eight-corpus comparisons contain 96 model–corpus pairs; additional corpora are separate. All 12 generated table fragments are included, including supplementary experiment tables.

## Full-precision baseline

Recommended protocol; means over the eight core corpora. Dagger marks prescribed query prompts; double dagger marks prescribed query and passage prefixes.

| Model | D | NFCorpus | SciFact | ArguAna | SCIDOCS | FiQA | TREC-COVID | Quora | ViHealthQA | Mean NDCG@10 | Mean Recall@100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mxbai-embed-xsmall-v1 | 384 | 0.320 | 0.659 | 0.498 | 0.215 | 0.371 | 0.490 | 0.877 | 0.072 | 0.438 | 0.584 |
| all-MiniLM-L6-v2 | 384 | 0.317 | 0.645 | 0.504 | 0.216 | 0.369 | 0.472 | 0.875 | 0.064 | 0.433 | 0.582 |
| e5-small-v2$^{\ddagger}$ | 384 | 0.326 | 0.687 | 0.420 | 0.177 | 0.375 | 0.744 | 0.849 | 0.093 | 0.459 | 0.568 |
| bge-small-en-v1.5 | 384 | 0.338 | 0.720 | 0.597 | 0.197 | 0.385 | 0.664 | 0.888 | 0.101 | **0.486** | **0.587** |
| e5-base-v2$^{\ddagger}$ | 768 | 0.355 | 0.719 | 0.447 | 0.187 | 0.399 | 0.696 | 0.861 | 0.079 | 0.468 | 0.584 |
| bge-base-en-v1.5 | 768 | 0.369 | 0.738 | 0.639 | 0.215 | 0.391 | 0.672 | 0.889 | 0.083 | 0.499 | 0.604 |
| all-mpnet-base-v2 | 768 | 0.334 | 0.656 | 0.466 | 0.238 | 0.500 | 0.513 | 0.874 | 0.044 | 0.453 | **0.605** |
| arctic-embed-m-v1.5$^{\dagger}$ | 768 | 0.363 | 0.716 | 0.598 | 0.215 | 0.424 | 0.846 | 0.866 | 0.067 | **0.512** | 0.594 |
| e5-large-v2$^{\ddagger}$ | 1024 | 0.372 | 0.722 | 0.466 | 0.205 | 0.411 | 0.666 | 0.856 | 0.104 | 0.475 | 0.597 |
| bge-large-en-v1.5 | 1024 | 0.370 | 0.735 | 0.639 | 0.209 | 0.443 | 0.644 | 0.890 | 0.100 | 0.504 | 0.613 |
| mxbai-embed-large-v1$^{\dagger}$ | 1024 | 0.388 | 0.739 | 0.659 | 0.231 | 0.453 | 0.755 | 0.888 | 0.103 | **0.527** | **0.619** |
| arctic-embed-l$^{\dagger}$ | 1024 | 0.377 | 0.738 | 0.592 | 0.214 | 0.447 | 0.806 | 0.870 | 0.058 | 0.513 | 0.599 |

## PCA compression

Recommended protocol; mean ± SD over the 32 model–corpus pairs in each dimensionality group.

| D | Variance | Retained dimensions / D | NDCG@10 retention | Recall@100 retention |
| --- | --- | --- | --- | --- |
| 384 | 90% | 0.51 $\pm$ 0.11 | 0.916 $\pm$ 0.106 | 0.952 $\pm$ 0.069 |
| 384 | 95% | 0.64 $\pm$ 0.11 | **0.939 $\pm$ 0.079** | **0.963 $\pm$ 0.056** |
| 384 | 99% | 0.83 $\pm$ 0.08 | 0.953 $\pm$ 0.065 | 0.971 $\pm$ 0.047 |
| 768 | 90% | 0.33 $\pm$ 0.07 | 0.916 $\pm$ 0.117 | 0.952 $\pm$ 0.087 |
| 768 | 95% | 0.44 $\pm$ 0.08 | **0.937 $\pm$ 0.101** | **0.961 $\pm$ 0.079** |
| 768 | 99% | 0.65 $\pm$ 0.08 | 0.948 $\pm$ 0.091 | 0.966 $\pm$ 0.075 |
| 1024 | 90% | 0.29 $\pm$ 0.06 | 0.904 $\pm$ 0.133 | 0.942 $\pm$ 0.112 |
| 1024 | 95% | 0.39 $\pm$ 0.06 | **0.921 $\pm$ 0.121** | **0.950 $\pm$ 0.108** |
| 1024 | 99% | 0.62 $\pm$ 0.05 | 0.930 $\pm$ 0.118 | 0.955 $\pm$ 0.104 |

## Quantization

Recommended protocol; 96 core model–corpus pairs. PQ/OPQ byte counts exclude codebooks.

| Method | Bytes/vector | Compression | NDCG@10 mean ± SD | NDCG@10 min | Recall@100 mean ± SD | Recall@100 min |
| --- | --- | --- | --- | --- | --- | --- |
| float32 exact | $4D$ | 1$\times$ | 1.000 $\pm$ 0.000 | 1.000 | 1.000 $\pm$ 0.000 | 1.000 |
| float16 scalar | $2D$ | 2$\times$ | 1.000 $\pm$ 0.001 | 0.997 | 1.000 $\pm$ 0.001 | 0.995 |
| **int8 scalar (SQ8)** | $D$ | 4$\times$ | **1.000 $\pm$ 0.002** | 0.995 | **1.000 $\pm$ 0.002** | 0.992 |
| 6-bit scalar (SQ6) | $0.75D$ | 5.3$\times$ | 1.000 $\pm$ 0.003 | 0.991 | 1.000 $\pm$ 0.003 | 0.989 |
| 4-bit scalar (SQ4) | $0.5D$ | 8$\times$ | 0.992 $\pm$ 0.012 | 0.945 | 0.996 $\pm$ 0.009 | 0.946 |
| binary (sign + Hamming) | $D/8$ | 32$\times$ | 0.777 $\pm$ 0.198 | 0.231 | 0.833 $\pm$ 0.166 | 0.361 |
| **centered binary** | $D/8$ | 32$\times$ | **0.858 $\pm$ 0.106** | 0.318 | **0.901 $\pm$ 0.096** | 0.391 |
| PCA-95 + int8 | $d^{*}$ | $4D/d^{*}$ | 0.932 $\pm$ 0.101 | 0.335 | 0.958 $\pm$ 0.083 | 0.393 |
| PCA-95 + binary | $d^{*}/8$ | $32D/d^{*}$ | 0.768 $\pm$ 0.118 | 0.493 | 0.778 $\pm$ 0.145 | 0.499 |
| PQ ($m{=}64$, 8 bit) | 64 | $D/16$ | 0.853 $\pm$ 0.121 | 0.497 | 0.912 $\pm$ 0.094 | 0.521 |
| OPQ ($m{=}64$, 8 bit) | 64 | $D/16$ | 0.933 $\pm$ 0.049 | 0.794 | 0.963 $\pm$ 0.034 | 0.823 |

## Uncertainty

Crossed model/corpus bootstrap intervals. Cell-level significant NDCG loss uses Holm-corrected Wilcoxon tests; non-inferiority requires a retention lower bound of at least 0.99.

| Configuration | NDCG@10 mean [95% CI] | Recall@100 mean [95% CI] | Significant NDCG loss cells | Non-inferior NDCG cells |
| --- | --- | --- | --- | --- |
| int8 scalar | 1.000 [0.999, 1.000] | 1.000 [0.999, 1.001] | **0/96** | **95/96** |
| 4-bit scalar | 0.992 [0.985, 0.997] | 0.996 [0.992, 0.999] | 6/96 | 25/96 |
| binary sign | 0.777 [0.653, 0.882] | 0.833 [0.730, 0.921] | 78/96 | 0/96 |
| centered binary | 0.858 [0.791, 0.912] | 0.901 [0.844, 0.950] | 79/96 | 0/96 |
| mean-centering only | 0.945 [0.891, 0.979] | 0.965 [0.923, 0.989] | 34/96 | 11/96 |
| PCA 95% variance | 0.932 [0.869, 0.973] | 0.958 [0.910, 0.987] | 41/96 | 8/96 |
| PCA 99% variance | 0.944 [0.888, 0.978] | 0.964 [0.921, 0.989] | 35/96 | 12/96 |
| truncation + renorm., $d{=}d^{*}_{95}$ | 0.944 [0.901, 0.974] | 0.960 [0.935, 0.982] | 45/96 | 10/96 |
| truncation + renorm., $d{=}d^{*}_{99}$ | 0.978 [0.962, 0.990] | 0.984 [0.972, 0.993] | 11/96 | 13/96 |

## Search timing on Quora

Milliseconds per query, top-1000 search; medians over 12 models. Overlap is the mean fraction of exact top-100 neighbours returned. Timing depends on the recorded environment.

| Index | Single / 1 thread (ms) | Single / 8 threads (ms) | Batch 128 / 1 thread (ms) | Batch 128 / 4 threads (ms) | Batch 128 / 8 threads (ms) | Top-100 overlap | Index size (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| float32 flat (exact) | 24.87 | 24.87 | **1.27** | 0.93 | 0.98 | 1.000 | 1,532 |
| int8 flat (SQ8) | 260.71 | 258.08 | 260.92 | 71.31 | 36.13 | 0.994 | 383 |
| binary flat (Hamming) | **1.91** | **2.01** | 1.89 | **0.52** | **0.29** | 0.573 | 48 |
| HNSW $M{=}16$, ef=1024 | 2.99 | 2.99 | 2.93 | 0.92 | 0.64 | 0.997 | 1,604 |
| HNSW $M{=}32$, ef=1024 | 3.48 | 3.49 | 3.39 | 1.08 | 0.74 | 0.998 | 1,668 |
| HNSW $M{=}32$, ef=4096 | 18.27 | 18.14 | 18.12 | 5.90 | 3.79 | 0.999 | 1,668 |

## Storage–quality Pareto frontier

Means over the eight core corpora; IDs match the Pareto figure.

| ID | Model | Configuration | Bytes/vector | Mean NDCG@10 | % of best | Mean Recall@100 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | all-MiniLM-L6-v2 | PCA-90 + binary | 22 | 0.347 | 65.8 | 0.493 |
| 2 | mxbai-embed-xsmall-v1 | PCA-90 + binary | 22 | 0.358 | 67.9 | 0.493 |
| 3 | all-mpnet-base-v2 | PCA-90 + binary | 26 | 0.388 | 73.5 | 0.535 |
| 4 | bge-base-en-v1.5 | PCA-90 + binary | 33 | 0.399 | 75.7 | 0.507 |
| 5 | mxbai-embed-large-v1 | PCA-90 + binary | 34 | 0.422 | 80.1 | 0.531 |
| 6 | mxbai-embed-large-v1 | PCA-95 + binary | 46 | 0.429 | 81.3 | 0.527 |
| **7** | **bge-small-en-v1.5** | **centered binary** | **48** | **0.435** | **82.4** | **0.550** |
| 8 | bge-base-en-v1.5 | centered binary | 96 | 0.459 | 87.1 | 0.579 |
| **9** | **mxbai-embed-large-v1** | **centered binary** | **128** | **0.498** | **94.5** | **0.601** |
| 10 | mxbai-embed-large-v1 | PCA-90 + int8 | 264 | 0.507 | 96.2 | 0.608 |
| 11 | mxbai-embed-large-v1 | PCA-95 + int8 | 367 | 0.512 | 97.1 | 0.610 |
| **12** | **mxbai-embed-large-v1** | **SQ4** | **513** | **0.525** | **99.5** | **0.619** |
| 13 | mxbai-embed-large-v1 | SQ6 | 769 | 0.527 | 100.0 | 0.619 |

## Additional corpora

First row: absolute baseline scores. Remaining rows: retention relative to that baseline; averages over 12 models. Core columns summarize the eight original corpora.

| Configuration | MIRACL-sw NDCG@10 | MIRACL-sw Recall@100 | MIRACL-id NDCG@10 | MIRACL-id Recall@100 | CQA-Android NDCG@10 | CQA-Android Recall@100 | Core NDCG@10 | Core Recall@100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| float32 baseline (absolute) | 0.229 | 0.519 | 0.134 | 0.386 | 0.507 | 0.847 | 0.481 | 0.595 |
| int8 scalar | 1.001 | 1.000 | 0.998 | 0.999 | 1.000 | 1.000 | 1.000 | 1.000 |
| binary sign | 0.573 | 0.646 | 0.558 | 0.596 | 0.807 | 0.889 | 0.777 | 0.833 |
| centered binary | 0.839 | 0.874 | 0.818 | 0.841 | 0.861 | 0.930 | 0.858 | 0.901 |
| mean-centering only | **1.050** | **1.023** | **1.096** | **1.048** | 0.949 | 0.976 | 0.945 | 0.965 |
| PCA 95% variance | **1.010** | 0.988 | **1.060** | **1.017** | 0.939 | 0.972 | 0.932 | 0.958 |
| PCA 99% variance | **1.044** | **1.018** | **1.091** | **1.045** | 0.947 | 0.976 | 0.944 | 0.964 |
| truncation + renorm., $d{=}d^{*}_{95}$ | 0.882 | 0.896 | 0.886 | 0.889 | 0.965 | 0.979 | 0.944 | 0.960 |

## PCA transfer

Relative to the target full-precision baseline. Means over 12 models and six targets per source; all-source rows combine the three sources.

| Source | Variance | Transferred NDCG retention | Target-fitted NDCG retention | Transferred Recall retention | Target-fitted Recall retention | Min transferred NDCG retention |
| --- | --- | --- | --- | --- | --- | --- |
| NFCorpus | 90% | 0.915 | 0.954 | 0.933 | 0.968 | 0.608 |
| NFCorpus | 95% | 0.960 | 0.983 | 0.970 | 0.987 | 0.738 |
| NFCorpus | 99% | 0.986 | 0.999 | 0.988 | 0.998 | 0.771 |
| SciFact | 90% | 0.935 | 0.942 | 0.954 | 0.961 | 0.665 |
| SciFact | 95% | 0.972 | 0.972 | 0.980 | 0.979 | 0.757 |
| SciFact | 99% | 0.987 | 0.988 | 0.991 | 0.991 | 0.764 |
| FiQA-2018 | 90% | 0.920 | 0.950 | 0.931 | 0.965 | 0.417 |
| FiQA-2018 | 95% | 0.974 | 0.978 | 0.971 | 0.982 | 0.566 |
| FiQA-2018 | 99% | 1.001 | 0.994 | 0.991 | 0.993 | 0.653 |
| All sources | 90% | **0.923** | **0.949** | **0.940** | **0.965** | 0.417 |
| All sources | 95% | **0.969** | **0.978** | **0.974** | **0.983** | 0.566 |
| All sources | 99% | **0.991** | **0.993** | **0.990** | **0.994** | 0.653 |

## Raw versus recommended protocol

Means over eight core corpora; compression retention uses the full-precision baseline of the same encoding protocol.

| Model | Raw NDCG@10 | Recommended NDCG@10 | Raw Recall@100 | Recommended Recall@100 | Raw PCA-95 NDCG retention | Recommended PCA-95 NDCG retention | Raw binary NDCG retention | Recommended binary NDCG retention |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| e5-small-v2 | 0.433 | 0.459 | 0.566 | 0.568 | 0.928 | 0.902 | 0.462 | 0.405 |
| e5-base-v2 | 0.448 | 0.468 | 0.579 | 0.584 | 0.934 | 0.938 | 0.550 | 0.522 |
| e5-large-v2 | 0.445 | 0.475 | 0.582 | 0.597 | 0.921 | 0.935 | 0.588 | 0.595 |
| mxbai-embed-large-v1 | 0.511 | 0.527 | 0.618 | 0.619 | 0.951 | 0.961 | 0.912 | 0.920 |
| arctic-embed-m-v1.5 | 0.298 | 0.512 | 0.428 | 0.594 | **1.243** | 0.886 | 0.943 | 0.834 |
| arctic-embed-l | 0.276 | 0.513 | 0.412 | 0.599 | **1.179** | 0.847 | **1.064** | 0.850 |

## Truncation

Mean ± SD over model–corpus pairs with d < D; n is the number of pairs.

| d | Unnormalized NDCG retention | Unnormalized Recall retention | Renormalized NDCG retention | Renormalized Recall retention | n |
| --- | --- | --- | --- | --- | --- |
| 32 | 0.166 $\pm$ 0.134 | 0.346 $\pm$ 0.226 | 0.377 $\pm$ 0.213 | 0.522 $\pm$ 0.224 | 96 |
| 64 | 0.362 $\pm$ 0.239 | 0.530 $\pm$ 0.263 | 0.610 $\pm$ 0.196 | 0.711 $\pm$ 0.182 | 96 |
| 96 | 0.504 $\pm$ 0.251 | 0.649 $\pm$ 0.243 | 0.729 $\pm$ 0.160 | 0.802 $\pm$ 0.141 | 96 |
| 128 | 0.590 $\pm$ 0.245 | 0.713 $\pm$ 0.224 | 0.800 $\pm$ 0.135 | 0.854 $\pm$ 0.112 | 96 |
| 192 | 0.728 $\pm$ 0.203 | 0.813 $\pm$ 0.171 | 0.882 $\pm$ 0.092 | 0.913 $\pm$ 0.075 | 96 |
| 256 | 0.819 $\pm$ 0.165 | 0.877 $\pm$ 0.125 | 0.926 $\pm$ 0.067 | 0.946 $\pm$ 0.051 | 96 |
| 384 | 0.878 $\pm$ 0.124 | 0.914 $\pm$ 0.090 | 0.952 $\pm$ 0.042 | 0.963 $\pm$ 0.035 | 64 |
| 512 | 0.922 $\pm$ 0.091 | 0.949 $\pm$ 0.061 | 0.971 $\pm$ 0.029 | 0.978 $\pm$ 0.026 | 64 |
| 768 | 0.950 $\pm$ 0.051 | 0.970 $\pm$ 0.035 | 0.983 $\pm$ 0.018 | 0.987 $\pm$ 0.015 | 32 |

## HNSW quality

N = NDCG@10 retention; R = Recall@100 retention; O = exact top-100 overlap. Mean over 12 models; efConstruction = 200.

| M | efSearch | NFCorpus N | NFCorpus R | NFCorpus O | CQA N | CQA R | CQA O | Quora N | Quora R | Quora O | MIRACL-sw N | MIRACL-sw R | MIRACL-sw O |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 1024 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | 1.000 | 1.000 | 0.997 | **0.941** | **0.944** | **0.952** |
| 16 | 2048 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 | **0.962** | **0.961** | **0.971** |
| 16 | 4096 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | **0.976** | **0.976** | **0.982** |
| 32 | 1024 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 | **0.962** | **0.965** | **0.963** |
| 32 | 2048 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | **0.976** | **0.978** | **0.978** |
| 32 | 4096 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | **0.987** | **0.988** | **0.987** |

## PCA under corpus drift

95% variance budget; means over 12 models. SciFact documents are appended as unjudged distractors. Fixed/refitted PCA retention is relative to the same expanded-index baseline.

| Corpus | Added documents (share) | Expanded / initial baseline NDCG | Fixed PCA NDCG retention | Refitted PCA NDCG retention | Fixed PCA Recall retention | Refitted PCA Recall retention |
| --- | --- | --- | --- | --- | --- | --- |
| NFCorpus | 1,295 (26%) | 0.963 | 0.884 | 0.914 | 0.880 | 0.927 |
| NFCorpus | 2,591 (42%) | 0.938 | 0.870 | 0.920 | 0.854 | 0.937 |
| NFCorpus | 5,183 (59%) | 0.902 | 0.855 | 0.929 | 0.834 | 0.950 |
| FiQA-2018 | 1,295 (2%) | 1.000 | 0.944 | 0.944 | 0.966 | 0.967 |
| FiQA-2018 | 2,591 (4%) | 1.000 | 0.943 | 0.944 | 0.964 | 0.967 |
| FiQA-2018 | 5,183 (8%) | 1.000 | 0.942 | 0.945 | 0.962 | 0.967 |

