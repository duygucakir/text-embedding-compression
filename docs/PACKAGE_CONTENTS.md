# Package inventory and checks

The package was assembled from an explicit allowlist. Individual copied source locations and SHA-256 values are recorded in `PROVENANCE.json`; all package files are covered by the root `checksums.sha256`.

Included: final experiment Python modules, dashboard code, setup/dependency files, two experiment configurations, core tests, final manuscript-output generator, 11 aggregate numerical report files, 13,960 per-task JSON result summaries, 13 published table/number files and eight published PNG figures. New README, citation, provenance and reproduction wrappers document the release.

Excluded: original datasets and query/corpus text; relevance-judgment files; all downloaded model repositories and weights; embedding/transform arrays; retrieval rankings and per-query NPZ archives; indexes; virtual environments and caches; SQLite state; logs, monitor history and recovery artifacts; earlier code snapshots; manuscript PDF/LaTeX text, publisher templates and reviewer correspondence.

Validation: 28 core tests passed. The final paper generator reproduced all 13 table/number files and eight images byte-for-byte. Copied files and their originals retained identical SHA-256 hashes. A code-only run workspace and CLI help were checked without running experiments. A targeted credential-pattern scan found no matches. Every file is below GitHub's 100 MiB individual-file limit.

The verification interpreter is now Python 3.12.16; the frozen published runtime records Python 3.12.14. The frozen configuration correctly refuses to mix those environments. The default configuration records a new runtime for a separate rerun. The paper-output reproduction does not depend on that frozen-run guard. See `VERIFICATION.json` for the checks and limits.
