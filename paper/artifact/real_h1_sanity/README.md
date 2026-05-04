# Real-H1 Strong-Candidate Sanity Set

This directory summarizes a contextual real-data sanity set for AeroTrack HardCases v0.1.
The cases are pre-existing strong-H1 candidate windows from the v0-lite development artifact.
They are not expert-adjudicated ecological truth and are not used for the main v0.1 Pd/FPR result.

The sanity rule is intentionally simple: an output alerts when at least 50 finite cells have `p_bio > 0.5`.
This checks that obvious strong biological-candidate windows produce broad biological mass in legacy outputs.

Files:

- `real_h1_sanity_manifest.csv`: case metadata and raw-volume counts when available.
- `real_h1_sanity_scores.csv`: per-case, per-method `p_bio` summaries.
- `real_h1_sanity_summary.csv`: method-level sanity alert counts.
- `real_h1_sanity_summary.json`: machine-readable summary and interpretation.
