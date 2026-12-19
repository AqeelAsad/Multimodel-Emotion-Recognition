# Reproducibility notes

The files here are selected copies of the source archive. Original scripts and results are preserved without edits. The archive is a record of the experiments, and does not establish that all upstream inputs can be independently regenerated.

- RAVDESS uses five actor-disjoint folds and three seeds. The V15 README documents the historical audio and face caches, input hash checks and the exploratory status of the comparison. The face cache has no detector-validity mask.
- IEMOCAP phase 6 final predictions are in `iemocap_phase6_outer_test_final_v1/outer_test_predictions.npz`. The analysis uses 10,000 bootstrap draws with seed 20261126. The evaluator checks a bound specification and original input identities. Historical fold-local normalization files and upstream feature provenance require separate verification.
- CREMA-D final probabilities are in `crema_avf_v2_three_seed_fixed_test_final/locked_test_predictions.npz`. The finalizer references the baseline and three AVF seed outputs. See its summary and identity files for the recorded protocol.

Raw datasets and pretrained checkpoints must be obtained separately under their licenses. The source archive does not include all historical caches, normalization files or exact extraction dependencies. Check the original extraction and checkpoint identities before claiming end-to-end reproduction. No training or locked test inference was rerun while preparing this repository.
