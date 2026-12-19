# Multimodel Emotion Recognition

Research code and saved evaluation evidence for dataset-specific emotion recognition on RAVDESS, IEMOCAP and CREMA-D. The experiments use different protocols and should be interpreted separately.

## Contents

The original experiment directory names are retained to preserve references in scripts.

| Experiment | Main code and evidence |
| --- | --- |
| RAVDESS | `ravdess_temporal_compare_v15_nocudnn/` and `ravdess_temporal_compare_v15_nocudnn_results/` |
| IEMOCAP | `iemocap_phase6_audio_multiseed_validation_v1/`, `iemocap_phase6_audio_fold*_seed*_v1_runner/`, `iemocap_phase6_outer_test_final_v1/`, `iemocap_phase6_analysis_only.py` and baseline predictions in `iemocap_improve_v2/` |
| CREMA-D | `crema_wavlm_au_baseline_v1/`, `crema_avf_official_recipe_*_v2/`, `crema_avf_v2_three_seed_fixed_test_final/` |

The RAVDESS comparison includes the full temporal model and its no-convolution ablation. IEMOCAP phase 6 is an audio-only final model. CREMA-D locked fusion uses the stored baseline and three-seed AVF probabilities. Saved outputs are provided for inspection; earlier validation and final test outputs have different roles.

## Reproduction

The archived scripts retain their original absolute `ROOT` paths and hash checks. Review each experiment README, script and configuration before running. The original project root was `/data_sata/Asad/Papers Work/AV_Emotion_Paper1`. On another machine, configure the paths in a separate working copy and obtain the required datasets, feature caches, pretrained weights and dependencies first. Check the expected hashes and split identities. Some historical caches and checkpoints are unavailable in this repository. The scripts cannot all be run from a fresh clone without these inputs.

Do not rerun locked test evaluation for model selection. Saved predictions permit independent metric calculation. The IEMOCAP analysis script expects the original baseline paths and the exact prediction file hash. See `REPRODUCIBILITY.md` for limitations and source provenance.

## Data and permissions

Raw datasets, model weights and feature caches are not included. Obtain datasets and third-party resources from their owners under the applicable terms. Saved predictions contain sample identifiers and labels. Keep this repository private until redistribution permissions have been checked.

## Source integrity

`source_manifest.json` records the original archive paths and SHA-256 hashes of the copied files. The archive was `manuscript_source_bundle_20261214_160959.zip`. Its SHA-256 is `0b5b3266b6a243fb22d0bb3b6bc64ddff8ebbd01c0c26014108bfd050c978852`.
