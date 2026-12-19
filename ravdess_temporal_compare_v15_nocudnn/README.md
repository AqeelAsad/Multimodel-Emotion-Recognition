# RAVDESS V15: full temporal model versus no convolution

One launch: two models x five actor-disjoint folds x seeds0,1,2 = 30 new runs.
Separate RAVDESS training with eight-class heads. This is not direct IEMOCAP
checkpoint transfer or cross-dataset inference without retraining.
The two arms differ only by removal of the residual audio convolution. Retained
initial parameters and post-construction RNG match. Parameter counts are saved.
No-convolution still retains normalized positions and attentive mean/std pooling.

Existing inputs required under project/results/:
ravdess_folds_8class.csv, labels.npy, audio_mid.npy, audio_late.npy,
audio_mask.npy, face_seq_frozen_backup.npy.
These are pinned to the hashes in the uploaded historical av_unimodal_v5 manifest.
Do not substitute face_seq.npy: it may contain a different visual encoder/cache.
No extraction, dependency installation or modification of existing results.

Historical fold_lj splits are bundled with IDs and actor lists, then checked against
CSV/labels and filename actor/emotion IDs. 1440 clips,24 actors,8 classes.
Folds0..3: train960,val180,test300; fold4: train1020,val180,test240.
Train/validation/test actors are disjoint within each fold. Every clip is tested
once per seed. Original split assignments and feature row order are preserved.

Settings fixed before this run: AdamWlr3e-4 wd1e-3, batch32, clip5, max50epochs,
patience10, train-only inverse-frequency weights, fusedCE+.2audioCE+.2faceCE,
face dropout.2, float32 TF32off. Select validationUAR then lower validationCE.
Eight-class output heads adapted identically in both arms. Original training loop
copied with only the two class-count constants changed from4 to8.
All30 checkpoint selections complete before ANY test scoring. No test-based
winner selection, tuning, calibration or automatic follow-up experiment.

Protocol qualifications:
- Legacy RAVDESS audio uses first200 frames (~4s), unlike IEMOCAP full-utterance pooling.
- Frozen face cache has16 embedded slots and no detector-validity mask. All slots
  are included; any upstream repeated/fallback crops are preserved. This is not
  a new claim that all frames have valid detected faces.
- Input hashes certify reuse of historical caches, not recertification of original
  pretrained-weight loading, cropping correctness or speaker identity.
- RAVDESS was evaluated in earlier work; this is exploratory second-dataset
  replication, not an untouched confirmatory benchmark or SOTA claim.
- Removing convolution lowers parameter count; not a parameter-matched comparison.

Run from project root:
    bash ravdess_temporal_compare_v15/run.sh "$PWD"
Output: ravdess_temporal_compare_v15_results/review.zip
Uses the existing iemocap_wavlm_pilot_v5/.venv (Torch2.2.2, NumPy1.26.4), with
phd_research/base environment fallback. CPU smoke tests precede GPU training.
Full model runs first, then no_conv. Live epoch logs include fold/seed, validation
metrics, patience and time. Epoch checkpoints support exact resume; completed
runs skip. Rerun same command after interruption; inference is recomputed.
Review includes configs, splits, histories, predictions and pooled/fold-wise
WA/UAR/macroF1/NLL, seed mean/population std, fixed equal-seed ensembles and
no_conv-minus-full differences. Checkpoints/features remain on the server.
