# Checkpoint export

The local export log reports 75 checkpoint files packed into six archives. The weights are stored separately from this Git repository.

| Archive | Reported contents | Count |
| --- | --- | ---: |
| IEMOCAP.tar | Audio checkpoints across five folds and three seeds | 15 |
| RAVDESS.tar | Full and no-convolution models across five folds and three seeds | 30 |
| CREMA_AV_seed0.tar | CREMA-D AVF, seed 0, five folds | 5 |
| CREMA_AV_seed1.tar | CREMA-D AVF, seed 1, five folds | 5 |
| CREMA_AV_seed2.tar | CREMA-D AVF, seed 2, five folds | 5 |
| CREMA_WavLM_AU.tar | CREMA-D WavLM+AU, three seeds and five folds | 15 |

## Storage and access

[Checkpoint export on Google Drive](https://drive.google.com/file/d/1lWAZ7oSPhy-GwaL7ihdUMKof4d7N4M-g/view) is a private ZIP. Access must be granted separately. The Drive metadata identifies it as GITHUB_CHECKPOINT_FOR_MULTIMODEL_EMOTION_RECOGNITION.zip. No raw datasets are listed in the export log.

## Verification status

The uploaded inventory contains 75 unique paths and valid SHA-256 strings. Its reported checkpoint sizes total 10,569,595,791 bytes before archive overhead or compression.

Comparison of the inventory's reported hashes with saved experiment records found:

- IEMOCAP: 15 of 15 match the hash-bound evaluator specification. Fold 0 seed 0 uses the phase 3 audio pilot.
- RAVDESS: 30 of 30 match the full and no-convolution runs in the V15 summary.
- CREMA-D AVF: 15 of 15 match the three fixed-test summaries.
- CREMA-D WavLM+AU: 15 have locally reported hashes, with no independent reference hash found in the selected saved records.

See [checkpoint_manifest.json](checkpoint_manifest.json) and [reference_comparison.json](reference_comparison.json). These comparisons check the supplied manifest against recorded hashes. The user ran a local binary verification across the six TAR archives. [checkpoint_binary_verification.json](checkpoint_binary_verification.json) reports 75 of 75 matching sizes and SHA-256 hashes. The report was cross-checked against the repository inventory. The TAR files and Drive ZIP were not independently rehashed by the repository reviewer. The weights are not included in Git. Obtain access to the private external archive separately.

Before sharing weights, check redistribution terms and obtain the necessary permissions. The SHA-256 integrity hashes are independent of Git's object hash algorithm.
