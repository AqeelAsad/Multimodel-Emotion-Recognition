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

The archive metadata and local export log have been checked. Drive could not preview the large ZIP, so the internal files and individual hashes have not yet been independently verified. Obtain checkpoint_manifest.json from the export folder and compare its SHA-256 values with the frozen experiment records before marking the export verified. The manifest's SHA-256 checks are independent of the repository's Git object hash algorithm.

The IEMOCAP export includes the phase 3 audio pilot checkpoint for fold 0 seed 0 and phase 6 checkpoints for the remaining entries. Verify the selected files against the locked evaluator specification. For RAVDESS, distinguish the full model from the no-convolution ablation. For CREMA-D, compare the AVF checkpoints with the saved run summaries. Check redistribution permissions before sharing weights or making this repository public.
