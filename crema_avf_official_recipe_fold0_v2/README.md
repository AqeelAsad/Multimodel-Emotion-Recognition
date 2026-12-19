# CREMA-D AVF official-recipe fold-0 V2

Validation-only seed-0/fold-0 gate.

Changes from V1:
- 30 epochs, patience 8, warm-up 5
- drop-path 0.10
- layer-wise LR decay 0.75
- label smoothing 0.10
- paired audio-video Mixup
- train-only crop, flip and random erasing
- unchanged actor split, cache, checkpoint and missing-video routing
- no test evaluation
