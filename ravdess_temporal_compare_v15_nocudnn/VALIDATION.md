Local tests passed under Python3.12.14, PyTorch2.2.2+cpu, NumPy1.26.4:
- Original V10 masking, NaN, empty/singleton, fallback and gradient checks.
- Actual historical1440-clip split identities reconstructed from archived split JSON;
  actor disjointness, class coverage, exact once-only outer-test coverage.
- Corrupted actor mapping rejected.
- Eight-class heads and8x8 confusion metrics including class7.
- Retained weights/post-init RNG identical for both arms across all3 seeds.
- Thirty synthetic eight-class AV runs through adapted original training loop.
- All30 selections sealed before test; validation replay; OOF/report archive.
- Both variants: exact interrupted-resume equality and completed skip.
- Python compilation, bash syntax and original model source hashes.
Local tests cannot certify GPU performance or raw server cache contents. Real
input hashes, array shapes/finite values, CSV labels and actor splits are checked
at server preflight; no fabricated accuracy or runtime is supplied.
