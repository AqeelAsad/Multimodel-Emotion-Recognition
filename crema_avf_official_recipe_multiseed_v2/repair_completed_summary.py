from pathlib import Path
import json, os, shutil, sys, torch

folder = Path(sys.argv[1])
expected_seed = int(sys.argv[2])
expected_fold = int(sys.argv[3])

summary_path = folder / "summary.json"
identity_path = folder / "identity.json"
best_path = folder / "best.pt"

if not summary_path.is_file():
    raise RuntimeError(f"Missing summary: {summary_path}")
if not identity_path.is_file() or not best_path.is_file():
    raise RuntimeError("Identity or best checkpoint missing")

identity = json.loads(identity_path.read_text())
cfg = identity.get("config", {})
if cfg.get("seed") != expected_seed or cfg.get("fold") != expected_fold:
    raise RuntimeError("Run identity does not match requested seed/fold")

checkpoint = torch.load(best_path, map_location="cpu", weights_only=False)
ck_cfg = checkpoint.get("identity", {}).get("config", {})
if ck_cfg.get("seed") != expected_seed or ck_cfg.get("fold") != expected_fold:
    raise RuntimeError("Best checkpoint identity mismatch")

summary = json.loads(summary_path.read_text())
if summary.get("status") != "validation_pilot_complete":
    raise RuntimeError("Completed summary has unexpected status")
if summary.get("fold") != expected_fold:
    raise RuntimeError("Completed summary has wrong fold")
if summary.get("seed") not in (0, expected_seed):
    raise RuntimeError("Completed summary has unexpected seed")

if summary.get("seed") != expected_seed:
    backup = summary_path.with_name(
        f"summary.json.before_controller_seed_fix_{os.getpid()}"
    )
    shutil.copy2(summary_path, backup)
    summary["seed"] = expected_seed
    temp = summary_path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(summary, indent=2))
    temp.replace(summary_path)
    print(
        f"AUTO-REPAIRED summary seed: fold={expected_fold}, "
        f"seed={expected_seed}"
    )
else:
    print(
        f"SUMMARY VERIFIED: fold={expected_fold}, seed={expected_seed}"
    )
