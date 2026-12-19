#!/usr/bin/env bash
set -euo pipefail
cd "/data_sata/Asad/Papers Work/AV_Emotion_Paper1"
exec 9>crema_wavlm_au_three_seeds.lock
flock -n 9 || { echo "Another three-seed launcher is active."; exit 1; }

py="$PWD/iemocap_wavlm_pilot_v5/.venv/bin/python"

for seed in 1 2; do
    echo "=== START SEED $seed ==="
    "$py" -u "crema_wavlm_au_seed${seed}_v1/run.py"
    echo "=== COMPLETE SEED $seed ==="
done

"$py" -u - <<'PY'
from pathlib import Path
import json, hashlib, zipfile, io
import numpy as np

root = Path.cwd()
folders = [
    root/"crema_wavlm_au_baseline_v1",
    root/"crema_wavlm_au_seed1_v1",
    root/"crema_wavlm_au_seed2_v1",
]
out = root/"crema_wavlm_au_three_seed_validation"
out.mkdir(exist_ok=True)
metrics = ("WA", "UAR", "macro_F1")
per_seed = []
references = {}
payload = {}

def score(y, p):
    assert p.shape == (len(y), 6)
    assert np.isfinite(p).all() and np.all(p >= 0)
    assert np.allclose(p.sum(1), 1, atol=1e-5)
    cm = np.zeros((6, 6), dtype=np.int64)
    np.add.at(cm, (y, p.argmax(1)), 1)
    tp = cm.diagonal()
    return {
        "WA": float(tp.sum()/len(y)),
        "UAR": float(np.mean(tp/np.maximum(cm.sum(1), 1))),
        "macro_F1": float(np.mean(
            2*tp/np.maximum(cm.sum(0)+cm.sum(1), 1))),
    }

base_identity = json.loads((folders[0]/"identity.json").read_text())
fold_results = []
for seed, folder in enumerate(folders):
    identity = json.loads((folder/"identity.json").read_text())
    assert identity["seed"] == seed
    for key in ("inputs", "checkpoint", "torch", "audio", "visual",
                "max_epochs", "patience", "selection", "test_scoring"):
        assert identity[key] == base_identity[key], f"Mismatch: {key}"
    by_mode = {}
    for mode in ("audio", "av"):
        scores = []
        for fold in range(5):
            run = folder/f"fold_{fold}"/mode
            record = json.loads((run/"complete.json").read_text())
            p = run/"validation_predictions.npz"
            data = p.read_bytes()
            assert hashlib.sha256(data).hexdigest() == \
                record["files"]["validation_predictions.npz"]
            with np.load(io.BytesIO(data), allow_pickle=False) as d:
                ids = d["ids"].copy()
                y = d["labels"].copy()
                prob = d["probabilities"].copy()
            assert len(set(ids.tolist())) == len(ids)
            if fold not in references:
                references[fold] = (ids, y)
            else:
                assert np.array_equal(ids, references[fold][0])
                assert np.array_equal(y, references[fold][1])
            m = score(y, prob)
            for k in metrics:
                assert abs(m[k]-record["validation"][k]) < 1e-9
            scores.append(m)
            fold_results.append({
                "seed": seed, "fold": fold, "mode": mode, **m
            })
            payload[f"seed_{seed}/fold_{fold}/{mode}/validation_predictions.npz"] = data
            payload[f"seed_{seed}/fold_{fold}/{mode}/complete.json"] = \
                (run/"complete.json").read_bytes()
        by_mode[mode] = {
            k: float(np.mean([m[k] for m in scores])) for k in metrics
        }
    per_seed.append({"seed": seed, **by_mode})
    print("VERIFIED SEED", seed, json.dumps(by_mode), flush=True)

stats = {}
for mode in ("audio", "av"):
    stats[mode] = {
        k: {
            "mean": float(np.mean([r[mode][k] for r in per_seed])),
            "std_population": float(np.std(
                [r[mode][k] for r in per_seed], ddof=0)),
        } for k in metrics
    }

paired = []
for seed in range(3):
    for fold in range(5):
        a = next(r for r in fold_results
                 if r["seed"] == seed and r["fold"] == fold and r["mode"] == "audio")
        v = next(r for r in fold_results
                 if r["seed"] == seed and r["fold"] == fold and r["mode"] == "av")
        paired.append({
            "seed": seed, "fold": fold,
            **{k+"_delta_pp": 100*(v[k]-a[k]) for k in metrics}
        })

summary = {
    "per_seed_fold_means": per_seed,
    "three_seed_statistics_of_fold_means": stats,
    "mean_av_minus_audio_pp": {
        k: 100*(stats["av"][k]["mean"]-stats["audio"][k]["mean"])
        for k in metrics
    },
    "positive_UAR_pairs_out_of_15": sum(
        r["UAR_delta_pp"] > 0 for r in paired),
    "paired_fold_seed_differences": paired,
    "test_scoring_performed": False,
    "interpretation": (
        "Validation-selected checkpoints; descriptive repeatability check. "
        "Fold/seed results are not independent statistical samples. "
        "No claim of final test performance or statistical significance."
    ),
}
(out/"summary.json").write_text(
    json.dumps(summary, indent=2, allow_nan=False)+"\n")
with zipfile.ZipFile(out/"review.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write(out/"summary.json", "summary.json")
    for name, data in payload.items():
        z.writestr(name, data)
    for seed, folder in enumerate(folders):
        for name in ("identity.json", "run.py"):
            z.write(folder/name, f"seed_{seed}/{name}")

print("\nFINAL THREE-SEED VALIDATION SUMMARY")
print(json.dumps(summary, indent=2))
print("\nUPLOAD:", out/"review.zip")
PY
