from pathlib import Path
from datetime import datetime
import hashlib, json, subprocess, sys, time
import numpy as np

ROOT = Path("/data_sata/Asad/Papers Work/AV_Emotion_Paper1")
JOB = ROOT / "iemocap_phase6_audio_multiseed_validation_v1"
CENTRAL = ROOT / "CHATGPT_OUTPUTS"
CENTRAL.mkdir(exist_ok=True)
CLASS_ORDER = ["angry", "happy_excited", "neutral", "sad"]

def need(x, message):
    if not x:
        raise RuntimeError(message)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def folder(seed, fold):
    if seed == 0 and fold == 0:
        return ROOT / "iemocap_phase3_audio_pilot_v1"
    return ROOT / f"iemocap_phase6_audio_fold{fold}_seed{seed}_v1"

def runner(seed, fold):
    return ROOT / f"iemocap_phase6_audio_fold{fold}_seed{seed}_v1_runner"

def load_summary(seed, fold):
    p = folder(seed, fold) / "summary.json"
    need(p.is_file(), f"Missing summary: {p}")
    d = json.loads(p.read_text())
    need(int(d.get("seed", -1)) == seed, f"Summary seed mismatch: {p}")
    need(int(d.get("fold", -1)) == fold, f"Summary fold mismatch: {p}")
    v = d.get("validation", {})
    for key in ("n", "WA", "UAR", "macro_F1", "NLL", "confusion"):
        need(key in v, f"Missing validation {key}: {p}")
    cm = np.asarray(v["confusion"], dtype=np.int64)
    need(cm.shape == (4, 4) and int(cm.sum()) == int(v["n"]),
         f"Invalid confusion matrix: {p}")
    return d

def prediction_arrays(seed, fold):
    p = folder(seed, fold) / "validation_predictions.npz"
    need(p.is_file(), f"Missing predictions: {p}")
    with np.load(p, allow_pickle=False) as z:
        keys = set(z.files)
        id_key = next((k for k in ("ids", "utterance_ids", "clip_ids") if k in keys), None)
        label_key = next((k for k in ("labels", "y", "targets") if k in keys), None)
        prob_key = next((k for k in ("probabilities", "probs", "probability") if k in keys), None)
        need(id_key and label_key and prob_key,
             f"Prediction keys not recognized in {p}: {sorted(keys)}")
        ids = np.asarray(z[id_key]).astype(str)
        labels = np.asarray(z[label_key], dtype=np.int64)
        probs = np.asarray(z[prob_key], dtype=np.float64)
    need(ids.ndim == 1 and labels.shape == ids.shape and probs.shape == (len(ids), 4),
         f"Prediction shapes invalid: {p}")
    need(len(set(ids.tolist())) == len(ids), f"Duplicate IDs: {p}")
    need(np.isfinite(probs).all() and (probs >= 0).all(), f"Invalid probabilities: {p}")
    probs /= probs.sum(axis=1, keepdims=True)
    return p, ids, labels, probs

def metrics(labels, probs):
    pred = probs.argmax(1)
    cm = np.zeros((4, 4), dtype=np.int64)
    np.add.at(cm, (labels, pred), 1)
    support = cm.sum(1)
    tp = np.diag(cm).astype(np.float64)
    recall = np.divide(tp, support, out=np.zeros(4), where=support != 0)
    predicted = cm.sum(0)
    precision = np.divide(tp, predicted, out=np.zeros(4), where=predicted != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(4), where=(precision + recall) != 0)
    clipped = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return {
        "n": int(len(labels)),
        "WA": float(tp.sum() / cm.sum()),
        "UAR": float(recall.mean()),
        "macro_F1": float(f1.mean()),
        "NLL": float(-np.log(clipped).mean()),
        "support": support.tolist(),
        "confusion": cm.tolist(),
        "recall": recall.tolist(),
    }

print("=== PHASE 6 SEEDS 1-2: FROZEN VALIDATION TRAINING ===", flush=True)
print("Outer-test inference is disabled.", flush=True)

for seed in (1, 2):
    for fold in range(5):
        out = folder(seed, fold)
        summary = out / "summary.json"
        if summary.is_file():
            load_summary(seed, fold)
            print(f"SKIP complete seed={seed} fold={fold}", flush=True)
            continue
        run = runner(seed, fold) / "run.sh"
        need(run.is_file(), f"Missing runner: {run}")
        print(f"START seed={seed} fold={fold} time={datetime.now().isoformat()}", flush=True)
        result = subprocess.run(["bash", str(run)])
        need(result.returncode == 0, f"Training failed seed={seed} fold={fold}")
        d = load_summary(seed, fold)
        v = d["validation"]
        print(
            f"COMPLETE seed={seed} fold={fold} best_epoch={d['best_epoch']} "
            f"WA={100*v['WA']:.3f}% UAR={100*v['UAR']:.3f}% "
            f"macro_F1={100*v['macro_F1']:.3f}%",
            flush=True,
        )

print("=== ALL 15 VALIDATION MODELS VERIFIED; BUILDING FIXED ENSEMBLE ===", flush=True)

per_seed = {}
fold_rows = []
ensemble_ids, ensemble_labels, ensemble_probs, ensemble_folds = [], [], [], []
all_seen = set()

for seed in (0, 1, 2):
    cms = []
    total_n = 0
    weighted_nll = 0.0
    fold_metrics = []
    for fold in range(5):
        d = load_summary(seed, fold)
        v = d["validation"]
        cm = np.asarray(v["confusion"], dtype=np.int64)
        cms.append(cm)
        total_n += int(v["n"])
        weighted_nll += int(v["n"]) * float(v["NLL"])
        fold_metrics.append({
            "fold": fold, "best_epoch": int(d["best_epoch"]),
            "n": int(v["n"]), "WA": float(v["WA"]),
            "UAR": float(v["UAR"]), "macro_F1": float(v["macro_F1"]),
            "NLL": float(v["NLL"]),
            "checkpoint_sha256": sha(folder(seed, fold) / "best.pt"),
            "predictions_sha256": sha(folder(seed, fold) / "validation_predictions.npz"),
        })
    pooled_cm = np.sum(cms, axis=0)
    labels_from_cm, probs_from_cm = [], []
    # Derive pooled classification metrics exactly from pooled confusion.
    support = pooled_cm.sum(1)
    tp = np.diag(pooled_cm).astype(float)
    recall = tp / support
    pred_support = pooled_cm.sum(0)
    precision = np.divide(tp, pred_support, out=np.zeros(4), where=pred_support != 0)
    f1 = np.divide(2*precision*recall, precision+recall,
                   out=np.zeros(4), where=(precision+recall) != 0)
    per_seed[str(seed)] = {
        "folds": fold_metrics,
        "pooled": {
            "n": total_n,
            "WA": float(tp.sum()/pooled_cm.sum()),
            "UAR": float(recall.mean()),
            "macro_F1": float(f1.mean()),
            "NLL": float(weighted_nll/total_n),
            "support": support.tolist(),
            "confusion": pooled_cm.tolist(),
        },
        "fold_mean": {k: float(np.mean([r[k] for r in fold_metrics]))
                      for k in ("WA", "UAR", "macro_F1", "NLL")},
        "fold_std_population": {k: float(np.std([r[k] for r in fold_metrics], ddof=0))
                                for k in ("WA", "UAR", "macro_F1", "NLL")},
    }

for fold in range(5):
    packs = [prediction_arrays(seed, fold) for seed in (0, 1, 2)]
    ref_ids, ref_labels = packs[0][1], packs[0][2]
    aligned = []
    for seed, (_, ids, labels, probs) in zip((0, 1, 2), packs):
        pos = {u: i for i, u in enumerate(ids.tolist())}
        need(set(pos) == set(ref_ids.tolist()),
             f"ID mismatch in ensemble seed={seed} fold={fold}")
        order = np.asarray([pos[u] for u in ref_ids.tolist()], dtype=np.int64)
        need(np.array_equal(labels[order], ref_labels),
             f"Label mismatch in ensemble seed={seed} fold={fold}")
        aligned.append(probs[order])
    mean_prob = np.mean(aligned, axis=0)
    fm = metrics(ref_labels, mean_prob)
    fold_rows.append({"fold": fold, "three_seed_ensemble": fm})
    for u in ref_ids.tolist():
        need(u not in all_seen, f"Validation utterance repeated across folds: {u}")
        all_seen.add(u)
    ensemble_ids.append(ref_ids)
    ensemble_labels.append(ref_labels)
    ensemble_probs.append(mean_prob.astype(np.float32))
    ensemble_folds.append(np.full(len(ref_ids), fold, dtype=np.int64))

ids = np.concatenate(ensemble_ids)
labels = np.concatenate(ensemble_labels)
probs = np.concatenate(ensemble_probs)
folds = np.concatenate(ensemble_folds)
need(len(ids) == 5523 and len(set(ids.tolist())) == 5523,
     "Three-seed validation ensemble does not cover exactly 5,523 utterances")
ensemble_metric = metrics(labels, probs)

pred_path = JOB / "three_seed_validation_predictions.npz"
tmp = JOB / "three_seed_validation_predictions.npz.tmp"
with tmp.open("wb") as f:
    np.savez_compressed(f, ids=ids, labels=labels,
                        probabilities=probs, folds=folds,
                        class_order=np.asarray(CLASS_ORDER))
tmp.replace(pred_path)

seed_pooled_values = {
    key: [per_seed[str(seed)]["pooled"][key] for seed in (0, 1, 2)]
    for key in ("WA", "UAR", "macro_F1", "NLL")
}
summary = {
    "status": "frozen_audio_three_seed_five_fold_validation_complete",
    "dataset": "IEMOCAP",
    "model": "Frozen dual-depth reliability-ready temporal SSL audio encoder",
    "seeds": [0, 1, 2],
    "folds": 5,
    "validation_runs": 15,
    "per_seed": per_seed,
    "per_fold_three_seed_ensemble": fold_rows,
    "three_seed_ensemble_pooled": ensemble_metric,
    "seed_pooled_mean": {k: float(np.mean(v)) for k, v in seed_pooled_values.items()},
    "seed_pooled_std_population": {k: float(np.std(v, ddof=0)) for k, v in seed_pooled_values.items()},
    "three_seed_validation_predictions_sha256": sha(pred_path),
    "architecture_changed": False,
    "hyperparameters_changed": False,
    "fusion_used": False,
    "outer_test_indices_loaded_by_phase6": False,
    "outer_test_predictions_read": False,
    "outer_test_inference_performed": False,
    "next_step": "Verify the complete three-seed validation package, then freeze checkpoints before any one-time outer-test inference.",
}

summary_path = JOB / "summary.json"
summary_path.write_text(json.dumps(summary, indent=2))
copy_text = "=== COPY SUMMARY START ===\n" + json.dumps(summary, indent=2) + "\n=== COPY SUMMARY END ===\n"
(JOB / "copy_summary.txt").write_text(copy_text)
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
archive = CENTRAL / f"iemocap_phase6_audio_three_seed_validation_{stamp}.txt"
archive.write_text(copy_text)
(CENTRAL / "latest_summary.txt").write_text(copy_text)
print(copy_text, flush=True)
print("SAVED:", summary_path, flush=True)
print("ARCHIVE:", archive, flush=True)
