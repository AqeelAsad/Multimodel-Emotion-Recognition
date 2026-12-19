from pathlib import Path
from datetime import datetime
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
CLASS_ORDER = np.array(["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"])
WEIGHT_BASELINE = 0.5
WEIGHT_AVF_V2 = 0.5

baseline_file = ROOT / "crema_fixed_test_v1/av_test_predictions.npz"
avf_file = OUT / "avf_test_predictions.npz"

def need(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def json_save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)

def probability_array(z):
    for key in (
        "ensemble_probabilities",
        "probabilities",
        "av_probabilities",
        "locked_probabilities",
    ):
        if key in z.files:
            a = np.asarray(z[key], dtype=np.float64)
            if a.ndim == 2 and a.shape[1] == 6:
                return a, key

    candidates = []
    for key in z.files:
        a = np.asarray(z[key])
        if a.ndim == 2 and a.shape[1] == 6:
            candidates.append((key, a.astype(np.float64)))

    need(len(candidates) == 1,
         f"Could not identify unique probability array: {[x[0] for x in candidates]}")
    return candidates[0][1], candidates[0][0]

def load(path):
    need(path.is_file(), f"Missing prediction file: {path}")
    with np.load(path, allow_pickle=False) as z:
        ids = np.asarray(z["ids"]).astype(str)
        labels = np.asarray(z["labels"], dtype=np.int64)
        probs, prob_key = probability_array(z)

        actors = (
            np.asarray(z["actors"], dtype=np.int64)
            if "actors" in z.files
            else np.array([int(x.split("_")[0]) for x in ids], dtype=np.int64)
        )

        folds = (
            np.asarray(z["folds"], dtype=np.int64)
            if "folds" in z.files
            else None
        )

        class_order = (
            np.asarray(z["class_order"]).astype(str)
            if "class_order" in z.files
            else CLASS_ORDER.copy()
        )

    need(len(ids) == len(labels) == len(probs) == len(actors),
         f"Length mismatch in {path}")
    need(len(set(ids.tolist())) == len(ids), f"Duplicate IDs in {path}")
    need(np.isfinite(probs).all(), f"Non-finite probabilities in {path}")
    need(np.all(probs >= 0), f"Negative probabilities in {path}")
    need(np.allclose(probs.sum(1), 1.0, atol=2e-4),
         f"Probability rows do not sum to one in {path}")
    need(class_order.tolist() == CLASS_ORDER.tolist(),
         f"Class order mismatch in {path}: {class_order.tolist()}")

    return {
        "ids": ids,
        "labels": labels,
        "actors": actors,
        "folds": folds,
        "probabilities": probs,
        "probability_key": prob_key,
    }

def align(reference, candidate):
    position = {clip_id: i for i, clip_id in enumerate(candidate["ids"])}
    need(set(reference["ids"]) == set(candidate["ids"]),
         "Baseline and AVF ID sets differ")

    order = np.array([position[x] for x in reference["ids"]], dtype=np.int64)
    aligned = {
        "ids": candidate["ids"][order],
        "labels": candidate["labels"][order],
        "actors": candidate["actors"][order],
        "probabilities": candidate["probabilities"][order],
        "folds": (
            candidate["folds"][order]
            if candidate["folds"] is not None else None
        ),
        "probability_key": candidate["probability_key"],
    }

    need(np.array_equal(reference["ids"], aligned["ids"]), "ID alignment failed")
    need(np.array_equal(reference["labels"], aligned["labels"]),
         "Labels differ after ID alignment")
    need(np.array_equal(reference["actors"], aligned["actors"]),
         "Actors differ after ID alignment")

    if reference["folds"] is not None and aligned["folds"] is not None:
        need(np.array_equal(reference["folds"], aligned["folds"]),
             "Fold assignments differ after alignment")

    return aligned

def metrics(labels, probabilities):
    predictions = probabilities.argmax(1)
    confusion = np.zeros((6, 6), dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)

    support = confusion.sum(1)
    recall = np.divide(
        np.diag(confusion),
        support,
        out=np.zeros(6, dtype=np.float64),
        where=support > 0,
    )

    precision_denominator = confusion.sum(0)
    precision = np.divide(
        np.diag(confusion),
        precision_denominator,
        out=np.zeros(6, dtype=np.float64),
        where=precision_denominator > 0,
    )

    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(6, dtype=np.float64),
        where=(precision + recall) > 0,
    )

    true_probability = np.clip(
        probabilities[np.arange(len(labels)), labels], 1e-12, 1.0
    )

    return {
        "n": int(len(labels)),
        "WA": float(np.trace(confusion) / confusion.sum()),
        "UAR": float(recall.mean()),
        "macro_F1": float(f1.mean()),
        "NLL": float(-np.log(true_probability).mean()),
        "support": support.tolist(),
        "confusion": confusion.tolist(),
    }

print("Loading saved fixed-test predictions...", flush=True)
baseline = load(baseline_file)
avf = align(baseline, load(avf_file))

folds = (baseline["folds"] if baseline["folds"] is not None else avf["folds"])
need(folds is not None, "Baseline prediction file has no fold assignments")
need(set(folds.tolist()) == {0, 1, 2, 3, 4},
     f"Unexpected fold values: {sorted(set(folds.tolist()))}")
need(len(baseline["ids"]) == 7442, "Expected exactly 7442 clips")

locked_probs = (
    WEIGHT_BASELINE * baseline["probabilities"] +
    WEIGHT_AVF_V2 * avf["probabilities"]
)
locked_probs /= locked_probs.sum(1, keepdims=True)

results = {
    "baseline": metrics(baseline["labels"], baseline["probabilities"]),
    "avf_v2": metrics(baseline["labels"], avf["probabilities"]),
    "locked_equal_ensemble": metrics(baseline["labels"], locked_probs),
}

per_fold = []
for fold in range(5):
    keep = folds == fold
    row = {
        "fold": fold,
        "actors": int(len(np.unique(baseline["actors"][keep]))),
        "baseline": metrics(
            baseline["labels"][keep],
            baseline["probabilities"][keep],
        ),
        "avf_v2": metrics(
            baseline["labels"][keep],
            avf["probabilities"][keep],
        ),
        "locked_equal_ensemble": metrics(
            baseline["labels"][keep],
            locked_probs[keep],
        ),
    }
    per_fold.append(row)

def differences(a, b):
    return {
        metric: float(100 * (a[metric] - b[metric]))
        for metric in ("WA", "UAR", "macro_F1")
    }

summary = {
    "status": "locked_v2_fixed_five_fold_test_complete",
    "n": 7442,
    "actors": int(len(np.unique(baseline["actors"]))),
    "folds": 5,
    "class_order": CLASS_ORDER.tolist(),
    "weights": {
        "wavlm_au": WEIGHT_BASELINE,
        "avf_v2": WEIGHT_AVF_V2,
    },
    "results": results,
    "differences_percentage_points": {
        "locked_ensemble_minus_baseline":
            differences(results["locked_equal_ensemble"],
                        results["baseline"]),
        "locked_ensemble_minus_avf_v2":
            differences(results["locked_equal_ensemble"],
                        results["avf_v2"]),
        "avf_v2_minus_baseline":
            differences(results["avf_v2"],
                        results["baseline"]),
    },
    "per_fold": per_fold,
    "probability_keys": {
        "baseline": baseline["probability_key"],
        "avf_v2": avf["probability_key"],
    },
    "input_sha256": {
        "baseline": sha(baseline_file),
        "avf_v2": sha(avf_file),
    },
    "test_weight_search_performed": False,
    "training_repeated": False,
    "selection_rule":
        "Exactly 0.5 WavLM+AU and 0.5 AVF-V2, locked before this test run",
    "limitations": [
        "Inference is conditional on saved models and the custom actor-disjoint five-fold protocol.",
        "AVF-V2 uses one training seed.",
        "Test data had been evaluated by earlier model versions before this locked V2 evaluation.",
        "Visual review and audio-video synchronization are not certified.",
        "Pretraining-data overlap is not certified."
    ],
}

prediction_file = OUT / "locked_test_predictions.npz"
tmp = OUT / "locked_test_predictions.npz.tmp"
with tmp.open("wb") as f:
    np.savez_compressed(
        f,
        ids=baseline["ids"],
        actors=baseline["actors"],
        labels=baseline["labels"],
        folds=folds,
        baseline_probabilities=baseline["probabilities"].astype(np.float32),
        avf_v2_probabilities=avf["probabilities"].astype(np.float32),
        locked_probabilities=locked_probs.astype(np.float32),
        class_order=CLASS_ORDER,
        baseline_weight=np.array(WEIGHT_BASELINE, dtype=np.float32),
        avf_v2_weight=np.array(WEIGHT_AVF_V2, dtype=np.float32),
    )
tmp.replace(prediction_file)

summary["prediction_sha256"] = sha(prediction_file)
json_save(OUT / "locked_summary.json", summary)

copy_text = (
    "=== COPY SUMMARY START ===\n"
    + json.dumps(summary, indent=2)
    + "\n=== COPY SUMMARY END ===\n"
)

central = ROOT / "CHATGPT_OUTPUTS"
central.mkdir(exist_ok=True)
(central / "latest_summary.txt").write_text(copy_text)
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
archive = central / f"crema_avf_v2_locked_fixed_test_{stamp}.txt"
archive.write_text(copy_text)

print(copy_text, flush=True)
print("LATEST SUMMARY:", central / "latest_summary.txt", flush=True)
print("ARCHIVE:", archive, flush=True)
print("LOCKED V2 FIXED-TEST EVALUATION COMPLETE", flush=True)
