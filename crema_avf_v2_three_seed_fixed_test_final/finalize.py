from pathlib import Path
from datetime import datetime
import hashlib
import json
import math
import numpy as np

ROOT = Path("/data_sata/Asad/Papers Work/AV_Emotion_Paper1")
OUT = ROOT / "crema_avf_v2_three_seed_fixed_test_final"
OUT.mkdir(exist_ok=True)

CLASS_ORDER = ["ANG", "DIS", "FEA", "HAP", "NEU", "SAD"]
SEED_FILES = {
    0: ROOT / (
        "crema_avf_official_recipe_fixed_test_v2/"
        "avf_test_predictions.npz"
    ),
    1: OUT / "seed1/avf_test_predictions.npz",
    2: OUT / "seed2/avf_test_predictions.npz",
}
BASELINE_FILE = ROOT / "crema_fixed_test_v1/av_test_predictions.npz"

EXPECTED_SEED0_HASH = (
    "7dd30b6a5a30adf6bc460e98f9cf3aa032ba1093734415bed0225fb8157ce419"
)
EXPECTED_BASELINE_HASH = (
    "25c721395e2659b31b3fef63d68685a5f66987e6a6f16c6d060e439e144a98f3"
)

def need(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def normalize(p):
    p = np.asarray(p, dtype=np.float64)
    need(np.isfinite(p).all(), "Non-finite probability")
    need((p >= 0).all(), "Negative probability")
    totals = p.sum(axis=1, keepdims=True)
    need((totals > 0).all(), "Zero probability row")
    return p / totals

def confusion(labels, predictions):
    cm = np.zeros((6, 6), dtype=np.int64)
    np.add.at(cm, (labels, predictions), 1)
    return cm

def metrics(labels, probabilities):
    pred = probabilities.argmax(axis=1)
    cm = confusion(labels, pred)
    support = cm.sum(axis=1)
    tp = np.diag(cm).astype(np.float64)
    recall = np.divide(
        tp, support,
        out=np.zeros(6, dtype=np.float64),
        where=support != 0
    )
    predicted = cm.sum(axis=0)
    precision = np.divide(
        tp, predicted,
        out=np.zeros(6, dtype=np.float64),
        where=predicted != 0
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(6, dtype=np.float64),
        where=(precision + recall) != 0
    )
    chosen = probabilities[np.arange(len(labels)), labels]
    return {
        "n": int(len(labels)),
        "WA": float(tp.sum() / len(labels)),
        "UAR": float(recall.mean()),
        "macro_F1": float(f1.mean()),
        "NLL": float(-np.log(np.clip(chosen, 1e-12, 1)).mean()),
        "support": support.tolist(),
        "recall_percent": {
            CLASS_ORDER[i]: float(100 * recall[i])
            for i in range(6)
        },
        "confusion": cm.tolist(),
    }

def difference(a, b):
    return {
        key: float(100 * (a[key] - b[key]))
        for key in ("WA", "UAR", "macro_F1")
    }

def load_avf(path):
    need(path.is_file(), f"Missing AVF prediction: {path}")
    with np.load(path, allow_pickle=False) as z:
        required = {
            "ids", "actors", "labels",
            "probabilities", "folds", "class_order"
        }
        need(required.issubset(z.files), f"Wrong AVF keys: {z.files}")
        data = {
            "ids": z["ids"].astype(str),
            "actors": z["actors"].astype(np.int64),
            "labels": z["labels"].astype(np.int64),
            "probabilities": normalize(z["probabilities"]),
            "folds": z["folds"].astype(np.int64),
            "class_order": z["class_order"].astype(str),
        }
    need(
        data["class_order"].tolist() == CLASS_ORDER,
        "AVF class order mismatch"
    )
    need(len(data["ids"]) == 7442, "Expected 7442 AVF clips")
    return data

def align(reference, candidate):
    need(
        len(set(candidate["ids"].tolist())) == len(candidate["ids"]),
        "Duplicate candidate IDs"
    )
    positions = {
        clip_id: index
        for index, clip_id in enumerate(candidate["ids"])
    }
    need(
        set(reference["ids"].tolist()) == set(positions),
        "AVF seed ID sets differ"
    )
    order = np.array(
        [positions[clip_id] for clip_id in reference["ids"]],
        dtype=np.int64
    )
    need(
        np.array_equal(candidate["labels"][order], reference["labels"]),
        "AVF labels differ"
    )
    need(
        np.array_equal(candidate["actors"][order], reference["actors"]),
        "AVF actors differ"
    )
    need(
        np.array_equal(candidate["folds"][order], reference["folds"]),
        "AVF folds differ"
    )
    return candidate["probabilities"][order]

def load_baseline(reference):
    need(BASELINE_FILE.is_file(), "Missing fixed baseline predictions")
    need(
        sha256(BASELINE_FILE) == EXPECTED_BASELINE_HASH,
        "Baseline prediction hash mismatch"
    )
    with np.load(BASELINE_FILE, allow_pickle=False) as z:
        ids = z["ids"].astype(str)
        labels = z["labels"].astype(np.int64)
        actors = z["actors"].astype(np.int64)
        probs = normalize(z["ensemble_probabilities"])

    positions = {clip_id: i for i, clip_id in enumerate(ids)}
    need(
        set(reference["ids"].tolist()) == set(positions),
        "Baseline/AVF ID sets differ"
    )
    order = np.array(
        [positions[clip_id] for clip_id in reference["ids"]],
        dtype=np.int64
    )
    need(
        np.array_equal(labels[order], reference["labels"]),
        "Baseline labels differ"
    )
    need(
        np.array_equal(actors[order], reference["actors"]),
        "Baseline actors differ"
    )
    return probs[order]

print("Loading and verifying fixed-test predictions...", flush=True)

need(
    sha256(SEED_FILES[0]) == EXPECTED_SEED0_HASH,
    "Clean Seed-0 prediction hash mismatch"
)

reference = load_avf(SEED_FILES[0])
seed_probabilities = {0: reference["probabilities"]}

for seed in (1, 2):
    seed_probabilities[seed] = align(
        reference, load_avf(SEED_FILES[seed])
    )
    print(
        f"VERIFIED seed={seed} prediction "
        f"SHA256={sha256(SEED_FILES[seed])}",
        flush=True
    )

v2_three_seed = normalize(
    (
        seed_probabilities[0]
        + seed_probabilities[1]
        + seed_probabilities[2]
    ) / 3.0
)
baseline = load_baseline(reference)
locked = normalize(0.5 * baseline + 0.5 * v2_three_seed)

labels = reference["labels"]
actors = reference["actors"]
folds = reference["folds"]

results = {
    "wavlm_au_baseline": metrics(labels, baseline),
    "v2_seed_0": metrics(labels, seed_probabilities[0]),
    "v2_seed_1": metrics(labels, seed_probabilities[1]),
    "v2_seed_2": metrics(labels, seed_probabilities[2]),
    "v2_three_seed_equal_ensemble": metrics(labels, v2_three_seed),
    "locked_equal_ensemble": metrics(labels, locked),
}

per_fold = []
for fold in range(5):
    keep = folds == fold
    fold_results = {
        "fold": fold,
        "actors": int(len(np.unique(actors[keep]))),
        "n": int(keep.sum()),
        "wavlm_au_baseline": metrics(labels[keep], baseline[keep]),
        "v2_three_seed_equal_ensemble":
            metrics(labels[keep], v2_three_seed[keep]),
        "locked_equal_ensemble": metrics(labels[keep], locked[keep]),
    }
    fold_results["locked_minus_baseline_pp"] = difference(
        fold_results["locked_equal_ensemble"],
        fold_results["wavlm_au_baseline"]
    )
    per_fold.append(fold_results)

# Exact McNemar: locked ensemble versus baseline.
baseline_correct = baseline.argmax(1) == labels
locked_correct = locked.argmax(1) == labels
baseline_only = int(np.sum(baseline_correct & ~locked_correct))
locked_only = int(np.sum(~baseline_correct & locked_correct))
discordant = baseline_only + locked_only

if discordant:
    k = min(baseline_only, locked_only)
    probability = sum(
        math.comb(discordant, i) for i in range(k + 1)
    ) / (2 ** discordant)
    mcnemar_p = min(1.0, 2.0 * probability)
else:
    mcnemar_p = 1.0

# Paired actor-cluster bootstrap inside each fold.
rng = np.random.default_rng(20261124)
replicates = 10000
metric_names = ("WA", "UAR", "macro_F1")
bootstrap = {name: np.empty(replicates) for name in metric_names}

actor_groups = {}
for fold in range(5):
    fold_actors = np.unique(actors[folds == fold])
    actor_groups[fold] = {
        int(actor): np.where((folds == fold) & (actors == actor))[0]
        for actor in fold_actors
    }

for replicate in range(replicates):
    selected = []
    for fold in range(5):
        available = np.array(sorted(actor_groups[fold]), dtype=np.int64)
        sampled = rng.choice(
            available, size=len(available), replace=True
        )
        selected.extend(
            actor_groups[fold][int(actor)]
            for actor in sampled
        )

    indices = np.concatenate(selected)
    base_m = metrics(labels[indices], baseline[indices])
    lock_m = metrics(labels[indices], locked[indices])

    for name in metric_names:
        bootstrap[name][replicate] = (
            100 * (lock_m[name] - base_m[name])
        )

    if (replicate + 1) % 1000 == 0:
        print(
            f"BOOTSTRAP {replicate + 1}/{replicates}",
            flush=True
        )

bootstrap_summary = {}
observed = difference(
    results["locked_equal_ensemble"],
    results["wavlm_au_baseline"]
)
for name in metric_names:
    values = bootstrap[name]
    bootstrap_summary[name] = {
        "observed_difference_pp": observed[name],
        "actor_cluster_bootstrap_95_interval_pp": [
            float(np.percentile(values, 2.5)),
            float(np.percentile(values, 97.5)),
        ],
        "interval_above_zero":
            bool(np.percentile(values, 2.5) > 0),
        "bootstrap_probability_improvement":
            float(np.mean(values > 0)),
    }

seed_matrix = {
    name: np.array(
        [results[f"v2_seed_{seed}"][name] for seed in (0, 1, 2)]
    )
    for name in metric_names
}
seed_mean_std = {
    name: {
        "mean_percent": float(100 * values.mean()),
        "std_population_percent": float(100 * values.std(ddof=0)),
    }
    for name, values in seed_matrix.items()
}

v2_prediction_path = OUT / "v2_three_seed_test_predictions.npz"
with (OUT / "v2_three_seed_test_predictions.npz.tmp").open("wb") as f:
    np.savez_compressed(
        f,
        ids=reference["ids"],
        actors=actors,
        labels=labels,
        folds=folds,
        probabilities=v2_three_seed.astype(np.float32),
        per_seed_probabilities=np.stack([
            seed_probabilities[0],
            seed_probabilities[1],
            seed_probabilities[2],
        ]).astype(np.float32),
        class_order=np.array(CLASS_ORDER),
        seed_weights=np.array([1/3, 1/3, 1/3], dtype=np.float32),
    )
(OUT / "v2_three_seed_test_predictions.npz.tmp").replace(
    v2_prediction_path
)

locked_path = OUT / "locked_test_predictions.npz"
with (OUT / "locked_test_predictions.npz.tmp").open("wb") as f:
    np.savez_compressed(
        f,
        ids=reference["ids"],
        actors=actors,
        labels=labels,
        folds=folds,
        baseline_probabilities=baseline.astype(np.float32),
        v2_three_seed_probabilities=v2_three_seed.astype(np.float32),
        locked_probabilities=locked.astype(np.float32),
        class_order=np.array(CLASS_ORDER),
        baseline_weight=np.array(0.5, dtype=np.float32),
        v2_weight=np.array(0.5, dtype=np.float32),
    )
(OUT / "locked_test_predictions.npz.tmp").replace(locked_path)

summary = {
    "status": "final_locked_three_seed_v2_fixed_test_complete",
    "n": 7442,
    "actors": 91,
    "folds": 5,
    "class_order": CLASS_ORDER,
    "results": results,
    "differences_percentage_points": {
        "v2_three_seed_minus_v2_seed0": difference(
            results["v2_three_seed_equal_ensemble"],
            results["v2_seed_0"]
        ),
        "locked_minus_wavlm_au_baseline": observed,
        "locked_minus_v2_three_seed": difference(
            results["locked_equal_ensemble"],
            results["v2_three_seed_equal_ensemble"]
        ),
    },
    "per_fold": per_fold,
    "three_seed_test_mean_std": seed_mean_std,
    "mcnemar_exact_locked_vs_baseline": {
        "baseline_only_correct": baseline_only,
        "locked_only_correct": locked_only,
        "discordant_total": discordant,
        "two_sided_p_value": float(mcnemar_p),
    },
    "paired_actor_cluster_bootstrap_locked_vs_baseline":
        bootstrap_summary,
    "method": {
        "v2_seed_weights": [1/3, 1/3, 1/3],
        "locked_weights": {
            "wavlm_au": 0.5,
            "v2_three_seed": 0.5,
        },
        "test_weight_search_performed": False,
        "additional_training_performed": False,
        "selection_basis":
            "Three-seed equal ensemble passed the validation-only gate",
        "bootstrap_replicates": replicates,
        "bootstrap_seed": 20261124,
        "bootstrap_unit":
            "Actor sampled with replacement inside each fixed test fold",
    },
    "input_sha256": {
        "wavlm_au_baseline": sha256(BASELINE_FILE),
        "v2_seed0": sha256(SEED_FILES[0]),
        "v2_seed1": sha256(SEED_FILES[1]),
        "v2_seed2": sha256(SEED_FILES[2]),
    },
    "output_sha256": {
        "v2_three_seed_predictions": sha256(v2_prediction_path),
        "locked_predictions": sha256(locked_path),
    },
    "experiments_frozen": True,
    "additional_seeds_required": False,
    "next_stage": "Freeze results and begin manuscript preparation",
}

summary_path = OUT / "final_summary.json"
summary_path.write_text(json.dumps(summary, indent=2))

copy_text = (
    "=== COPY SUMMARY START ===\n"
    + json.dumps(summary, indent=2)
    + "\n=== COPY SUMMARY END ===\n"
)
(OUT / "copy_summary.txt").write_text(copy_text)

central = ROOT / "CHATGPT_OUTPUTS"
central.mkdir(exist_ok=True)
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
archive = central / f"avf_v2_final_locked_three_seed_{stamp}.txt"
archive.write_text(copy_text)
(central / "latest_summary.txt").write_text(copy_text)

print("\n" + copy_text, flush=True)
print("FINAL SUMMARY:", summary_path, flush=True)
print("ARCHIVE:", archive, flush=True)
print("EXPERIMENTAL PHASE FROZEN", flush=True)
