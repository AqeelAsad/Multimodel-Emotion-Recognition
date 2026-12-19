from pathlib import Path
from datetime import datetime
import hashlib, json, re, shutil, sys
import numpy as np
import torch

ROOT = Path("/data_sata/Asad/Papers Work/AV_Emotion_Paper1")
OUT = ROOT / "iemocap_phase6_pretest_freeze_v1"
CENTRAL = ROOT / "CHATGPT_OUTPUTS"
MASTER = ROOT / "iemocap_phase6_audio_multiseed_validation_v1/summary.json"
FEATURE_GATE = ROOT / "iemocap_phase3_audio_feature_gate_v1/summary.json"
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

def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)

def output_folder(seed, fold):
    if seed == 0 and fold == 0:
        return ROOT / "iemocap_phase3_audio_pilot_v1"
    return ROOT / f"iemocap_phase6_audio_fold{fold}_seed{seed}_v1"

def runner_script(seed, fold):
    if seed == 0 and fold == 0:
        return ROOT / "iemocap_phase3_audio_pilot_v1_runner/train.py"
    return ROOT / f"iemocap_phase6_audio_fold{fold}_seed{seed}_v1_runner/train.py"

def pred_arrays(path):
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        ik = next((k for k in ("ids", "utterance_ids", "clip_ids") if k in keys), None)
        yk = next((k for k in ("labels", "y", "targets") if k in keys), None)
        pk = next((k for k in ("probabilities", "probs", "probability") if k in keys), None)
        need(ik and yk and pk, f"Unrecognized prediction keys: {path}: {sorted(keys)}")
        ids = np.asarray(z[ik]).astype(str)
        labels = np.asarray(z[yk], dtype=np.int64)
        probs = np.asarray(z[pk], dtype=np.float64)
    need(ids.ndim == 1 and labels.shape == ids.shape and probs.shape == (len(ids), 4),
         f"Invalid prediction shapes: {path}")
    need(len(set(ids.tolist())) == len(ids), f"Duplicate prediction IDs: {path}")
    need(np.isfinite(probs).all() and (probs >= 0).all(), f"Invalid probabilities: {path}")
    need(np.allclose(probs.sum(1), 1.0, atol=2e-4), f"Probabilities do not sum to one: {path}")
    return ids, labels, probs

def extract_norm_path(script):
    text = script.read_text()

    quoted_npz = re.findall(
        r'["\']([^"\']+\.npz)["\']',
        text,
        flags=re.I,
    )
    paths = []

    def add_path(q):
        q = q.resolve()
        if (
            q.is_file()
            and "AV_EMOTION_EVIDENCE_ARCHIVE" not in q.parts
            and "iemocap_phase6_pretest_freeze_v1" not in q.parts
            and ".before_" not in q.name
        ):
            paths.append(q)

    for raw in quoted_npz:
        candidate = Path(raw)

        direct = (
            [candidate]
            if candidate.is_absolute()
            else [ROOT / candidate, script.parent / candidate]
        )

        found_direct = False
        for q in direct:
            if q.is_file():
                add_path(q)
                found_direct = True

        if not found_direct:
            for q in ROOT.rglob(candidate.name):
                add_path(q)

    if not paths:
        for pattern in (
            "*norm*.npz",
            "*stat*.npz",
            "*mean*.npz",
        ):
            for q in ROOT.rglob(pattern):
                add_path(q)

    unique_paths = sorted(set(paths), key=str)
    scored = []

    for q in unique_paths:
        try:
            with np.load(q, allow_pickle=False) as z:
                keys = [str(k).lower() for k in z.files]
        except Exception:
            continue

        has_mean = any("mean" in k for k in keys)
        has_std = any(
            "std" in k or "scale" in k
            for k in keys
        )

        if not (has_mean and has_std):
            continue

        score = 20
        low = str(q).lower()

        if q.parent.name in text:
            score += 10
        if q.name in text:
            score += 8
        if "train_only" in low:
            score += 4
        if "normalization" in low or "norm" in q.name.lower():
            score += 3
        if "phase3_audio" in low or "phase6_audio" in low:
            score += 2

        scored.append((score, q, keys))

    need(
        scored,
        f"No mean/std normalization NPZ resolved from {script}; "
        f"quoted NPZ names={quoted_npz}",
    )

    best_score = max(item[0] for item in scored)
    best = [
        (q, keys)
        for score, q, keys in scored
        if score == best_score
    ]

    if len(best) > 1:
        hashes = {sha(q) for q, _ in best}

        need(
            len(hashes) == 1,
            f"Ambiguous normalization artifacts for {script}: "
            f"{[str(q) for q, _ in best]}",
        )

        best.sort(
            key=lambda item: (
                len(item[0].parts),
                str(item[0]),
            )
        )

    return best[0][0]

def normalized_source(text):
    text = re.sub(r'([\"\']seed[\"\']\s*:\s*)[012](?=\s*[,}])', r'\g<1><SEED>', text)
    text = re.sub(r'iemocap_phase6_audio_fold\d+_seed\d+_v1',
                  'iemocap_phase6_audio_fold<FOLD>_seed<SEED>_v1', text)
    text = text.replace('iemocap_phase3_audio_pilot_v1',
                        'iemocap_phase6_audio_fold<FOLD>_seed<SEED>_v1')
    text = re.sub(r'seed[-=][012]', 'seed=<SEED>', text)
    return text

need(MASTER.is_file(), f"Missing three-seed summary: {MASTER}")
master = json.loads(MASTER.read_text())
need(master.get("status") == "frozen_audio_three_seed_five_fold_validation_complete",
     "Three-seed validation summary is incomplete")
need(master.get("seeds") == [0, 1, 2] and int(master.get("validation_runs", 0)) == 15,
     "Expected exactly 15 locked validation runs")
need(not master.get("architecture_changed") and not master.get("hyperparameters_changed"),
     "Architecture/hyperparameter freeze flag failed")
need(not master.get("outer_test_predictions_read") and not master.get("outer_test_inference_performed"),
     "Outer-test gate was already crossed")

feature_inventory = {
    "audio_mid.npy": (
        ROOT / "iemocap_audio_features_v1/audio_mid.npy",
        "6a4a841da8c524cfb00862acd82e06f81ef30150667ddaf66bada869b03f4420",
    ),
    "audio_late.npy": (
        ROOT / "iemocap_audio_features_v1/audio_late.npy",
        "2e8916d8e94ee9616e9fe3d0f155d962e8457a1c66edcffe341d30719419511e",
    ),
    "audio_mask.npy": (
        ROOT / "iemocap_audio_features_v1/audio_mask.npy",
        "5e10aa6ec333adc5e3243b3a6aa33d772566156194a5c5845ffa05c2dd1ea232",
    ),
}
feature_hashes = {}
for name, (path, expected) in feature_inventory.items():
    need(path.is_file(), f"Missing frozen feature: {path}")
    actual = sha(path)
    need(actual == expected, f"Frozen feature hash mismatch: {path}")
    feature_hashes[name] = {
        "path": str(path),
        "sha256": actual,
        "bytes": path.stat().st_size,
    }

canonical_ids = np.load(ROOT / "iemocap_audio_features_v1/utterance_ids.npy", allow_pickle=False).astype(str)
canonical_labels = np.load(ROOT / "iemocap_audio_features_v1/labels.npy", allow_pickle=False).astype(np.int64)
need(len(canonical_ids) == 5523 and len(set(canonical_ids.tolist())) == 5523,
     "Canonical ID population is not exactly 5,523 unique utterances")

records = []
validation_seen = []
test_seen = []
normalization_by_fold = {}
source_fingerprints = {}

for seed in (0, 1, 2):
    for fold in range(5):
        row = master["per_seed"][str(seed)]["folds"][fold]
        need(int(row["fold"]) == fold, "Master fold ordering changed")
        folder = output_folder(seed, fold)
        script = runner_script(seed, fold)
        summary_path = folder / "summary.json"
        checkpoint = folder / "best.pt"
        predictions = folder / "validation_predictions.npz"
        identity_path = folder / "identity.json"
        for p in (script, summary_path, checkpoint, predictions):
            need(p.is_file(), f"Missing locked artifact: {p}")

        summary = json.loads(summary_path.read_text())
        need(int(summary.get("seed", -1)) == seed and int(summary.get("fold", -1)) == fold,
             f"Summary identity mismatch: {summary_path}")
        need(int(summary["best_epoch"]) == int(row["best_epoch"]),
             f"Best epoch mismatch: seed={seed} fold={fold}")
        actual_ck = sha(checkpoint)
        actual_pr = sha(predictions)
        need(actual_ck == row["checkpoint_sha256"], f"Checkpoint hash mismatch: {checkpoint}")
        need(actual_pr == row["predictions_sha256"], f"Prediction hash mismatch: {predictions}")

        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        need(isinstance(ck, dict) and isinstance(ck.get("model"), dict),
             f"Checkpoint model state missing: {checkpoint}")
        need(int(ck.get("epoch", summary["best_epoch"])) == int(summary["best_epoch"]),
             f"Checkpoint epoch mismatch: {checkpoint}")
        ck_identity = ck.get("identity", {})
        if isinstance(ck_identity, dict) and isinstance(ck_identity.get("config"), dict):
            cfg = ck_identity["config"]
            need(int(cfg.get("seed", seed)) == seed and int(cfg.get("fold", fold)) == fold,
                 f"Checkpoint identity mismatch: {checkpoint}")

        split_path = ROOT / f"iemocap_face_features_v5/fold_{fold}.npz"
        need(split_path.is_file(), f"Missing canonical split: {split_path}")
        with np.load(split_path, allow_pickle=False) as z:
            for key in ("train", "validation", "test", "utterance_ids", "labels"):
                need(key in z.files, f"Missing split key {key}: {split_path}")
            split_ids = np.asarray(z["utterance_ids"]).astype(str)
            split_labels = np.asarray(z["labels"], dtype=np.int64)
            va = np.asarray(z["validation"], dtype=np.int64)
            te = np.asarray(z["test"], dtype=np.int64)
            tr = np.asarray(z["train"], dtype=np.int64)
        need(np.array_equal(split_ids, canonical_ids) and np.array_equal(split_labels, canonical_labels),
             f"Canonical split ID/label mismatch: {split_path}")
        need(not (set(tr.tolist()) & set(va.tolist()) or set(tr.tolist()) & set(te.tolist()) or set(va.tolist()) & set(te.tolist())),
             f"Partition overlap: {split_path}")

        ids, labels, probs = pred_arrays(predictions)
        expected_ids = canonical_ids[va]
        expected_labels = canonical_labels[va]
        pos = {u: i for i, u in enumerate(ids.tolist())}
        need(set(pos) == set(expected_ids.tolist()),
             f"Validation prediction ID mismatch: seed={seed} fold={fold}")
        order = np.asarray([pos[u] for u in expected_ids.tolist()], dtype=np.int64)
        need(np.array_equal(labels[order], expected_labels),
             f"Validation prediction label mismatch: seed={seed} fold={fold}")

        norm = extract_norm_path(script)
        norm_hash = sha(norm)
        normalization_by_fold.setdefault(fold, set()).add((str(norm), norm_hash))

        source_text = script.read_text()
        source_hash = sha(script)
        semantic_hash = hashlib.sha256(normalized_source(source_text).encode()).hexdigest()
        source_fingerprints.setdefault(fold, set()).add(semantic_hash)

        identity_hash = sha(identity_path) if identity_path.is_file() else None
        records.append({
            "seed": seed, "fold": fold,
            "best_epoch": int(summary["best_epoch"]),
            "checkpoint": str(checkpoint), "checkpoint_sha256": actual_ck,
            "checkpoint_bytes": checkpoint.stat().st_size,
            "validation_predictions": str(predictions),
            "validation_predictions_sha256": actual_pr,
            "training_script": str(script), "training_script_sha256": source_hash,
            "training_script_semantic_sha256": semantic_hash,
            "identity": str(identity_path) if identity_path.is_file() else None,
            "identity_sha256": identity_hash,
            "normalization": str(norm), "normalization_sha256": norm_hash,
            "split": str(split_path), "split_sha256": sha(split_path),
            "validation_n": int(len(va)), "test_n_structural_only": int(len(te)),
            "model_tensor_count": int(len(ck["model"])),
        })
        validation_seen.extend(expected_ids.tolist() if seed == 0 else [])
        test_seen.extend(canonical_ids[te].tolist() if seed == 0 else [])
        del ck

for fold, values in normalization_by_fold.items():
    need(len(values) == 1,
         f"Seeds do not share one frozen normalization for fold {fold}: {sorted(values)}")
for fold, values in source_fingerprints.items():
    need(len(values) == 1,
         f"Seed-specific source behaviour differs in fold {fold}: {sorted(values)}")
need(len(validation_seen) == 5523 and len(set(validation_seen)) == 5523,
     "Validation partitions do not cover every utterance exactly once")
need(len(test_seen) == 5523 and len(set(test_seen)) == 5523,
     "Outer-test split definitions do not cover every utterance exactly once")

ensemble_predictions = ROOT / "iemocap_phase6_audio_multiseed_validation_v1/three_seed_validation_predictions.npz"
need(ensemble_predictions.is_file(), f"Missing validation ensemble: {ensemble_predictions}")
need(sha(ensemble_predictions) == master["three_seed_validation_predictions_sha256"],
     "Three-seed validation ensemble hash mismatch")

manifest = {
    "lock_status": "pretest_checkpoint_freeze_passed",
    "created": datetime.now().isoformat(),
    "dataset": "IEMOCAP",
    "task": "four-class emotion recognition",
    "class_order": CLASS_ORDER,
    "protocol": "five-session rotation; 3 train / 1 validation / 1 outer test",
    "population": 5523,
    "model": "Frozen dual-depth reliability-ready temporal SSL audio encoder",
    "seeds": [0, 1, 2],
    "folds": [0, 1, 2, 3, 4],
    "selected_checkpoints": records,
    "feature_source": feature_hashes,
    "fixed_inference_rule": {
        "within_fold": "arithmetic mean of seed-0, seed-1 and seed-2 class probabilities",
        "seed_weights": [1/3, 1/3, 1/3],
        "prediction": "argmax in locked class order",
        "weight_search_authorized": False,
        "temperature_or_threshold_search_authorized": False,
    },
    "validation_ensemble": {
        "WA": master["three_seed_ensemble_pooled"]["WA"],
        "UAR": master["three_seed_ensemble_pooled"]["UAR"],
        "macro_F1": master["three_seed_ensemble_pooled"]["macro_F1"],
        "NLL": master["three_seed_ensemble_pooled"]["NLL"],
        "predictions_sha256": master["three_seed_validation_predictions_sha256"],
    },
    "checks": {
        "checkpoints": 15,
        "checkpoint_hashes_match": True,
        "prediction_hashes_match": True,
        "checkpoint_identities_match": True,
        "validation_IDs_and_labels_match": True,
        "partition_overlap": False,
        "each_utterance_validated_once": True,
        "each_utterance_in_one_outer_test_split": True,
        "one_normalization_per_fold_shared_across_seeds": True,
        "source_semantics_same_across_seeds_within_fold": True,
    },
    "outer_test": {
        "indices_read_for_structural_audit": True,
        "media_loaded": False,
        "prediction_values_read": False,
        "inference_performed": False,
        "metrics_computed": False,
        "one_time_inference_authorized_after_this_lock": True,
        "retraining_after_test_authorized": False,
    },
    "next_step": "Build and inspect a hash-bound one-time outer-test evaluator; run it once only after evaluator preflight passes.",
}

manifest_path = OUT / "pretest_lock_manifest.json"
if manifest_path.exists():
    old = json.loads(manifest_path.read_text())
    old.pop("created", None)
    new = dict(manifest); new.pop("created", None)
    need(old == new, "Existing pretest manifest differs; refusing overwrite")
else:
    atomic_json(manifest_path, manifest)

summary = {
    "status": "pretest_checkpoint_freeze_passed",
    "selected_checkpoints": 15,
    "seeds": [0, 1, 2],
    "folds": 5,
    "population": 5523,
    "validation_ensemble": manifest["validation_ensemble"],
    "checkpoint_hashes_match": True,
    "prediction_hashes_match": True,
    "split_and_ID_checks_passed": True,
    "normalization_and_source_freeze_passed": True,
    "outer_test_media_loaded": False,
    "outer_test_prediction_values_read": False,
    "outer_test_inference_performed": False,
    "pretest_lock_manifest": str(manifest_path),
    "pretest_lock_manifest_sha256": sha(manifest_path),
    "next_step": manifest["next_step"],
}
atomic_json(OUT / "summary.json", summary)
text = "=== COPY SUMMARY START ===\n" + json.dumps(summary, indent=2) + "\n=== COPY SUMMARY END ===\n"
(OUT / "copy_summary.txt").write_text(text)
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
archive = CENTRAL / f"iemocap_phase6_pretest_freeze_{stamp}.txt"
archive.write_text(text)
(CENTRAL / "latest_summary.txt").write_text(text)
print(text)
print("ARCHIVE:", archive)
