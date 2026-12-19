from pathlib import Path
from datetime import datetime
import ast, hashlib, json, os, re, shutil, sys, tempfile

import numpy as np
import torch
from torch import nn

ROOT = Path("/data_sata/Asad/Papers Work/AV_Emotion_Paper1")
OUT = ROOT / "iemocap_phase6_outer_test_evaluator_no_forward_preflight_v1"
CHAT = ROOT / "CHATGPT_OUTPUTS"
LOCK = ROOT / "iemocap_phase6_pretest_freeze_v1/pretest_lock_manifest.json"
EXPECTED_LOCK_SHA = "304c197d9f8abed1492f8a6afc6f320bc6b48ddc1c79a4475d232ac14bd53219"
FEATURES = ROOT / "iemocap_audio_features_v1"
FEATURE_PATHS = {
    "audio_mid.npy": FEATURES / "audio_mid.npy",
    "audio_late.npy": FEATURES / "audio_late.npy",
    "audio_mask.npy": FEATURES / "audio_mask.npy",
}
EXPECTED_FEATURE_SHA = {
    "audio_mid.npy": "6a4a841da8c524cfb00862acd82e06f81ef30150667ddaf66bada869b03f4420",
    "audio_late.npy": "2e8916d8e94ee9616e9fe3d0f155d962e8457a1c66edcffe341d30719419511e",
    "audio_mask.npy": "5e10aa6ec333adc5e3243b3a6aa33d772566156194a5c5845ffa05c2dd1ea232",
}

def need(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)

def all_dicts(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from all_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from all_dicts(child)

def all_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from all_strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from all_strings(child)

def scalar_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None

def infer_seed_fold(record):
    seed = scalar_int(record.get("seed"))
    fold = scalar_int(record.get("fold"))
    if seed is not None and fold is not None:
        return seed, fold
    joined = " ".join(all_strings(record))
    sm = re.search(r"seed[_-]?(\d+)", joined, re.I)
    fm = re.search(r"fold[_-]?(\d+)", joined, re.I)
    return (int(sm.group(1)) if sm else None,
            int(fm.group(1)) if fm else None)

def existing_paths(record, suffix=None):
    result = []
    for text in all_strings(record):
        p = Path(text)
        if suffix is not None and not str(p).endswith(suffix):
            continue
        if p.is_file():
            result.append(p.resolve())
    return list(dict.fromkeys(result))

def checkpoint_hash_from_record(record):
    for key, value in record.items():
        key_l = str(key).lower()
        if isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value):
            if "checkpoint" in key_l or "best" in key_l:
                return value
    for d in all_dicts(record):
        if d is record:
            continue
        found = checkpoint_hash_from_record(d)
        if found:
            return found
    return None

def collect_lock_records(lock):
    candidates = []
    for d in all_dicts(lock):
        seed, fold = infer_seed_fold(d)
        if seed not in (0, 1, 2) or fold not in range(5):
            continue
        pts = existing_paths(d, "best.pt")
        if len(pts) == 1:
            candidates.append((seed, fold, d, pts[0]))
    chosen = {}
    for seed, fold, d, checkpoint in candidates:
        key = (seed, fold)
        score = len(json.dumps(d, default=str))
        if key not in chosen or score < chosen[key][0]:
            chosen[key] = (score, d, checkpoint)
    need(len(chosen) == 15,
         f"Could not resolve exactly 15 checkpoint records from lock; resolved {len(chosen)}")
    return [(seed, fold, chosen[(seed, fold)][1], chosen[(seed, fold)][2])
            for seed in range(3) for fold in range(5)]

def source_index(required_hashes):
    found = {}
    for path in ROOT.rglob("train.py"):
        if any(part in {"AV_EMOTION_EVIDENCE_ARCHIVE_V1", "__pycache__"}
               for part in path.parts):
            continue
        digest = sha256(path)
        if digest in required_hashes:
            found[digest] = path.resolve()
    return found

def normalization_index(required_hashes):
    found = {}
    patterns = ("*normalization*.npz", "*normalisation*.npz")
    seen = set()
    for pattern in patterns:
        for path in ROOT.rglob(pattern):
            path = path.resolve()
            if path in seen:
                continue
            seen.add(path)
            digest = sha256(path)
            if digest in required_hashes:
                found[digest] = path
    return found

def extract_model_definitions(source_path):
    tree = ast.parse(source_path.read_text(), filename=str(source_path))
    wanted = {"TemporalResidualBlock", "AttentiveStatisticsPool",
              "masked_mean", "DualDepthAudioModel"}
    nodes = [node for node in tree.body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef))
             and node.name in wanted]
    names = {node.name for node in nodes}
    need(names == wanted,
         f"Model definitions missing in {source_path}: {sorted(wanted - names)}")
    module = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"torch": torch, "nn": nn}
    exec(compile(module, str(source_path), "exec"), namespace)
    return namespace["DualDepthAudioModel"]

need(LOCK.is_file(), f"Missing lock manifest: {LOCK}")
need(sha256(LOCK) == EXPECTED_LOCK_SHA, "Pretest lock manifest hash mismatch")
lock = json.loads(LOCK.read_text())
records = collect_lock_records(lock)

for name, path in FEATURE_PATHS.items():
    need(path.is_file(), f"Missing feature file: {path}")
    need(sha256(path) == EXPECTED_FEATURE_SHA[name], f"Feature hash mismatch: {name}")

# Read only array headers. No audio feature values are indexed or loaded.
mid = np.load(FEATURE_PATHS["audio_mid.npy"], allow_pickle=False, mmap_mode="r")
late = np.load(FEATURE_PATHS["audio_late.npy"], allow_pickle=False, mmap_mode="r")
mask = np.load(FEATURE_PATHS["audio_mask.npy"], allow_pickle=False, mmap_mode="r")
need(mid.shape == (5523, 200, 1024), f"Unexpected mid shape: {mid.shape}")
need(late.shape == mid.shape, f"Unexpected late shape: {late.shape}")
need(mask.shape == (5523, 200), f"Unexpected mask shape: {mask.shape}")

loaded = []
required_source_hashes = set()
required_norm_hashes = set()

for seed, fold, record, checkpoint in records:
    actual_checkpoint_sha = sha256(checkpoint)
    expected_checkpoint_sha = checkpoint_hash_from_record(record)
    if expected_checkpoint_sha is not None:
        need(actual_checkpoint_sha == expected_checkpoint_sha,
             f"Checkpoint hash mismatch seed={seed} fold={fold}")
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    need(set(ck) == {"identity", "epoch", "model", "validation_metrics"},
         f"Unexpected checkpoint keys seed={seed} fold={fold}: {sorted(ck)}")
    identity = ck["identity"]
    config = identity["config"]
    need(int(config["seed"]) == seed and int(config["fold"]) == fold,
         f"Checkpoint identity mismatch seed={seed} fold={fold}")
    need(config["dataset"] == "IEMOCAP", "Wrong dataset in checkpoint")
    need(int(config["model_dimension"]) == 256, "Model dimension changed")
    source_sha = identity["training_script_sha256"]
    norm_sha = identity["source_sha256"]["normalization"]
    split_key = f"fold_{fold}.npz"
    split_sha = identity["source_sha256"][split_key]
    required_source_hashes.add(source_sha)
    required_norm_hashes.add(norm_sha)
    loaded.append({
        "seed": seed, "fold": fold,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": actual_checkpoint_sha,
        "checkpoint_epoch": int(ck["epoch"]),
        "checkpoint_model_tensors": len(ck["model"]),
        "training_script_sha256": source_sha,
        "normalization_sha256": norm_sha,
        "split_sha256": split_sha,
        "config": config,
        "state": ck["model"],
    })

sources = source_index(required_source_hashes)
norms = normalization_index(required_norm_hashes)
need(set(sources) == required_source_hashes,
     f"Training source resolution failed: missing {sorted(required_source_hashes-set(sources))}")
need(set(norms) == required_norm_hashes,
     f"Normalization resolution failed: missing {sorted(required_norm_hashes-set(norms))}")

fold_reports = []
test_seen = []
for item in loaded:
    seed, fold = item["seed"], item["fold"]
    source = sources[item["training_script_sha256"]]
    norm = norms[item["normalization_sha256"]]
    split = ROOT / f"iemocap_face_features_v5/fold_{fold}.npz"
    need(split.is_file(), f"Missing split file: {split}")
    need(sha256(split) == item["split_sha256"],
         f"Split hash mismatch seed={seed} fold={fold}")

    with np.load(split, allow_pickle=False) as z:
        train = np.asarray(z["train"], dtype=np.int64)
        validation = np.asarray(z["validation"], dtype=np.int64)
        test = np.asarray(z["test"], dtype=np.int64)
        ids = np.asarray(z["utterance_ids"]).astype(str)
        labels = np.asarray(z["labels"], dtype=np.int64)
    need(len(ids) == len(labels) == 5523, "Canonical population changed")
    need(set(np.unique(labels).tolist()) == {0, 1, 2, 3}, "Class order changed")
    need(set(train).isdisjoint(validation) and set(train).isdisjoint(test)
         and set(validation).isdisjoint(test), f"Partition overlap fold={fold}")
    need(len(train) + len(validation) + len(test) == 5523,
         f"Partition coverage mismatch fold={fold}")
    if seed == 0:
        test_seen.extend(test.tolist())

    with np.load(norm, allow_pickle=False) as z:
        norm_keys = set(z.files)
        need({"mid_mean", "mid_std", "late_mean", "late_std",
              "training_indices_sha256", "training_utterances"}.issubset(norm_keys),
             f"Normalization keys incomplete seed={seed} fold={fold}")
        for key in ("mid_mean", "mid_std", "late_mean", "late_std"):
            value = np.asarray(z[key], dtype=np.float32)
            need(value.shape == (1024,) and np.isfinite(value).all(),
                 f"Invalid normalization {key} seed={seed} fold={fold}")
            if key.endswith("std"):
                need((value > 0).all(), f"Nonpositive std seed={seed} fold={fold}")
        need(int(z["training_utterances"]) == len(train),
             f"Normalization training count mismatch seed={seed} fold={fold}")

    Model = extract_model_definitions(source)
    model = Model(dimension=256, dropout=float(item["config"]["dropout"]))
    result = model.load_state_dict(item["state"], strict=True)
    need(not result.missing_keys and not result.unexpected_keys,
         f"Strict state load failed seed={seed} fold={fold}")
    state = model.state_dict()
    need(len(state) == 79, f"Tensor count changed seed={seed} fold={fold}")
    need(tuple(state["classifier.4.weight"].shape) == (4, 256),
         f"Classifier shape changed seed={seed} fold={fold}")
    need(tuple(state["position"].shape) == (1, 200, 256),
         f"Position shape changed seed={seed} fold={fold}")
    del model, item["state"]

    fold_reports.append({
        "seed": seed, "fold": fold,
        "checkpoint": item["checkpoint"],
        "checkpoint_sha256": item["checkpoint_sha256"],
        "checkpoint_epoch": item["checkpoint_epoch"],
        "training_script": str(source),
        "training_script_sha256": item["training_script_sha256"],
        "normalization": str(norm),
        "normalization_sha256": item["normalization_sha256"],
        "split": str(split),
        "split_sha256": item["split_sha256"],
        "train_n": len(train), "validation_n": len(validation), "test_n": len(test),
        "strict_state_load": True,
        "model_tensors": len(state),
        "classifier_shape": [4, 256],
    })

need(len(fold_reports) == 15, "Not all checkpoint models were verified")
need(len(test_seen) == 5523 and len(set(test_seen)) == 5523,
     "Five-fold outer-test coverage is not exactly once")

spec = {
    "version": 1,
    "created": datetime.now().astimezone().isoformat(),
    "pretest_lock_manifest": str(LOCK),
    "pretest_lock_manifest_sha256": EXPECTED_LOCK_SHA,
    "feature_files": {name: {"path": str(FEATURE_PATHS[name]),
                              "sha256": EXPECTED_FEATURE_SHA[name]}
                      for name in FEATURE_PATHS},
    "class_order": [0, 1, 2, 3],
    "population": 5523,
    "records": fold_reports,
}
spec_path = OUT / "hash_bound_evaluator_spec.json"
atomic_json(spec_path, spec)

summary = {
    "status": "hash_bound_outer_test_evaluator_no_forward_preflight_passed",
    "dataset": "IEMOCAP",
    "locked_checkpoints_verified": 15,
    "seeds": [0, 1, 2],
    "folds": 5,
    "population": 5523,
    "feature_hashes_verified": True,
    "split_hashes_verified": True,
    "fold_local_normalizations_verified": True,
    "strict_checkpoint_state_loads_passed": True,
    "checkpoint_model_tensors": 79,
    "classifier_output_classes": 4,
    "every_utterance_in_outer_test_exactly_once": True,
    "outer_test_indices_read_for_structure": True,
    "outer_test_feature_values_read": False,
    "model_instantiated_on_cpu": True,
    "model_forward_performed": False,
    "outer_test_probabilities_created": False,
    "outer_test_inference_performed": False,
    "evaluator_spec": str(spec_path),
    "evaluator_spec_sha256": sha256(spec_path),
    "next_step": "Freeze the one-time GPU evaluator against this spec, inspect its no-forward source audit, then execute exactly one outer-test pass.",
}
summary_path = OUT / "summary.json"
atomic_json(summary_path, summary)
text = "=== COPY SUMMARY START ===\n" + json.dumps(summary, indent=2) + "\n=== COPY SUMMARY END ===\n"
(OUT / "copy_summary.txt").write_text(text)
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
(CHAT / "iemocap_phase6_outer_test_evaluator_no_forward_preflight_latest.txt").write_text(text)
(CHAT / f"iemocap_phase6_outer_test_evaluator_no_forward_preflight_{stamp}.txt").write_text(text)
print(text)
print("SPEC:", spec_path)
print("LATEST SUMMARY:", CHAT / "iemocap_phase6_outer_test_evaluator_no_forward_preflight_latest.txt")
