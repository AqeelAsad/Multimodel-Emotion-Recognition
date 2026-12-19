from pathlib import Path
from datetime import datetime
import ast, hashlib, json, os, sys, time

import numpy as np
import torch
from torch import nn

ROOT = Path("/data_sata/Asad/Papers Work/AV_Emotion_Paper1")
OUT = ROOT / "iemocap_phase6_outer_test_final_v1"
CHAT = ROOT / "CHATGPT_OUTPUTS"
SPEC_PATH = ROOT / "iemocap_phase6_outer_test_evaluator_no_forward_preflight_v1/hash_bound_evaluator_spec.json"
IDENTITY_PATH = OUT / "evaluator_identity.json"
EXPECTED_SPEC_SHA = "7de30e3b12b975da1a5a1ee95f60dbffdb3090cfd523ccdc9e2738cc256b4ef8"
EXPECTED_LOCK_SHA = "304c197d9f8abed1492f8a6afc6f320bc6b48ddc1c79a4475d232ac14bd53219"
BATCH_SIZE = 24
CLASS_ORDER = np.arange(4, dtype=np.int64)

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

def atomic_npz(path, **arrays):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)

def confusion_matrix(labels, probabilities, classes=4):
    predicted = probabilities.argmax(axis=1)
    cm = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(cm, (labels, predicted), 1)
    return cm

def metrics(labels, probabilities):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    need(probabilities.shape == (len(labels), 4), "Probability shape mismatch")
    need(np.isfinite(probabilities).all(), "Nonfinite probabilities")
    need(np.allclose(probabilities.sum(1), 1.0, atol=2e-5), "Probabilities do not sum to one")
    cm = confusion_matrix(labels, probabilities)
    support = cm.sum(axis=1)
    predicted_support = cm.sum(axis=0)
    tp = np.diag(cm).astype(np.float64)
    recall = np.divide(tp, support, out=np.zeros(4), where=support > 0)
    precision = np.divide(tp, predicted_support, out=np.zeros(4), where=predicted_support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(4), where=(precision + recall) > 0)
    clipped = np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, 1.0)
    return {
        "n": int(len(labels)),
        "WA": float(tp.sum() / len(labels)),
        "UAR": float(recall.mean()),
        "macro_F1": float(f1.mean()),
        "NLL": float(-np.log(clipped).mean()),
        "support": support.tolist(),
        "confusion": cm.tolist(),
    }

def extract_model(source_path):
    tree = ast.parse(Path(source_path).read_text(), filename=str(source_path))
    wanted = {"TemporalResidualBlock", "AttentiveStatisticsPool",
              "masked_mean", "DualDepthAudioModel"}
    nodes = [node for node in tree.body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef))
             and node.name in wanted]
    need({node.name for node in nodes} == wanted,
         f"Model definitions missing: {source_path}")
    module = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"torch": torch, "nn": nn}
    exec(compile(module, str(source_path), "exec"), namespace)
    return namespace["DualDepthAudioModel"]

def load_normalization(path, device):
    with np.load(path, allow_pickle=False) as z:
        values = [np.asarray(z[key], dtype=np.float32)
                  for key in ("mid_mean", "mid_std", "late_mean", "late_std")]
    for value in values:
        need(value.shape == (1024,) and np.isfinite(value).all(),
             f"Invalid normalization: {path}")
    return [torch.from_numpy(value).to(device).view(1, 1, -1)
            for value in values]

@torch.no_grad()
def infer_record(record, mid, late, audio_mask, canonical_ids, canonical_labels, device):
    checkpoint_path = Path(record["checkpoint"])
    source_path = Path(record["training_script"])
    normalization_path = Path(record["normalization"])
    split_path = Path(record["split"])
    seed, fold = int(record["seed"]), int(record["fold"])

    need(sha256(checkpoint_path) == record["checkpoint_sha256"],
         f"Checkpoint changed seed={seed} fold={fold}")
    need(sha256(source_path) == record["training_script_sha256"],
         f"Training source changed seed={seed} fold={fold}")
    need(sha256(normalization_path) == record["normalization_sha256"],
         f"Normalization changed seed={seed} fold={fold}")
    need(sha256(split_path) == record["split_sha256"],
         f"Split changed seed={seed} fold={fold}")

    with np.load(split_path, allow_pickle=False) as z:
        test_indices = np.asarray(z["test"], dtype=np.int64)
        ids = np.asarray(z["utterance_ids"]).astype(str)
        labels = np.asarray(z["labels"], dtype=np.int64)
    need(np.array_equal(ids, canonical_ids), f"ID order mismatch fold={fold}")
    need(np.array_equal(labels, canonical_labels), f"Label mismatch fold={fold}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["identity"]["config"]
    need(int(config["seed"]) == seed and int(config["fold"]) == fold,
         "Checkpoint identity mismatch")
    Model = extract_model(source_path)
    model = Model(dimension=256, dropout=float(config["dropout"])).to(device)
    result = model.load_state_dict(checkpoint["model"], strict=True)
    need(not result.missing_keys and not result.unexpected_keys, "Strict model load failed")
    model.eval()

    mid_mean, mid_std, late_mean, late_std = load_normalization(normalization_path, device)
    probabilities = np.empty((len(test_indices), 4), dtype=np.float32)
    started = time.time()

    for start in range(0, len(test_indices), BATCH_SIZE):
        stop = min(start + BATCH_SIZE, len(test_indices))
        batch_indices = test_indices[start:stop]
        mid_batch = torch.from_numpy(np.asarray(mid[batch_indices], dtype=np.float32)).to(device)
        late_batch = torch.from_numpy(np.asarray(late[batch_indices], dtype=np.float32)).to(device)
        mask_batch = torch.from_numpy(np.asarray(audio_mask[batch_indices], dtype=np.bool_)).to(device)
        mid_batch = torch.clamp((mid_batch - mid_mean) / mid_std, -12.0, 12.0)
        late_batch = torch.clamp((late_batch - late_mean) / late_std, -12.0, 12.0)
        mid_batch = mid_batch.masked_fill(~mask_batch.unsqueeze(-1), 0.0)
        late_batch = late_batch.masked_fill(~mask_batch.unsqueeze(-1), 0.0)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
            logits, _, _, _ = model(mid_batch, late_batch, mask_batch)
        probabilities[start:stop] = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        done = stop
        if done % 240 < BATCH_SIZE or done == len(test_indices):
            elapsed = time.time() - started
            remaining = elapsed / done * (len(test_indices) - done) / 60.0
            print(f"seed={seed} fold={fold} TEST {done}/{len(test_indices)} remaining_min={remaining:.1f}", flush=True)

    del model, checkpoint
    torch.cuda.empty_cache()
    return test_indices, probabilities

need(SPEC_PATH.is_file(), f"Missing evaluator spec: {SPEC_PATH}")
need(sha256(SPEC_PATH) == EXPECTED_SPEC_SHA, "Evaluator spec hash mismatch")
need(IDENTITY_PATH.is_file(), "Evaluator identity missing; run source audit first")
identity = json.loads(IDENTITY_PATH.read_text())
need(identity["evaluator_spec_sha256"] == EXPECTED_SPEC_SHA, "Identity spec mismatch")
need(identity["run_once_sha256"] == sha256(Path(__file__).resolve()), "Evaluator source hash mismatch")
need(identity.get("source_audit_passed") is True, "No-forward source audit has not passed")

summary_path = OUT / "summary.json"
need(not summary_path.exists(), "FINAL OUTER TEST ALREADY COMPLETE; REFUSING SECOND RUN")
marker = OUT / "ONE_TIME_RUN_STARTED.json"
try:
    fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
except FileExistsError:
    raise RuntimeError("One-time evaluator was already started; refusing an automatic rerun")
with os.fdopen(fd, "w") as f:
    json.dump({"started": datetime.now().astimezone().isoformat(),
               "evaluator_sha256": identity["run_once_sha256"],
               "spec_sha256": EXPECTED_SPEC_SHA}, f, indent=2)
    f.write("\n")

need(torch.cuda.is_available(), "CUDA GPU unavailable")
device = torch.device("cuda")
print("GPU:", torch.cuda.get_device_name(0), flush=True)
print("LOCKED ONE-TIME IEMOCAP OUTER-TEST INFERENCE STARTED", flush=True)

spec = json.loads(SPEC_PATH.read_text())
need(spec["pretest_lock_manifest_sha256"] == EXPECTED_LOCK_SHA, "Lock SHA mismatch in spec")
records = spec["records"]
need(len(records) == 15, "Expected 15 frozen records")

feature_files = spec["feature_files"]
for item in feature_files.values():
    need(sha256(item["path"]) == item["sha256"], "Feature file changed")
mid = np.load(feature_files["audio_mid.npy"]["path"], allow_pickle=False, mmap_mode="r")
late = np.load(feature_files["audio_late.npy"]["path"], allow_pickle=False, mmap_mode="r")
audio_mask = np.load(feature_files["audio_mask.npy"]["path"], allow_pickle=False, mmap_mode="r")

fold0 = Path(next(r["split"] for r in records if r["seed"] == 0 and r["fold"] == 0))
with np.load(fold0, allow_pickle=False) as z:
    canonical_ids = np.asarray(z["utterance_ids"]).astype(str)
    canonical_labels = np.asarray(z["labels"], dtype=np.int64)
need(len(canonical_ids) == 5523, "Population changed")

seed_probabilities = np.empty((3, 5523, 4), dtype=np.float32)
coverage = np.zeros((3, 5523), dtype=np.int8)
per_seed_fold = []

for record in sorted(records, key=lambda x: (x["seed"], x["fold"])):
    seed, fold = int(record["seed"]), int(record["fold"])
    indices, probabilities = infer_record(record, mid, late, audio_mask,
                                           canonical_ids, canonical_labels, device)
    need(not coverage[seed, indices].any(), f"Duplicate test indices seed={seed}")
    seed_probabilities[seed, indices] = probabilities
    coverage[seed, indices] = 1
    per_seed_fold.append({"seed": seed, "fold": fold,
                          **metrics(canonical_labels[indices], probabilities)})

need((coverage == 1).all(), "Outer-test coverage incomplete")
ensemble_probabilities = seed_probabilities.mean(axis=0, dtype=np.float64).astype(np.float32)
per_seed_pooled = {str(seed): metrics(canonical_labels, seed_probabilities[seed])
                   for seed in range(3)}
ensemble = metrics(canonical_labels, ensemble_probabilities)

prediction_path = OUT / "outer_test_predictions.npz"
atomic_npz(prediction_path,
           ids=canonical_ids,
           labels=canonical_labels,
           probabilities_seed0=seed_probabilities[0],
           probabilities_seed1=seed_probabilities[1],
           probabilities_seed2=seed_probabilities[2],
           probabilities_ensemble=ensemble_probabilities,
           class_order=CLASS_ORDER)

summary = {
    "status": "locked_one_time_outer_test_complete",
    "dataset": "IEMOCAP",
    "protocol": "four-class five-session LOSO; 3 train / 1 validation / 1 outer test session",
    "model": "Frozen dual-depth reliability-ready temporal SSL audio encoder",
    "n": 5523,
    "seeds": [0, 1, 2],
    "per_seed_fold": per_seed_fold,
    "per_seed_pooled": per_seed_pooled,
    "fixed_equal_probability_three_seed_ensemble": ensemble,
    "test_tuning": False,
    "training_repeated": False,
    "checkpoint_selection": "Frozen validation UAR, then WA, then lower NLL",
    "evaluator_spec_sha256": EXPECTED_SPEC_SHA,
    "evaluator_sha256": identity["run_once_sha256"],
    "prediction_sha256": sha256(prediction_path),
    "outer_test_inference_runs": 1,
    "interpretation_constraint": "Conditional on the locked five-session protocol and frozen checkpoints; no post-test tuning.",
}
atomic_json(summary_path, summary)
text = "=== COPY SUMMARY START ===\n" + json.dumps(summary, indent=2) + "\n=== COPY SUMMARY END ===\n"
(OUT / "copy_summary.txt").write_text(text)
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
(CHAT / "iemocap_phase6_locked_outer_test_latest.txt").write_text(text)
(CHAT / f"iemocap_phase6_locked_outer_test_{stamp}.txt").write_text(text)
print(text)
print("PREDICTIONS:", prediction_path)
print("LATEST SUMMARY:", CHAT / "iemocap_phase6_locked_outer_test_latest.txt")
