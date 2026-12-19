import os, sys, json, hashlib, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = Path(__file__).resolve().parent
SOURCE_TRAIN = ROOT / "crema_avf_official_recipe_seed2_fold0_v2/train.py"
CLASS_ORDER = ["ANG","DIS","FEA","HAP","NEU","SAD"]

def need(x, message):
    if not x:
        raise RuntimeError(message)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    os.replace(tmp, path)

# Reuse the exact verified model, preprocessing and routing implementation.
text = SOURCE_TRAIN.read_text()
marker = "start_epoch, best_epoch, bad_epochs = 1, 0, 0"
need(marker in text, "Canonical training source structure changed")
prefix = text.split(marker, 1)[0]

# Ensure the imported training prefix resolves paths from its own location.
prefix = prefix.replace(
    "ROOT = Path(__file__).resolve().parent.parent",
    "ROOT = SOURCE_TRAIN.resolve().parent.parent"
)

exec(compile(prefix, str(SOURCE_TRAIN), "exec"), globals())

# Remove the optimizer: fixed evaluation performs no updates.
del opt
model.eval()

splits_candidates = list(ROOT.glob("crema_training_inputs_v1_*/splits.json"))
need(len(splits_candidates) == 1,
     f"Expected one splits.json, found {len(splits_candidates)}")
splits_path = splits_candidates[0]
splits = json.loads(splits_path.read_text())
fold_defs = splits["folds"]
need(len(fold_defs) == 5, "Expected five folds")

index_paths = [
    ROOT / "crema_avf_fold0_index_g359dqpm/index.json",
    ROOT / "crema_avf_official_recipe_fold1_v2/index.json",
    ROOT / "crema_avf_official_recipe_fold2_v2/index.json",
    ROOT / "crema_avf_official_recipe_fold3_v2/index.json",
    ROOT / "crema_avf_official_recipe_fold4_v2/index.json",
]
checkpoint_paths = [
    ROOT / "crema_avf_official_recipe_seed2_fold0_v2/best.pt",
    ROOT / "crema_avf_official_recipe_seed2_fold1_v2/best.pt",
    ROOT / "crema_avf_official_recipe_seed2_fold2_v2/best.pt",
    ROOT / "crema_avf_official_recipe_seed2_fold3_v2/best.pt",
    ROOT / "crema_avf_official_recipe_seed2_fold4_v2/best.pt",
]
expected_checkpoint_hashes = [
    "9296e35b12d3f10cb4dd471c6bfe127abe774c5a7b468eb08f81b91107dc896e",
    "6246f324e95f8420a79d915296b79f50cad0700a5554157ecae8ab5198cf4c18",
    "962343a119ab9211dcecbb2d9425df1e1a56a8a7aacc633722b6f7f71a5e7820",
    "87cb64f018d99a1b2ceaf8d3fad7305bd13f89241b8829c6012db10b5cd19835",
    "4bce52f6cdbced2405d6c7bbcdabac824dec498e4391d7ea3e77fb4423c3a58f",
]

# Make one verified cache lookup covering all 7,442 clips.
cache_by_id = {}
for path in index_paths:
    need(path.is_file(), f"Missing index: {path}")
    for record in json.loads(path.read_text()):
        cid = record["clip_id"]
        if cid in cache_by_id:
            old = cache_by_id[cid]
            need(old["cache_sha256"] == record["cache_sha256"],
                 f"Conflicting cache for {cid}")
        else:
            cache_by_id[cid] = record

need(len(cache_by_id) == 7442,
     f"Expected 7442 cached clips, found {len(cache_by_id)}")
print("CACHE MAP READY: 7442 unique clips", flush=True)

def partition_ids(fold_obj, name):
    obj = fold_obj[name]
    ids = obj.get("clip_ids") if isinstance(obj, dict) else None
    need(ids is not None, f"Missing {name}.clip_ids in splits")
    return [str(x) for x in ids]

all_ids, all_actors, all_labels, all_probs, all_folds = [], [], [], [], []
fold_results = []

for fold in range(5):
    fold_dir = OUT / f"fold_{fold}"
    fold_dir.mkdir(exist_ok=True)
    prediction_file = fold_dir / "test_predictions.npz"
    completion_file = fold_dir / "complete.json"

    test_ids = partition_ids(fold_defs[fold], "test")
    need(len(test_ids) == len(set(test_ids)), f"Duplicate Fold-{fold} test IDs")
    need(all(cid in cache_by_id for cid in test_ids),
         f"Fold-{fold} has uncached test IDs")

    if completion_file.is_file() and prediction_file.is_file():
        complete = json.loads(completion_file.read_text())
        need(complete["prediction_sha256"] == sha(prediction_file),
             f"Fold-{fold} saved prediction hash mismatch")
        z = np.load(prediction_file, allow_pickle=False)
        ids = z["ids"]
        actors = z["actors"]
        labels = z["labels"]
        probabilities = z["probabilities"]
        need(ids.tolist() == test_ids, f"Fold-{fold} saved IDs changed")
        print(f"RESUME SKIP fold={fold} n={len(ids)}", flush=True)
    else:
        checkpoint = checkpoint_paths[fold]
        need(sha(checkpoint) == json.loads((checkpoint.parent / 'summary.json').read_text())['best_checkpoint_sha256'],
             f"Fold-{fold} checkpoint hash mismatch")

        saved = torch.load(
            checkpoint, map_location="cpu", weights_only=False
        )
        need(saved["identity"]["config"]["fold"] == fold,
             f"Wrong checkpoint fold: {fold}")
        model.load_state_dict(saved["model"], strict=True)
        del saved
        model.cuda().eval()

        probabilities, labels, actors = [], [], []
        started = time.time()

        with torch.no_grad():
            for number, cid in enumerate(test_ids, 1):
                record = cache_by_id[cid]
                need(sha(record["cache_path"]) == record["cache_sha256"],
                     f"Cache hash mismatch: {cid}")

                v, audio, available, y = item(record)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = model(v, audio, available)

                need(torch.isfinite(logits).all().item(),
                     f"Nonfinite logits: {cid}")
                probabilities.append(
                    logits.float().softmax(-1)[0].cpu().numpy()
                )
                labels.append(int(y.item()))
                actors.append(int(record["actor_id"]))

                if number % 100 == 0 or number == len(test_ids):
                    elapsed = time.time() - started
                    remaining = elapsed / number * (len(test_ids)-number)
                    print(
                        f"fold={fold} TEST {number}/{len(test_ids)} "
                        f"elapsed_min={elapsed/60:.1f} "
                        f"remaining_min={remaining/60:.1f}",
                        flush=True
                    )

        ids = np.asarray(test_ids)
        actors = np.asarray(actors, dtype=np.int64)
        labels = np.asarray(labels, dtype=np.int64)
        probabilities = np.asarray(probabilities, dtype=np.float32)

        tmp = Path(str(prediction_file) + ".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(
                f, ids=ids, actors=actors, labels=labels,
                probabilities=probabilities,
                class_order=np.asarray(CLASS_ORDER),
                fold=np.full(len(ids), fold, dtype=np.int64),
            )
        os.replace(tmp, prediction_file)

        fold_metric = metrics(labels, probabilities)
        complete = {
            "fold": fold,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": expected_checkpoint_hashes[fold],
            "best_epoch": int(
                torch.load(checkpoint, map_location="cpu",
                           weights_only=False)["epoch"]
            ),
            "test": fold_metric,
            "prediction_sha256": sha(prediction_file),
            "selection": "validation UAR, then WA, then lower NLL",
            "test_tuning": False,
        }
        write_json(completion_file, complete)
        print(
            f"FOLD {fold} COMPLETE "
            f"WA={100*fold_metric['WA']:.3f}% "
            f"UAR={100*fold_metric['UAR']:.3f}% "
            f"F1={100*fold_metric['macro_F1']:.3f}%",
            flush=True
        )

    fold_metric = metrics(labels, probabilities)
    fold_results.append({"fold": fold, **fold_metric})
    all_ids.extend(ids.tolist())
    all_actors.extend(actors.tolist())
    all_labels.extend(labels.tolist())
    all_probs.extend(probabilities.tolist())
    all_folds.extend([fold] * len(ids))

need(len(all_ids) == 7442, f"Pooled test size is {len(all_ids)}, expected 7442")
need(len(set(all_ids)) == 7442, "Test folds are not mutually exclusive")

all_ids = np.asarray(all_ids)
all_actors = np.asarray(all_actors, dtype=np.int64)
all_labels = np.asarray(all_labels, dtype=np.int64)
all_probs = np.asarray(all_probs, dtype=np.float32)
all_folds = np.asarray(all_folds, dtype=np.int64)

pooled_file = OUT / "avf_test_predictions.npz"
tmp = Path(str(pooled_file) + ".tmp")
with tmp.open("wb") as f:
    np.savez_compressed(
        f, ids=all_ids, actors=all_actors, labels=all_labels,
        probabilities=all_probs, folds=all_folds,
        class_order=np.asarray(CLASS_ORDER),
    )
os.replace(tmp, pooled_file)

summary = {
    "status": "fixed_five_fold_test_complete",
    "model": "Official-recipe-inspired AVF-MAE++ V2 seed 2",
    "n": 7442,
    "per_fold": fold_results,
    "pooled": metrics(all_labels, all_probs),
    "prediction_sha256": sha(pooled_file),
    "checkpoint_sha256": expected_checkpoint_hashes,
    "test_tuning": False,
    "training_repeated": False,
    "next_stage": "Locked 0.5/0.5 fusion with saved WavLM+AU test probabilities",
    "limitations": [
        "Single AVF training seed.",
        "Custom actor-disjoint five-fold protocol.",
        "Fixed cached temporal windows.",
        "Two missing-video clips use the explicit audio-only route.",
        "Visual review and audio-video synchronization are not certified.",
        "Pretraining-data overlap is not certified."
    ],
}
write_json(OUT / "summary.json", summary)

print("\n=== COPY SUMMARY START ===")
print(json.dumps(summary, indent=2))
print("=== COPY SUMMARY END ===")
print("AVF FIXED FIVE-FOLD TEST EVALUATION COMPLETE", flush=True)
