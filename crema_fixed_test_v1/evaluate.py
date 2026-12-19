import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import csv, json, hashlib, zipfile, fcntl
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT = Path("/data_sata/Asad/Papers Work/AV_Emotion_Paper1")
INPUT = ROOT/"crema_training_inputs_v1_f3436280"
BASE = ROOT/"crema_wavlm_au_baseline_v1"
RUNS = [BASE, ROOT/"crema_wavlm_au_seed1_v1",
        ROOT/"crema_wavlm_au_seed2_v1"]
OUT = ROOT/"crema_fixed_test_v1"
lock = (OUT/".lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
torch.set_num_threads(4)

def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8*1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def js(p, obj):
    t = Path(str(p)+".tmp")
    t.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    os.replace(t, p)

def metrics(y, p):
    need(len(y) > 0, "Empty evaluation subset")
    need(p.shape == (len(y), 6) and np.isfinite(p).all(),
         "Invalid predictions")
    need(np.allclose(p.sum(1), 1, atol=1e-5), "Invalid probabilities")
    cm = np.zeros((6, 6), dtype=np.int64)
    np.add.at(cm, (y, p.argmax(1)), 1)
    tp = cm.diagonal()
    support = cm.sum(1)
    return {
        "n": len(y),
        "WA": float(tp.sum()/len(y)),
        "UAR": float(np.mean(tp/np.maximum(support, 1))),
        "macro_F1": float(np.mean(
            2*tp/np.maximum(cm.sum(0)+support, 1))),
        "support": support.tolist(),
        "recall": (tp/np.maximum(support, 1)).tolist(),
        "confusion": cm.tolist(),
    }

class Model(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.audio = nn.Sequential(
            nn.Linear(dim,128), nn.ReLU(),
            nn.Dropout(.3), nn.Linear(128,6))
        self.visual = nn.Sequential(
            nn.Linear(70,64), nn.ReLU(),
            nn.Dropout(.3), nn.Linear(64,6))

    def forward(self, a, v, present, use_au):
        logits = self.audio(a)
        if use_au:
            logits = logits + self.visual(v)*present[:,None]
        return logits

print("=== VERIFYING INPUTS AND CHECKPOINTS ===", flush=True)
checks = json.loads((INPUT/"checksums.json").read_text())
for name, digest in checks.items():
    need(sha(INPUT/name) == digest, "Input changed: "+name)
cfg = json.loads((INPUT/"input_config.json").read_text())
AU = Path(cfg["au_directory"])
for name, digest in cfg["array_sha256"].items():
    need(sha(AU/name) == digest, "AU changed: "+name)

with (INPUT/"manifest.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
ids = np.array([r["clip_id"] for r in rows])
y = np.array([int(r["label"]) for r in rows])
actors = np.array([int(r["actor_id"]) for r in rows])
flagged = np.array([bool(int(r["ambiguous_audio_label"])) for r in rows])
N = len(rows)
need(N == 7442 and int(flagged.sum()) == 6, "Population mismatch")
folds = json.loads((INPUT/"splits.json").read_text())["folds"]

seen = np.zeros(N, dtype=int)
for fold in folds:
    parts = [np.array(fold[k]["indices"], dtype=int)
             for k in ("train","validation","test")]
    need(np.array_equal(np.sort(np.concatenate(parts)), np.arange(N)),
         "Partition coverage mismatch")
    groups = [set(actors[ix].tolist()) for ix in parts]
    need(all(not groups[i] & groups[j]
             for i in range(3) for j in range(i)), "Actor overlap")
    seen[parts[2]] += 1
need(np.all(seen == 1), "Test coverage mismatch")

identities = [json.loads((p/"identity.json").read_text()) for p in RUNS]
checkpoint_hashes = {}
for seed, folder in enumerate(RUNS):
    need(identities[seed]["seed"] == seed, "Seed identity mismatch")
    need(identities[seed]["inputs"] == checks, "Training inputs changed")
    for key in ("checkpoint","audio","visual","max_epochs","patience","selection"):
        need(identities[seed][key] == identities[0][key],
             "Training configuration mismatch: "+key)
    for fold in folds:
        for mode in ("audio","av"):
            run = folder/f"fold_{fold['fold']}"/mode
            done = json.loads((run/"complete.json").read_text())
            for name, digest in done["files"].items():
                need(sha(run/name) == digest, "Run file changed: "+str(run/name))
            checkpoint_hashes[f"{seed}/{fold['fold']}/{mode}"] = \
                done["files"]["best.pt"]

plan = {
    "script_sha256": sha(__file__),
    "input_checksums": checks,
    "checkpoint_hashes": checkpoint_hashes,
    "class_order": ["ANG","DIS","FEA","HAP","NEU","SAD"],
    "seeds": [0,1,2],
    "ensemble_rule": "Arithmetic mean of three seed probabilities, weights 1/3 each",
    "selection": "Previously saved validation-selected checkpoints",
    "primary_population": 7442,
    "supplementary_population": 7436,
    "test_weight_selection": False,
    "training": False,
}
if (OUT/"evaluation_plan.json").exists():
    need(json.loads((OUT/"evaluation_plan.json").read_text()) == plan,
         "Evaluation identity changed; preserve existing output.")
else:
    js(OUT/"evaluation_plan.json", plan)

print("=== LOADING VERIFIED AUDIO CACHE ===", flush=True)
audio = []
for i, r in enumerate(rows):
    p = BASE/"audio_cache"/(r["clip_id"]+".npy")
    receipt = json.loads(p.with_suffix(".json").read_text())
    need(receipt["source_sha256"] == r["audio_sha256"], "Cache source mismatch")
    need(sha(p) == receipt["sha256"], "Corrupt audio cache")
    x = np.load(p, allow_pickle=False)
    need(x.ndim == 1 and np.isfinite(x).all(), "Invalid feature")
    audio.append(x)
    if (i+1) % 1000 == 0:
        print(f"CACHE {i+1}/{N}", flush=True)
A = np.stack(audio).astype(np.float32)

au = np.load(AU/"au.npy", mmap_mode="r")
mask = np.load(AU/"mask.npy")
offsets = np.load(AU/"offsets.npy")
available = np.load(AU/"face_available.npy").astype(bool)
need(np.array_equal(np.load(AU/"clip_ids.npy"), ids), "AU ID order mismatch")
V = np.zeros((N,70), dtype=np.float32)
for i in range(N):
    a,b = int(offsets[i]),int(offsets[i+1])
    x = au[a:b][mask[a:b]]
    if len(x):
        V[i] = np.concatenate([x.mean(0),x.std(0)])

def predict(net, state, ix, mode):
    a = ((A[ix]-state["audio_mean"])/state["audio_std"]).astype(np.float32)
    v = ((V[ix]-state["au_mean"])/state["au_std"]).astype(np.float32)
    v[~available[ix]] = 0
    need(np.isfinite(a).all() and np.isfinite(v).all(), "Invalid standardized inputs")
    result = []
    net.eval()
    with torch.inference_mode():
        for k in range(0,len(ix),128):
            p = net(
                torch.from_numpy(a[k:k+128]),
                torch.from_numpy(v[k:k+128]),
                torch.tensor(available[ix[k:k+128]], dtype=torch.float32),
                mode == "av"
            ).softmax(-1).numpy()
            result.append(p)
    return np.concatenate(result)

oof = {mode: np.full((3,N,6), np.nan, dtype=np.float32)
       for mode in ("audio","av")}
fold_records = []
for seed, folder in enumerate(RUNS):
    for fold in folds:
        fi = fold["fold"]
        tr = np.array(fold["train"]["indices"], dtype=int)
        va = np.array(fold["validation"]["indices"], dtype=int)
        te = np.array(fold["test"]["indices"], dtype=int)
        for mode in ("audio","av"):
            run = folder/f"fold_{fi}"/mode
            state = torch.load(run/"best.pt", map_location="cpu", weights_only=False)
            need(state["mode"] == mode and state["audio_dim"] == A.shape[1],
                 "Checkpoint architecture mismatch")
            good = tr[available[tr]]
            for name, expected in {
                "audio_mean": A[tr].mean(0),
                "audio_std": np.maximum(A[tr].std(0),1e-5),
                "au_mean": V[good].mean(0),
                "au_std": np.maximum(V[good].std(0),1e-5),
            }.items():
                need(np.allclose(state[name], expected, rtol=1e-5, atol=1e-6),
                     "Train-only normalization mismatch: "+name)
            net = Model(A.shape[1])
            net.load_state_dict(state["state_dict"], strict=True)

            # Replay validation before accepting checkpoint inference.
            replay = predict(net,state,va,mode)
            with np.load(run/"validation_predictions.npz", allow_pickle=False) as d:
                need(np.array_equal(d["ids"], ids[va]), "Validation IDs mismatch")
                need(np.array_equal(d["labels"], y[va]), "Validation labels mismatch")
                error = float(np.max(np.abs(replay-d["probabilities"])))
                need(error <= 1e-4, f"Validation replay mismatch: {error}")

            p = predict(net,state,te,mode)
            oof[mode][seed,te] = p
            record = {
                "seed": seed, "fold": fi, "mode": mode,
                "validation_replay_max_abs_error": error,
                "primary": metrics(y[te],p),
                "supplementary": metrics(y[te][~flagged[te]],p[~flagged[te]]),
            }
            fold_records.append(record)
            print(f"TEST seed={seed} fold={fi} mode={mode} "
                  f"WA={record['primary']['WA']:.4f} "
                  f"UAR={record['primary']['UAR']:.4f}", flush=True)

summary = {
    "class_order": plan["class_order"],
    "fold_results": fold_records,
    "models": {},
    "training_started": False,
    "test_weight_selection_performed": False,
    "protocol": "Custom actor-disjoint five-fold; fixed three-seed evaluation",
    "limitations": [
        "Fold test actors occur in other folds' training/validation sets.",
        "Results are cross-validation estimates, not an untouched external holdout.",
        "Audio-video synchronization is not certified.",
        "Six ambiguous clips retained in primary scores.",
    ],
}
for mode,p in oof.items():
    need(np.isfinite(p).all(), "Incomplete test predictions")
    ensemble = p.mean(0)
    per_seed = [metrics(y,x) for x in p]
    fold_means = []
    for seed in range(3):
        records = [r["primary"] for r in fold_records
                   if r["mode"] == mode and r["seed"] == seed]
        fold_means.append({
            k: float(np.mean([r[k] for r in records]))
            for k in ("WA","UAR","macro_F1")
        })
    summary["models"][mode] = {
        "per_seed_pooled_test": per_seed,
        "per_seed_fold_means": fold_means,
        "pooled_seed_mean_std_population": {
            k: {
                "mean": float(np.mean([r[k] for r in per_seed])),
                "std": float(np.std([r[k] for r in per_seed],ddof=0)),
            } for k in ("WA","UAR","macro_F1")
        },
        "equal_weight_ensemble_pooled": metrics(y,ensemble),
        "ensemble_supplementary": metrics(y[~flagged],ensemble[~flagged]),
        "ensemble_per_fold": [
            {"fold":f["fold"], **metrics(
                y[np.array(f["test"]["indices"])],
                ensemble[np.array(f["test"]["indices"])])}
            for f in folds
        ],
    }
    np.savez_compressed(
        OUT/f"{mode}_test_predictions.npz",
        ids=ids, labels=y, actors=actors, flagged=flagged,
        per_seed_probabilities=p, ensemble_probabilities=ensemble)

summary["ensemble_av_minus_audio_pp"] = {
    k: 100*(
        summary["models"]["av"]["equal_weight_ensemble_pooled"][k] -
        summary["models"]["audio"]["equal_weight_ensemble_pooled"][k])
    for k in ("WA","UAR","macro_F1")
}
js(OUT/"summary.json",summary)
files = [OUT/"evaluation_plan.json", OUT/"summary.json",
         OUT/"audio_test_predictions.npz", OUT/"av_test_predictions.npz",
         Path(__file__)]
js(OUT/"checksums.json",{p.name:sha(p) for p in files})
with zipfile.ZipFile(OUT/"review.zip","w",zipfile.ZIP_DEFLATED) as z:
    for p in files+[OUT/"checksums.json"]:
        z.write(p,p.name)
    z.write(INPUT/"splits.json","splits.json")
    z.write(INPUT/"manifest.csv","manifest.csv")
print("\nFINAL FIXED TEST RESULTS",flush=True)
for mode in ("audio","av"):
    print(mode,json.dumps(
        summary["models"][mode]["equal_weight_ensemble_pooled"],indent=2))
print("AV MINUS AUDIO:",summary["ensemble_av_minus_audio_pp"])
print("UPLOAD:",OUT/"review.zip")
