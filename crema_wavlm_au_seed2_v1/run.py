import os, subprocess, time

# Select GPU before importing torch; CPU remains a supported fallback.
if "CUDA_VISIBLE_DEVICES" not in os.environ:
    try:
        lines = subprocess.check_output([
            "nvidia-smi",
            "--query-gpu=index,memory.free",
            "--format=csv,noheader,nounits"
        ], text=True).strip().splitlines()
        choices = [tuple(map(int, x.split(","))) for x in lines]
        gpu, free = max(choices, key=lambda x: x[1])
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu) if free >= 8000 else ""
        print(f"GPU physical={gpu} free={free} MiB; "
              f"selected={os.environ['CUDA_VISIBLE_DEVICES'] or 'CPU'}",
              flush=True)
    except Exception:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "4"

import csv, hashlib, json, random, wave, zipfile, fcntl
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from transformers import WavLMModel, Wav2Vec2FeatureExtractor

ROOT = Path("/data_sata/Asad/Papers Work/AV_Emotion_Paper1")
INPUT = ROOT/"crema_training_inputs_v1_f3436280"
CK = Path("/data_sata/Asad/Papers Work/emotions_recongnition_paper1/wavlm-large")
OUT = ROOT/"crema_wavlm_au_seed2_v1"
OUT.mkdir(exist_ok=True)
lock = (OUT/".lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
torch.set_num_threads(4)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("DEVICE:", device, flush=True)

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
    tmp = Path(str(p)+".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    os.replace(tmp, p)

def np_save(p, x):
    tmp = Path(str(p)+".tmp")
    with tmp.open("wb") as f:
        np.save(f, x, allow_pickle=False)
    os.replace(tmp, p)

def seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

checks = json.loads((INPUT/"checksums.json").read_text())
for name, digest in checks.items():
    need(sha(INPUT/name) == digest, "Input changed: "+name)
cfg = json.loads((INPUT/"input_config.json").read_text())
splits = json.loads((INPUT/"splits.json").read_text())["folds"]
AU = Path(cfg["au_directory"])
for name, digest in cfg["array_sha256"].items():
    need(sha(AU/name) == digest, "AU file changed: "+name)
with (INPUT/"manifest.csv").open(newline="") as f:
    rows = list(csv.DictReader(f))
N = len(rows)
labels = np.array([int(r["label"]) for r in rows], dtype=np.int64)
need(N == 7442, "Unexpected population")
need(CK.is_dir(), "Local WavLM checkpoint not found: "+str(CK))

print("FINGERPRINTING LOCAL WAVLM...", flush=True)
checkpoint_files = sorted(
    p for p in CK.rglob("*")
    if p.is_file() and p.suffix in {".json", ".bin", ".safetensors"}
)
need(checkpoint_files, "No checkpoint files")
checkpoint_hashes = {str(p.relative_to(CK)): sha(p) for p in checkpoint_files}
identity = {
    "script_sha256": sha(__file__),
    "inputs": checks,
    "checkpoint": checkpoint_hashes,
    "torch": torch.__version__,
    "device": str(device),
    "audio": "Frozen WavLM final hidden states; full-clip mean and population std",
    "visual": "35 valid-frame AU means and population stds",
    "seed": 2, "max_epochs": 60, "patience": 12,
    "selection": "Validation UAR, then WA; retain earlier epoch for exact ties",
    "test_scoring": False,
}
if (OUT/"identity.json").exists():
    need(json.loads((OUT/"identity.json").read_text()) == identity,
         "Run identity changed. Preserve this run and use a separate output directory.")
else:
    js(OUT/"identity.json", identity)

# Frozen feature cache: source and feature hashes are checked on resume.
CACHE = ROOT/"crema_wavlm_au_baseline_v1"/"audio_cache"
CACHE.mkdir(exist_ok=True)
print("VERIFYING WAV HASHES...", flush=True)
for i, r in enumerate(rows):
    need(sha(r["audio_path"]) == r["audio_sha256"],
         "WAV changed: "+r["clip_id"])
    if (i+1) % 1000 == 0:
        print(f"WAV VERIFIED {i+1}/{N}", flush=True)

missing = []
features = [None]*N
for i, r in enumerate(rows):
    p = CACHE/(r["clip_id"]+".npy")
    receipt = p.with_suffix(".json")
    if p.exists() and receipt.exists():
        info = json.loads(receipt.read_text())
        need(info["source_sha256"] == r["audio_sha256"], "Cache source mismatch")
        need(sha(p) == info["sha256"], "Corrupt audio cache: "+str(p))
        x = np.load(p, allow_pickle=False)
        need(x.ndim == 1 and np.isfinite(x).all(), "Invalid cached feature")
        features[i] = x
    else:
        missing.append(i)

need(not missing, "Incomplete baseline cache; stopping without extraction")
if missing:
    print("LOADING WAVLM; remaining clips:", len(missing), flush=True)
    # Support the legacy weight_norm representation used by this local checkpoint.
    with patch.object(torch.nn.utils.parametrizations, "weight_norm",
                      torch.nn.utils.weight_norm):
        encoder, loading = WavLMModel.from_pretrained(
            str(CK), local_files_only=True, output_loading_info=True)
    js(OUT/"checkpoint_loading.json", {
        k: sorted(v) if isinstance(v, set) else v for k, v in loading.items()
    })
    need(not any(loading.get(k) for k in
                 ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")),
         "Incomplete checkpoint load; inspect checkpoint_loading.json")
    processor = Wav2Vec2FeatureExtractor.from_pretrained(
        str(CK), local_files_only=True)
    encoder.eval().requires_grad_(False).to(device)
    start = time.time()

    for done, i in enumerate(missing, 1):
        r = rows[i]
        with wave.open(r["audio_path"], "rb") as w:
            need(w.getframerate() == 16000 and w.getnchannels() == 1
                 and w.getsampwidth() == 2, "Expected mono 16 kHz PCM16 WAV")
            audio = np.frombuffer(w.readframes(w.getnframes()),
                                  dtype="<i2").astype(np.float32)/32768.0
        inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            h = encoder(**{k: v.to(device) for k, v in inputs.items()
                           if k in {"input_values", "attention_mask"}}).last_hidden_state
            x = torch.cat([h.mean(1), h.std(1, unbiased=False)], -1)[0]
            x = x.float().cpu().numpy()
        need(np.isfinite(x).all(), "Nonfinite WavLM features")
        p = CACHE/(r["clip_id"]+".npy")
        np_save(p, x)
        js(p.with_suffix(".json"), {
            "source_sha256": r["audio_sha256"], "sha256": sha(p)
        })
        features[i] = x
        if done % 50 == 0 or done == len(missing):
            elapsed = time.time()-start
            eta = elapsed/done*(len(missing)-done)/3600
            print(f"AUDIO {done}/{len(missing)} elapsed={elapsed/60:.1f}m "
                  f"remaining={eta:.2f}h", flush=True)
    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()

A = np.stack(features).astype(np.float32)
need(np.isfinite(A).all(), "Invalid audio array")
print("AUDIO FEATURES:", A.shape, flush=True)

au = np.load(AU/"au.npy", mmap_mode="r")
mask = np.load(AU/"mask.npy")
offsets = np.load(AU/"offsets.npy")
available = np.load(AU/"face_available.npy").astype(bool)
V = np.zeros((N, 70), dtype=np.float32)
for i in range(N):
    a, b = int(offsets[i]), int(offsets[i+1])
    x = au[a:b][mask[a:b]]
    if len(x):
        V[i] = np.concatenate([x.mean(0), x.std(0)])
need(np.isfinite(V).all(), "Invalid AU pooling")

class Model(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.audio = nn.Sequential(
            nn.Linear(dim, 128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128, 6))
        self.visual = nn.Sequential(
            nn.Linear(70, 64), nn.ReLU(), nn.Dropout(.3), nn.Linear(64, 6))

    def forward(self, a, v, present, use_au):
        logits = self.audio(a)
        if use_au:
            logits = logits + self.visual(v)*present[:, None]
        return logits

def metrics(y, p):
    pred = p.argmax(1)
    cm = np.zeros((6, 6), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)
    tp = np.diag(cm)
    support = cm.sum(1)
    recall = tp/np.maximum(support, 1)
    f1 = 2*tp/np.maximum(cm.sum(0)+support, 1)
    return {"WA": float(tp.sum()/len(y)), "UAR": float(recall.mean()),
            "macro_F1": float(f1.mean()), "support": support.tolist()}

def predict(net, a, v, present, use_au):
    net.eval()
    result = []
    with torch.inference_mode():
        for j in range(0, len(a), 128):
            result.append(net(a[j:j+128], v[j:j+128],
                              present[j:j+128], use_au).softmax(-1).cpu().numpy())
    return np.concatenate(result)

results = []
for fold in splits:
    fi = fold["fold"]
    tr = np.array(fold["train"]["indices"])
    va = np.array(fold["validation"]["indices"])
    # Test data are not transformed or scored during this validation run.
    am, ast = A[tr].mean(0), np.maximum(A[tr].std(0), 1e-5)
    good = tr[available[tr]]
    need(len(good) > 0, "No valid training AU clips")
    vm, vst = V[good].mean(0), np.maximum(V[good].std(0), 1e-5)

    def tensors(ix):
        av = ((A[ix]-am)/ast).astype(np.float32)
        vv = ((V[ix]-vm)/vst).astype(np.float32)
        vv[~available[ix]] = 0
        return (
            torch.tensor(av, device=device),
            torch.tensor(vv, device=device),
            torch.tensor(available[ix], dtype=torch.float32, device=device),
        )
    at, vt, pt = tensors(tr)
    ax, vx, px = tensors(va)
    yt = torch.tensor(labels[tr], device=device)

    for mode in ("audio", "av"):
        folder = OUT/f"fold_{fi}"/mode
        folder.mkdir(parents=True, exist_ok=True)
        donefile = folder/"complete.json"
        if donefile.exists():
            record = json.loads(donefile.read_text())
            for name, digest in record["files"].items():
                need(sha(folder/name) == digest, "Completed output changed")
            results.append(record)
            print(f"SKIP fold={fi} mode={mode}", flush=True)
            continue

        # Same initial parameters, sample order and seed for both arms.
        # An interrupted fold/arm restarts reproducibly from epoch 1.
        seed(2)
        net = Model(A.shape[1]).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=.01)
        best_key = (-1.0, -1.0)
        best_state = None
        best_epoch = 0
        best_metrics = None

        for epoch in range(1, 61):
            start = time.time()
            net.train()
            order = np.random.default_rng(2 * 100000 + epoch).permutation(len(tr))
            loss_sum = 0.0
            for k in range(0, len(order), 64):
                ix = torch.tensor(order[k:k+64], device=device)
                opt.zero_grad(set_to_none=True)
                logits = net(at[ix], vt[ix], pt[ix], mode == "av")
                loss = nn.functional.cross_entropy(logits, yt[ix])
                need(torch.isfinite(loss).item(), "Nonfinite training loss")
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                loss_sum += loss.item()*len(ix)

            probs = predict(net, ax, vx, px, mode == "av")
            m = metrics(labels[va], probs)
            key = (m["UAR"], m["WA"])
            if key > best_key:
                best_key, best_epoch, best_metrics = key, epoch, m
                best_state = {k: v.detach().cpu().clone()
                              for k, v in net.state_dict().items()}
            print(f"fold={fi} mode={mode} epoch={epoch}/60 "
                  f"loss={loss_sum/len(tr):.4f} "
                  f"val_UAR={m['UAR']:.4f} val_WA={m['WA']:.4f} "
                  f"best={best_epoch} sec={time.time()-start:.1f}", flush=True)
            if epoch-best_epoch >= 12:
                break

        net.load_state_dict(best_state)
        probs = predict(net, ax, vx, px, mode == "av")
        tmp = folder/"best.pt.tmp"
        torch.save({
            "state_dict": best_state, "audio_dim": A.shape[1],
            "mode": mode, "best_epoch": best_epoch,
            "audio_mean": am, "audio_std": ast,
            "au_mean": vm, "au_std": vst,
        }, tmp)
        os.replace(tmp, folder/"best.pt")
        np.savez_compressed(
            folder/"validation_predictions.npz",
            ids=np.array([rows[i]["clip_id"] for i in va]),
            labels=labels[va], probabilities=probs)
        record = {
            "fold": fi, "mode": mode, "best_epoch": best_epoch,
            "validation": best_metrics,
            "files": {name: sha(folder/name) for name in
                      ("best.pt", "validation_predictions.npz")},
        }
        js(donefile, record)
        results.append(record)
        del net, opt

means = {
    mode: {
        metric: float(np.mean([r["validation"][metric] for r in results
                               if r["mode"] == mode]))
        for metric in ("WA", "UAR", "macro_F1")
    }
    for mode in ("audio", "av")
}
final = {
    "fold_mean_validation": means,
    "av_minus_audio_percentage_points": {
        k: 100*(means["av"][k]-means["audio"][k]) for k in means["audio"]
    },
    "runs": results,
    "test_scoring_performed": False,
    "limitations": [
        "Frozen pooled-feature baseline, not WavLM fine-tuning.",
        "Validation is also used for epoch selection.",
        "Custom actor-disjoint protocol; not a verified published split.",
        "Audio-video synchronization is not certified.",
    ],
}
js(OUT/"summary.json", final)
with zipfile.ZipFile(OUT/"review.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and "audio_cache" not in p.parts and (
            p.suffix in {".json", ".npz"} or p.name == "run.py"
        ):
            z.write(p, str(p.relative_to(OUT)))
print("FINAL VALIDATION RESULTS", json.dumps(means, indent=2), flush=True)
print("UPLOAD:", OUT/"review.zip", flush=True)
print("DONE — test scores remain unevaluated.", flush=True)
