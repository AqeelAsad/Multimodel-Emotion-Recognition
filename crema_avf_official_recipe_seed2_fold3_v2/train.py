import os
import sys
import json
import math
import time
import random
import hashlib
import shutil
import subprocess
import fcntl
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
lock = (OUT / ".lock").open("a")
try:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit("STOP: this training directory already has an active job")

def need(ok, message):
    if not ok:
        raise RuntimeError(message)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda: f.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def js(p, obj):
    p = Path(p)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    os.replace(tmp, p)

INDEX = ROOT / "crema_avf_fold3_train_v1/index.json"
SOURCE = ROOT / "tools/AVF-MAE_inspect_qguwhhgw/AVF-MAE-main"
WEIGHTS = ROOT / "tools/AVF-MAE%2B%2B_base.pth"
EXPECTED_INDEX = "02553a58a50c89d979835f202a42ad3383eceff348a1fb7ba9447700d5542972"
EXPECTED_WEIGHTS = "36dd8de778a480e1d067f8dc6f99ecb4abe458bfc40a86b86a455a334df662d3"
SOURCE_HASHES = {
    "modeling_finetune_av.py":
        "dd029aa3460241af7aa824d573c6aaaf4673ea6bb514bc565bc30bf5a3257eee",
    "modeling_attention_av.py":
        "12b417f71075423793594dd2e826b6259897c4cfb169c2a6b2d1e44ada62d332",
}
CFG = {
    "fold": 3, "seed": 2, "epochs": 30, "patience": 8,
    "microbatch": 1, "accumulation": 16,
    "backbone_lr": 1e-5, "new_parameter_lr": 1e-4,
    "weight_decay": .05, "auxiliary_audio_weight": .2,
    "warmup_epochs": 5, "minimum_lr_ratio": .1,
    "gradient_clip": 5., "precision": "BF16",
    "layer_decay": .75, "drop_path": .10,
    "label_smoothing": .10,
    "mixup_alpha": .80, "mixup_probability": .80,
    "random_crop_min_scale": .80,
    "horizontal_flip_probability": .50,
    "random_erasing_probability": .25,
    "selection": "validation UAR, then WA, then lower NLL",
    "windows": "cached aligned windows; train-only spatial augmentation",
    "partial_video": "nearest valid sampled frame imputation",
    "missing_video": "audio-only branch",
    "audio_padding": "normalized raw-zero padding; no attention-mask claim",
    "class_order": ["ANG","DIS","FEA","HAP","NEU","SAD"],
    "test_evaluation": False,
}
need(sha(INDEX) == EXPECTED_INDEX, "Index hash mismatch")
for name, digest in SOURCE_HASHES.items():
    need(sha(SOURCE / name) == digest, "Model source changed: " + name)

identity = {
    "config": CFG, "index_sha256": EXPECTED_INDEX,
    "checkpoint_sha256": EXPECTED_WEIGHTS,
    "source_sha256": SOURCE_HASHES,
    "training_script_sha256": sha(__file__),
}
identity_file = OUT / "identity.json"
if identity_file.exists():
    need(json.loads(identity_file.read_text()) == identity,
         "Existing run identity differs; refusing incompatible resume")
else:
    js(identity_file, identity)

if (OUT / "summary.json").exists():
    summary = json.loads((OUT / "summary.json").read_text())
    if summary.get("status") == "validation_pilot_complete":
        need(sha(OUT / "best.pt") == summary["best_checkpoint_sha256"],
             "Completed checkpoint hash mismatch")
        need(sha(OUT / "validation_predictions.npz") ==
             summary["validation_predictions_sha256"],
             "Completed prediction hash mismatch")
        print("ALREADY COMPLETE")
        print(json.dumps(summary, indent=2))
        raise SystemExit(0)

need(shutil.disk_usage(OUT).free >= 10 * 2**30,
     "Need at least 10 GiB free for checkpoint replacement")

print("Waiting for a GPU with at least 10 GiB free...", flush=True)
while True:
    text = subprocess.check_output([
        "nvidia-smi", "--query-gpu=uuid,memory.free",
        "--format=csv,noheader,nounits"
    ], text=True)
    choices = []
    for line in text.strip().splitlines():
        uuid, free = line.split(",")
        choices.append((int(free.strip()), uuid.strip()))
    free, gpu = max(choices)
    if free >= 10240:
        break
    print(f"GPU WAIT: maximum free={free} MiB; checking in 30s", flush=True)
    time.sleep(30)

os.environ["CUDA_VISIBLE_DEVICES"] = gpu
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
need(torch.cuda.is_bf16_supported(), "BF16 unsupported")
random.seed(CFG["seed"])
np.random.seed(CFG["seed"])
torch.manual_seed(CFG["seed"])
torch.cuda.manual_seed_all(CFG["seed"])

runtime = {
    "torch": torch.__version__, "numpy": np.__version__,
    "gpu_name": torch.cuda.get_device_name(0),
    "gpu_uuid": gpu,
}
if (OUT / "runtime.json").exists():
    previous = json.loads((OUT / "runtime.json").read_text())
    need(previous["torch"] == runtime["torch"] and
         previous["numpy"] == runtime["numpy"],
         "Package versions changed since previous run")
else:
    js(OUT / "runtime.json", runtime)
print("GPU SELECTED:", gpu, "free MiB:", free, flush=True)

records = json.loads(INDEX.read_text())
need(len(records) == 5973, "Unexpected index length for fold 3")
need(len({r["clip_id"] for r in records}) == len(records), "Duplicate IDs")
need(all(r["partition"] in ("train", "validation") for r in records),
     "Unexpected partition")
train = [r for r in records if r["partition"] == "train"]
validation = [r for r in records if r["partition"] == "validation"]
need(len(train) == 4497 and len(validation) == 1476, "Partition counts changed for fold 3")
need(not ({r["actor_id"] for r in train} &
          {r["actor_id"] for r in validation}), "Actor overlap")
for i, r in enumerate(records, 1):
    need(sha(r["cache_path"]) == r["cache_sha256"],
         "Cache changed: " + r["clip_id"])
    if i % 500 == 0:
        print(f"CACHE VERIFIED {i}/{len(records)}", flush=True)

print("Loading original pretrained checkpoint...", flush=True)
need(sha(WEIGHTS) == EXPECTED_WEIGHTS, "Checkpoint hash mismatch")
ck = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
a = ck["args"]
a = a if isinstance(a, dict) else vars(a)
sys.path.insert(0, str(SOURCE))
from modeling_finetune_av import avit_dim512_patch16_160_a256

net = avit_dim512_patch16_160_a256(
    pretrained=False, num_classes=6,
    depth=a["encoder_depth"], depth_audio=a["encoder_depth_audio"],
    fusion_depth=a["encoder_fusion_depth"],
    all_frames=a["num_frames"], tubelet_size=2,
    attn_type=a["attn_type"],
    lg_region_size=tuple(a["lg_region_size"]),
    lg_region_size_audio=tuple(a["lg_region_size_audio"]),
    lg_first_attn_type=a["lg_first_attn_type"],
    lg_third_attn_type=a["lg_third_attn_type"],
    lg_attn_param_sharing_first_third=a["lg_attn_param_sharing_first_third"],
    lg_attn_param_sharing_all=a["lg_attn_param_sharing_all"],
    lg_no_second=a["lg_no_second"], lg_no_third=a["lg_no_third"],
    drop_path_rate=CFG["drop_path"],
    init_scale=.001,
)
new_names = {
    "fc_norm.bias", "fc_norm.weight", "head.bias", "head.weight",
    "layer_weights_audio", "layer_weights_video",
}
allowed_removed = {
    "mask_token", "mask_token_audio", "decoder", "decoder_audio",
    "encoder_to_decoder", "encoder_to_decoder_audio",
}
state = net.state_dict()
saved = ck["model"]
need(set(state)-set(saved) == new_names, "Unexpected new parameters")
need(all(k.split(".")[0] in allowed_removed for k in set(saved)-set(state)),
     "Unexpected pretrained parameters")
for key in set(state) & set(saved):
    need(state[key].shape == saved[key].shape, "Shape mismatch: " + key)
    state[key] = saved[key]
net.load_state_dict(state, strict=True)
del state, saved, ck

class RoutedModel(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.audio_head = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 6))

    def audio_logits(self, audio):
        h = self.base.encoder_audio(audio)
        weights = self.base.layer_weights_audio.softmax(0)
        h = torch.einsum("bnlc,l->bnc", h, weights).mean(1)
        return self.audio_head(h)

    def forward(self, video, audio, available):
        aux = self.audio_logits(audio)
        if not available:
            return aux, aux
        return self.base(video, audio), aux

model = RoutedModel(net).cuda()

def layer_id(name):
    if name.startswith("audio_head."):
        return 13, True
    short = name[5:] if name.startswith("base.") else name
    if short in new_names:
        return 13, True
    if short.startswith(("encoder.patch_embed.", "encoder_audio.patch_embed.")):
        return 0, False
    for prefix in ("encoder.blocks.", "encoder_audio.blocks."):
        if short.startswith(prefix):
            return 1 + int(short[len(prefix):].split(".", 1)[0]), False
    if short.startswith("encoder_fusion.blocks."):
        return 11 + int(short.split(".")[2]), False
    return 13, False

groups = {}
for name, p in model.named_parameters():
    lid, is_new = layer_id(name)
    if is_new:
        key = ("new", 13)
        lr = CFG["new_parameter_lr"]
    else:
        key = ("backbone", lid)
        lr = CFG["backbone_lr"] * CFG["layer_decay"] ** (13 - lid)
    groups.setdefault(key, {
        "params": [], "lr": lr, "initial_lr": lr,
        "group_type": key[0], "layer_id": lid
    })["params"].append(p)

opt = torch.optim.AdamW(
    list(groups.values()), weight_decay=CFG["weight_decay"], foreach=False
)

print("OPTIMIZER GROUPS", flush=True)
for group in opt.param_groups:
    print(
        f"  type={group['group_type']} layer={group['layer_id']} "
        f"parameters={sum(p.numel() for p in group['params'])} "
        f"lr={group['lr']:.3e}",
        flush=True
    )

mean = torch.tensor([.485,.456,.406]).view(1,3,1,1,1)
std = torch.tensor([.229,.224,.225]).view(1,3,1,1,1)

def augment_video(v):
    # v is [1,3,T,H,W] in the unnormalised [0,1] range.
    _, channels, frames, height, width = v.shape
    scale = random.uniform(CFG["random_crop_min_scale"], 1.0)
    crop = max(8, min(height, width, int(round(min(height, width) * scale))))
    top = random.randint(0, height-crop)
    left = random.randint(0, width-crop)
    x = v[:, :, :, top:top+crop, left:left+crop]
    x = x.permute(0,2,1,3,4).reshape(frames, channels, crop, crop)
    x = F.interpolate(
        x, size=(height, width), mode="bilinear", align_corners=False
    )
    x = x.reshape(1, frames, channels, height, width).permute(0,2,1,3,4)

    if random.random() < CFG["horizontal_flip_probability"]:
        x = x.flip(-1)

    if random.random() < CFG["random_erasing_probability"]:
        erase_h = random.randint(max(1, height//10), max(2, height//3))
        erase_w = random.randint(max(1, width//10), max(2, width//3))
        erase_top = random.randint(0, height-erase_h)
        erase_left = random.randint(0, width-erase_w)
        fill = torch.tensor([.485,.456,.406], dtype=x.dtype).view(1,3,1,1,1)
        x[:, :, :, erase_top:erase_top+erase_h,
          erase_left:erase_left+erase_w] = fill
    return x

def item(r, augment=False):
    with np.load(r["cache_path"], allow_pickle=False) as z:
        need(str(z["clip_id"].item()) == r["clip_id"], "Wrong cache ID")
        pixels = z["video"].astype(np.float32)
        mask = z["face_mask"].copy()
        audio = z["audio"].copy()
        am = z["audio_mask"].copy()
        times = z["requested_times"].copy()
        label = int(z["label"])
    need(label == r["label"], "Label mismatch")
    valid = np.flatnonzero(mask)
    available = bool(len(valid))
    if available:
        for i in np.flatnonzero(~mask):
            j = valid[np.argmin(np.abs(times[valid] - times[i]))]
            pixels[i] = pixels[j]
    else:
        pixels = np.zeros_like(pixels)
    audio[:, ~am, :] = 4.2677393 / (2 * 4.5689974)
    v = torch.from_numpy(pixels).permute(3,0,1,2)[None] / 255.
    if augment and available:
        v = augment_video(v)
    v = (v - mean) / std
    need(torch.isfinite(v).all().item() and np.isfinite(audio).all(),
         "Nonfinite inputs")
    return (
        v.cuda(), torch.from_numpy(audio)[None].cuda(), available,
        torch.tensor([label], device="cuda"),
    )

def metrics(labels, probabilities):
    labels = np.asarray(labels)
    pred = probabilities.argmax(1)
    cm = np.zeros((6,6), dtype=np.int64)
    np.add.at(cm, (labels, pred), 1)
    support = cm.sum(1)
    recall = np.divide(np.diag(cm), support,
                       out=np.zeros(6), where=support > 0)
    denom = cm.sum(0) + support
    f1 = np.divide(2*np.diag(cm), denom,
                   out=np.zeros(6), where=denom > 0)
    nll = -np.log(np.clip(probabilities[np.arange(len(labels)), labels],
                         1e-12, 1)).mean()
    return {
        "n": len(labels), "WA": float(np.trace(cm)/cm.sum()),
        "UAR": float(recall.mean()), "macro_F1": float(f1.mean()),
        "NLL": float(nll), "support": support.tolist(),
        "confusion": cm.tolist(),
    }

@torch.no_grad()
def evaluate():
    model.eval()
    probabilities, labels = [], []
    for i, r in enumerate(validation, 1):
        v, audio, available, y = item(r)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, _ = model(v, audio, available)
        need(torch.isfinite(logits).all().item(), "Nonfinite validation logits")
        probabilities.append(logits.float().softmax(-1)[0].cpu().numpy())
        labels.append(int(y.item()))
        if i % 500 == 0:
            print(f"VALIDATION {i}/{len(validation)}", flush=True)
    probabilities = np.asarray(probabilities)
    return metrics(labels, probabilities), probabilities

def save_torch(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)

def rank(m):
    return (m["UAR"], m["WA"], -m["NLL"])

start_epoch, best_epoch, bad_epochs = 1, 0, 0
best = None
if (OUT / "last.pt").exists():
    ck = torch.load(OUT / "last.pt", map_location="cpu", weights_only=False)
    need(ck["identity"] == identity, "Checkpoint identity mismatch")
    model.load_state_dict(ck["model"], strict=True)
    opt.load_state_dict(ck["optimizer"])
    best, best_epoch, bad_epochs = ck["best"], ck["best_epoch"], ck["bad_epochs"]
    start_epoch = ck["epoch"] + 1
    random.setstate(ck["python_rng"])
    np.random.set_state(ck["numpy_rng"])
    torch.set_rng_state(ck["torch_rng"])
    torch.cuda.set_rng_state_all(ck["cuda_rng"])
    del ck
    print(f"RESUME next_epoch={start_epoch} best_epoch={best_epoch}", flush=True)

def lr_factor(epoch):
    if epoch <= CFG["warmup_epochs"]:
        return epoch / CFG["warmup_epochs"]
    fraction = ((epoch-CFG["warmup_epochs"]) /
                (CFG["epochs"]-CFG["warmup_epochs"]))
    return .1 + .9*.5*(1 + math.cos(math.pi*fraction))

print("START Fold-3 seed-0: train=4497 validation=1476; test excluded", flush=True)
for epoch in range(start_epoch, CFG["epochs"] + 1):
    if bad_epochs >= CFG["patience"]:
        break
    t0 = time.time()
    model.train()
    for group in opt.param_groups:
        group["lr"] = group["initial_lr"] * lr_factor(epoch)
    order = np.random.permutation(len(train))
    total_loss, seen = 0., 0
    accum = CFG["accumulation"]
    torch.cuda.reset_peak_memory_stats()

    for begin in range(0, len(order), accum):
        batch = order[begin:begin+accum]
        opt.zero_grad(set_to_none=True)
        for j in batch:
            v, audio, available, y = item(train[int(j)], augment=True)
            mixed = False
            if available and random.random() < CFG["mixup_probability"]:
                other_index = random.randrange(len(train))
                v2, audio2, available2, y2 = item(
                    train[other_index], augment=True
                )
                if available2:
                    lam = float(np.random.beta(
                        CFG["mixup_alpha"], CFG["mixup_alpha"]
                    ))
                    v = lam*v + (1.0-lam)*v2
                    audio = lam*audio + (1.0-lam)*audio2
                    mixed = True

            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, aux = model(v, audio, available)
                if mixed:
                    loss = (
                        lam * F.cross_entropy(
                            logits.float(), y,
                            label_smoothing=CFG["label_smoothing"]
                        )
                        + (1.0-lam) * F.cross_entropy(
                            logits.float(), y2,
                            label_smoothing=CFG["label_smoothing"]
                        )
                    )
                    loss = loss + CFG["auxiliary_audio_weight"] * (
                        lam * F.cross_entropy(
                            aux.float(), y,
                            label_smoothing=CFG["label_smoothing"]
                        )
                        + (1.0-lam) * F.cross_entropy(
                            aux.float(), y2,
                            label_smoothing=CFG["label_smoothing"]
                        )
                    )
                else:
                    loss = F.cross_entropy(
                        logits.float(), y,
                        label_smoothing=CFG["label_smoothing"]
                    )
                    if available:
                        loss = loss + CFG["auxiliary_audio_weight"] * \
                               F.cross_entropy(
                                   aux.float(), y,
                                   label_smoothing=CFG["label_smoothing"]
                               )
            need(torch.isfinite(loss).item(), "Nonfinite training loss")
            (loss / len(batch)).backward()
            total_loss += float(loss.detach())
            seen += 1
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), CFG["gradient_clip"], error_if_nonfinite=True
        )
        opt.step()
        if seen % 256 == 0 or seen == len(train):
            elapsed = time.time()-t0
            eta = elapsed/max(seen,1)*(len(train)-seen)/60
            print(
                f"epoch={epoch}/{CFG['epochs']} TRAIN {seen}/{len(train)} "
                f"loss={total_loss/seen:.4f} elapsed_min={elapsed/60:.1f} "
                f"train_remaining_min={eta:.1f}", flush=True
            )

    val, _ = evaluate()
    improved = best is None or rank(val) > rank(best)
    if improved:
        best, best_epoch, bad_epochs = val, epoch, 0
        save_torch(OUT / "best.pt", {
            "identity": identity, "epoch": epoch,
            "metrics": val, "model": model.state_dict(),
        })
    else:
        bad_epochs += 1

    seconds = time.time()-t0
    row = {
        "epoch": epoch, "training_loss": total_loss/seen,
        "validation": val, "best_epoch": best_epoch,
        "bad_epochs": bad_epochs, "seconds": seconds,
        "peak_reserved_GiB": torch.cuda.max_memory_reserved()/2**30,
        "backbone_lr_min": min(
            g["lr"] for g in opt.param_groups
            if g["group_type"] == "backbone"
        ),
        "backbone_lr_max": max(
            g["lr"] for g in opt.param_groups
            if g["group_type"] == "backbone"
        ),
        "new_parameter_lr": max(
            g["lr"] for g in opt.param_groups
            if g["group_type"] == "new"
        ),
    }
    save_torch(OUT / "last.pt", {
        "identity": identity, "epoch": epoch, "model": model.state_dict(),
        "optimizer": opt.state_dict(), "best": best,
        "best_epoch": best_epoch, "bad_epochs": bad_epochs,
        "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
    })
    js(OUT / f"epoch_{epoch:03d}.json", row)
    print(
        f"EPOCH {epoch}/{CFG['epochs']} "
        f"val_UAR={100*val['UAR']:.3f}% val_WA={100*val['WA']:.3f}% "
        f"best={best_epoch} patience={bad_epochs}/{CFG['patience']} "
        f"minutes={seconds/60:.1f} "
        f"remaining_max_h={(CFG['epochs']-epoch)*seconds/3600:.2f}",
        flush=True
    )

need((OUT / "best.pt").exists(), "No best checkpoint")
best_ck = torch.load(OUT / "best.pt", map_location="cpu", weights_only=False)
need(best_ck["identity"] == identity, "Best checkpoint identity mismatch")
model.load_state_dict(best_ck["model"], strict=True)
best_epoch = best_ck["epoch"]
del best_ck
final, probabilities = evaluate()
prediction_path = OUT / "validation_predictions.npz"
tmp = OUT / "validation_predictions.npz.tmp"
with tmp.open("wb") as f:
    np.savez_compressed(
        f, ids=np.array([r["clip_id"] for r in validation]),
        actors=np.array([r["actor_id"] for r in validation]),
        labels=np.array([r["label"] for r in validation]),
        probabilities=probabilities,
        class_order=np.array(CFG["class_order"]),
    )
os.replace(tmp, prediction_path)

summary = {
    "status": "validation_pilot_complete",
    "fold": 3, "seed": CFG["seed"], "best_epoch": best_epoch,
    "validation": final,
    "output_directory": str(OUT),
    "best_checkpoint_sha256": sha(OUT / "best.pt"),
    "validation_predictions_sha256": sha(prediction_path),
    "test_evaluated": False, "additional_folds_started": False,
    "limitations": [
        "Fold-3, single-seed validation run with checkpoint selection.",
        "Cached aligned windows with train-only controlled augmentation.",
        "Official-recipe-inspired layer decay, regularisation and paired AV Mixup.",
        "Adapted AVF reference with auxiliary audio head.",
        "Visual review and audio-video synchronization remain unverified.",
        "Pretraining-data overlap is not certified.",
        "Not directly comparable with pooled five-fold test accuracy."
    ],
}
js(OUT / "summary.json", summary)
print("\n=== COPY SUMMARY START ===")
print(json.dumps(summary, indent=2))
print("=== COPY SUMMARY END ===")
central = ROOT / "CHATGPT_OUTPUTS"
central.mkdir(exist_ok=True)
copy_text = (
    "=== COPY SUMMARY START ===\n"
    + json.dumps(summary, indent=2)
    + "\n=== COPY SUMMARY END ===\n"
)
(central / "latest_summary.txt").write_text(copy_text)
stamp = time.strftime("%Y%m%d_%H%M%S")
(central / f"crema_avf_official_recipe_fold3_v2_{stamp}.txt").write_text(
    copy_text
)
print("LATEST SUMMARY:", central / "latest_summary.txt")
print("FOLD-0 VALIDATION PILOT COMPLETE", flush=True)
