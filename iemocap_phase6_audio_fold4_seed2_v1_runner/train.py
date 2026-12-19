from pathlib import Path
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

ROOT = Path("/data_sata/Asad/Papers Work/AV_Emotion_Paper1")
FEATURES = ROOT / "iemocap_audio_features_v1"
GATE = ROOT / "iemocap_phase3_audio_feature_gate_v1"
OUT = ROOT / "iemocap_phase6_audio_fold4_seed2_v1"
CHAT = ROOT / "CHATGPT_OUTPUTS"

MID_PATH = FEATURES / "audio_mid.npy"
LATE_PATH = FEATURES / "audio_late.npy"
MASK_PATH = FEATURES / "audio_mask.npy"
SPLIT_PATH = ROOT / "iemocap_face_features_v5/fold_4.npz"
NORM_PATH = ROOT / "iemocap_phase6_audio_seed0_expansion_v1/fold4_train_only_normalization.npz"

EXPECTED_HASHES = {
    "audio_mid.npy":
        "6a4a841da8c524cfb00862acd82e06f81ef30150667ddaf66bada869b03f4420",
    "audio_late.npy":
        "2e8916d8e94ee9616e9fe3d0f155d962e8457a1c66edcffe341d30719419511e",
    "audio_mask.npy":
        "5e10aa6ec333adc5e3243b3a6aa33d772566156194a5c5845ffa05c2dd1ea232",
    "fold_4.npz":
        "d8b20152ac474604ecd0dd00d8ec970696350043bd2d224bc3a1877b57431170",
    "normalization":
        "3735eaf7941d966a6b2fec00d266349325f71dff0dcd89b402bcdc5ff2d72659",
}

BASELINE = {
    "WA": 0.7556160653505786,
    "UAR": 0.7572575740651103,
    "macro_F1": 0.7565540814190616,
    "NLL": 0.7685211693725692,
}

CONFIG = {
    "dataset": "IEMOCAP",
    "fold": 4,
    "seed": 2,
    "epochs": 35,
    "patience": 8,
    "batch_size": 24,
    "learning_rate": 2.0e-4,
    "minimum_lr_ratio": 0.1,
    "warmup_epochs": 3,
    "weight_decay": 1.0e-3,
    "label_smoothing": 0.05,
    "auxiliary_loss_weight": 0.10,
    "gradient_clip": 5.0,
    "model_dimension": 256,
    "transformer_heads": 8,
    "transformer_layers": 2,
    "dropout": 0.15,
    "input_feature_clamp": 12.0,
    "feature_noise_std": 0.01,
    "temporal_feature_mask_probability": 0.05,
    "selection":
        "validation UAR, then WA, then lower NLL",
    "pilot_gate":
        "at least +0.5 percentage points validation UAR",
    "outer_test_inference": False,
}


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(
            lambda: handle.read(8 * 1024 * 1024), b""
        ):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def save_torch(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metrics(labels, probabilities):
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(
        probabilities, dtype=np.float64
    )

    probabilities = np.clip(probabilities, 1e-8, 1.0)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    predictions = probabilities.argmax(axis=1)

    confusion = np.zeros((4, 4), dtype=np.int64)
    for true, predicted in zip(labels, predictions):
        confusion[true, predicted] += 1

    wa = float(np.trace(confusion) / confusion.sum())
    recalls = []
    f1_values = []

    for label in range(4):
        tp = confusion[label, label]
        fn = confusion[label].sum() - tp
        fp = confusion[:, label].sum() - tp

        recall = tp / (tp + fn) if tp + fn else 0.0
        precision = tp / (tp + fp) if tp + fp else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        recalls.append(recall)
        f1_values.append(f1)

    nll = float(
        -np.log(
            probabilities[np.arange(len(labels)), labels]
        ).mean()
    )

    return {
        "n": int(len(labels)),
        "WA": wa,
        "UAR": float(np.mean(recalls)),
        "macro_F1": float(np.mean(f1_values)),
        "NLL": nll,
        "support": confusion.sum(axis=1).tolist(),
        "confusion": confusion.tolist(),
    }


class AudioDataset(Dataset):
    def __init__(self, indices, mid, late, mask, labels, ids):
        self.indices = np.asarray(indices, dtype=np.int64)
        self.mid = mid
        self.late = late
        self.mask = mask
        self.labels = labels
        self.ids = ids

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = int(self.indices[position])

        return {
            "mid": torch.from_numpy(
                np.array(
                    self.mid[index],
                    dtype=np.float32,
                    copy=True
                )
            ),
            "late": torch.from_numpy(
                np.array(
                    self.late[index],
                    dtype=np.float32,
                    copy=True
                )
            ),
            "mask": torch.from_numpy(
                np.array(
                    self.mask[index],
                    dtype=bool,
                    copy=True
                )
            ),
            "label": torch.tensor(
                int(self.labels[index]),
                dtype=torch.long
            ),
            "id": str(self.ids[index]),
        }


class TemporalResidualBlock(nn.Module):
    def __init__(self, dimension, dilation, dropout):
        super().__init__()

        self.norm = nn.LayerNorm(dimension)
        self.depthwise = nn.Conv1d(
            dimension,
            dimension,
            kernel_size=5,
            padding=2 * dilation,
            dilation=dilation,
            groups=dimension,
        )
        self.pointwise = nn.Conv1d(
            dimension, 2 * dimension, kernel_size=1
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        residual = x
        value = self.norm(x)
        value = value.transpose(1, 2)
        value = self.depthwise(value)
        value = self.pointwise(value)
        value, gate = value.chunk(2, dim=1)
        value = value * torch.sigmoid(gate)
        value = value.transpose(1, 2)
        value = self.dropout(value)
        value = value.masked_fill(
            ~mask.unsqueeze(-1), 0.0
        )
        return residual + value


class AttentiveStatisticsPool(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.score = nn.Sequential(
            nn.LayerNorm(dimension),
            nn.Linear(dimension, dimension // 2),
            nn.Tanh(),
            nn.Linear(dimension // 2, 1),
        )

    def forward(self, x, mask):
        score = self.score(x).squeeze(-1)
        score = score.masked_fill(~mask, -1e4)
        weight = torch.softmax(score, dim=1)

        mean = torch.sum(
            weight.unsqueeze(-1) * x, dim=1
        )
        variance = torch.sum(
            weight.unsqueeze(-1)
            * torch.square(x - mean.unsqueeze(1)),
            dim=1
        )
        standard_deviation = torch.sqrt(
            torch.clamp(variance, min=1e-6)
        )

        masked_x = x.masked_fill(
            ~mask.unsqueeze(-1), -1e4
        )
        maximum = masked_x.max(dim=1).values

        return torch.cat(
            [mean, standard_deviation, maximum],
            dim=-1
        )


def masked_mean(x, mask):
    weight = mask.unsqueeze(-1).to(x.dtype)
    denominator = weight.sum(dim=1).clamp_min(1.0)
    return (x * weight).sum(dim=1) / denominator


class DualDepthAudioModel(nn.Module):
    def __init__(self, dimension=256, dropout=0.15):
        super().__init__()

        self.mid_projection = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, dimension),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.late_projection = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Linear(1024, dimension),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.depth_gate = nn.Sequential(
            nn.LayerNorm(3 * dimension),
            nn.Linear(3 * dimension, dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dimension, 1),
        )

        self.position = nn.Parameter(
            torch.zeros(1, 200, dimension)
        )
        nn.init.trunc_normal_(self.position, std=0.02)

        self.temporal_blocks = nn.ModuleList([
            TemporalResidualBlock(
                dimension, dilation=1, dropout=dropout
            ),
            TemporalResidualBlock(
                dimension, dilation=2, dropout=dropout
            ),
            TemporalResidualBlock(
                dimension, dilation=4, dropout=dropout
            ),
        ])

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dimension,
            nhead=8,
            dim_feedforward=3 * dimension,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2,
            norm=nn.LayerNorm(dimension),
        )

        self.pool = AttentiveStatisticsPool(dimension)

        self.classifier = nn.Sequential(
            nn.LayerNorm(3 * dimension),
            nn.Linear(3 * dimension, dimension),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dimension, 4),
        )

        self.mid_auxiliary = nn.Sequential(
            nn.LayerNorm(dimension),
            nn.Linear(dimension, 4),
        )
        self.late_auxiliary = nn.Sequential(
            nn.LayerNorm(dimension),
            nn.Linear(dimension, 4),
        )

    def forward(self, mid, late, mask):
        mid_projected = self.mid_projection(mid)
        late_projected = self.late_projection(late)

        gate_input = torch.cat(
            [
                mid_projected,
                late_projected,
                torch.abs(
                    late_projected - mid_projected
                ),
            ],
            dim=-1,
        )
        gate = torch.sigmoid(
            self.depth_gate(gate_input)
        )

        fused = (
            gate * late_projected
            + (1.0 - gate) * mid_projected
        )
        fused = fused + self.position[:, :fused.shape[1]]
        fused = fused.masked_fill(
            ~mask.unsqueeze(-1), 0.0
        )

        for block in self.temporal_blocks:
            fused = block(fused, mask)

        fused = self.transformer(
            fused,
            src_key_padding_mask=~mask
        )
        fused = fused.masked_fill(
            ~mask.unsqueeze(-1), 0.0
        )

        pooled = self.pool(fused, mask)
        logits = self.classifier(pooled)

        mid_logits = self.mid_auxiliary(
            masked_mean(mid_projected, mask)
        )
        late_logits = self.late_auxiliary(
            masked_mean(late_projected, mask)
        )

        return logits, mid_logits, late_logits, gate


def augment_features(mid, late, mask, noise_std, mask_probability):
    if noise_std > 0:
        mid = mid + torch.randn_like(mid) * noise_std
        late = late + torch.randn_like(late) * noise_std

    if mask_probability > 0:
        temporal_drop = (
            torch.rand(
                mask.shape,
                device=mask.device
            ) < mask_probability
        ) & mask

        mid = mid.masked_fill(
            temporal_drop.unsqueeze(-1), 0.0
        )
        late = late.masked_fill(
            temporal_drop.unsqueeze(-1), 0.0
        )

    return mid, late


def normalize_features(
    mid, late, mask,
    mid_mean, mid_std,
    late_mean, late_std,
    clamp_value
):
    mid = (mid - mid_mean) / mid_std
    late = (late - late_mean) / late_std

    mid = torch.clamp(
        mid, -clamp_value, clamp_value
    )
    late = torch.clamp(
        late, -clamp_value, clamp_value
    )

    mid = mid.masked_fill(
        ~mask.unsqueeze(-1), 0.0
    )
    late = late.masked_fill(
        ~mask.unsqueeze(-1), 0.0
    )

    return mid, late


def make_loader(dataset, shuffle, epoch=0):
    generator = torch.Generator()
    generator.manual_seed(CONFIG["seed"] + epoch * 1009)

    return DataLoader(
        dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=shuffle,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        generator=generator,
        drop_last=False,
    )


@torch.no_grad()
def evaluate(
    model, loader, device,
    mid_mean, mid_std,
    late_mean, late_std
):
    model.eval()

    all_ids = []
    all_labels = []
    all_probabilities = []
    gate_sum = 0.0
    gate_count = 0

    for batch in loader:
        mid = batch["mid"].to(
            device, non_blocking=True
        )
        late = batch["late"].to(
            device, non_blocking=True
        )
        mask = batch["mask"].to(
            device, non_blocking=True
        )
        labels = batch["label"].to(
            device, non_blocking=True
        )

        mid, late = normalize_features(
            mid, late, mask,
            mid_mean, mid_std,
            late_mean, late_std,
            CONFIG["input_feature_clamp"]
        )

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            logits, _, _, gate = model(
                mid, late, mask
            )

        probabilities = torch.softmax(
            logits.float(), dim=-1
        )

        gate_mask = mask.unsqueeze(-1)
        gate_sum += float(
            gate.masked_select(gate_mask).sum().item()
        )
        gate_count += int(gate_mask.sum().item())

        all_ids.extend(batch["id"])
        all_labels.append(labels.cpu().numpy())
        all_probabilities.append(
            probabilities.cpu().numpy()
        )

    labels = np.concatenate(all_labels)
    probabilities = np.concatenate(all_probabilities)

    result = compute_metrics(labels, probabilities)
    result["mean_late_layer_gate"] = (
        gate_sum / gate_count
    )

    return all_ids, labels, probabilities, result


for path in (
    MID_PATH, LATE_PATH, MASK_PATH,
    SPLIT_PATH, NORM_PATH
):
    need(path.is_file(), f"Missing required file: {path}")

need(sha256(MID_PATH) == EXPECTED_HASHES["audio_mid.npy"],
     "audio_mid hash mismatch")
need(sha256(LATE_PATH) == EXPECTED_HASHES["audio_late.npy"],
     "audio_late hash mismatch")
need(sha256(MASK_PATH) == EXPECTED_HASHES["audio_mask.npy"],
     "audio_mask hash mismatch")
need(sha256(SPLIT_PATH) == EXPECTED_HASHES["fold_4.npz"],
     "fold-4 split hash mismatch")
need(sha256(NORM_PATH) == EXPECTED_HASHES["normalization"],
     "training-only normalization hash mismatch")

OUT.mkdir(exist_ok=True)
CHAT.mkdir(exist_ok=True)

lock_handle = (OUT / ".lock").open("a")
try:
    fcntl.flock(
        lock_handle,
        fcntl.LOCK_EX | fcntl.LOCK_NB
    )
except BlockingIOError:
    raise RuntimeError(
        "Another pilot process is already active"
    )

script_path = Path(__file__).resolve()
identity = {
    "config": CONFIG,
    "source_sha256": EXPECTED_HASHES,
    "training_script_sha256": sha256(script_path),
    "baseline_reference": BASELINE,
}

identity_path = OUT / "identity.json"

if identity_path.exists():
    need(
        json.loads(identity_path.read_text()) == identity,
        "Existing pilot identity differs"
    )
else:
    save_json(identity_path, identity)

if (OUT / "summary.json").exists():
    summary = json.loads(
        (OUT / "summary.json").read_text()
    )
    print("PILOT ALREADY COMPLETE")
    print("=== COPY SUMMARY START ===")
    print(json.dumps(summary, indent=2))
    print("=== COPY SUMMARY END ===")
    raise SystemExit(0)

need(torch.cuda.is_available(), "CUDA GPU unavailable")

seed_everything(CONFIG["seed"])
device = torch.device("cuda")

print("GPU:", torch.cuda.get_device_name(0), flush=True)
print("CONFIG:", json.dumps(CONFIG, indent=2), flush=True)

mid = np.load(
    MID_PATH, allow_pickle=False, mmap_mode="r"
)
late = np.load(
    LATE_PATH, allow_pickle=False, mmap_mode="r"
)
audio_mask = np.load(
    MASK_PATH, allow_pickle=False, mmap_mode="r"
)

with np.load(SPLIT_PATH, allow_pickle=False) as z:
    train_indices = np.asarray(
        z["train"], dtype=np.int64
    )
    validation_indices = np.asarray(
        z["validation"], dtype=np.int64
    )
    utterance_ids = np.asarray(
        z["utterance_ids"]
    ).astype(str)
    labels = np.asarray(
        z["labels"], dtype=np.int64
    )

# Test indices are deliberately not loaded.
need(len(train_indices) == 3199,
     "Unexpected training size")
need(len(validation_indices) == 1083,
     "Unexpected validation size")
need(set(train_indices).isdisjoint(validation_indices),
     "Train/validation overlap")

with np.load(NORM_PATH, allow_pickle=False) as z:
    mid_mean_np = np.asarray(
        z["mid_mean"], dtype=np.float32
    )
    mid_std_np = np.asarray(
        z["mid_std"], dtype=np.float32
    )
    late_mean_np = np.asarray(
        z["late_mean"], dtype=np.float32
    )
    late_std_np = np.asarray(
        z["late_std"], dtype=np.float32
    )
    normalization_training_count = int(
        z["training_utterances"]
    )

need(normalization_training_count == len(train_indices),
     "Normalization training count mismatch")

mid_mean = torch.from_numpy(
    mid_mean_np
).to(device).view(1, 1, -1)
mid_std = torch.from_numpy(
    mid_std_np
).to(device).view(1, 1, -1)
late_mean = torch.from_numpy(
    late_mean_np
).to(device).view(1, 1, -1)
late_std = torch.from_numpy(
    late_std_np
).to(device).view(1, 1, -1)

train_dataset = AudioDataset(
    train_indices, mid, late,
    audio_mask, labels, utterance_ids
)
validation_dataset = AudioDataset(
    validation_indices, mid, late,
    audio_mask, labels, utterance_ids
)

validation_loader = make_loader(
    validation_dataset, shuffle=False
)

class_counts = np.bincount(
    labels[train_indices], minlength=4
).astype(np.float64)

class_weights = (
    len(train_indices) / (4.0 * class_counts)
)
class_weights /= class_weights.mean()

class_weights_tensor = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=device
)

model = DualDepthAudioModel(
    dimension=CONFIG["model_dimension"],
    dropout=CONFIG["dropout"],
).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=CONFIG["learning_rate"],
    weight_decay=CONFIG["weight_decay"],
    betas=(0.9, 0.98),
)

start_epoch = 1
best_metrics = None
best_epoch = 0
bad_epochs = 0

last_path = OUT / "last.pt"

if last_path.exists():
    checkpoint = torch.load(
        last_path,
        map_location="cpu",
        weights_only=False
    )
    need(
        checkpoint["identity"] == identity,
        "Resume checkpoint identity mismatch"
    )

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    start_epoch = int(checkpoint["epoch"]) + 1
    best_metrics = checkpoint["best_metrics"]
    best_epoch = int(checkpoint["best_epoch"])
    bad_epochs = int(checkpoint["bad_epochs"])

    random.setstate(checkpoint["python_rng"])
    np.random.set_state(checkpoint["numpy_rng"])
    torch.set_rng_state(checkpoint["torch_rng"])

    if checkpoint.get("cuda_rng") is not None:
        torch.cuda.set_rng_state_all(
            checkpoint["cuda_rng"]
        )

    print(
        f"RESUME next_epoch={start_epoch} "
        f"best_epoch={best_epoch}",
        flush=True
    )

criterion = nn.CrossEntropyLoss(
    weight=class_weights_tensor,
    label_smoothing=CONFIG["label_smoothing"],
)

def selection_key(value):
    return (
        value["UAR"],
        value["WA"],
        -value["NLL"],
    )

for epoch in range(
    start_epoch, CONFIG["epochs"] + 1
):
    if bad_epochs >= CONFIG["patience"]:
        print("EARLY STOPPING", flush=True)
        break

    if epoch <= CONFIG["warmup_epochs"]:
        factor = epoch / CONFIG["warmup_epochs"]
    else:
        progress = (
            (epoch - CONFIG["warmup_epochs"])
            / (
                CONFIG["epochs"]
                - CONFIG["warmup_epochs"]
            )
        )
        cosine = 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )
        factor = (
            CONFIG["minimum_lr_ratio"]
            + (1.0 - CONFIG["minimum_lr_ratio"])
            * cosine
        )

    current_lr = CONFIG["learning_rate"] * factor
    for group in optimizer.param_groups:
        group["lr"] = current_lr

    train_loader = make_loader(
        train_dataset, shuffle=True, epoch=epoch
    )

    model.train()
    epoch_started = time.time()
    running_loss = 0.0
    seen = 0

    for step, batch in enumerate(train_loader, 1):
        mid_batch = batch["mid"].to(
            device, non_blocking=True
        )
        late_batch = batch["late"].to(
            device, non_blocking=True
        )
        mask_batch = batch["mask"].to(
            device, non_blocking=True
        )
        label_batch = batch["label"].to(
            device, non_blocking=True
        )

        mid_batch, late_batch = normalize_features(
            mid_batch, late_batch, mask_batch,
            mid_mean, mid_std,
            late_mean, late_std,
            CONFIG["input_feature_clamp"]
        )

        mid_batch, late_batch = augment_features(
            mid_batch,
            late_batch,
            mask_batch,
            CONFIG["feature_noise_std"],
            CONFIG[
                "temporal_feature_mask_probability"
            ],
        )

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
        ):
            logits, mid_logits, late_logits, _ = model(
                mid_batch,
                late_batch,
                mask_batch
            )

            main_loss = criterion(
                logits, label_batch
            )
            auxiliary_loss = (
                criterion(mid_logits, label_batch)
                + criterion(late_logits, label_batch)
            ) / 2.0

            loss = (
                main_loss
                + CONFIG["auxiliary_loss_weight"]
                * auxiliary_loss
            )

        loss.backward()

        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            CONFIG["gradient_clip"]
        )

        need(
            torch.isfinite(gradient_norm).item(),
            "Nonfinite gradient norm"
        )

        optimizer.step()

        batch_size = len(label_batch)
        running_loss += float(loss.item()) * batch_size
        seen += batch_size

        if step % 25 == 0 or seen == len(train_dataset):
            elapsed = time.time() - epoch_started
            remaining = (
                elapsed / seen
                * (len(train_dataset) - seen)
                / 60
            )
            print(
                f"epoch={epoch}/{CONFIG['epochs']} "
                f"TRAIN {seen}/{len(train_dataset)} "
                f"loss={running_loss/seen:.4f} "
                f"lr={current_lr:.2e} "
                f"remaining_min={remaining:.1f}",
                flush=True
            )

    (
        validation_ids,
        validation_labels,
        validation_probabilities,
        validation_metrics,
    ) = evaluate(
        model,
        validation_loader,
        device,
        mid_mean,
        mid_std,
        late_mean,
        late_std,
    )

    improved = (
        best_metrics is None
        or selection_key(validation_metrics)
        > selection_key(best_metrics)
    )

    if improved:
        best_metrics = validation_metrics
        best_epoch = epoch
        bad_epochs = 0

        save_torch(
            OUT / "best.pt",
            {
                "identity": identity,
                "epoch": epoch,
                "model": model.state_dict(),
                "validation_metrics":
                    validation_metrics,
            }
        )
    else:
        bad_epochs += 1

    epoch_record = {
        "epoch": epoch,
        "training_loss": running_loss / seen,
        "learning_rate": current_lr,
        "validation": validation_metrics,
        "best_epoch": best_epoch,
        "bad_epochs": bad_epochs,
        "seconds": time.time() - epoch_started,
    }
    save_json(
        OUT / f"epoch_{epoch:03d}.json",
        epoch_record
    )

    save_torch(
        last_path,
        {
            "identity": identity,
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_metrics": best_metrics,
            "best_epoch": best_epoch,
            "bad_epochs": bad_epochs,
            "python_rng": random.getstate(),
            "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng":
                torch.cuda.get_rng_state_all(),
        }
    )

    print(
        f"EPOCH {epoch}/{CONFIG['epochs']} "
        f"val_UAR={100*validation_metrics['UAR']:.3f}% "
        f"val_WA={100*validation_metrics['WA']:.3f}% "
        f"val_F1={100*validation_metrics['macro_F1']:.3f}% "
        f"val_NLL={validation_metrics['NLL']:.4f} "
        f"best={best_epoch} "
        f"patience={bad_epochs}/{CONFIG['patience']}",
        flush=True
    )

need((OUT / "best.pt").is_file(),
     "Best checkpoint missing")

best_checkpoint = torch.load(
    OUT / "best.pt",
    map_location="cpu",
    weights_only=False
)
model.load_state_dict(best_checkpoint["model"])

(
    validation_ids,
    validation_labels,
    validation_probabilities,
    final_metrics,
) = evaluate(
    model,
    validation_loader,
    device,
    mid_mean,
    mid_std,
    late_mean,
    late_std,
)

prediction_path = OUT / "validation_predictions.npz"
temporary_prediction = OUT / "validation_predictions.npz.tmp"

with temporary_prediction.open("wb") as handle:
    np.savez_compressed(
        handle,
        ids=np.asarray(validation_ids),
        labels=validation_labels.astype(np.int64),
        probabilities=validation_probabilities.astype(
            np.float32
        ),
        class_order=np.arange(4, dtype=np.int64),
    )

temporary_prediction.replace(prediction_path)

difference_pp = {
    metric: 100.0 * (
        final_metrics[metric] - BASELINE[metric]
    )
    for metric in ("WA", "UAR", "macro_F1")
}

pilot_passed = difference_pp["UAR"] >= 0.5

summary = {
    "status": "validation_audio_upgrade_pilot_complete",
    "dataset": "IEMOCAP",
    "fold": 4,
    "seed": 2,
    "model":
        "Dual-depth reliability-ready temporal SSL audio encoder",
    "best_epoch": int(best_checkpoint["epoch"]),
    "validation": final_metrics,
    "frozen_reference": BASELINE,
    "difference_percentage_points": difference_pp,
    "minimum_required_UAR_gain_pp": 0.5,
    "pilot_gate_passed": bool(pilot_passed),
    "feature_source_sha256": EXPECTED_HASHES,
    "best_checkpoint_sha256":
        sha256(OUT / "best.pt"),
    "validation_predictions_sha256":
        sha256(prediction_path),
    "selection_partition": "validation only",
    "normalization":
        "Fold-4 training frames only",
    "outer_test_indices_loaded": False,
    "outer_test_predictions_read": False,
    "outer_test_inference_performed": False,
    "additional_folds_started": False,
    "next_step": (
        "If the +0.5 pp UAR gate passes, freeze this audio "
        "architecture and proceed to the temporal-AU fusion pilot. "
        "If it fails, stop expansion and diagnose validation errors "
        "without using outer-test results."
    ),
}

save_json(OUT / "summary.json", summary)

text = (
    "=== COPY SUMMARY START ===\n"
    + json.dumps(summary, indent=2)
    + "\n=== COPY SUMMARY END ===\n"
)

(OUT / "copy_summary.txt").write_text(text)

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
(CHAT / "iemocap_phase3_audio_pilot_v1_latest.txt").write_text(
    text
)
(CHAT / f"iemocap_phase3_audio_pilot_v1_{stamp}.txt").write_text(
    text
)

print(text)
print("BEST CHECKPOINT:", OUT / "best.pt")
print("LATEST SUMMARY:",
      CHAT / "iemocap_phase3_audio_pilot_v1_latest.txt")
