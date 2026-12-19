from pathlib import Path
from datetime import datetime
import hashlib
import json
import math
import re
import sys

import numpy as np

ROOT = Path("/data_sata/Asad/Papers Work/AV_Emotion_Paper1")
FINAL_NPZ = ROOT / "iemocap_phase6_outer_test_final_v1/outer_test_predictions.npz"
BASELINE_ROOT = ROOT / "iemocap_improve_v2"
EXPECTED_FINAL_SHA = (
    "38dd571fa465cc3d287e877dc37cf77eae964fc238d63da1b1671099faba6e64"
)
N_BOOT = 10000
BOOT_SEED = 20261126
CLASS_NAMES = ["angry", "happy_excited", "neutral", "sad"]
EXPECTED_N = 5523


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def as_ids(a):
    return np.asarray(a).astype(str).reshape(-1)


def check_probs(p, n, name):
    p = np.asarray(p, dtype=np.float64)
    need(p.shape == (n, 4), f"{name}: expected probability shape ({n}, 4), got {p.shape}")
    need(np.isfinite(p).all(), f"{name}: non-finite probability values")
    need((p >= 0).all(), f"{name}: negative probability values")
    need(np.allclose(p.sum(axis=1), 1.0, atol=2e-4),
         f"{name}: rows do not sum to one; refusing to guess whether values are logits")
    return p


def metric_bundle(y, p):
    y = np.asarray(y, dtype=np.int64)
    p = check_probs(p, len(y), "metric input")
    pred = p.argmax(axis=1)
    cm = np.zeros((4, 4), dtype=np.int64)
    np.add.at(cm, (y, pred), 1)

    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    tp = np.diag(cm).astype(float)
    recall = np.divide(tp, support, out=np.zeros(4), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros(4), where=predicted > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(4), where=(precision + recall) > 0)

    onehot = np.eye(4, dtype=float)[y]
    nll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)).mean()
    brier = np.square(p - onehot).sum(axis=1).mean()

    confidence = p.max(axis=1)
    correct = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    for j in range(15):
        take = ((confidence >= edges[j]) &
                (confidence < edges[j + 1] if j < 14 else confidence <= edges[j + 1]))
        if take.any():
            ece += take.mean() * abs(correct[take].mean() - confidence[take].mean())

    return {
        "n": int(len(y)),
        "WA": float((pred == y).mean()),
        "UAR": float(recall.mean()),
        "macro_F1": float(f1.mean()),
        "NLL": float(nll),
        "Brier": float(brier),
        "ECE_15": float(ece),
        "class_support": support.tolist(),
        "class_precision": precision.tolist(),
        "class_recall": recall.tolist(),
        "class_F1": f1.tolist(),
        "confusion": cm.tolist(),
    }


def identify_keys(z):
    keys = set(z.files)

    id_key = next((k for k in ("test_ids", "ids", "utterance_ids") if k in keys), None)
    label_key = next((k for k in ("test_labels", "labels", "y_true") if k in keys), None)

    prob_key = next((k for k in (
        "probabilities_ensemble", "ensemble_probabilities",
        "test_probs", "probabilities", "probs", "oof_probabilities"
    ) if k in keys), None)

    # Prefer explicit test arrays if the file also contains validation arrays.
    if {"test_ids", "test_labels", "test_probs"}.issubset(keys):
        id_key, label_key, prob_key = "test_ids", "test_labels", "test_probs"

    if not (id_key and label_key and prob_key):
        return None

    ids = as_ids(z[id_key])
    labels = np.asarray(z[label_key], dtype=np.int64).reshape(-1)
    probs = np.asarray(z[prob_key])
    if probs.shape != (len(ids), 4) or len(labels) != len(ids):
        return None

    return ids, labels, probs, (id_key, label_key, prob_key)


def load_baseline():
    # Frozen comparison target: audio_residual, three seeds, five test folds.
    # warm_av and warm_noaux are deliberately excluded.
    fold_predictions = {}
    source_files = []
    inspected = []

    for fold in range(5):
        seed_data = {}
        for seed in range(3):
            path = (
                BASELINE_ROOT / f"fold_{fold}" /
                f"audio_residual_seed{seed}" / "test_predictions.npz"
            )
            need(path.is_file(), f"Missing frozen baseline prediction: {path}")

            with np.load(path, allow_pickle=False) as z:
                parsed = identify_keys(z)
                need(parsed is not None,
                     f"Could not identify test IDs/labels/probabilities in {path}")
                ids, labels, probs, keys = parsed

            probs = check_probs(probs, len(ids), str(path))
            need(len(set(ids.tolist())) == len(ids),
                 f"Duplicate IDs inside baseline file: {path}")
            need(np.isin(labels, np.arange(4)).all(),
                 f"Baseline labels outside four-class range: {path}")

            seed_data[seed] = {
                uid: (int(labels[i]), probs[i])
                for i, uid in enumerate(ids)
            }
            source_files.append({
                "path": str(path),
                "sha256": sha256(path),
                "seed": seed,
                "fold": fold,
                "keys": list(keys),
                "rows": int(len(ids)),
            })
            inspected.append({
                "path": str(path),
                "rows": int(len(ids)),
                "keys": list(keys),
            })

        reference_ids = set(seed_data[0])
        need(reference_ids, f"Fold {fold}: seed-0 baseline file is empty")
        for seed in (1, 2):
            need(set(seed_data[seed]) == reference_ids,
                 f"Fold {fold}: baseline test IDs differ across seeds")
            for uid in reference_ids:
                need(seed_data[seed][uid][0] == seed_data[0][uid][0],
                     f"Fold {fold}: labels differ across seeds for {uid}")

        fold_predictions[fold] = {}
        for uid in reference_ids:
            averaged = np.mean(
                [seed_data[s][uid][1] for s in (0, 1, 2)],
                axis=0,
                dtype=np.float64,
            )
            fold_predictions[fold][uid] = (seed_data[0][uid][0], averaged)

    by_id = {}
    for fold in range(5):
        for uid, value in fold_predictions[fold].items():
            need(uid not in by_id,
                 f"Baseline ID occurs in more than one test fold: {uid}")
            by_id[uid] = value

    need(len(by_id) == EXPECTED_N,
         f"Three-seed audio-residual baseline covers {len(by_id)} IDs; "
         f"expected {EXPECTED_N}")
    return by_id, source_files, inspected

def session_from_id(uid):
    m = re.match(r"^(Ses\d{2})", uid)
    need(m is not None, f"Unexpected IEMOCAP utterance ID: {uid}")
    return m.group(1)


def dialogue_from_id(uid):
    parts = uid.split("_")
    need(len(parts) >= 3, f"Cannot derive dialogue cluster from ID: {uid}")
    return "_".join(parts[:-1])


def exact_mcnemar(correct_a, correct_b):
    # b = model A only correct; c = model B only correct.
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(correct_b & ~correct_a))
    n = b + c
    if n == 0:
        return {"model_A_only_correct": b, "model_B_only_correct": c,
                "discordant": 0, "two_sided_p": 1.0}
    lower = min(b, c)
    tail = sum(math.comb(n, k) for k in range(lower + 1)) / (2 ** n)
    return {
        "model_A_only_correct": b,
        "model_B_only_correct": c,
        "discordant": n,
        "two_sided_p": float(min(1.0, 2.0 * tail)),
        "note": "Utterance-level exact McNemar is descriptive; it does not account for dialogue clustering."
    }


def main():
    need(FINAL_NPZ.is_file(), f"Locked prediction file missing: {FINAL_NPZ}")
    final_hash = sha256(FINAL_NPZ)
    need(final_hash == EXPECTED_FINAL_SHA,
         f"Locked prediction SHA mismatch: got {final_hash}")

    with np.load(FINAL_NPZ, allow_pickle=False) as z:
        required = {"ids", "labels", "probabilities_ensemble"}
        need(required.issubset(set(z.files)),
             f"Expected keys {sorted(required)}; found {z.files}")
        ids = as_ids(z["ids"])
        y = np.asarray(z["labels"], dtype=np.int64).reshape(-1)
        p_final = check_probs(z["probabilities_ensemble"], len(ids), "final model")
        available_keys = list(z.files)

    need(len(ids) == EXPECTED_N and len(y) == EXPECTED_N,
         f"Final archive population mismatch: ids={len(ids)}, labels={len(y)}")
    need(len(set(ids.tolist())) == EXPECTED_N, "Final archive contains duplicate IDs")
    need(np.isin(y, np.arange(4)).all(), "Labels outside the four-class range")

    baseline_map, baseline_sources, baseline_candidates = load_baseline()
    need(set(baseline_map) == set(ids.tolist()),
         "Baseline and final prediction ID sets differ")

    p_base = np.empty_like(p_final)
    y_base = np.empty_like(y)
    for i, uid in enumerate(ids):
        y_base[i], p_base[i] = baseline_map[uid]
    need(np.array_equal(y_base, y),
         "Baseline labels do not match the locked final labels by utterance ID")

    sessions = np.asarray([session_from_id(x) for x in ids])
    dialogues = np.asarray([dialogue_from_id(x) for x in ids])

    final_metrics = metric_bundle(y, p_final)
    baseline_metrics = metric_bundle(y, p_base)

    per_session = {}
    for session in sorted(set(sessions)):
        ix = np.flatnonzero(sessions == session)
        per_session[session] = {
            "n": int(len(ix)),
            "final": metric_bundle(y[ix], p_final[ix]),
            "baseline": metric_bundle(y[ix], p_base[ix]),
        }

    # Paired bootstrap: resample dialogue clusters with replacement within
    # each held-out session, preserving pairing between the two systems.
    rng = np.random.default_rng(BOOT_SEED)
    session_dialogues = {
        s: sorted(set(dialogues[sessions == s].tolist()))
        for s in sorted(set(sessions))
    }
    dialogue_rows = {
        d: np.flatnonzero(dialogues == d)
        for d in sorted(set(dialogues))
    }
    boot_metrics = {k: np.empty(N_BOOT, dtype=np.float64)
                    for k in ("WA", "UAR", "macro_F1", "NLL", "Brier", "ECE_15")}

    for b in range(N_BOOT):
        pieces = []
        for s, groups in session_dialogues.items():
            draws = rng.choice(groups, size=len(groups), replace=True)
            pieces.extend(dialogue_rows[d] for d in draws)
        ix = np.concatenate(pieces)
        ma = metric_bundle(y[ix], p_final[ix])
        mb = metric_bundle(y[ix], p_base[ix])
        for key in boot_metrics:
            scale = 100.0 if key in ("WA", "UAR", "macro_F1") else 1.0
            boot_metrics[key][b] = (ma[key] - mb[key]) * scale

    differences = {}
    for key, vals in boot_metrics.items():
        differences[key] = {
            "observed_final_minus_baseline": (
                (final_metrics[key] - baseline_metrics[key]) *
                (100.0 if key in ("WA", "UAR", "macro_F1") else 1.0)
            ),
            "paired_dialogue_cluster_bootstrap_95_CI": [
                float(np.percentile(vals, 2.5)),
                float(np.percentile(vals, 97.5)),
            ],
            "bootstrap_probability_final_better": float(np.mean(vals > 0)),
            "difference_unit": "percentage points" if key in ("WA", "UAR", "macro_F1") else "absolute",
        }

    pred_final = p_final.argmax(axis=1) == y
    pred_base = p_base.argmax(axis=1) == y

    report = {
        "status": "iemocap_analysis_only_complete",
        "dataset": "IEMOCAP",
        "n": EXPECTED_N,
        "class_order": CLASS_NAMES,
        "final_prediction_file": str(FINAL_NPZ),
        "final_prediction_sha256_verified": final_hash,
        "final_npz_keys": available_keys,
        "baseline_sources": baseline_sources,
        "metrics": {
            "final_locked_model": final_metrics,
            "frozen_audio_baseline": baseline_metrics,
            "final_minus_baseline_with_paired_cluster_CI": differences,
        },
        "paired_correctness": exact_mcnemar(pred_final, pred_base),
        "per_session": per_session,
        "cluster_method": {
            "unit": "dialogue",
            "resampling": "dialogues sampled with replacement within each held-out session",
            "replicates": N_BOOT,
            "seed": BOOT_SEED,
            "pairing": "same sampled utterance rows used for final model and baseline",
            "limitation": "This quantifies dialogue-level variation conditional on the five observed sessions; it does not estimate variation over new sessions."
        },
        "test_tuning_performed": False,
        "training_or_model_forward_performed": False,
        "outer_test_inference_repeated": False,
        "baseline_candidate_files": baseline_candidates,
    }

    out_root = ROOT / "iemocap_phase6_analysis_only_v1"
    out_root.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = out_root / stamp
    out_dir.mkdir(exist_ok=False)

    json_path = out_dir / "analysis_report.json"
    txt_path = out_dir / "analysis_report.txt"
    json_path.write_text(json.dumps(report, indent=2) + "\n")

    lines = [
        "=== IEMOCAP ANALYSIS-ONLY REPORT ===",
        f"Population: {EXPECTED_N}",
        f"Final prediction SHA-256 verified: {final_hash}",
        "",
        "METRICS",
    ]
    for label, m in (("Final locked model", final_metrics),
                     ("Frozen audio baseline", baseline_metrics)):
        lines.append(
            f"{label}: WA={m['WA']*100:.4f}% "
            f"UAR={m['UAR']*100:.4f}% "
            f"Macro-F1={m['macro_F1']*100:.4f}% "
            f"NLL={m['NLL']:.6f} Brier={m['Brier']:.6f} "
            f"ECE-15={m['ECE_15']:.6f}"
        )
    lines += ["", "FINAL MINUS BASELINE"]
    for key, d in differences.items():
        lo, hi = d["paired_dialogue_cluster_bootstrap_95_CI"]
        lines.append(
            f"{key}: observed={d['observed_final_minus_baseline']:.6f} "
            f"95% CI=[{lo:.6f}, {hi:.6f}] "
            f"P(diff>0)={d['bootstrap_probability_final_better']:.4f} "
            f"({d['difference_unit']})"
        )
    lines += [
        "",
        "PAIRED CORRECTNESS",
        json.dumps(report["paired_correctness"], indent=2),
        "",
        "PER SESSION",
    ]
    for session, d in per_session.items():
        a, b = d["final"], d["baseline"]
        lines.append(
            f"{session} n={d['n']}: "
            f"final WA/UAR/F1={a['WA']*100:.3f}/{a['UAR']*100:.3f}/{a['macro_F1']*100:.3f}% ; "
            f"baseline={b['WA']*100:.3f}/{b['UAR']*100:.3f}/{b['macro_F1']*100:.3f}%"
        )
    lines += [
        "",
        "CLASS-WISE FINAL MODEL",
        "class | support | precision | recall | F1",
    ]
    for i, name in enumerate(CLASS_NAMES):
        lines.append(
            f"{name} | {final_metrics['class_support'][i]} | "
            f"{final_metrics['class_precision'][i]*100:.3f}% | "
            f"{final_metrics['class_recall'][i]*100:.3f}% | "
            f"{final_metrics['class_F1'][i]*100:.3f}%"
        )
    lines += [
        "",
        "No model forward, training, test tuning, or repeat outer-test inference was performed.",
        f"JSON: {json_path}",
        f"TXT: {txt_path}",
    ]
    txt_path.write_text("\n".join(lines) + "\n")
    print(txt_path.read_text())


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        sys.exit(1)
