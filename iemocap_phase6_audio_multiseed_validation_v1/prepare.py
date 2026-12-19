from pathlib import Path
import json, re, shutil, stat

ROOT = Path("/data_sata/Asad/Papers Work/AV_Emotion_Paper1")
JOB = ROOT / "iemocap_phase6_audio_multiseed_validation_v1"

TEMPLATES = {
    0: (ROOT / "iemocap_phase3_audio_pilot_v1_runner/train.py",
        "iemocap_phase3_audio_pilot_v1"),
    1: (ROOT / "iemocap_phase6_audio_fold1_seed0_v1_runner/train.py",
        "iemocap_phase6_audio_fold1_seed0_v1"),
    2: (ROOT / "iemocap_phase6_audio_fold2_seed0_v1_runner/train.py",
        "iemocap_phase6_audio_fold2_seed0_v1"),
    3: (ROOT / "iemocap_phase6_audio_fold3_seed0_v1_runner/train.py",
        "iemocap_phase6_audio_fold3_seed0_v1"),
    4: (ROOT / "iemocap_phase6_audio_fold4_seed0_v1_runner/train.py",
        "iemocap_phase6_audio_fold4_seed0_v1"),
}

def need(x, message):
    if not x:
        raise RuntimeError(message)

created = []
for seed in (1, 2):
    for fold in range(5):
        source, old_output = TEMPLATES[fold]
        need(source.is_file(), f"Missing verified seed-0 template: {source}")
        text = source.read_text()

        target_output = f"iemocap_phase6_audio_fold{fold}_seed{seed}_v1"
        output_hits = text.count(old_output)
        need(output_hits >= 1,
             f"Template output path not found for fold={fold}: {old_output}")
        text = text.replace(old_output, target_output)

        seed_pattern = re.compile(r'([\"\']seed[\"\']\s*:\s*)0(?=\s*[,}])')
        text, seed_hits = seed_pattern.subn(rf'\g<1>{seed}', text)
        need(seed_hits >= 1,
             f"Seed configuration was not patched for fold={fold} seed={seed}")

        # Cosmetic progress strings only; model behaviour is controlled by CFG.
        text = text.replace("seed-0", f"seed-{seed}")
        text = text.replace("seed=0", f"seed={seed}")

        runner = ROOT / f"{target_output}_runner"
        runner.mkdir(exist_ok=True)
        target = runner / "train.py"
        if target.exists():
            need(target.read_text() == text,
                 f"Existing runner differs; refusing overwrite: {target}")
        else:
            target.write_text(text)

        run = runner / "run.sh"
        run_text = f'''#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec "/home/Asad/miniconda3/envs/phd_research/bin/python" -u train.py
'''
        if run.exists():
            need(run.read_text() == run_text,
                 f"Existing run.sh differs; refusing overwrite: {run}")
        else:
            run.write_text(run_text)
            run.chmod(run.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)

        created.append({
            "seed": seed, "fold": fold,
            "runner": str(runner),
            "output": str(ROOT / target_output),
            "template": str(source),
        })

(JOB / "prepared_jobs.json").write_text(json.dumps(created, indent=2))
print(f"PREPARED/VERIFIED {len(created)} frozen jobs")
for row in created:
    print(f"  seed={row['seed']} fold={row['fold']} -> {row['output']}")
