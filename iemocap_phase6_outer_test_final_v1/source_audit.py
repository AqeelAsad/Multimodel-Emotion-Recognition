from pathlib import Path
from datetime import datetime
import ast, hashlib, json

ROOT = Path("/data_sata/Asad/Papers Work/AV_Emotion_Paper1")
OUT = ROOT / "iemocap_phase6_outer_test_final_v1"
CHAT = ROOT / "CHATGPT_OUTPUTS"
RUN = OUT / "run_once.py"
IDENTITY = OUT / "evaluator_identity.json"
SPEC = ROOT / "iemocap_phase6_outer_test_evaluator_no_forward_preflight_v1/hash_bound_evaluator_spec.json"
EXPECTED_SPEC_SHA = "7de30e3b12b975da1a5a1ee95f60dbffdb3090cfd523ccdc9e2738cc256b4ef8"

def need(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def atomic_json(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)

need(RUN.is_file() and IDENTITY.is_file() and SPEC.is_file(), "Evaluator build incomplete")
need(sha256(SPEC) == EXPECTED_SPEC_SHA, "Evaluator spec hash mismatch")
identity = json.loads(IDENTITY.read_text())
need(sha256(RUN) == identity["run_once_sha256"], "Evaluator source changed")
need(identity["evaluator_spec_sha256"] == EXPECTED_SPEC_SHA, "Identity spec mismatch")
spec = json.loads(SPEC.read_text())
need(len(spec["records"]) == 15, "Evaluator spec does not contain 15 records")

source = RUN.read_text()
tree = ast.parse(source, filename=str(RUN))
call_names = []
for node in ast.walk(tree):
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            call_names.append(node.func.id)
        elif isinstance(node.func, ast.Attribute):
            call_names.append(node.func.attr)

for forbidden in ("backward", "step", "zero_grad"):
    need(forbidden not in call_names, f"Forbidden training call found: {forbidden}")
need("Adam" not in source and "AdamW" not in source and "SGD" not in source,
     "Optimizer construction found in evaluator")
need("@torch.no_grad()" in source, "Inference function is not no-grad")
need("FINAL OUTER TEST ALREADY COMPLETE; REFUSING SECOND RUN" in source,
     "Completed-run guard missing")
need("O_EXCL" in source, "Atomic one-time start guard missing")
need("test_tuning\": False" in source, "No-test-tuning declaration missing")
need("seed_probabilities.mean" in source, "Fixed equal-probability ensemble missing")
need(not (OUT / "ONE_TIME_RUN_STARTED.json").exists(),
     "One-time evaluator has already been started")
need(not (OUT / "outer_test_predictions.npz").exists(),
     "Outer-test predictions already exist")
need(not (OUT / "summary.json").exists(), "Outer-test summary already exists")

identity["status"] = "no_forward_source_audit_passed"
identity["source_audit_passed"] = True
identity["source_audit_time"] = datetime.now().astimezone().isoformat()
identity["outer_test_inference_performed"] = False
atomic_json(IDENTITY, identity)

summary = {
    "status": "one_time_outer_test_evaluator_source_audit_passed",
    "dataset": "IEMOCAP",
    "evaluator_spec_sha256": EXPECTED_SPEC_SHA,
    "run_once_sha256": identity["run_once_sha256"],
    "locked_records": 15,
    "training_or_optimizer_calls_found": False,
    "torch_no_grad_verified": True,
    "atomic_one_time_start_guard_verified": True,
    "completed_run_guard_verified": True,
    "fixed_equal_probability_three_seed_ensemble_verified": True,
    "test_tuning_permitted": False,
    "model_forward_performed": False,
    "outer_test_feature_values_read": False,
    "outer_test_probabilities_created": False,
    "outer_test_inference_performed": False,
    "final_evaluator": str(RUN),
    "evaluator_identity": str(IDENTITY),
    "next_step": "Execute run_once.py exactly once on GPU; do not alter source, spec, checkpoints, splits or normalizations.",
}
atomic_json(OUT / "source_audit_summary.json", summary)
text = "=== COPY SUMMARY START ===\n" + json.dumps(summary, indent=2) + "\n=== COPY SUMMARY END ===\n"
(OUT / "source_audit_copy_summary.txt").write_text(text)
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
(CHAT / "iemocap_phase6_outer_test_evaluator_source_audit_latest.txt").write_text(text)
(CHAT / f"iemocap_phase6_outer_test_evaluator_source_audit_{stamp}.txt").write_text(text)
print(text)
print("FINAL EVALUATOR:", RUN)
print("LATEST SUMMARY:", CHAT / "iemocap_phase6_outer_test_evaluator_source_audit_latest.txt")
