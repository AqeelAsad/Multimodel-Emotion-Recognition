#!/usr/bin/env python3
"""Verify exported checkpoint bytes against checkpoint_manifest.json."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import tarfile

def digest(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
        h.update(chunk)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--archives", type=Path, required=True,
                   help="Directory containing the exported .tar files")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    records = json.loads(args.manifest.read_text())
    expected = {r["path"]: r for r in records}
    if len(expected) != len(records) or not expected:
        raise ValueError("Empty inventory or duplicate paths")
    if any(not re.fullmatch(r"[0-9a-f]{64}", r["sha256"]) for r in records):
        raise ValueError("Invalid SHA-256 in inventory")
    seen = {}
    errors = []
    archives = sorted(args.archives.glob("*.tar"))
    if not archives:
        raise SystemExit("No .tar archives found")
    for archive in archives:
        print("Checking", archive.name, flush=True)
        with tarfile.open(archive, "r|*") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                name = member.name.removeprefix("./").lstrip("/")
                matches = [k for k in expected if name == k or name.endswith("/" + k)]
                if not matches:
                    continue
                if len(matches) != 1 or matches[0] in seen:
                    errors.append("Ambiguous or duplicate member: " + name)
                    continue
                key = matches[0]
                with tar.extractfile(member) as stream:
                    actual = digest(stream)
                rec = expected[key]
                ok = member.size == rec["bytes"] and actual == rec["sha256"]
                seen[key] = {"archive": archive.name, "bytes": member.size,
                             "sha256": actual, "matches_manifest": ok}
                if not ok:
                    errors.append("Size or hash mismatch: " + key)
    for key in expected.keys() - seen.keys():
        errors.append("Missing: " + key)
    report = {"expected": len(expected), "found": len(seen),
              "all_match": not errors, "errors": errors, "files": seen}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("Found", len(seen), "of", len(expected), "| all_match:", not errors)
    print("Report:", args.output)
    raise SystemExit(1 if errors else 0)

if __name__ == "__main__":
    main()
