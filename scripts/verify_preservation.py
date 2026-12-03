"""Verify the source assets and their archived copies against the recorded hashes."""

import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
baseline = json.loads((root / "evidence/source-assets-before.json").read_text(encoding="utf-8-sig"))
results = []
for entry in baseline:
    source = Path(entry["source"])
    copy = root / "assets/piper" / entry["relative"]
    source_hash = hashlib.file_digest(source.open("rb"), "sha256").hexdigest().upper()
    copy_hash = hashlib.file_digest(copy.open("rb"), "sha256").hexdigest().upper()
    results.append(
        {
            "source": str(source),
            "source_unchanged": source_hash == entry["sha256"],
            "copy_matches_source": copy_hash == source_hash,
        }
    )
report = {
    "checked_files": len(results),
    "passed": all(item["source_unchanged"] and item["copy_matches_source"] for item in results),
    "files": results,
}
(root / "evidence/source-preservation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
assert report["passed"], "An original asset or archived copy no longer matches the baseline"
print(f"Verified {len(results)} original asset files and archived copies: unchanged")
