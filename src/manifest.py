"""Write a run manifest next to logs.jsonl for reproducibility."""
import hashlib, json, os, platform, subprocess, sys
from pathlib import Path

def _sha256(path):
    h = hashlib.sha256(); h.update(Path(path).read_bytes()); return h.hexdigest()

def _git_rev(path="."):
    try: return subprocess.check_output(["git","-C",path,"rev-parse","HEAD"],text=True).strip()
    except Exception: return None

def write_manifest(out_path, seed_path="seed.jsonl", ncm_path=None):
    manifest = {"schema_version": 1, "python": sys.version, "platform": platform.platform(),
        "repo_revision": _git_rev("."), "ncm_revision": _git_rev(ncm_path) if ncm_path else None,
        "ncm_repo_id": os.getenv("NCM_XSUM_REPO",""),
        "models": {"extractor": os.getenv("OPENAI_MODEL_EXTRACTOR","gpt-4o-mini"),
                   "executor": os.getenv("OPENAI_MODEL_EXECUTOR","gpt-4o")},
        "seed_sha256": _sha256(seed_path) if Path(seed_path).exists() else None}
    Path(out_path).write_text(json.dumps(manifest, indent=2)); return manifest

if __name__ == "__main__":
    print(json.dumps(write_manifest("logs/manifest.json"), indent=2))
