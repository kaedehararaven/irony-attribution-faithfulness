"""Fetch and verify the recorded data/model files. Does not load the model."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config/artifacts.json").read_text())


def verify_file(path, expected):
    with Path(path).open("rb") as f:
        observed = hashlib.file_digest(f, "sha256").hexdigest()
    if observed != expected:
        raise ValueError(f"SHA-256 mismatch for {Path(path).name}")


def main():
    from huggingface_hub import hf_hub_download
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("dataset", "model", "all"))
    parser.add_argument("--offline", action="store_true", help="Verify already cached files")
    args = parser.parse_args()
    if args.kind in ("dataset", "all"):
        import pyarrow.parquet as pq
        source = CONFIG["dataset"]
        for split, item in source["splits"].items():
            path = hf_hub_download(source["repo"], item["file"], repo_type="dataset",
                                   revision=source["revision"], local_files_only=args.offline)
            verify_file(path, item["sha256"])
            if pq.read_metadata(path).num_rows != item["rows"]:
                raise ValueError(f"Unexpected size for split {split}")
            print(f"Verified {split}: {item['rows']} rows")
    if args.kind in ("model", "all"):
        source = CONFIG["model"]
        for name, digest in source["artifacts"].items():
            path = hf_hub_download(source["repo"], name, revision=source["revision"],
                                   local_files_only=args.offline)
            verify_file(path, digest)
        print(f"Verified model artifacts at {source['revision']}")


if __name__ == "__main__":
    main()
