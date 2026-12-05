"""Batch-upload hybrid_large to SentientNapkin/viobench-hybrid-large with quota guard."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, get_token
from huggingface_hub.errors import HfHubHTTPError

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common

REPO_ID = "SentientNapkin/viobench-hybrid-large"
OUT_ROOT = common.SEB_ROOT / "hybrid_large"

STAGE3_BREAKDOWN = {
    "raw/": "3,994.93 GB (24,553 files)",
    "shards/": "316.14 GB (492 files)",
    "twin/": "40.93 GB (126 files)",
    "generator/": "0.01 GB (3 files)",
}


def main() -> None:
    tok = get_token()
    os.environ["HF_HOME"] = str(common.SEB_TMP / "hf")
    api = HfApi(token=tok)
    api.create_repo(REPO_ID, repo_type="dataset", private=True, exist_ok=True)
    existing = set(api.list_repo_files(REPO_ID, repo_type="dataset"))
    print(f"Existing files in {REPO_ID}: {len(existing)}")

    # Upload metadata & val first, then train shards in batches of 3
    all_files: list[Path] = []
    for name in ("README.md", "manifest.parquet"):
        p = OUT_ROOT / name
        if p.exists():
            all_files.append(p)
    all_files.extend(sorted((OUT_ROOT / "val").glob("*.tar")))
    all_files.extend(sorted((OUT_ROOT / "train").glob("*.tar")))

    pending = [p for p in all_files if str(p.relative_to(OUT_ROOT)) not in existing]
    print(f"Pending files to upload: {len(pending)}")

    batch_size = 3
    for i in range(0, len(pending), batch_size):
        batch = pending[i : i + batch_size]
        ops = [
            CommitOperationAdd(path_in_repo=str(p.relative_to(OUT_ROOT)), path_or_fileobj=str(p))
            for p in batch
        ]
        rels = [str(p.relative_to(OUT_ROOT)) for p in batch]
        print(f"Committing batch {i // batch_size + 1}/{(len(pending) + batch_size - 1) // batch_size}: {rels}")
        try:
            api.create_commit(
                repo_id=REPO_ID,
                repo_type="dataset",
                operations=ops,
                commit_message=f"Upload batch {i // batch_size + 1}: {', '.join(rels)}",
            )
        except HfHubHTTPError as e:
            msg = str(e)
            print(f"HF ERROR during commit: {msg}")
            if "quota" in msg.lower() or "storage" in msg.lower() or e.response.status_code in (402, 413, 429, 507):
                print("QUOTA / STORAGE LIMIT HIT. Reporting SentientNapkin/viobench-stage3 folder breakdown:")
                for k, v in STAGE3_BREAKDOWN.items():
                    print(f"  {k}: {v}")
                sys.exit(2)
            raise
    print(f"ALL {len(pending)} pending files uploaded to {REPO_ID}!")


if __name__ == "__main__":
    main()
