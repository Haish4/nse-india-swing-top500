"""Keep the data off GitHub: share / restore it through a Hugging Face dataset repo.

    python -m src.storage push <user>/<repo>   # needs `huggingface-cli login` (write token)
    python -m src.storage pull <user>/<repo>   # public repo: no login needed

``push`` uploads the parsed source tables (bhav, delivery, indices, participant), the
modelling dataset, prices and the trained models. ``pull`` restores them in place, so
``python run_pipeline.py --mode file`` works without hitting NSE at all, and a later
``--mode download`` run only fetches the days that are newer than the restored tables
(the parsed tables are the incremental store; raw files are not needed once parsed).
"""
from __future__ import annotations

import sys

from huggingface_hub import HfApi, snapshot_download

from src import config as C

PATTERNS = ["data/processed/*.parquet", "models/*.joblib", "data/raw/holidays.txt"]


def push(repo: str) -> None:
    api = HfApi()
    api.create_repo(repo, repo_type="dataset", exist_ok=True)
    api.upload_folder(folder_path=str(C.ROOT), repo_id=repo, repo_type="dataset",
                      allow_patterns=PATTERNS)
    print(f"uploaded -> https://huggingface.co/datasets/{repo}")


def pull(repo: str) -> None:
    snapshot_download(repo, repo_type="dataset", local_dir=str(C.ROOT), allow_patterns=PATTERNS)
    print("restored data/processed/*.parquet and models/")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("push", "pull"):
        sys.exit(__doc__)
    {"push": push, "pull": pull}[sys.argv[1]](sys.argv[2])
