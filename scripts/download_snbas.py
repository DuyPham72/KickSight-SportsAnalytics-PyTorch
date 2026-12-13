"""Download the SN-BAS-2025 train/valid/test zips from Hugging Face (needs HF_TOKEN in .env and the signed SoccerNet NDA).

  python scripts/download_snbas.py      -> data/SoccerNet/SN-BAS-2025/{train,valid,test}.zip (unzip them in place)
"""
import os, sys
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run as python scripts/<name>.py
from kicksight.paths import DATA, ROOT

load_dotenv(ROOT / ".env")
TOK = os.getenv("HF_TOKEN")
DST = DATA / "SoccerNet" / "SN-BAS-2025"

for name in ["train.zip", "valid.zip", "test.zip"]:
    print(f"[get] {name}")
    p = hf_hub_download("SoccerNet/SN-BAS-2025", name, repo_type="dataset", token=TOK, local_dir=str(DST))
    print("     ->", p)
print("[done]")
