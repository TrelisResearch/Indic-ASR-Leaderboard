"""Publish the leaderboard to a free *static* Hugging Face Space (no Gradio / no hardware needed).

    export HF_TOKEN=hf_...            # needs write access, never commit it
    uv run python scripts/push_space.py --space_id <owner>/<name>

Renders results/*/summary.json into one interactive index.html (filters, tabs, heatmaps) plus the Space
metadata README, and uploads them. The Space is created if missing.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from indic_asr.languages import LANGUAGE_NAMES  # noqa: E402
from indic_asr.score import load_results  # noqa: E402

DATASETS = {"ringg_asr": "Hindi ASR Benchmark (RinggAI)", "vaani": "Vaani Benchmark (ARTPARK-IISc)"}
# Parameter counts; read from the Hub where safetensors metadata exists, otherwise estimated
# (Koyal/IndicConformer: "600m" in the name; SraVaani: 0.9 GB fp16 TorchScript file).
SIZES = {
    "adalat-ai/koyal-indic-600m-1.0": 600e6,
    "ai4bharat/IndicConformer": 600e6,
    "ARTPARK-IISc/SraVaani-1.0": 454e6,
    "Aditya02/chiraiya-grpo": 789e6,
    "bharatgenai/Shrutam-2": 1.91e9,
    "bodhan-ai/indic-transcribe-core": 1.22e9,
    "shunyalabs/zero-stt-hinglish": 764e6,
    "Trelis/streaming-transcription-1": 2.03e9,
    "Trelis/tara": 1.54e9,
}
SPACE_README = """---
title: Indic ASR Leaderboard
emoji: 🎙️
colorFrom: yellow
colorTo: green
sdk: static
pinned: false
license: apache-2.0
---
"""


def render_html() -> str:
    df = load_results(str(ROOT / "results"))
    rows = [
        {k: (None if v != v else v) for k, v in r.items()}  # NaN -> null
        for r in df[["model", "dataset", "subset", "lang", "wer", "cer", "wer_raw", "cer_raw", "rtfx"]].round(3).to_dict("records")
    ]
    data = {
        "rows": rows,
        "datasets": DATASETS,
        "langs": {c: LANGUAGE_NAMES.get(c, c) for c in df["lang"].unique()},
        "sizes": {m: SIZES.get(m, 0) for m in df["model"].unique()},
    }
    template = (ROOT / "leaderboard" / "static_template.html").read_text()
    return template.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--space_id", default="Aditya02/Indic-ASR-Leaderboard")
    p.add_argument("--private", action="store_true")
    args = p.parse_args()

    api = HfApi()
    api.create_repo(args.space_id, repo_type="space", space_sdk="static", exist_ok=True, private=args.private)
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "README.md").write_text(SPACE_README)
        (Path(tmp) / "index.html").write_text(render_html())
        api.upload_folder(folder_path=tmp, repo_id=args.space_id, repo_type="space", commit_message="Update leaderboard")
    print(f"https://huggingface.co/spaces/{args.space_id}")


if __name__ == "__main__":
    main()
