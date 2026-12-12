# Indic ASR Leaderboard

A benchmark and leaderboard for automatic speech recognition on Indian languages, modelled on the
Hugging Face [Open ASR Leaderboard](https://github.com/huggingface/open_asr_leaderboard).

Every model is evaluated through the same pipeline: same data loading, same 16 kHz mono audio, same
text normalisation, same metrics (WER, CER, RTFx).

## Datasets

| Key | Source | Notes |
|---|---|---|
| `ringg_asr` | [RinggAI/ASR-Benchmarking-Dataset](https://huggingface.co/datasets/RinggAI/ASR-Benchmarking-Dataset) | Hindi, `eval` split, ~15.5 h. Subsets: `commonvoice`, `fleurs`, `indictts`, `kathbath`, `kathbath_noisy`, `mucs`. Reference: `original_reference`. |
| `vaani` | [ARTPARK-IISc/Vaani-Benchmark-V1.0](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-Benchmark-V1.0) | 14 languages (hindi telugu malayalam mizo nepali khortha bengali assamese chhattisgarhi gujarati manipuri nyishi tamil english), `test` split, ~24.8 h, three human transcripts per clip. **Gated**: accept the terms on the dataset page with the account behind `HF_TOKEN`. |

For `vaani`, bracketed annotations (`(..)`, `[..]`, `{..}`, `<..>`) are stripped from the references and every clip is
scored against its closest transcript (multi-reference WER/CER, `indic_asr/metrics.py`). Models only run on the
languages they support; the other languages stay empty in the tables. Export `HF_TOKEN` first for gated models.

## Setup (uv)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # once
git clone <this repo> && cd Indic-ASR-Leaderboard
export HF_TOKEN=hf_...                              # never commit tokens
uv sync                                             # core deps (tests, scoring)
```

Model dependencies are uv extras: `--extra models` (transformers based models), `--extra nemo` (Koyal),
`--extra leaderboard` (Gradio). The launch scripts select the right extra automatically.

## Run a benchmark

```bash
bash models/pingala/run_pingala.sh                       # all datasets and subsets
MAX_SAMPLES=50 DATASETS=ringg_asr bash models/koyal/run_koyal.sh   # quick check
```

Each `models/<name>/` folder has exactly two files: `run_eval.py` (inference) and `run_<name>.sh`
(launcher). Useful variables: `MODEL_ID`, `BATCH_SIZE`, `DATASETS`, `DEVICE`, `MAX_SAMPLES`,
`RESULTS_DIR`, `TORCH_BACKEND`. Extra flags are forwarded to `run_eval.py`
(`uv run python models/pingala/run_eval.py --help`).

| Folder | Model | Languages |
|---|---|---|
| `indic_conformer` | [ai4bharat/IndicConformer](https://huggingface.co/ai4bharat/IndicConformer) (NeMo, AI4Bharat NeMo fork) | IN-22 |
| `indic_transcribe_core` | [bodhan-ai/indic-transcribe-core](https://huggingface.co/bodhan-ai/indic-transcribe-core) | 25 |
| `shrutam2` | [bharatgenai/Shrutam-2](https://huggingface.co/bharatgenai/Shrutam-2) | 12 |
| `koyal` | [adalat-ai/koyal-indic-600m-1.0](https://huggingface.co/adalat-ai/koyal-indic-600m-1.0) | hi kn ml te |
| `pingala` | [shunyalabs/zero-stt-hinglish](https://huggingface.co/shunyalabs/zero-stt-hinglish) (Whisper-medium fine-tune) | hi en |
| `chiraiya` | [Aditya02/chiraiya-grpo](https://huggingface.co/Aditya02/chiraiya-grpo) | hi |
| `sravaani` | [ARTPARK-IISc/SraVaani-1.0](https://huggingface.co/ARTPARK-IISc/SraVaani-1.0) | 65 |
| `trelis_streaming` | [Trelis/streaming-transcription-1](https://huggingface.co/Trelis/streaming-transcription-1) (480 ms causal streaming ASR) | hi en |
| `trelis_tara` | [Trelis/tara](https://huggingface.co/Trelis/tara) (Whisper large-v3 fine-tune for Hindi/Hinglish and Indian English) | hi en |
| `openai_api` | any OpenAI-compatible transcription API | example of an API model |

Several of these are gated; accept their terms with the account behind `HF_TOKEN`.
Languages a model does not support are skipped automatically.


### Run on a Slurm GPU cluster

`tmp/` is git-ignored; create `tmp/run_benchmark.slurm` (the commands below are the whole recipe):

```bash
#!/bin/bash
#SBATCH --job-name=indic-asr
#SBATCH --partition=<gpu-partition>      # e.g. h200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1                     # required, otherwise no GPU is visible
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=tmp/logs/%x-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"                 # submit from the repository root
export PATH="${HOME}/.local/bin:${PATH}" # uv
export DEVICE=cuda:0
bash "models/${MODEL:-sravaani}/run_${MODEL:-sravaani}.sh"
```

1. **Prepare on a login node (internet access):** `uv sync`, `export HF_TOKEN=hf_...`, then run the launcher
   once with `MAX_SAMPLES=8 DEVICE=cpu` or just create the venv and pre-download the weights and dataset.
2. **Submit from the repo root:** `mkdir -p tmp/logs && MODEL=pingala sbatch --export=ALL tmp/run_benchmark.slurm`
   (`--export=ALL` forwards `HF_TOKEN`; add `HF_HUB_OFFLINE=1` if compute nodes have no internet).
3. **Smoke test first:** `sbatch --time=00:15:00 --export=ALL,MAX_SAMPLES=8 tmp/run_benchmark.slurm`.
4. **Watch and score:** `squeue -u $USER`, `tail -f tmp/logs/indic-asr-<jobid>.log`, then
   `uv run python -m indic_asr.score` (see Standardisation for `--metric` options).

## Add a model

Inherit from the base class in `indic_asr/base.py` and call `main`:

```python
from indic_asr.base import ASRModel, Sample
from indic_asr.runner import main

class MyModel(ASRModel):
    name = "my-model"
    default_model_id = "org/my-model"
    supported_languages = ["hi", "ta"]            # None = no restriction

    def load(self): ...                             # build model once
    def transcribe_batch(self, batch: list[Sample]) -> list[str]: ...

if __name__ == "__main__":
    main(MyModel)
```

Optional hooks: `add_args` (model flags), `preprocess`, `postprocess`, `supports`, `sync`.
Helpers: `self.language_name(lang)`, `self.temp_wavs(batch)` (for path-only toolkits).

**API models**: inherit `APIASRModel` instead and implement only `request(wav_bytes, sample) -> str`.
Threading (`--num_workers`), retries with backoff and API-key handling (`api_key_env`) come with the
base class; see `models/openai_api/run_eval.py`. Moving a model between local and hosted execution is a
change of parent class.

## Standardisation (as in the Open ASR Leaderboard)

* **Unified sample schema** (`Sample`): 16 kHz mono float32 audio, reference text, ISO language code.
* **Shared normaliser** (`indic_asr/normalizer.py`) applied to both references and predictions: NFC,
  zero-width removal, digit unification across scripts, punctuation/danda removal, lower-casing.
* **Metrics** (`indic_asr/metrics.py`): WER (word level), CER (grapheme level, suited to Indic scripts), each reported
  on normalised text (`wer`, `cer`) and on unnormalised text (`wer_raw`, `cer_raw`; exact strings, whitespace-trimmed)
  and **RTFx** = audio seconds / inference seconds. Warmup batches are excluded from timing and GPU work
  is synchronised. For API models RTFx includes network latency.
* **Reproducibility**: fixed seed, greedy/default decoding, per-model batch size recorded in the launcher.
* **Outputs**: `results/<model>/<dataset>/<subset>.jsonl` (reference, prediction, normalised texts,
  durations) and `results/<model>/summary.json`.
* **Scoring**: `uv run python -m indic_asr.score` prints per-dataset tables ranked by macro-average WER over subsets, with per-subset columns (`--metric wer|cer|wer_raw|cer_raw`).

## Leaderboard

```bash
uv run --extra leaderboard python leaderboard/app.py
```

A Gradio app (like the original Space) with normalised and unnormalised WER and CER tables, and footers for
supporting the project, submitting models and credits.

### Publish to a free static Hugging Face Space

```bash
export HF_TOKEN=<your-write-token>
uv run python scripts/push_space.py --space_id <owner>/<space-name>
```

This renders `results/*/summary.json` into a static `index.html` (no hardware or Gradio needed) and
creates the Space if it does not exist. Live: https://huggingface.co/spaces/Aditya02/Indic-ASR-Leaderboard

## Tests

```bash
uv run pytest
```

## Support & submissions

* 💖 Support this work: [GitHub Sponsors](https://github.com/sponsors/AdityaKulshrestha)
* 📬 Submit your model for evaluation: **kulshresthaaditya02@gmail.com**

## Credits & citations

* **ASR Benchmarking Dataset**: RinggAI, [RinggAI/ASR-Benchmarking-Dataset](https://huggingface.co/datasets/RinggAI/ASR-Benchmarking-Dataset). It aggregates Common Voice, FLEURS, IndicTTS, Kathbath (clean and noisy) and MUCS; check each source licence.
* **Open ASR Leaderboard**: Hugging Face, the design this project follows (Apache-2.0).
* **Vaani Benchmark**: ARTPARK-IISc / IISc Bengaluru, [Vaani-Benchmark-V1.0](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-Benchmark-V1.0) (CC-BY-4.0); Pulikodan et al., *VAANI: Capturing the language landscape for an inclusive digital India*, 2026 (arXiv:2603.28714).
* Model authors: AI4Bharat, Bodhan AI, BharatGen, Adalat AI, Shunya Labs, ARTPARK-IISc.

Licensed under Apache-2.0. Datasets and models keep their own licences.
