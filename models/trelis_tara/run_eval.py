"""Trelis Tara (Whisper large-v3 fine-tune for Hindi, Hindi-English code-switched speech, and Indian English)."""

import argparse
import sys
from pathlib import Path

_parents = Path(__file__).resolve().parents
sys.path.insert(0, str(_parents[min(2, len(_parents) - 1)]))

import torch  # noqa: E402
from transformers import WhisperForConditionalGeneration, WhisperProcessor  # noqa: E402

from indic_asr.base import ASRModel, Sample  # noqa: E402
from indic_asr.runner import main  # noqa: E402

MAX_TARGET_POSITIONS = 444


class TrelisTara(ASRModel):
    name = "trelis-tara"
    default_model_id = "Trelis/tara"
    supported_languages = ["hi", "en"]

    @classmethod
    def add_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--revision",
            type=str,
            default="3708497252b89dd54e37b011792273598d3dec8a",
            help="Pinned Hugging Face commit SHA for Trelis/tara.",
        )
        parser.add_argument(
            "--hi_mode",
            type=str,
            default="hi",
            choices=["hi", "mixedcode"],
            help="Hindi decoding prefix: 'hi' (Devanagari only, matches Devanagari references) or 'mixedcode'.",
        )

    def load(self) -> None:
        torch_dtype = getattr(torch, self.dtype)
        self.processor = WhisperProcessor.from_pretrained(self.model_id, revision=self.args.revision)
        self.model = (
            WhisperForConditionalGeneration.from_pretrained(
                self.model_id,
                revision=self.args.revision,
                torch_dtype=torch_dtype,
            )
            .to(self.device)
            .eval()
        )
        self.model.generation_config.forced_decoder_ids = None
        tok = self.processor.tokenizer
        sot = self.model.config.decoder_start_token_id
        trn = tok.convert_tokens_to_ids("<|transcribe|>")
        nts = tok.convert_tokens_to_ids("<|notimestamps|>")
        self.prefixes = {
            "en": [sot, tok.convert_tokens_to_ids("<|en|>"), trn, nts],
            "hi": (
                [sot, tok.convert_tokens_to_ids("<|hi|>"), tok.convert_tokens_to_ids("<|mixedcode|>"), trn, nts]
                if self.args.hi_mode == "mixedcode"
                else [sot, tok.convert_tokens_to_ids("<|hi|>"), trn, nts]
            ),
        }

    @torch.inference_mode()
    def transcribe_batch(self, batch: list[Sample]) -> list[str]:
        torch_dtype = getattr(torch, self.dtype)
        outs: list[str] = [""] * len(batch)
        for lang in {s.lang for s in batch}:
            idx = [i for i, s in enumerate(batch) if s.lang == lang]
            prefix = self.prefixes.get(lang, self.prefixes["hi"])
            feats = self.processor.feature_extractor(
                [batch[i].audio for i in idx],
                sampling_rate=self.sampling_rate,
                return_tensors="pt",
            ).input_features.to(self.device, dtype=torch_dtype)
            decoder_input_ids = torch.tensor([prefix] * len(idx), dtype=torch.long, device=self.device)
            pred_ids = self.model.generate(
                feats,
                decoder_input_ids=decoder_input_ids,
                do_sample=False,
                num_beams=1,
                max_new_tokens=MAX_TARGET_POSITIONS - len(prefix),
            )
            texts = self.processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
            for i, t in zip(idx, texts):
                outs[i] = t.strip()
        return outs


if __name__ == "__main__":
    main(TrelisTara)
