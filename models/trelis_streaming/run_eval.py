"""Trelis Streaming Transcription 1 (480 ms causal chunked streaming ASR across 20 languages, including Hindi and English)."""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

_parents = Path(__file__).resolve().parents
sys.path.insert(0, str(_parents[min(2, len(_parents) - 1)]))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from transformers import (  # noqa: E402
    AutoTokenizer,
    Qwen3ASRConfig,
    Qwen3ASRForConditionalGeneration,
    WhisperFeatureExtractor,
)
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config  # noqa: E402
from transformers.models.qwen3_asr.configuration_qwen3_asr import Qwen3ASREncoderConfig  # noqa: E402

from indic_asr.base import ASRModel, Sample  # noqa: E402
from indic_asr.runner import main  # noqa: E402

ISO_TO_LANGUAGE = {
    "ar": "Arabic",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "hi": "Hindi",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "ru": "Russian",
    "sv": "Swedish",
    "th": "Thai",
    "tr": "Turkish",
    "vi": "Vietnamese",
    "zh": "Chinese",
}


def _remap_state_dict(raw_sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k.startswith("thinker.audio_tower.proj1."):
            nk = k.replace("thinker.audio_tower.proj1.", "model.multi_modal_projector.linear_1.")
        elif k.startswith("thinker.audio_tower.proj2."):
            nk = k.replace("thinker.audio_tower.proj2.", "model.multi_modal_projector.linear_2.")
        elif k.startswith("thinker.audio_tower."):
            nk = k.replace("thinker.audio_tower.", "model.audio_tower.")
        elif k.startswith("thinker.model."):
            nk = k.replace("thinker.model.", "model.language_model.")
        elif k.startswith("thinker.lm_head."):
            nk = k.replace("thinker.lm_head.", "lm_head.")
        else:
            nk = k
        out[nk] = v
    return out


def _build_config(raw_cfg: dict) -> Qwen3ASRConfig:
    if "thinker_config" in raw_cfg:
        tc = raw_cfg["thinker_config"]
        ac_raw, tcfg_raw = tc["audio_config"], tc["text_config"]
        audio_token_id = tc.get("audio_token_id", 151676)
    else:
        ac_raw, tcfg_raw = raw_cfg["audio_config"], raw_cfg["text_config"]
        audio_token_id = raw_cfg.get("audio_token_id", 151676)
    audio_cfg = Qwen3ASREncoderConfig(
        num_mel_bins=ac_raw.get("num_mel_bins", 128),
        encoder_layers=ac_raw.get("encoder_layers", 24),
        encoder_attention_heads=ac_raw.get("encoder_attention_heads", 16),
        encoder_ffn_dim=ac_raw.get("encoder_ffn_dim", 4096),
        d_model=ac_raw.get("d_model", 1024),
        dropout=0.0,
        attention_dropout=0.0,
        activation_function=ac_raw.get("activation_function", "gelu"),
        activation_dropout=0.0,
        scale_embedding=ac_raw.get("scale_embedding", False),
        n_window=ac_raw.get("n_window", 50),
        output_dim=ac_raw.get("output_dim", 2048),
        n_window_infer=ac_raw.get("n_window_infer", 800),
        downsample_hidden_size=ac_raw.get("downsample_hidden_size", 480),
        max_position_embeddings=13,
    )
    text_cfg = Qwen3Config(
        vocab_size=tcfg_raw["vocab_size"],
        hidden_size=tcfg_raw["hidden_size"],
        intermediate_size=tcfg_raw["intermediate_size"],
        num_hidden_layers=tcfg_raw["num_hidden_layers"],
        num_attention_heads=tcfg_raw["num_attention_heads"],
        num_key_value_heads=tcfg_raw["num_key_value_heads"],
        head_dim=tcfg_raw.get("head_dim", 128),
        hidden_act=tcfg_raw.get("hidden_act", "silu"),
        max_position_embeddings=tcfg_raw.get("max_position_embeddings", 65536),
        rms_norm_eps=tcfg_raw.get("rms_norm_eps", 1e-6),
        rope_theta=tcfg_raw.get("rope_theta", 1000000),
        tie_word_embeddings=tcfg_raw.get("tie_word_embeddings", True),
    )
    return Qwen3ASRConfig(
        audio_config=audio_cfg,
        text_config=text_cfg,
        audio_token_id=audio_token_id,
        tie_word_embeddings=True,
    )


class CausalChunkedEncoder(nn.Module):
    """480 ms causal chunked encoder (48 mel frames -> 6 tokens/chunk at 12.5 Hz, left_ctx=96)."""

    def __init__(self, audio_tower: nn.Module, projector: nn.Module, left_ctx: int = 96):
        super().__init__()
        self.audio_tower = audio_tower
        self.projector = projector
        self.left_ctx = left_ctx
        self.d_model = int(audio_tower.config.d_model)

    def encode_batch(self, input_features: torch.Tensor, input_features_mask: torch.Tensor):
        B, M, T_mel = input_features.shape
        at = self.audio_tower
        mel_lens = input_features_mask.sum(-1).to(torch.long)
        chunk_len = 48
        rem = T_mel % chunk_len
        if rem != 0:
            input_features = F.pad(input_features, (0, chunk_len - rem), value=0.0)
            input_features_mask = F.pad(input_features_mask, (0, chunk_len - rem), value=0)
            T_mel = input_features.shape[-1]
        num_chunks = T_mel // chunk_len
        chunked = (
            input_features.view(B, M, num_chunks, chunk_len)
            .permute(0, 2, 1, 3)
            .reshape(B * num_chunks, 1, M, chunk_len)
        )
        c = F.gelu(at.conv2d3(F.gelu(at.conv2d2(F.gelu(at.conv2d1(chunked))))))
        _, C, Fb, ts = c.shape
        c = at.conv_out(c.permute(0, 3, 1, 2).contiguous().view(B * num_chunks, ts, C * Fb))
        c = c + at.positional_embedding.positional_embedding[:ts].to(c.dtype)
        x = c.view(B, num_chunks * ts, self.d_model)
        out_lens = torch.clamp(((mel_lens + chunk_len - 1) // chunk_len) * ts, min=ts, max=num_chunks * ts)

        T = x.shape[1]
        q_idx = torch.arange(T, device=x.device)[:, None]
        k_idx = torch.arange(T, device=x.device)[None, :]
        q_end = ((q_idx // ts) + 1) * ts - 1
        base_mask = (k_idx <= q_end) & (k_idx >= (q_idx - self.left_ctx))
        key_valid = torch.arange(T, device=x.device)[None, :] < out_lens[:, None]
        mask = (base_mask.unsqueeze(0) & key_valid.unsqueeze(1)) | torch.eye(
            T, dtype=torch.bool, device=x.device
        ).unsqueeze(0)
        attn_mask = mask.unsqueeze(1)

        h = x
        for layer in at.layers:
            h_norm = layer.self_attn_layer_norm(h)
            sa = layer.self_attn
            q = sa.q_proj(h_norm).view(B, T, sa.num_heads, sa.head_dim).transpose(1, 2)
            k = sa.k_proj(h_norm).view(B, T, sa.num_heads, sa.head_dim).transpose(1, 2)
            v = sa.v_proj(h_norm).view(B, T, sa.num_heads, sa.head_dim).transpose(1, 2)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
            h = h + sa.out_proj(out.transpose(1, 2).contiguous().view(B, T, self.d_model))
            h = h + layer.fc2(layer.activation_fn(layer.fc1(layer.final_layer_norm(h))))
        return self.projector(at.ln_post(h)), out_lens


class TrelisStreamingASR(ASRModel):
    name = "trelis-streaming-transcription-1"
    default_model_id = "Trelis/streaming-transcription-1"
    supported_languages = ["hi", "en"]

    @classmethod
    def add_args(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--revision",
            type=str,
            default="56eed5d16ffeb16c315eb2bcf103e6fa0023a1a1",
            help="Pinned Hugging Face commit SHA for Trelis/streaming-transcription-1.",
        )
        parser.add_argument(
            "--mode",
            type=str,
            default="verbatim",
            choices=["verbatim", "clean"],
            help="Transcription mode ('verbatim' or 'clean').",
        )

    def load(self) -> None:
        self.torch_dtype = getattr(torch, self.dtype)
        snap = (
            self.model_id
            if os.path.isdir(self.model_id)
            else snapshot_download(self.model_id, revision=self.args.revision)
        )
        with open(os.path.join(snap, "config.json")) as f:
            cfg = _build_config(json.load(f))
        sd: dict[str, torch.Tensor] = {}
        for sf_path in sorted(glob.glob(os.path.join(snap, "*.safetensors"))):
            sd.update(_remap_state_dict(load_file(sf_path, device="cpu")))
        self.model = Qwen3ASRForConditionalGeneration(cfg).to(self.torch_dtype)
        self.model.load_state_dict(sd, strict=True)
        self.model = self.model.to(self.device).eval()

        self.fe = WhisperFeatureExtractor.from_pretrained(snap)
        self.tok = AutoTokenizer.from_pretrained(snap)
        self.encoder = (
            CausalChunkedEncoder(self.model.model.audio_tower, self.model.model.multi_modal_projector, left_ctx=96)
            .to(self.device)
            .eval()
        )
        self.lm = self.model.model.language_model
        self.lm_head = self.model.lm_head
        self.embed = self.lm.get_input_embeddings()
        self.eos_ids = {151643, 151645}

        prefix_ids = self.tok.encode(
            f"<|im_start|>system\nmode={self.args.mode}<|im_end|>\n<|im_start|>user\n", add_special_tokens=False
        )
        audio_bos_id = self.tok.convert_tokens_to_ids("<|audio_start|>")
        audio_eos_id = self.tok.convert_tokens_to_ids("<|audio_end|>")
        with torch.inference_mode():
            self.p_emb = self.embed(torch.tensor([prefix_ids], device=self.device, dtype=torch.long))
            self.bos_emb = self.embed(torch.tensor([[audio_bos_id]], device=self.device, dtype=torch.long))
            self.eos_emb = self.embed(torch.tensor([[audio_eos_id]], device=self.device, dtype=torch.long))
            self.pad_emb = self.embed(torch.tensor([[151643]], device=self.device, dtype=torch.long))
            self.suffix_embs = {}
            for lang_code, lang_name in ISO_TO_LANGUAGE.items():
                s_ids = self.tok.encode(
                    f"<|im_end|>\n<|im_start|>assistant\nlanguage {lang_name}<asr_text>", add_special_tokens=False
                )
                self.suffix_embs[lang_code] = self.embed(torch.tensor([s_ids], device=self.device, dtype=torch.long))

    @torch.inference_mode()
    def transcribe_batch(self, batch: list[Sample]) -> list[str]:
        outs: list[str] = [""] * len(batch)
        for lang in {s.lang for s in batch}:
            idx = [i for i, s in enumerate(batch) if s.lang == lang]
            wavs = [batch[i].audio for i in idx]
            s_emb = self.suffix_embs.get(lang, self.suffix_embs["hi"])

            mel_out = self.fe(
                wavs,
                sampling_rate=self.sampling_rate,
                return_tensors="pt",
                padding=True,
                truncation=False,
                return_attention_mask=True,
            )
            feats = mel_out["input_features"].to(device=self.device, dtype=self.torch_dtype)
            mask = mel_out["attention_mask"].to(device=self.device)
            h, out_lens = self.encoder.encode_batch(feats, mask)

            B = len(wavs)
            seqs = [
                torch.cat([self.p_emb, self.bos_emb, h[b : b + 1, : int(out_lens[b].item()), :], self.eos_emb, s_emb], dim=1)
                for b in range(B)
            ]
            max_len = max(s.shape[1] for s in seqs)
            padded = self.pad_emb.expand(B, max_len, -1).clone()
            attn_mask = torch.zeros((B, max_len), device=self.device, dtype=torch.long)
            for b, s in enumerate(seqs):
                L = s.shape[1]
                padded[b, max_len - L :] = s[0]
                attn_mask[b, max_len - L :] = 1
            pos_ids = (attn_mask.cumsum(-1) - 1).clamp(min=0)

            out = self.lm(
                inputs_embeds=padded,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                use_cache=True,
                return_dict=True,
            )
            kv = out.past_key_values
            next_tok = torch.argmax(self.lm_head(out.last_hidden_state[:, -1:, :]), dim=-1)

            gen_tokens = [[] for _ in range(B)]
            finished = [False] * B
            cur_pos = pos_ids[:, -1:]
            for _ in range(256):
                t_list = next_tok[:, 0].tolist()
                all_done = True
                for b, tid in enumerate(t_list):
                    if not finished[b]:
                        if tid in self.eos_ids:
                            finished[b] = True
                        else:
                            gen_tokens[b].append(tid)
                            all_done = False
                if all_done:
                    break
                cur_pos = cur_pos + 1
                attn_mask = torch.cat([attn_mask, torch.ones((B, 1), device=self.device, dtype=torch.long)], dim=1)
                step_emb = self.embed(next_tok)
                out = self.lm(
                    inputs_embeds=step_emb,
                    attention_mask=attn_mask,
                    position_ids=cur_pos,
                    past_key_values=kv,
                    use_cache=True,
                    return_dict=True,
                )
                kv = out.past_key_values
                next_tok = torch.argmax(self.lm_head(out.last_hidden_state[:, -1:, :]), dim=-1)

            for i, tids in zip(idx, gen_tokens):
                txt = self.tok.decode(tids, skip_special_tokens=True)
                if "<asr_text>" in txt:
                    txt = txt.split("<asr_text>", 1)[-1]
                outs[i] = txt.strip()
        return outs


if __name__ == "__main__":
    main(TrelisStreamingASR)
