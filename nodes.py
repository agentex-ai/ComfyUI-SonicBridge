"""
ComfyUI Custom Node: SonicBridge (Bilingual EN+ZH Text Encoder Replacement)
Replaces 11.1 GB UMT5-XXL (Wan2.1 / Wan2.2) and 5.2 GB Gemma-2-2B (Sana_Sprint_0.6B)
with compact bilingual CrossLingualBridge checkpoints from `agentex-ai`.
"""

import json
import os
import shutil

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as load_safetensors
from transformers import AutoConfig, AutoModel, AutoTokenizer

_CACHE = {}


class _CrossBlock(nn.Module):
    def __init__(self, d_h: int = 768, n_heads: int = 8, dropout: float = 0.05):
        super().__init__()
        self.nq1 = nn.LayerNorm(d_h)
        self.nk1 = nn.LayerNorm(d_h)
        self.xattn = nn.MultiheadAttention(d_h, n_heads, dropout=dropout, batch_first=True)
        self.n2 = nn.LayerNorm(d_h)
        self.sattn = nn.MultiheadAttention(d_h, n_heads, dropout=dropout, batch_first=True)
        self.n3 = nn.LayerNorm(d_h)
        self.ffn = nn.Sequential(
            nn.Linear(d_h, d_h * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_h * 4, d_h),
        )

    def forward(self, q, kv, kv_pad):
        qn, kvn = self.nq1(q), self.nk1(kv)
        q = q + self.xattn(qn, kvn, kvn, key_padding_mask=kv_pad, need_weights=False)[0]
        qn2 = self.n2(q)
        q = q + self.sattn(qn2, qn2, qn2, need_weights=False)[0]
        q = q + self.ffn(self.n3(q))
        return q


class _CrossLingualBridge(nn.Module):
    def __init__(self, d_s: int, d_t: int, out_len: int = 64, d_h: int = 768, n_layers: int = 4, n_heads: int = 8):
        super().__init__()
        self.proj_in = nn.Linear(d_s, d_h)
        self.queries = nn.Parameter(torch.randn(1, out_len, d_h) * 0.02)
        self.blocks = nn.ModuleList([_CrossBlock(d_h, n_heads) for _ in range(n_layers)])
        self.norm_out = nn.LayerNorm(d_h)
        self.proj_out = nn.Linear(d_h, d_t)
        self.mask_head = nn.Linear(d_h, 1)

    def forward(self, x, src_mask):
        kv = self.proj_in(x)
        q = self.queries.expand(x.size(0), -1, -1)
        pad = ~src_mask
        for blk in self.blocks:
            q = blk(q, kv, pad)
        h = self.norm_out(q)
        return self.proj_out(h), self.mask_head(h).squeeze(-1)


def _resolve_checkpoint(preset: str, custom_path: str):
    if custom_path and custom_path.strip() and custom_path.strip().lower() != "auto":
        return custom_path.strip(), None
    if preset == "Wan (harrier-0.6b, Pro)":
        return hf_hub_download("agentex-ai/SonicBridge-Wan", "bridge_harrier06b.pt"), None
    if preset == "Wan (e5-small, 35.7x)":
        return hf_hub_download("agentex-ai/SonicBridge-Wan", "bridge_e5.pt"), None
    if preset == "Sana (SonicDecision-Nano, 29.7x)":
        ckpt_p = hf_hub_download("agentex-ai/SonicBridge-Sana", "bridge_nano.pt")
        vmap_p = hf_hub_download("agentex-ai/SonicBridge-Sana", "nano_vocab_map.json")
        return ckpt_p, vmap_p
    return hf_hub_download("agentex-ai/SonicBridge-Sana", "bridge_e5.pt"), None


def _load_bundle(preset: str, custom_path: str, device: str):
    key = (preset, custom_path.strip(), device)
    if key in _CACHE:
        return _CACHE[key]

    ckpt_path, vmap_path = _resolve_checkpoint(preset, custom_path)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    backbone = ckpt.get("backbone", "intfloat/multilingual-e5-small")

    lut = None
    if "SonicDecision" in backbone:
        tier = "ultra" if "Ultra" in backbone else "nano"
        local_dir = os.path.join(os.path.dirname(__file__), ".cache", tier)
        os.makedirs(local_dir, exist_ok=True)
        for fn in ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]:
            try:
                shutil.copy2(hf_hub_download(backbone, fn), os.path.join(local_dir, fn))
            except Exception:
                pass
        weights_p = hf_hub_download(backbone, "fp16/backbone.safetensors")
        sd = load_safetensors(weights_p)
        cfg = AutoConfig.from_pretrained(local_dir)
        emb_key = "embeddings.word_embeddings.weight"
        if emb_key in sd:
            cfg.vocab_size = int(sd[emb_key].shape[0])
        s_mod = AutoModel.from_config(cfg)
        s_mod.load_state_dict(sd, strict=False)
        s_mod = s_mod.to(device=device, dtype=torch.float16).eval()
        s_tok = AutoTokenizer.from_pretrained(local_dir)
        if s_tok.pad_token is None:
            s_tok.pad_token = s_tok.eos_token
        use_prefix = tier == "nano"
        if tier == "nano" and vmap_path and os.path.exists(vmap_path):
            with open(vmap_path, "r", encoding="utf-8") as f:
                vm = json.load(f)
            base_rows = max(int(vm["base_rows"]), len(s_tok) + 1)
            unk_id = s_tok.unk_token_id if (s_tok.unk_token_id is not None and 0 <= s_tok.unk_token_id < cfg.vocab_size) else 0
            lut = torch.full((base_rows,), unk_id, dtype=torch.long)
            for old_s, new_id in vm["old_to_new"].items():
                oi, ni = int(old_s), int(new_id)
                if 0 <= oi < base_rows and 0 <= ni < cfg.vocab_size:
                    lut[oi] = ni
    else:
        s_tok = AutoTokenizer.from_pretrained(backbone)
        s_mod = AutoModel.from_pretrained(backbone, dtype=torch.float16).to(device).eval()
        use_prefix = True

    out_len = int(ckpt.get("out_len", ckpt.get("target_len", 64)))
    bridge = _CrossLingualBridge(
        int(ckpt["d_s"]),
        int(ckpt["d_t"]),
        out_len=out_len,
        d_h=int(ckpt.get("d_h", 768 if "Wan" in preset else 512)),
        n_layers=int(ckpt.get("n_layers", 4 if "Wan" in preset else 3)),
    ).to(device).eval()
    bridge.load_state_dict(ckpt["state_dict"])

    bundle = {
        "tok": s_tok,
        "mod": s_mod,
        "bridge": bridge,
        "t_mean": ckpt["t_mean"].to(device, dtype=torch.float32),
        "t_std": ckpt["t_std"].to(device, dtype=torch.float32),
        "out_len": out_len,
        "wan_max_len": int(ckpt.get("wan_max_len", out_len)),
        "neg_emb": ckpt.get("neg_emb_full"),
        "use_prefix": use_prefix,
        "lut": lut,
        "is_wan": "Wan" in preset,
    }
    _CACHE[key] = bundle
    return bundle


class SonicBridgeTextEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "default": "一只毛茸茸的金色泰迪幼犬在阳光草地上奔跑"}),
                "preset": (
                    [
                        "Wan (harrier-0.6b, Pro)",
                        "Wan (e5-small, 35.7x)",
                        "Sana (SonicDecision-Nano, 29.7x)",
                        "Sana (e5-small, 19.8x)",
                    ],
                ),
                "ckpt_path": ("STRING", {"default": "auto"}),
                "device": (["cuda", "cpu"],),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "encode"
    CATEGORY = "conditioning/SonicBridge"

    def encode(self, text: str, preset: str, ckpt_path: str, device: str):
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        b = _load_bundle(preset, ckpt_path, device)
        inp = f"query: {text}" if b["use_prefix"] else text
        tok = b["tok"](
            [inp], padding="max_length", truncation=True, max_length=b["out_len"], return_tensors="pt"
        )
        ids = tok["input_ids"]
        if b["lut"] is not None:
            ids = b["lut"][ids.clamp(0, b["lut"].numel() - 1)]
            tok["input_ids"] = ids
        if "token_type_ids" in tok:
            tok["token_type_ids"] = torch.zeros_like(ids)
        tok = {k: v.to(device) for k, v in tok.items()}

        with torch.no_grad():
            h = b["mod"](**tok).last_hidden_state.to(torch.float32)
            pn, ml = b["bridge"](h, tok["attention_mask"].to(torch.bool))
            pm = ml > 0.0
            pm[:, 0] = True
            raw = torch.where(pm.unsqueeze(-1), pn * b["t_std"] + b["t_mean"], torch.zeros_like(pn))
            if b["is_wan"] and b["wan_max_len"] > b["out_len"]:
                raw = F.pad(raw, (0, 0, 0, b["wan_max_len"] - b["out_len"]))
                raw = raw[:, : b["wan_max_len"], :]

        cond_meta = {} if b["is_wan"] else {"attention_mask": pm.cpu()}
        return ([[raw.cpu(), cond_meta]],)


class SonicBridgeWanNegative:
    """Returns the cached static UMT5-XXL negative embedding in 0 ms (no 11.1 GB encoder!)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "preset": (["Wan (harrier-0.6b, Pro)", "Wan (e5-small, 35.7x)"],),
                "ckpt_path": ("STRING", {"default": "auto"}),
                "device": (["cuda", "cpu"],),
            }
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("negative_conditioning",)
    FUNCTION = "get_neg"
    CATEGORY = "conditioning/SonicBridge"

    def get_neg(self, preset: str, ckpt_path: str, device: str):
        if device == "cuda" and not torch.cuda.is_available():
            device = "cpu"
        b = _load_bundle(preset, ckpt_path, device)
        if b["neg_emb"] is None:
            raise ValueError("Selected checkpoint does not include cached neg_emb_full.")
        return ([[b["neg_emb"].cpu(), {}]],)


NODE_CLASS_MAPPINGS = {
    "SonicBridgeTextEncode": SonicBridgeTextEncode,
    "SonicBridgeWanNegative": SonicBridgeWanNegative,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SonicBridgeTextEncode": "SonicBridge Text Encode (EN/ZH)",
    "SonicBridgeWanNegative": "SonicBridge Wan Static Negative (0 ms)",
}
