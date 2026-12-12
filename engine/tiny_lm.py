"""纯 PyTorch 从零实现的极轻量级字符/词元因果 Transformer 语言模型。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn


class CharTokenizer:
    """轻量级字符级分词器，支持从语料自动构建词表并持久化。"""

    PAD_TOKEN = "<PAD>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"
    UNK_TOKEN = "<UNK>"

    def __init__(self, token_to_id: Dict[str, int]) -> None:
        self.token_to_id = token_to_id
        self.id_to_token = {v: k for k, v in token_to_id.items()}
        self.pad_id = token_to_id[self.PAD_TOKEN]
        self.bos_id = token_to_id[self.BOS_TOKEN]
        self.eos_id = token_to_id[self.EOS_TOKEN]
        self.unk_id = token_to_id[self.UNK_TOKEN]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @classmethod
    def fit(cls, texts: List[str]) -> "CharTokenizer":
        specials = [cls.PAD_TOKEN, cls.BOS_TOKEN, cls.EOS_TOKEN, cls.UNK_TOKEN]
        chars = sorted({ch for t in texts for ch in t})
        token_to_id: Dict[str, int] = {tok: idx for idx, tok in enumerate(specials)}
        for ch in chars:
            if ch not in token_to_id:
                token_to_id[ch] = len(token_to_id)
        return cls(token_to_id)

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = False) -> List[int]:
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)
        for ch in text:
            ids.append(self.token_to_id.get(ch, self.unk_id))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        specials = {self.pad_id, self.bos_id, self.eos_id, self.unk_id}
        chars: List[str] = []
        for idx in ids:
            if skip_special and idx in specials:
                continue
            chars.append(self.id_to_token.get(idx, ""))
        return "".join(chars)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.token_to_id, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CharTokenizer":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls({str(k): int(v) for k, v in data.items()})


class TinyCausalTransformerLM(nn.Module):
    """从零初始化权重的轻量级 Decoder-only 因果 Transformer 语言模型。"""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
        max_seq_len: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.config = {
            "vocab_size": vocab_size,
            "d_model": d_model,
            "nhead": nhead,
            "num_layers": num_layers,
            "dim_feedforward": dim_feedforward,
            "max_seq_len": max_seq_len,
            "dropout": dropout,
        }
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, seq_len)
        x = self.token_emb(input_ids) + self.pos_emb(positions)
        causal_mask = torch.triu(
            torch.full((seq_len, seq_len), float("-inf"), device=device), diagonal=1
        )
        h = self.blocks(x, mask=causal_mask)
        h = self.ln_f(h)
        return self.lm_head(h)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 96,
        eos_id: int = 2,
        temperature: float = 0.2,
        device: str = "cpu",
    ) -> List[int]:
        """自回归生成后续 Token 序列。"""
        self.eval()
        max_len = int(self.config["max_seq_len"])
        generated = list(prompt_ids)[-(max_len - 1) :]
        for _ in range(max_new_tokens):
            ctx = generated[-(max_len - 1) :]
            inp = torch.tensor([ctx], dtype=torch.long, device=device)
            logits = self.forward(inp)[0, -1, :]
            if temperature <= 1e-5:
                next_id = int(torch.argmax(logits).item())
            else:
                probs = torch.softmax(logits / temperature, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1).item())
            generated.append(next_id)
            if next_id == eos_id:
                break
        return generated[len(prompt_ids) :]

    def save_pretrained(self, save_dir: Path, tokenizer: CharTokenizer) -> None:
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), save_dir / "model.pt")
        (save_dir / "config.json").write_text(
            json.dumps(self.config, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tokenizer.save(save_dir / "vocab.json")

    @classmethod
    def load_pretrained(cls, save_dir: Path, device: str = "cpu") -> tuple["TinyCausalTransformerLM", CharTokenizer]:
        cfg = json.loads((save_dir / "config.json").read_text(encoding="utf-8"))
        tokenizer = CharTokenizer.load(save_dir / "vocab.json")
        model = cls(**cfg)
        state = torch.load(save_dir / "model.pt", map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.to(device)
        return model, tokenizer
