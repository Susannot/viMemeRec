"""Single-stage Pure-PyTorch Pragmatic Dual-Encoder for Context-Aware Meme Recommendation."""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from vimemerec.data.schemas import (
    CTX_REQ_LABELS,
    FUNCTION_LABELS,
    STANCE_LABELS,
    STRUCT_FEAT_DIM,
    TARGET_LABELS,
)


class _ModalityProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ContextEncoder(nn.Module):
    """Encodes multi-modal root/parent context via Masked Cross-Modal Attention + Pragmatic Heads."""

    def __init__(
        self,
        vl_dim: int,
        siglip_dim: int,
        text_dim: int,
        embed_dim: int = 512,
        num_heads: int = 4,
        dropout: float = 0.25,
        struct_dim: int = STRUCT_FEAT_DIM,
        use_pragmatic_head: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.struct_dim = struct_dim
        self.use_pragmatic_head = use_pragmatic_head

        # 6 tokens: root_vl, root_siglip, root_txt, parent_vl, parent_siglip, parent_txt
        self.proj_root_vl = _ModalityProjector(vl_dim, embed_dim, dropout)
        self.proj_root_sig = _ModalityProjector(siglip_dim, embed_dim, dropout)
        self.proj_root_txt = _ModalityProjector(text_dim, embed_dim, dropout)
        self.proj_parent_vl = _ModalityProjector(vl_dim, embed_dim, dropout)
        self.proj_parent_sig = _ModalityProjector(siglip_dim, embed_dim, dropout)
        self.proj_parent_txt = _ModalityProjector(text_dim, embed_dim, dropout)

        self.modality_type_embed = nn.Parameter(torch.randn(1, 6, embed_dim) * 0.02)

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(embed_dim)
        self.pool_scorer = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.Tanh(),
            nn.Linear(embed_dim // 2, 1),
        )

        self.fusion_mlp = nn.Sequential(
            nn.Linear(embed_dim + struct_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )
        self.out_norm = nn.LayerNorm(embed_dim)

        if use_pragmatic_head:
            self.head_target = nn.Linear(embed_dim, len(TARGET_LABELS))
            self.head_stance = nn.Linear(embed_dim, len(STANCE_LABELS))
            self.head_function = nn.Linear(embed_dim, len(FUNCTION_LABELS))
            self.head_ctx_req = nn.Linear(embed_dim, len(CTX_REQ_LABELS))

    def forward(
        self,
        root_vl: torch.Tensor,
        root_siglip: torch.Tensor,
        root_txt: torch.Tensor,
        parent_vl: torch.Tensor,
        parent_siglip: torch.Tensor,
        parent_txt: torch.Tensor,
        modality_mask: torch.Tensor,
        struct_feat: torch.Tensor,
    ) -> Dict[str, object]:
        t0 = self.proj_root_vl(root_vl)
        t1 = self.proj_root_sig(root_siglip)
        t2 = self.proj_root_txt(root_txt)
        t3 = self.proj_parent_vl(parent_vl)
        t4 = self.proj_parent_sig(parent_siglip)
        t5 = self.proj_parent_txt(parent_txt)

        tokens = torch.stack([t0, t1, t2, t3, t4, t5], dim=1) + self.modality_type_embed

        # Guard against pathological rows with all 6 modalities missing so softmax never NaNs
        safe_mask = modality_mask.clone()
        all_missing = safe_mask.sum(dim=1) <= 0
        if all_missing.any():
            safe_mask[all_missing, 0] = 1.0

        tokens = tokens * safe_mask.unsqueeze(-1).to(tokens.dtype)
        key_padding_mask = ~(safe_mask.bool())

        attn_out, _ = self.cross_attn(
            tokens, tokens, tokens, key_padding_mask=key_padding_mask, need_weights=False
        )
        tokens = self.attn_norm(tokens + attn_out)
        tokens = tokens * safe_mask.unsqueeze(-1).to(tokens.dtype)

        pool_logits = self.pool_scorer(tokens).squeeze(-1).float()
        pool_logits = pool_logits.masked_fill(key_padding_mask, -1e9)
        pool_weights = F.softmax(pool_logits, dim=-1).to(tokens.dtype)
        h_attn = (pool_weights.unsqueeze(-1) * tokens).sum(dim=1)

        fused = self.fusion_mlp(torch.cat([h_attn, struct_feat.to(h_attn.dtype)], dim=-1))
        h_ctx = self.out_norm(h_attn + fused)
        e_ctx = F.normalize(h_ctx.float(), p=2, dim=-1)

        prag_logits: Optional[Dict[str, torch.Tensor]] = None
        if self.use_pragmatic_head:
            h_f = h_ctx.float()
            prag_logits = {
                "target": self.head_target(h_f),
                "stance": self.head_stance(h_f),
                "function": self.head_function(h_f),
                "ctx_req": self.head_ctx_req(h_f),
            }

        return {"e_ctx": e_ctx, "h_ctx": h_ctx, "pragmatic_logits": prag_logits}


class MemeEncoder(nn.Module):
    """Encodes candidate memes from VL + SigLIP2 + train-fold reply centroid + visual metadata."""

    def __init__(
        self,
        vl_dim: int,
        siglip_dim: int,
        text_dim: int,
        meta_dim: int = 8,
        embed_dim: int = 512,
        dropout: float = 0.25,
        reply_dropout: float = 0.30,
        use_reply_centroid: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.reply_dropout = reply_dropout
        self.use_reply_centroid = use_reply_centroid

        self.proj_vl = _ModalityProjector(vl_dim, embed_dim, dropout)
        self.proj_sig = _ModalityProjector(siglip_dim, embed_dim, dropout)
        self.proj_meta = nn.Sequential(
            nn.Linear(meta_dim, embed_dim // 4),
            nn.LayerNorm(embed_dim // 4),
            nn.GELU(),
        )
        self.vis_skip = nn.Linear(embed_dim * 2, embed_dim)

        in_fused = embed_dim * 2 + (embed_dim // 4)
        if use_reply_centroid:
            self.proj_reply = _ModalityProjector(text_dim, embed_dim, dropout)
            in_fused += embed_dim + 1  # +1 for active_reply_mask indicator

        self.fusion_mlp = nn.Sequential(
            nn.Linear(in_fused, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
        )
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        meme_vl: torch.Tensor,
        meme_siglip: torch.Tensor,
        meme_reply: torch.Tensor,
        has_reply: torch.Tensor,
        visual_meta: torch.Tensor,
    ) -> torch.Tensor:
        h_vl = self.proj_vl(meme_vl)
        h_sig = self.proj_sig(meme_siglip)
        h_meta = self.proj_meta(visual_meta.to(h_vl.dtype))
        skip = self.vis_skip(torch.cat([h_vl, h_sig], dim=-1))

        parts = [h_vl, h_sig, h_meta]
        if self.use_reply_centroid:
            active_mask = has_reply.unsqueeze(-1).to(h_vl.dtype)
            if self.training and self.reply_dropout > 0.0:
                keep = (torch.rand_like(active_mask) >= self.reply_dropout).to(h_vl.dtype)
                active_mask = active_mask * keep
            h_rep = self.proj_reply(meme_reply) * active_mask
            parts.extend([h_rep, active_mask])

        fused = self.fusion_mlp(torch.cat(parts, dim=-1))
        h_meme = self.out_norm(skip + fused)
        return F.normalize(h_meme.float(), p=2, dim=-1)


class PragmaticDualEncoder(nn.Module):
    """Full-catalog contrastive dual-encoder with auxiliary pragmatic prediction heads."""

    def __init__(
        self,
        vl_dim: int,
        siglip_dim: int,
        text_dim: int,
        embed_dim: int = 512,
        num_heads: int = 4,
        dropout: float = 0.25,
        reply_dropout: float = 0.30,
        struct_dim: int = STRUCT_FEAT_DIM,
        temperature_init: float = 0.07,
        temperature_min: float = 0.03,
        temperature_max: float = 0.20,
        use_pragmatic_head: bool = True,
        use_reply_centroid: bool = True,
    ):
        super().__init__()
        self.temperature_min = float(temperature_min)
        self.temperature_max = float(temperature_max)
        self.context_encoder = ContextEncoder(
            vl_dim=vl_dim,
            siglip_dim=siglip_dim,
            text_dim=text_dim,
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            struct_dim=struct_dim,
            use_pragmatic_head=use_pragmatic_head,
        )
        self.meme_encoder = MemeEncoder(
            vl_dim=vl_dim,
            siglip_dim=siglip_dim,
            text_dim=text_dim,
            embed_dim=embed_dim,
            dropout=dropout,
            reply_dropout=reply_dropout,
            use_reply_centroid=use_reply_centroid,
        )
        self.log_scale = nn.Parameter(
            torch.tensor(math.log(1.0 / float(temperature_init)), dtype=torch.float32)
        )

    @property
    def has_pragmatic_head(self) -> bool:
        return self.context_encoder.use_pragmatic_head

    def get_logit_scale(self) -> torch.Tensor:
        return self.log_scale.exp().clamp(
            min=1.0 / self.temperature_max,
            max=1.0 / self.temperature_min,
        )

    def encode_context(self, batch: Dict[str, torch.Tensor]) -> Dict[str, object]:
        return self.context_encoder(
            root_vl=batch["root_vl"],
            root_siglip=batch["root_siglip"],
            root_txt=batch["root_txt"],
            parent_vl=batch["parent_vl"],
            parent_siglip=batch["parent_siglip"],
            parent_txt=batch["parent_txt"],
            modality_mask=batch["modality_mask"],
            struct_feat=batch["struct_feat"],
        )

    def encode_all_memes(self, catalog_tensors: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.meme_encoder(
            meme_vl=catalog_tensors["meme_vl"],
            meme_siglip=catalog_tensors["meme_siglip"],
            meme_reply=catalog_tensors["meme_reply"],
            has_reply=catalog_tensors["has_reply"],
            visual_meta=catalog_tensors["visual_meta"],
        )

    def forward(
        self,
        ctx_batch: Dict[str, torch.Tensor],
        catalog_tensors: Dict[str, torch.Tensor],
    ) -> Dict[str, object]:
        ctx_out = self.encode_context(ctx_batch)
        e_ctx = ctx_out["e_ctx"]
        e_meme = self.encode_all_memes(catalog_tensors)
        scale = self.get_logit_scale()
        logits = scale * torch.matmul(e_ctx, e_meme.t())
        return {
            "logits": logits,
            "e_ctx": e_ctx,
            "e_meme": e_meme,
            "pragmatic_logits": ctx_out["pragmatic_logits"],
            "temperature": 1.0 / scale,
        }
