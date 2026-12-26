"""End-to-end count attribution model running frozen Puffin-D inside forward."""

from __future__ import annotations

import torch
import torch.nn as nn

from model.bpnet_puffin_attention import center_crop


class FullSequenceCountTarget(nn.Module):
    """Attribute one stage's predicted log-count through both DNA and Puffin-D paths."""

    def __init__(
        self,
        predictor: nn.Module,
        puffin_model: nn.Module,
        full_context: torch.Tensor,
        puffin_mean: torch.Tensor,
        puffin_std: torch.Tensor,
        model_stage_index: int,
        dna_input_size: int,
        output_size: int,
    ) -> None:
        super().__init__()
        if full_context.ndim != 3 or full_context.shape[:2] != (1, 4):
            raise ValueError(
                "full_context 应为 (1, 4, genome_window)，实际为 "
                f"{tuple(full_context.shape)}"
            )
        if dna_input_size <= 0 or dna_input_size > full_context.shape[-1]:
            raise ValueError(f"无效 dna_input_size={dna_input_size}")
        if output_size <= 0 or output_size > full_context.shape[-1]:
            raise ValueError(f"无效 output_size={output_size}")
        if puffin_mean.ndim != 3 or puffin_std.shape != puffin_mean.shape:
            raise ValueError("Puffin-D mean/std 应为相同的三维广播张量")

        self.predictor = predictor
        self.puffin_model = puffin_model
        self.model_stage_index = int(model_stage_index)
        self.dna_input_size = int(dna_input_size)
        self.output_size = int(output_size)
        self.context_size = int(full_context.shape[-1])
        self.insert_start = (self.context_size - self.dna_input_size) // 2
        self.insert_end = self.insert_start + self.dna_input_size

        # Keep flanks constant; concat preserves gradients to the central DNA.
        self.register_buffer(
            "left_context",
            full_context[..., :self.insert_start].detach(),
            persistent=False,
        )
        self.register_buffer(
            "right_context",
            full_context[..., self.insert_end:].detach(),
            persistent=False,
        )
        self.register_buffer("puffin_mean", puffin_mean.detach(), persistent=False)
        self.register_buffer("puffin_std", puffin_std.detach(), persistent=False)

        # Freeze parameters while keeping input gradients enabled.
        self.predictor.requires_grad_(False)
        self.puffin_model.requires_grad_(False)
        self.predictor.eval()
        self.puffin_model.eval()

    def reconstruct_puffin_input(self, dna: torch.Tensor) -> torch.Tensor:
        """Embed central DNA into the fixed 100 kb flanking context."""
        expected = (4, self.dna_input_size)
        if dna.ndim != 3 or tuple(dna.shape[1:]) != expected:
            raise ValueError(
                f"归因 DNA 应为 (batch, {expected[0]}, {expected[1]})，"
                f"实际为 {tuple(dna.shape)}"
            )
        batch = dna.shape[0]
        return torch.cat((
            self.left_context.expand(batch, -1, -1),
            dna,
            self.right_context.expand(batch, -1, -1),
        ), dim=-1)

    def puffin_features(self, dna: torch.Tensor) -> torch.Tensor:
        """Compute central Puffin-D features dynamically from the 100 kb input."""
        full_sequence = self.reconstruct_puffin_input(dna)
        hidden = self.puffin_model.forward_features(full_sequence)
        return center_crop(hidden, self.output_size)

    def forward(self, dna: torch.Tensor) -> torch.Tensor:
        puffin = self.puffin_features(dna)
        puffin = (puffin - self.puffin_mean) / self.puffin_std
        count = self.predictor(dna, puffin)[1]
        return count[:, self.model_stage_index]


class FullSequenceCountContrastTarget(FullSequenceCountTarget):
    """Attribute the log-count difference (post_stage - pre_stage) end-to-end."""

    def __init__(
        self,
        predictor: nn.Module,
        puffin_model: nn.Module,
        full_context: torch.Tensor,
        puffin_mean: torch.Tensor,
        puffin_std: torch.Tensor,
        pre_stage_index: int,
        post_stage_index: int,
        dna_input_size: int,
        output_size: int,
    ) -> None:
        super().__init__(
            predictor=predictor,
            puffin_model=puffin_model,
            full_context=full_context,
            puffin_mean=puffin_mean,
            puffin_std=puffin_std,
            model_stage_index=post_stage_index,
            dna_input_size=dna_input_size,
            output_size=output_size,
        )
        self.pre_stage_index = int(pre_stage_index)
        self.post_stage_index = int(post_stage_index)
        if self.pre_stage_index == self.post_stage_index:
            raise ValueError("pre_stage_index 与 post_stage_index 不能相同")

    def forward(self, dna: torch.Tensor) -> torch.Tensor:
        puffin = self.puffin_features(dna)
        puffin = (puffin - self.puffin_mean) / self.puffin_std
        count = self.predictor(dna, puffin)[1]
        return count[:, self.post_stage_index] - count[:, self.pre_stage_index]
