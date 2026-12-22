"""把冻结的 Puffin-D 放入 forward 的端到端 count 归因模型。

训练时，BPNet 分支读取中心 2114 bp DNA，Puffin-D 分支读取同一位点按链方向
定向的 100 kb DNA。常规推理为了效率使用预计算 Puffin-D 隐藏特征；归因时若仍
把该特征当作常量，就会遗漏 ``DNA -> Puffin-D -> count`` 这条路径。

本模块保留每个位点 100 kb 序列的固定两侧背景，只把待归因的中心 2114 bp 嵌回
100 kb 输入，然后在 forward 内依次运行冻结的 Puffin-D 和冻结的最终预测模型。
因此返回的 DNA attribution 同时包含直接 BPNet 路径和间接 Puffin-D 路径。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from model.bpnet_puffin_attention import center_crop


class FullSequenceCountTarget(nn.Module):
    """端到端解释一个阶段的预测 log-count。

    Parameters
    ----------
    predictor
        已训练的 BPNet + Puffin-D 融合模型。
    puffin_model
        官方 Puffin-D 网络；参数被冻结，但保留从输出到输入 DNA 的梯度。
    full_context
        单个位点按链方向定向的 100 kb one-hot，形状为 ``(1, 4, 100000)``。
    puffin_mean, puffin_std
        最终预测模型训练时使用的 Puffin-D 通道标准化统计量。
    model_stage_index
        需要解释的 count 输出通道。
    dna_input_size
        BPNet 分支的中心 DNA 长度，当前为 2114 bp。
    output_size
        Puffin-D 中心隐藏特征及模型 profile 的长度，当前为 1000 bp。
    """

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

        # 两侧参考背景是常量；使用 torch.cat 而不是原位赋值，确保梯度从完整
        # 100 kb Puffin 输入可靠地回传到中心 dna 参数。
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

        # 冻结参数不会切断对输入的梯度；这正是归因模型需要的行为。
        self.predictor.requires_grad_(False)
        self.puffin_model.requires_grad_(False)
        self.predictor.eval()
        self.puffin_model.eval()

    def reconstruct_puffin_input(self, dna: torch.Tensor) -> torch.Tensor:
        """把中心 DNA 嵌回固定的 100 kb 位点背景。"""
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
        """从包含当前中心 DNA 的 100 kb 序列动态计算中央 Puffin-D 特征。"""
        full_sequence = self.reconstruct_puffin_input(dna)
        hidden = self.puffin_model.forward_features(full_sequence)
        return center_crop(hidden, self.output_size)

    def forward(self, dna: torch.Tensor) -> torch.Tensor:
        puffin = self.puffin_features(dna)
        puffin = (puffin - self.puffin_mean) / self.puffin_std
        count = self.predictor(dna, puffin)[1]
        return count[:, self.model_stage_index]


class FullSequenceCountContrastTarget(FullSequenceCountTarget):
    """端到端解释两个阶段预测 log-count 的差值。

    目标严格定义为 ``post_stage - pre_stage``。把差值放在同一个 forward 中，
    并对这一标量直接运行 DeepLIFT-SHAP，可避免分别解释两个阶段时因背景序列
    不同而引入额外差异。Puffin-D 仍在 forward 内动态计算，因此归因同时覆盖
    DNA 的直接分支和 DNA→Puffin-D 的间接分支。
    """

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
