# SPDX-License-Identifier: Apache-2.0
"""SM80 prequantized W8A8-INT8 routed-MoE dispatch via DeepGEMM."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from sglang.srt.layers.moe import get_moe_a2a_backend, get_moe_runner_backend
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8MoEMethod

if TYPE_CHECKING:
    from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
    from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput

logger = logging.getLogger(__name__)
_MAX_NATIVE_TOKENS = 8192


class A100W8A8MoEMethod(W8A8Int8MoEMethod):
    """Run prequantized W8A8-INT8 routed experts through DeepGEMM SM80 kernels."""

    @classmethod
    def from_layer(cls, layer: FusedMoE, quant_config) -> A100W8A8MoEMethod | None:
        config = layer.moe_runner_config
        if (
            not torch.cuda.is_available()
            or torch.cuda.get_device_capability() != (8, 0)
            or layer.moe_ep_size != 1
            or not get_moe_a2a_backend().is_none()
            or not (get_moe_runner_backend().is_triton() or get_moe_runner_backend().is_auto())
            or layer.with_bias
            or layer.num_fused_shared_experts
            or layer.params_dtype != torch.bfloat16
            or layer.top_k != 6
            or layer.hidden_size % 64 != 0
            or layer.intermediate_size_per_partition % 64 != 0
            or not config.is_gated
            or config.activation != "silu"
            or config.apply_router_weight_on_input
            or config.no_combine
            or config.routed_scaling_factor not in (None, 1.0)
            or config.gemm1_alpha is not None
            or config.gemm1_clamp_limit is not None
            or config.swiglu_limit is not None
        ):
            return None
        return cls(quant_config)

    def __init__(self, quant_config):
        super().__init__(quant_config)
        from deep_gemm import _C
        from deep_gemm.sm80_int8_moe import sm80_w8a8_moe_forward

        required = (
            "build_moe_route",
            "per_token_quant_int8",
            "silu_and_mul_quant_int8",
            "m_grouped_gemm_int8_int8_bf16_nt_nopad",
        )
        if not all(callable(getattr(_C, name, None)) for name in required):
            raise RuntimeError("SM80 W8A8 MoE requires DeepGEMM SM80 INT8 extension")
        self._forward_native = sm80_w8a8_moe_forward

    @torch.no_grad()
    def process_weights_after_loading(self, layer):
        super().process_weights_after_loading(layer)
        if getattr(layer, "layer_id", None) == 1:
            logger.info("SM80 W8A8 MoE enabled with loaded INT8 expert weights")

    def apply(self, layer, dispatch_output: StandardDispatchOutput):
        x = dispatch_output.hidden_states
        weights = dispatch_output.topk_output.topk_weights
        ids = dispatch_output.topk_output.topk_ids
        if (
            not 0 < x.shape[0] <= _MAX_NATIVE_TOKENS
            or not x.is_contiguous()
            or not ids.is_contiguous()
            or not weights.is_contiguous()
            or x.dtype != torch.bfloat16
            or weights.dtype != torch.float32
            or ids.dtype not in (torch.int32, torch.int64)
        ):
            return super().apply(layer, dispatch_output)
        return StandardCombineInput(
            hidden_states=self._forward_native(
                x,
                ids,
                weights,
                layer.w13_weight,
                layer.w13_weight_scale,
                layer.w2_weight,
                layer.w2_weight_scale,
                align_fn=moe_align_block_size,
            )
        )
