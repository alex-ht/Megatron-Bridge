# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
from random import gammavariate

import torch
from megatron.core.models.gpt.gpt_model import GPTModel
from transformers import AutoConfig, Gemma4ForCausalLM

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import (
    AutoMapping,
    GatedMLPMapping,
    QKVMapping,
)
from megatron.bridge.models.conversion.transformers_compat import (
    rope_local_base_freq_from_hf,
    rope_scaling_factor_from_hf,
    rope_theta_from_hf,
)
from megatron.bridge.models.gemma.gemma4_provider import Gemma4ModelProvider
from megatron.bridge.models.hf_pretrained.causal_lm import PreTrainedCausalLM


# Register Gemma4-specific module types
AutoMapping.register_module_type("Gemma4TEDotProductAttention", "replicated")
AutoMapping.register_module_type("TERowParallelLinearLayerNorm", "row")


@MegatronModelBridge.register_bridge(
    source=Gemma4ForCausalLM,
    target=GPTModel,
    provider=Gemma4ModelProvider,
    model_type="gemma4",
)
class Gemma4ModelBridge(MegatronModelBridge):
    """
    Megatron Bridge for Gemma4 (text decoder)。
    """

    def provider_bridge(self, hf_pretrained: PreTrainedCausalLM) -> Gemma4ModelProvider:
        provider = super().provider_bridge(hf_pretrained)
        hf_config = hf_pretrained.config

        # Precision（與 Gemma3 一樣，從完整 VL config 讀取）
        hf_vl_config = AutoConfig.from_pretrained(hf_pretrained._model_name_or_path)
        params_dtype = self.dtype_from_hf(hf_vl_config, default=torch.float32)
        provider.fp16 = params_dtype == torch.float16
        provider.bf16 = params_dtype == torch.bfloat16
        provider.params_dtype = params_dtype
        provider.autocast_dtype = params_dtype

        # Gemma4-specific
        provider.window_size = hf_config.sliding_window
        provider.rotary_base = (
            rope_local_base_freq_from_hf(hf_config),
            rope_theta_from_hf(hf_config),
        )
        provider.softmax_scale = 1.0  # Gemma4 固定 scaling=1.0
        provider.rope_scaling_factor = rope_scaling_factor_from_hf(hf_config)
        provider.use_per_layer_embeddings = getattr(hf_config, "use_per_layer_embeddings", False)
        provider.hidden_size_per_layer_input = getattr(hf_config, "hidden_size_per_layer_input", 0)
        provider.global_head_dim = getattr(hf_config, "global_head_dim", None)
        provider.head_dim = getattr(hf_config, "head_dim", None)

        return provider

    @classmethod
    def megatron_to_hf_config(cls, provider: Gemma4ModelProvider) -> dict:
        hf_config = super().megatron_to_hf_config(provider)

        if isinstance(provider.rotary_base, tuple):
            rope_local_base_freq, rope_theta = provider.rotary_base
            hf_config["rope_local_base_freq"] = rope_local_base_freq
            hf_config["rope_theta"] = rope_theta

        hf_config["sliding_window"] = provider.window_size
        # Gemma4 沒有 query_pre_attn_scalar，直接省略

        if getattr(provider, "rope_scaling_factor", 1.0) != 1.0:
            hf_config["rope_scaling"] = {
                "factor": provider.rope_scaling_factor,
                "type": "linear",
            }

        return hf_config

    def mapping_registry(self) -> MegatronMappingRegistry:
        mapping = {
            # word embedding
            "embedding.word_embeddings.weight": "model.embed_tokens.weight",
            # attention
            "decoder.layers.*.self_attention.linear_qkv.layer_norm_weight": "model.layers.*.input_layernorm.weight",
            "decoder.layers.*.self_attention.q_layernorm.weight": "model.layers.*.self_attn.q_norm.weight",
            "decoder.layers.*.self_attention.k_layernorm.weight": "model.layers.*.self_attn.k_norm.weight",
            "decoder.layers.*.self_attention.v_layernorm.weight": "model.layers.*.self_attn.v_norm.weight",  # Gemma4 新增
            "decoder.layers.*.self_attention.linear_proj.weight": "model.layers.*.self_attn.o_proj.weight",
            "decoder.layers.*.self_attention.linear_proj.post_layernorm.weight": "model.layers.*.post_attention_layernorm.weight",
            # mlp
            "decoder.layers.*.mlp.linear_fc1.layer_norm_weight": "model.layers.*.pre_feedforward_layernorm.weight",
            "decoder.layers.*.mlp.linear_fc2.weight": "model.layers.*.mlp.down_proj.weight",
            "decoder.layers.*.mlp.linear_fc2.post_layernorm.weight": "model.layers.*.post_feedforward_layernorm.weight",
            # final norm
            "decoder.final_layernorm.weight": "model.norm.weight",
        }
        mapping_list = [AutoMapping(megatron_param=k, hf_param=v) for k, v in mapping.items()]

        mapping_list.extend(
            [
                QKVMapping(
                    megatron_param="decoder.layers.*.self_attention.linear_qkv.weight",
                    q="model.layers.*.self_attn.q_proj.weight",
                    k="model.layers.*.self_attn.k_proj.weight",
                    v="model.layers.*.self_attn.v_proj.weight",
                ),
                GatedMLPMapping(
                    megatron_param="decoder.layers.*.mlp.linear_fc1.weight",
                    gate="model.layers.*.mlp.gate_proj.weight",
                    up="model.layers.*.mlp.up_proj.weight",
                ),
            ]
        )

        return MegatronMappingRegistry(*mapping_list)
