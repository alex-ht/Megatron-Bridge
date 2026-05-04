import torch
import torch.nn as nn
import torch.nn.functional as F
from megatron.core.extensions.transformer_engine import TENorm
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.core.transformer.transformer_layer import TransformerLayer


class Gemma4PerLayerEmbedding(MegatronModule):
    """
    Gemma4 Per-Layer Embeddings (獨立版 - 簡潔版)
    每個 Transformer Layer 擁有自己獨立的 PLE embedding
    """

    def __init__(
        self,
        config: TransformerConfig,
        vocab_size: int,
        hidden_size_per_layer_input: int,  # ple_dim，通常 128~256
        rms_norm_eps: float = 1e-6,
    ):
        super().__init__(config=config)

        self.ple_dim = hidden_size_per_layer_input
        self.per_layer_input_scale = 2.0**-0.5  # 1/sqrt(2)，與 HF 官方一致

        # Token-identity embedding（每個 layer 獨立）
        self.embed_tokens_per_layer = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=hidden_size_per_layer_input,
        )

        # Context-aware projection
        self.per_layer_model_projection = nn.Linear(
            config.hidden_size,
            hidden_size_per_layer_input,
            bias=False,
        )

        # Norm
        self.per_layer_projection_norm = TENorm(
            config=config,
            hidden_size=hidden_size_per_layer_input,
            eps=rms_norm_eps,
        )

    def forward(
        self,
        input_ids: torch.Tensor,  # [batch, seq_len]
        hidden_states: torch.Tensor,  # [batch, seq_len, hidden_size]
    ) -> torch.Tensor:
        """
        Returns: [batch, seq_len, ple_dim]   ← 只回傳本層需要的 PLE
        """
        # 1. Token-identity
        token_ple = self.embed_tokens_per_layer(input_ids)  # [b, s, ple_dim]

        # 2. Context-aware
        ctx = self.per_layer_model_projection(hidden_states)  # [b, s, ple_dim]
        ctx = ctx * (self.config.hidden_size**-0.5)
        ctx = self.per_layer_projection_norm(ctx)

        # 3. Combine
        ple = (ctx + token_ple) * self.per_layer_input_scale

        return ple


class Gemma4TransformerLayer(TransformerLayer):
    """
    Gemma4 專用 Layer，繼承原生 TransformerLayer，
    額外加入 PLE pathway，但不修改 TransformerLayerSubmodules。
    """

    def __init__(self, config: TransformerConfig, layer_number: int, **kwargs):
        super().__init__(config=config, layer_number=layer_number, **kwargs)

        self.use_ple = getattr(config, "use_per_layer_embeddings", False)
        self.hidden_size_per_layer_input = getattr(config, "hidden_size_per_layer_input", 0)

        if self.use_ple and self.hidden_size_per_layer_input > 0:
            self.per_layer_embedding = Gemma4PerLayerEmbedding(
                config=config,
                vocab_size=config.vocab_size,
                hidden_size_per_layer_input=self.hidden_size_per_layer_input,
                rms_norm_eps=config.rms_norm_eps,
            )

            # PLE pathway 需要的額外模組
            self.per_layer_input_gate = nn.Linear(config.hidden_size, self.hidden_size_per_layer_input, bias=False)
            self.per_layer_projection = nn.Linear(self.hidden_size_per_layer_input, config.hidden_size, bias=False)
            self.post_per_layer_input_norm = TENorm(config, hidden_size=config.hidden_size, eps=config.rms_norm_eps)
            self.layer_scalar = nn.Parameter(torch.ones(1, dtype=config.params_dtype))

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        context=None,
        rotary_pos_emb=None,
        inference_params=None,
        packed_seq_params=None,
        **kwargs,  # 必須接收 input_ids
    ):
        # === 1. 原生 TransformerLayer 的 forward ===
        hidden_states = super().forward(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            context=context,
            rotary_pos_emb=rotary_pos_emb,
            inference_params=inference_params,
            packed_seq_params=packed_seq_params,
            **kwargs,
        )

        # === 2. PLE Pathway（只在啟用時執行）===
        if self.use_ple and hasattr(self, "per_layer_embedding"):
            input_ids = kwargs.get("input_ids") or getattr(context, "input_ids", None)
            if input_ids is None:
                # 如果上層沒傳，可從 kwargs 或其他方式取得（視你的 bridge 而定）
                raise RuntimeError("PLE 需要 input_ids，請確保上層 forward 有傳入")

            residual = hidden_states

            # 取得本層 PLE
            layer_ple = self.per_layer_embedding(input_ids, hidden_states)  # [b, s, ple_dim]

            # Gate + PLE
            gate = self.per_layer_input_gate(hidden_states)
            ple_hidden = F.silu(gate) * layer_ple  # 或使用 config.act_fn
            ple_hidden = self.per_layer_projection(ple_hidden)
            ple_hidden = self.post_per_layer_input_norm(ple_hidden)

            hidden_states = residual + ple_hidden
            hidden_states = hidden_states * self.layer_scalar

        return hidden_states
