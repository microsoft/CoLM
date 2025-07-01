import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from dataclasses import dataclass, field, asdict
from typing import Optional, List, Any, Literal
from MatLM.models import (
    model_utils,
    register_model,
    register_model_configuration,
    register_model_architecture,
)


@register_model_configuration("MatryoshkaTransformer")
@dataclass
class MatryoshkaTransformerConfig:
    vocab_size: int = field(
        default=-1,
        metadata={"help": "The number of vocabulary, determined by tokenizer."},
    )
    dim: int = field(
        default=4096,
        metadata={"help": "The dimension size of hidden feature."}
    )
    hidden_dim: int = field(
        default=11008,
        metadata={"help": "The dimension size of FFN layer."}
    )
    n_layers: int = field(
        default=32,
        metadata={"help": "The number of layers."}
    )
    n_head: int = field(
        default=32,
        metadata={"help": "The number of attention heads."}
    )
    norm_eps: float = field(
        default=1e-5,
        metadata={"help": "The value for RMS norm."}
    )
    theta: float = field(
        default=10000.0,
        metadata={"help": "The theta parameters."}
    )
    max_seq_len: int = field(
        default=2048,
        metadata={"help": "The maximum sequence length."}
    )
    matryoshka_setting: List[int] = field(
        default_factory=lambda: [1, 1, 2, 4, 8, 16],
        metadata={"help": "The matryoshka setting for Matryoshka Transformer."}
    )
    tied_weight: bool = field(
        default=False,
        metadata={"help": "Tied word embeddings with output layer."}
    )
    attn_implementation: Literal["vanilla", "flash_attn", "sdpa"] = field(
        default="flash_attn",
        metadata={"help": "The implementation of attention."}
    )

    @property
    def dict(self):
        return {k: str(v) for k, v in asdict(self).items()}


def convert_heads_to_dimensions(dim: int, heads: List[int] = [8, 8, 16], cumsum: bool = False) -> np.array:
    assert dim % sum(heads) == 0, f"The sum of {heads} should be divisible by {dim}."
    head_dim = dim // sum(heads)
    if cumsum:
        heads = np.cumsum(heads)
    return np.array(heads) * head_dim


class MatryoshkaOps:

    def __init__(
        self,
        dim: int = 4096,
        hidden_dim: int = None,
        matryoshka_setting: List[int] = [1, 1, 2, 4, 8, 16],
    ):
        self.dim = dim
        self.hidden_dim = hidden_dim or dim
        self.matryoshka_setting = matryoshka_setting

        self.input_dims = convert_heads_to_dimensions(dim, matryoshka_setting, cumsum=True)
        self.output_dims = convert_heads_to_dimensions(self.hidden_dim, matryoshka_setting)

    def __call__(self, x: torch.Tensor, head: int = None) -> torch.Tensor:
        if head is None:
            return x
        assert (
            0 <= head < len(self.input_dims)
        ), f"The head id should be in [0, {len(self.input_dims)})."
        input_dim = self.input_dims[head]
        return x[..., :input_dim]

    def __len__(self):
        return len(self.input_dims)

    @property
    def base_dim(self):
        return self.input_dims[0]


class MatryoshkaLinear(nn.Module):

    def __init__(
        self, 
        dim: int = 4096,
        hidden_dim: int = None,
        matryoshka_setting: List[int] = [1, 1, 2, 4, 8, 16],
        bias=False
    ):
        super().__init__()
        self.dim = dim
        self.hidden_dim = hidden_dim or dim
        self.matryosha_setting = matryoshka_setting

        self.input_dims = convert_heads_to_dimensions(self.dim, matryoshka_setting, cumsum=True)
        self.output_dims = convert_heads_to_dimensions(self.hidden_dim, matryoshka_setting)

        self.mlps = nn.ModuleList([
            nn.Linear(indim, outdim, bias=bias)
            for indim, outdim in zip(self.input_dims, self.output_dims)
        ])

    def forward(self, x: torch.Tensor, head: int = None) -> torch.Tensor:
        if head is None:
            outputs = [self.mlps[i](x[..., :indim]) for i, indim in enumerate(self.input_dims)]
        else:
            assert (
                0 <= head < len(self.input_dims)
            ), f"The head id should be in [0, {len(self.input_dims)})."
            # Can be optimized
            outputs = [self.mlps[i](x[..., :indim]) for i, indim in enumerate(self.input_dims[:head + 1])]
        return torch.cat(outputs, dim=-1)


class MatryoshkaRMSNorm(nn.Module):

    # Can be optimized
    def __init__(self, dim: int, eps: float = 1e-6, matryoshka_setting: List[int] = [1, 1, 2, 4, 8, 16]):
        super().__init__()
        self.ops = MatryoshkaOps(dim, matryoshka_setting=matryoshka_setting)
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        # Reshape the final dim as [dim // base_dim, base_dim]
        x = x.view(*x.shape[:-1], -1, self.ops.base_dim)
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
    
    def forward(self, x: torch.Tensor, head: int = None) -> torch.Tensor:
        x = self.ops(x, head=head)
        output = self._norm(x.float()).type_as(x).view_as(x)
        return output * self.weight[:x.shape[-1]]


class MatryoshkaFFN(nn.Module):

    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        matryoshka_setting: List[int] = [1, 1, 2, 4, 8, 16],
    ):
        super().__init__()

        self.w1 = MatryoshkaLinear(dim, hidden_dim, matryoshka_setting=matryoshka_setting)
        self.w2 = MatryoshkaLinear(hidden_dim, dim, matryoshka_setting=matryoshka_setting)
        self.w3 = MatryoshkaLinear(dim, hidden_dim, matryoshka_setting=matryoshka_setting)

    def forward(self, x: torch.Tensor, head: int = None) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x, head)) * self.w3(x, head), head)


class MatryoshkaAttention(nn.Module):

    def __init__(
        self,
        dim: int,
        n_head: int,
        matryoshka_setting: List[int] = [1, 1, 2, 4, 8, 16],
        attn_impl: str = "vanilla",
        dropout: float = 0.0,
    ):
        super().__init__()
        assert sum(matryoshka_setting) == n_head

        self.n_head = n_head # The head number of query
        self.head_dim = dim // n_head
        self.n_kv_head = matryoshka_setting[0]
        self.dropout = dropout
        self.ops = MatryoshkaOps(dim, matryoshka_setting=matryoshka_setting)

        self.wq = MatryoshkaLinear(
            dim=dim,
            matryoshka_setting=matryoshka_setting,
            bias=False,
        )
        # For key / value, we only use the first matryoshka head.
        self.wk = MatryoshkaLinear(
            self.n_kv_head * self.head_dim,
            matryoshka_setting=[matryoshka_setting[0]],
            bias=False,
        )
        self.wv = MatryoshkaLinear(
            self.n_kv_head * self.head_dim,
            matryoshka_setting=[matryoshka_setting[0]],
            bias=False,
        )
        self.wo = MatryoshkaLinear(
            dim=dim,
            matryoshka_setting=matryoshka_setting,
            bias=False,
        )
        self.attn_impl = attn_impl

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        matryoshka_head: int = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.ops(x, head=matryoshka_head)
        bsz, seqlen, dim = x.shape
        n_q_head = dim // self.head_dim
        n_rep = n_q_head // self.n_kv_head

        xq, xk, xv = self.wq(x, matryoshka_head), self.wk(x), self.wv(x)
        xq = xq.view(bsz, seqlen, n_q_head, self.head_dim)
        xk = xk.view(bsz, seqlen, self.n_kv_head, self.head_dim)
        xv = xv.view(bsz, seqlen, self.n_kv_head, self.head_dim)

        # [bsz, seqlen, n_head, head_dim]
        output = model_utils.attention_forward(
            xq, xk, xv, mask=mask, dropout=self.dropout, causal=True, attn_impl=self.attn_impl, freqs_cis=freqs_cis
        )
        # [bsz, seqlen, dim]
        output = output.view(bsz, seqlen, -1)
        return self.wo(output, matryoshka_head)


class MatryoshkaTransformerLayer(nn.Module):

    def __init__(self, args: MatryoshkaTransformerConfig):
        super().__init__()

        self.attention = MatryoshkaAttention(
            dim=args.dim,
            n_head=args.n_head,
            matryoshka_setting=args.matryoshka_setting,
            attn_impl=args.attn_implementation,
        )
        self.ffn = MatryoshkaFFN(
            dim=args.dim,
            hidden_dim=args.hidden_dim,
            matryoshka_setting=args.matryoshka_setting,
        )
        self.attention_norm = MatryoshkaRMSNorm(
            dim=args.dim,
            eps=args.norm_eps,
            matryoshka_setting=args.matryoshka_setting
        )
        self.ffn_norm = MatryoshkaRMSNorm(
            dim=args.dim,
            eps=args.norm_eps,
            matryoshka_setting=args.matryoshka_setting
        )
        self.ops = MatryoshkaOps(args.dim, matryoshka_setting=args.matryoshka_setting)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        head: int = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.ops(x, head=head)
        h = x + self.attention(
            self.attention_norm(x, head=head),
            freqs_cis=freqs_cis,
            matryoshka_head=head,
            mask=mask,
        )
        out = h + self.ffn(
            self.ffn_norm(x, head=head),
            head=head
        )
        return out


class MatryoshkaEmbedding(nn.Embedding):

    def __init__(
        self,
        dim: int,
        vocab_size: int, 
        matryoshka_setting: List[int] = [1, 1, 2, 4, 8, 16],
        padding_idx: Optional[int] = None,
    ):
        super().__init__(vocab_size, dim, padding_idx)

        self.output_dims = convert_heads_to_dimensions(dim, matryoshka_setting, cumsum=True)
        self.n_heads = len(matryoshka_setting)

    def forward(self, tokens: torch.Tensor, head: int = None) -> torch.Tensor:
        if head is None:
            return F.embedding(tokens, self.weight, self.padding_idx)
        else:
            assert (
                head < self.n_heads
            ), f"The head should be smaller than {self.n_heads}"
            dim = self.output_dims[head]
            return F.embedding(tokens, self.weight[:, :dim], self.padding_idx)


class MatryoshkaLMHead(nn.Module):

    def __init__(
        self,
        dim: int = 4096,
        vocab_size: int = None,
        matryoshka_setting: List[int] = [1, 1, 2, 4, 8, 16],
        weight: torch.nn.Parameter = None,
    ):
        super().__init__()
        self.ops = MatryoshkaOps(dim, matryoshka_setting=matryoshka_setting)
        self.dim = dim
        self.vocab_size = vocab_size
        if weight is None:
            weight = nn.Linear(dim, vocab_size, bias=False).weight
        self.weight = weight

    def forward(self, x: torch.Tensor, head: int = None, return_all_logits: bool = False) -> Any:
        x = self.ops(x, head=head)
        
        if not return_all_logits:
            if head is None:
                return F.linear(x, self.weight)
            else:
                dim = self.ops.input_dims[head]
                return F.linear(x, self.weight[..., :dim])
        else:
            # Can be optimized
            if head is None:
                head = len(self.ops)
            else:
                head = head + 1

            outputs, input_offset, logits = [], 0, 0.0
            for indim in self.ops.output_dims[:head]:
                logits += F.linear(
                    x[..., input_offset:input_offset + indim],
                    self.weight[..., input_offset:input_offset + indim]
                )
                input_offset += indim
                outputs.append(logits)
            return outputs

    def __str__(self):
        return f"MatryoshkaLMHead(dim={self.dim}, vocab_size={self.vocab_size})"


@register_model("MatryoshkaTransformer")
class MatryoshkaTransformer(nn.Module):

    def __init__(self, args: MatryoshkaTransformerConfig):
        super().__init__()
        self.args = args
        self.vocab_size = args.vocab_size
        self.n_layers = args.n_layers

        self.tok_embeddings = MatryoshkaEmbedding(
            args.dim, args.vocab_size, args.matryoshka_setting,
        )
        self.layers = nn.ModuleList([
            MatryoshkaTransformerLayer(args) for _ in range(args.n_layers)
        ])

        self.norm = MatryoshkaRMSNorm(
            args.dim, args.norm_eps, args.matryoshka_setting,
        )
        self.freqs_cis = model_utils.precompute_freqs_cis(
            args.dim // args.n_head, args.max_seq_len * 2, args.theta
        )
        self.output = MatryoshkaLMHead(
            args.dim, args.vocab_size, args.matryoshka_setting
        )

    @classmethod
    def build_model(cls, args: MatryoshkaTransformerConfig):
        return cls(args)

    def forward(
        self,
        tokens: torch.Tensor,
        head: int = None,
        return_all_logits: bool = False,
    ) -> torch.Tensor:
        features = self.extract_features(tokens, head=head)
        output = self.output(features, head=head, return_all_logits=return_all_logits)
        return output

    def extract_features(self, tokens: torch.Tensor, head: int = None) -> torch.Tensor:
        bsz, seqlen = tokens.shape
        h = self.tok_embeddings(tokens, head=head)
        self.freqs_cis = self.freqs_cis.to(h.device)
        mask = model_utils.create_causal_mask(seqlen, device=tokens.device)

        for layer_id, layer in enumerate(self.layers):
            h = layer(h, freqs_cis=self.freqs_cis, mask=mask, head=head)
        h = self.norm(h, head=head)
        return h


@register_model_architecture("MatryoshkaTransformer", "MatryoshkaTransformer")
def base_architecture(args: MatryoshkaTransformerConfig):
    return args


@register_model_architecture("MatryoshkaTransformer", "matryformer_1600M")
def matryoshka_transformer_1600M_standard(args: MatryoshkaTransformerConfig):
    args.matryoshka_setting = [16, 16]
    args.dim = 2048
    args.hidden_dim = 8192
    return args


@register_model_architecture("MatryoshkaTransformer", "matryformer_4B")
def matryoshka_transformer_4B_standard(args: MatryoshkaTransformerConfig):
    args.matryoshka_setting = [8, 8, 8, 8]
    return args


@register_model_architecture("MatryoshkaTransformer", "matryformer_7B")
def matryoshka_transformer_4B_standard(args: MatryoshkaTransformerConfig):
    args.matryoshka_setting = [8, 8, 8, 8]
    args.n_layers = 64
    return args