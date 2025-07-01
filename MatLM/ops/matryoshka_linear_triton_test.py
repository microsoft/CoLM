import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

import triton
import triton.language as tl

from typing import List


def convert_heads_to_dims(
    dim: int,
    heads: List[int] = [8, 8, 16],
    cumsum: bool = False
) -> np.array:
    """Map matryoshka heads to the corresponding dimensions (inputs / outputs)."""
    assert dim % sum(heads) == 0, f"{dim} should be divisible by the sum of {heads}."
    head_dim = dim // sum(heads)
    if cumsum:
        heads = np.cumsum(heads)
    return np.array(heads) * head_dim


class MatryoshkaLinearCondensed(nn.Module):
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
        
        self.in_features = convert_heads_to_dims(self.dim, matryoshka_setting, cumsum=True)
        self.out_features = convert_heads_to_dims(self.hidden_dim, matryoshka_setting)
        self.num_heads = len(self.in_features)

        self.weight_sizes = [(in_f, out_f) for in_f, out_f in zip(self.in_features, self.out_features)]
        self.weight_params_count = [in_f * out_f for (in_f, out_f) in self.weight_sizes]
        total_weight_params = sum(self.weight_params_count)
        total_bias_params = sum(self.out_features) if bias else 0

        self.total_params = total_weight_params + total_bias_params
        self.param = nn.Parameter(torch.empty(self.total_params))

        self.weight_offsets = []
        self.bias_offsets = []
        w_cursor = 0
        b_cursor = total_weight_params
        for i in range(self.num_heads):
            self.weight_offsets.append(w_cursor)
            self.bias_offsets.append(b_cursor)
            w_cursor += self.weight_params_count[i]
            b_cursor += self.out_features[i] if bias else 0

    def load_weight(self, mlps):
        with torch.no_grad():
            for i, layer in enumerate(mlps):
                w_off = self.weight_offsets[i]
                w_len = self.weight_params_count[i]
                b_off = self.bias_offsets[i]
                b_len = self.out_features[i]

                weight_flat = layer.weight.data.view(-1)
                bias_flat = layer.bias.data.view(-1)

                if weight_flat.numel() != w_len:
                    raise ValueError(f"Layer {i} mismatch in weight size!")
                if bias_flat.numel() != b_len:
                    raise ValueError(f"Layer {i} mismatch in bias size!")

                self.param.data[w_off : w_off + w_len].copy_(weight_flat)
                self.param.data[b_off : b_off + b_len].copy_(bias_flat) 

    def forward(self, x: torch.Tensor, head: int = None):
        if head is None:
            heads_to_run = range(self.num_heads)
        else:
            heads_to_run = range(head + 1)

        outs = []
        for i in heads_to_run:
            w_off = self.weight_offsets[i]
            w_len = self.weight_params_count[i]
            out_f = self.out_features[i]
            in_f  = self.in_features[i]
            weight_i = self.param[w_off : w_off + w_len].view(out_f, in_f)

            x_i = x[..., :in_f]

            sub_out = x_i.matmul(weight_i.t())
            outs.append(sub_out)

        return torch.cat(outs, dim=-1)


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
        self.matryoshka_setting = matryoshka_setting

        self.input_dims = convert_heads_to_dims(
            self.dim, matryoshka_setting, cumsum=True
        )
        self.output_head_dims = convert_heads_to_dims(
            self.hidden_dim, matryoshka_setting
        )
        self.output_dims = convert_heads_to_dims(
            self.hidden_dim, matryoshka_setting, cumsum=True
        )

        self.mlps = nn.ModuleList([
            nn.Linear(indim, outdim, bias=bias)
            for indim, outdim in zip(self.input_dims, self.output_head_dims)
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

    def triton_forward(self, x: torch.Tensor, head: int = None) -> torch.Tensor:
        if head is None:
            head = len(self.input_dims) - 1
        assert (
            0 <= head < len(self.input_dims)
        ), f"The head id should be in [0, {len(self.input_dims)})."

        # outputs: [bsz, seq, hidden_dim]
        B, L = x.shape[0], x.shape[1]
        outputs = torch.zeros(
            B, L, self.output_dims[head], device=x.device, dtype=x.dtype
        )
        # x:
        #   [L * output_dims[head], output_dims[head], 1]
        # output stride: 
        #   [L * output_dims[head], output_dims[head], 1]
        for i in range(head + 1):
            # input parameters:
            # x_ptr: input tensor, shape is [bsz, seq, dim]
            # w_ptr: weight, shape is [out_dim, in_dim]
            # o_ptr: weight, shape is [bsz, seq, dim]
            offset, I, O = sum(self.output_head_dims[:i]), int(self.input_dims[i]), int(self.output_head_dims[i])
            # pid_o = B * (L // BLOCK_SIZE_M)
            grid = lambda META: (
                B * triton.cdiv(L, META['BLOCK_SIZE_M']) * triton.cdiv(O, META['BLOCK_SIZE_O']),
            )
            matmul_kernel[grid](
                x, self.mlps[i].weight, outputs,
                B, L, I, O, int(offset),
                x.stride(0), x.stride(1), x.stride(2),
                self.mlps[i].weight.stride(0), self.mlps[i].weight.stride(1),
                outputs.stride(0), outputs.stride(1), outputs.stride(2),
                BLOCK_SIZE_M=32,
                BLOCK_SIZE_O=128,
                BLOCK_SIZE_I=64,
            )

        return outputs


@triton.jit
def matmul_kernel(
    # Pointer to matrices
    # x_ptr: input tensor, shape is [bsz, seq, dim]
    # w_ptr: weight, shape is [out_dim, in_dim]
    # o_ptr: weight, shape is [bsz, seq, dim]
    x_ptr, w_ptr, o_ptr,
    # M: bsz, N: seq, I: in_dim, O: out_dim, S: output_start
    B, L, I, O, S, 
    # The stride of each ptr
    stride_xm, stride_xn, stride_xk,
    stride_wo, stride_wi,
    stride_om, stride_on, stride_ok,
    # META parameters
    BLOCK_SIZE_M: tl.constexpr, # block size along seq (2nd dimension)
    BLOCK_SIZE_O: tl.constexpr, # block size along out (3rd dimension)
    BLOCK_SIZE_I: tl.constexpr, # block size along inp (for matmul)
):
    """
        Kernel for compute the matmul O[..., S:S+O] = x[..., :I] x w
        The shape of x[...,  :I  ] is [B, L, I],
        The shape of w             is [O, I]
        The shape of O[..., S:S+O] is [B, L, O]
    """
    # pid is the block id of the outputs 
    

    # pid_i = B * (M / BLOCK_SIZE_M) * (N / BLOCK_SIZE_N)
    # pid_o = (O / BLOCK_SIZE_O)
    pid_i = tl.program_id(axis=0)
    # num_pid_m: The number of pid along the seq dimension
    # num_pid_n: The number of pid along the out dimension
    # num_pid_m * num_pid_n * batch = the number of pid_i (axis=0)
    num_pid_m = tl.cdiv(L, BLOCK_SIZE_M) 
    num_pid_n = tl.cdiv(O, BLOCK_SIZE_O)

    pid_b  = pid_i // (num_pid_m * num_pid_n)
    pid_mn = pid_i % (num_pid_m * num_pid_n)

    pid_m  = pid_mn // num_pid_n
    pid_n  = pid_mn % num_pid_n

    # offset_xm: offset of x along the seq
    offset_xm = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % L
    offset_on = (pid_n * BLOCK_SIZE_O + tl.arange(0, BLOCK_SIZE_O)) % O 
    # create block for input
    offset_ib = tl.arange(0, BLOCK_SIZE_I)
    # create ptrs for x_ptr [BLOCK_SIZE_M, BLOCK_SIZE_I]
    x_ptrs = x_ptr + (
        pid_b * stride_xm + \
        offset_xm[:, None] * stride_xn + \
        offset_ib[None, :] * stride_xk
    )
    # create ptrs for w_ptr [BLOCK_SIZE_O, BLOCK_SIZE_I]
    w_ptrs = w_ptr + (
        offset_on[:, None] * stride_wo + \
        offset_ib[None, :] * stride_wi
    )

    # create output tensor [BLOCK_SIZE_M, BLOCK_SIZE_O]
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_O), dtype=tl.float32)

    for i in range(0, tl.cdiv(I, BLOCK_SIZE_I)):
        x = tl.load(x_ptrs, mask=offset_ib[None, :] < I - BLOCK_SIZE_I, other=0.0)
        w = tl.load(w_ptrs, mask=offset_ib[None, :] < I - BLOCK_SIZE_I, other=0.0)

        accumulator = tl.dot(x, w.T, accumulator)
        x_ptrs += BLOCK_SIZE_I * stride_xk
        w_ptrs += BLOCK_SIZE_I * stride_wi

    o = accumulator.to(tl.float16)

    offset_om = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offset_on = pid_n * BLOCK_SIZE_O + tl.arange(0, BLOCK_SIZE_O) + S
    o_ptrs = o_ptr + (
        pid_b * stride_om + \
        offset_om[:, None] * stride_on + \
        offset_on[None, :] * stride_ok
    )
    o_mask =(offset_om[:, None] < L) & (offset_on[None, :] < (S + O))
    tl.store(o_ptrs, o, mask=o_mask)