import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import time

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

        self.weights = nn.ParameterList([
            nn.Parameter(torch.empty(indim, outdim))
            for indim, outdim in zip(self.input_dims, self.output_head_dims)
        ])
        self._init_weights()

    def _init_weights(self):
        std = 0.02
        for weight in self.weights:
            weight.data.normal_(mean=0.0, std=std)

    def forward(self, x: torch.Tensor, head: int = None) -> torch.Tensor:
        if head is None:
            head = len(self.input_dims) - 1
        assert (
            0 <= head < len(self.input_dims)
        ), f"The head id should be in [0, {len(self.input_dims)})."

        B, L = x.shape[0], x.shape[1]
        outputs = torch.zeros(
            B, L, self.output_dims[head], device=x.device, dtype=x.dtype
        )

        for i in range(head + 1):
            grid = lambda META: (
                B, triton.cdiv(L, META['BLOCK_SIZE_M']) * triton.cdiv(self.output_head_dims[i], META['BLOCK_SIZE_N'])
            )
            matmul_kernel[grid](
                x, self.weights[i], outputs,
                L, int(self.output_head_dims[i]), int(self.input_dims[i]), int(sum(self.output_head_dims[:i])),
                x.stride(0), x.stride(1), x.stride(2),
                self.weights[i].stride(0), self.weights[i].stride(1),
                outputs.stride(0), outputs.stride(1), outputs.stride(2),
            )

        return outputs

    def triton_compute(self, x: torch.Tensor, head: int = None) -> torch.Tensor:
        if head is None:
            head = len(self.input_dims) - 1
        assert (
            0 <= head < len(self.input_dims)
        ), f"The head id should be in [0, {len(self.input_dims)})."

        B, L = x.shape[0], x.shape[1]
        outputs = torch.zeros(
            B, L, self.output_dims[head], device=x.device, dtype=x.dtype
        )

        for i in range(head + 1):
            # x_ptr: pointer to x array [b, m, i (self.input_dims[i])] 
            _matmul.apply(
                x,
                self.weights[i],
                outputs,
                B,
                L,
                int(self.output_head_dims[i]),
                int(self.input_dims[i]),
                int(sum(self.output_head_dims[:i])),
            )

        return outputs


class _matmul(torch.autograd.Function):

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w: torch.Tensor,
        o: torch.Tensor,
        B: int,
        L: int,
        N: int,
        K: int,
        S: int,
    ):
        grid = lambda META: (
            B, triton.cdiv(L, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N'])
        )
        matmul_kernel[grid](
            x, w, o,
            L, N, K, S,
            x.stride(0), x.stride(1), x.stride(2),
            w.stride(0), w.stride(1),
            o.stride(0), o.stride(1), o.stride(2),
        )


def get_cuda_autotune_config():
    return [
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4,
                      num_warps=4),
    ]


@triton.autotune(
    configs=get_cuda_autotune_config(),
    key=['M', 'N', 'K'],
)
@triton.jit
def matmul_kernel(
    # Pointers
    # - x_ptr: pointer to x array [b, m, k]
    # - w_ptr: pointer to weight  [k, n]
    # - o_ptr: pointer to output  [b, m, n]
    x_ptr, w_ptr, o_ptr,
    M, N, K, S, 
    # strides
    stride_xb, stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_ob, stride_om, stride_on,
    # META parameters
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid_b  = tl.program_id(axis=0)
    pid_mn = tl.program_id(axis=1)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid_mn // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid_mn % num_pid_in_group) % group_size_m)
    pid_n = (pid_mn % num_pid_in_group) // group_size_m
    #pid_m  = pid_mn // num_pid_n
    #pid_n  = pid_mn % num_pid_n
    
    x_ptrs = tl.make_block_ptr(
        base=x_ptr + pid_b * stride_xb, # [m x k]
        shape=(M, K),
        strides=(stride_xm, stride_xk),
        offsets=(pid_m * BLOCK_SIZE_M, 0),
        block_shape=(BLOCK_SIZE_M, BLOCK_SIZE_K),
        order=(1, 0),
    )
    w_ptrs = tl.make_block_ptr( # block_size_n x block_size_k
        base=w_ptr,
        shape=(K, N),
        strides=(stride_wn, stride_wk),
        offsets=(0, pid_n * BLOCK_SIZE_N),
        block_shape=(BLOCK_SIZE_K, BLOCK_SIZE_N),
        order=(1, 0),
    )
    o_ptrs = tl.make_block_ptr(
        base=o_ptr + pid_b * stride_ob + S, # [m x n]
        shape=(M, N),
        strides=(stride_om, stride_on),
        offsets=(pid_m * BLOCK_SIZE_M, pid_n * BLOCK_SIZE_N),
        block_shape=(BLOCK_SIZE_M, BLOCK_SIZE_N),
        order=(1, 0)
    )
    
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for i in range(0, tl.cdiv(K, BLOCK_SIZE_K)):   
        x = tl.load(x_ptrs, boundary_check=(0,), padding_option='zero')
        w = tl.load(w_ptrs)

        accumulator = tl.dot(x, w, accumulator)
        x_ptrs = tl.advance(x_ptrs, offsets=(0, BLOCK_SIZE_K))
        w_ptrs = tl.advance(w_ptrs, offsets=(BLOCK_SIZE_K, 0))
    
    o = accumulator.to(tl.bfloat16)
    tl.store(o_ptrs, o, boundary_check=(0,))


def test_net(net, inputs, name: str = "standard"):
    total_time = 0.0

    for i in range(10):
        torch.cuda.synchronize()

        start = time.time()
        with torch.no_grad():
            net(inputs)

        torch.cuda.synchronize()
        total_time += time.time() - start
    print(name, "total_time = {}".format(total_time))


def main():
    net = MatryoshkaLinear(dim=4096, matryoshka_setting=[8, 8, 16]).to(torch.bfloat16).to("cuda")
    net1 = nn.Linear(4096, 4096).to(torch.bfloat16).to("cuda")
    x = torch.rand(4, 4096, 4096).to(torch.bfloat16).to("cuda")
    o1 = net(x)
    o2 = net.triton_compute(x)

    if torch.allclose(o2, o1, atol=1e-2, rtol=0):
        print("✅ Triton and Torch match")
    else:
        print("❌ Triton and Torch differ")

if __name__ == '__main__':
    main()