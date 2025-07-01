import time
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


def convert_heads_to_dimensions(dim: int, heads: List[int] = [8, 8, 16], cumsum: bool = False) -> np.array:
    assert dim % sum(heads) == 0, f"The sum of {heads} should be divisible by {dim}."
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
        
        self.in_features = convert_heads_to_dimensions(self.dim, matryoshka_setting, cumsum=True)
        self.out_features = convert_heads_to_dimensions(self.hidden_dim, matryoshka_setting)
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

            b_off = self.bias_offsets[i]
            b_len = self.out_features[i]
            bias_i = self.param[b_off : b_off + b_len]

            x_i = x[..., :in_f]

            sub_out = x_i.matmul(weight_i.t()) + bias_i
            outs.append(sub_out)

        return torch.cat(outs, dim=-1)


if __name__ == "__main__":
    dim = 4096
    matryoshka_setting = [1, 1, 2, 4, 8, 16]
    batch_size = 32
    dtype = torch.float16

    # Initialize model
    model_v1 = MatryoshkaLinear(dim, dim, matryoshka_setting, True).to("cuda").to(dtype)
    model_v2 = MatryoshkaLinearCondensed(dim, dim, matryoshka_setting, True).to("cuda").to(dtype)
    model_linear = nn.Linear(dim, dim).to("cuda").to(dtype)
    # model_v2.load_state()

    # Input tensor
    x = torch.randn(batch_size, 4096, dim, device="cuda", dtype=dtype)

    # Forward pass
    test_time = 10
    pytorch_v1_time, pytorch_v21_time, pytorch_v22_time, pytorch_linear_time = (
        0,
        0,
        0,
        0,
    )
    # output_triton = model(x)

    for i in range(test_time):
        torch.cuda.synchronize()
        start = time.time()
        with torch.no_grad():
            output_pytorch = model_v1(x)
        torch.cuda.synchronize()
        pytorch_v1_time += time.time() - start
    print("Pytorch V1 Time", pytorch_v1_time / test_time)

    for i in range(test_time):
        torch.cuda.synchronize()
        start = time.time()
        with torch.no_grad():
            output_pytorch = model_v2(x)
            # output_21 = model_v2.pytorch_forward(x).cpu()
            # output_22 = model_v2.optimized_forward(x).cpu()
            # print(torch.allclose(output_21, output_22, atol=1e-2, rtol=1e-2))

        torch.cuda.synchronize()
        pytorch_v21_time += time.time() - start
    print("Pytorch V2.1 Time", pytorch_v21_time / test_time)

    # for i in range(test_time):
    #     torch.cuda.synchronize()
    #     start = time.time()
    #     with torch.no_grad():
    #         output_pytorch = model_v2.triton_forward(x)
    #     torch.cuda.synchronize()
    #     pytorch_v22_time += time.time() - start
    # print("Pytorch V2.2 Time", pytorch_v22_time / test_time)

    for i in range(test_time):
        torch.cuda.synchronize()
        start = time.time()
        with torch.no_grad():
            output_pytorch = model_linear(x)
        torch.cuda.synchronize()
        pytorch_linear_time += time.time() - start
    print("Pytorch Linear Time", pytorch_linear_time / test_time)
    # print(torch.allclose(output_triton, output_pytorch, atol=1e-2, rtol=1e-2))  # Expected: True
