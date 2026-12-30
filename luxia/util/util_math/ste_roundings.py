import math

import torch
from luxia.types import round_t

_NOISE_STD = 1.0 / math.sqrt(12.0)  # σ for uniform-quantization noise, 1-LSB step


class STE_Ceil(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        x_round = torch.ceil(input)
        return x_round

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output  # Bypass gradient unchanged


class STE_Floor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        x_round = torch.floor(input)
        return x_round

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output  # Bypass gradient unchanged


class STE_Round(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        x_round = torch.round(input)
        return x_round

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output  # Bypass gradient unchanged


class STE_Trunc(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        x_round = torch.trunc(input)
        return x_round

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output  # Bypass gradient unchanged


def apply_ste_rounding(x, round_type):

    if round_type == round_t.FLOOR:
        return STE_Floor.apply(x)
    elif round_type == round_t.CEIL:
        return STE_Ceil.apply(x)
    elif round_type == round_t.ROUND:
        return STE_Round.apply(x)
    elif round_type == round_t.TRUNC:
        return STE_Trunc.apply(x)
    elif round_type == round_t.NOISE:
        # Kirtas-style additive Gaussian noise injection.
        # Variance = Δ²/12 for a uniform quantizer with step Δ=1 LSB.
        # Gradients flow naturally (no STE needed).
        return x + torch.randn_like(x) * _NOISE_STD
    else:
        raise ValueError("Invalid rounding type")
