"""Integral PINN method."""

from .surrogate import ResidualBlock, TimeResNet
from .train import train_integral_model

__all__ = ["ResidualBlock", "TimeResNet", "train_integral_model"]
