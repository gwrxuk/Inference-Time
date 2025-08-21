"""
Acceleration Modules

Collection of inference acceleration techniques for reasoning-centric LLMs,
including speculative decoding, parallel reasoning, adaptive control, and model compression.
"""

from .base import AccelerationModule
from .speculative_decoding import SpeculativeDecoding
from .parallel_branches import ParallelBranches
from .adaptive_controller import AdaptiveController
from .model_compression import ModelCompression

__all__ = [
    "AccelerationModule",
    "SpeculativeDecoding",
    "ParallelBranches", 
    "AdaptiveController",
    "ModelCompression",
]
