"""
Inference-Time Acceleration for Reasoning-Centric LLMs

A unified framework for accelerating inference in reasoning-centric Large Language Models
while maintaining robust performance through various acceleration techniques.
"""

__version__ = "0.1.0"
__author__ = "Research Team"

from .reasoning_engine import UnifiedReasoningEngine
from .acceleration import (
    SpeculativeDecoding,
    ParallelBranches,
    AdaptiveController,
    ModelCompression,
)

__all__ = [
    "UnifiedReasoningEngine",
    "SpeculativeDecoding", 
    "ParallelBranches",
    "AdaptiveController",
    "ModelCompression",
]
