"""
Evaluation Framework

Comprehensive evaluation system for reasoning-centric LLMs with
benchmarks, metrics, and analysis tools for acceleration techniques.
"""

from .benchmarks import BenchmarkSuite, GSM8K, MathDataset, LogicalDeduction, StrategyQA, TowerOfHanoi
from .metrics import MetricsCalculator, AccuracyMetric, SpeedMetric, EfficiencyMetric
from .evaluator import ReasoningEvaluator
from .analysis import ResultAnalyzer, TradeoffAnalyzer

__all__ = [
    "BenchmarkSuite",
    "GSM8K",
    "MathDataset", 
    "LogicalDeduction",
    "StrategyQA",
    "TowerOfHanoi",
    "MetricsCalculator",
    "AccuracyMetric",
    "SpeedMetric",
    "EfficiencyMetric",
    "ReasoningEvaluator",
    "ResultAnalyzer",
    "TradeoffAnalyzer",
]
