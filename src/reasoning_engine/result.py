"""
Reasoning Result Data Structures

Classes to represent the results of reasoning operations, including
performance metrics and detailed reasoning traces.
"""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import time


@dataclass
class ReasoningStep:
    """Represents a single step in the reasoning process."""
    step_id: int
    content: str
    confidence: float
    tokens_generated: int
    time_taken: float
    model_used: str  # Which model generated this step
    
    
@dataclass
class ReasoningTrace:
    """Complete trace of the reasoning process."""
    steps: List[ReasoningStep]
    total_tokens: int
    total_time: float
    strategy_used: str
    acceleration_methods: List[str]
    
    @property
    def tokens_per_second(self) -> float:
        """Calculate tokens per second for this trace."""
        if self.total_time == 0:
            return 0.0
        return self.total_tokens / self.total_time


@dataclass
class ReasoningResult:
    """Complete result of a reasoning operation."""
    answer: str
    confidence: float
    reasoning_trace: ReasoningTrace
    
    # Performance metrics
    baseline_time: Optional[float] = None
    accelerated_time: Optional[float] = None
    baseline_tokens: Optional[int] = None
    accelerated_tokens: Optional[int] = None
    
    # Metadata
    question: str = ""
    correct_answer: Optional[str] = None
    task_type: str = ""
    model_config: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.model_config is None:
            self.model_config = {}
    
    @property
    def speedup(self) -> float:
        """Calculate speedup compared to baseline."""
        if self.baseline_time is None or self.accelerated_time is None:
            return 1.0
        if self.accelerated_time == 0:
            return float('inf')
        return self.baseline_time / self.accelerated_time
    
    @property
    def token_efficiency(self) -> float:
        """Calculate token efficiency (baseline tokens / accelerated tokens)."""
        if self.baseline_tokens is None or self.accelerated_tokens is None:
            return 1.0
        if self.accelerated_tokens == 0:
            return float('inf')
        return self.baseline_tokens / self.accelerated_tokens
    
    @property
    def is_correct(self) -> bool:
        """Check if the answer is correct (if ground truth is available)."""
        if self.correct_answer is None:
            return True  # Assume correct if no ground truth
        return self.answer.strip().lower() == self.correct_answer.strip().lower()
    
    @property
    def tokens_per_second(self) -> float:
        """Get tokens per second from the reasoning trace."""
        return self.reasoning_trace.tokens_per_second
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "answer": self.answer,
            "confidence": self.confidence,
            "question": self.question,
            "correct_answer": self.correct_answer,
            "task_type": self.task_type,
            "speedup": self.speedup,
            "token_efficiency": self.token_efficiency,
            "is_correct": self.is_correct,
            "tokens_per_second": self.tokens_per_second,
            "total_tokens": self.reasoning_trace.total_tokens,
            "total_time": self.reasoning_trace.total_time,
            "strategy_used": self.reasoning_trace.strategy_used,
            "acceleration_methods": self.reasoning_trace.acceleration_methods,
            "model_config": self.model_config,
            "reasoning_steps": len(self.reasoning_trace.steps),
        }


class ReasoningResultCollection:
    """Collection of reasoning results with aggregate statistics."""
    
    def __init__(self):
        self.results: List[ReasoningResult] = []
    
    def add_result(self, result: ReasoningResult):
        """Add a result to the collection."""
        self.results.append(result)
    
    def add_results(self, results: List[ReasoningResult]):
        """Add multiple results to the collection."""
        self.results.extend(results)
    
    @property
    def accuracy(self) -> float:
        """Calculate overall accuracy."""
        if not self.results:
            return 0.0
        correct = sum(1 for r in self.results if r.is_correct)
        return correct / len(self.results)
    
    @property
    def average_speedup(self) -> float:
        """Calculate average speedup across all results."""
        if not self.results:
            return 1.0
        speedups = [r.speedup for r in self.results if r.speedup != float('inf')]
        return sum(speedups) / len(speedups) if speedups else 1.0
    
    @property
    def average_tokens_per_second(self) -> float:
        """Calculate average tokens per second."""
        if not self.results:
            return 0.0
        tps_values = [r.tokens_per_second for r in self.results if r.tokens_per_second > 0]
        return sum(tps_values) / len(tps_values) if tps_values else 0.0
    
    def get_results_by_task_type(self, task_type: str) -> List[ReasoningResult]:
        """Get results filtered by task type."""
        return [r for r in self.results if r.task_type == task_type]
    
    def get_summary_stats(self) -> Dict[str, Any]:
        """Get summary statistics for the collection."""
        if not self.results:
            return {}
        
        return {
            "total_results": len(self.results),
            "accuracy": self.accuracy,
            "average_speedup": self.average_speedup,
            "average_tokens_per_second": self.average_tokens_per_second,
            "average_confidence": sum(r.confidence for r in self.results) / len(self.results),
            "task_types": list(set(r.task_type for r in self.results if r.task_type)),
            "strategies_used": list(set(r.reasoning_trace.strategy_used for r in self.results)),
            "acceleration_methods": list(set(
                method for r in self.results 
                for method in r.reasoning_trace.acceleration_methods
            )),
        }
