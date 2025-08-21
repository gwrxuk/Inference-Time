"""
Evaluation Metrics

Comprehensive metrics for evaluating reasoning performance and
acceleration effectiveness across different dimensions.
"""

import time
import numpy as np
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass
import re
from ..reasoning_engine.result import ReasoningResult, ReasoningResultCollection


@dataclass
class MetricResult:
    """Result of a metric calculation."""
    name: str
    value: float
    unit: str
    description: str
    details: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.details is None:
            self.details = {}


class BaseMetric(ABC):
    """Abstract base class for evaluation metrics."""
    
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
    
    @abstractmethod
    def calculate(
        self,
        results: Union[List[ReasoningResult], ReasoningResultCollection],
        **kwargs
    ) -> MetricResult:
        """Calculate the metric value."""
        pass
    
    def __str__(self) -> str:
        return f"{self.name}: {self.description}"


class AccuracyMetric(BaseMetric):
    """Measures reasoning accuracy."""
    
    def __init__(self, strict_match: bool = True):
        super().__init__(
            "Accuracy",
            "Percentage of correct answers"
        )
        self.strict_match = strict_match
    
    def calculate(
        self,
        results: Union[List[ReasoningResult], ReasoningResultCollection],
        **kwargs
    ) -> MetricResult:
        """Calculate accuracy metric."""
        if isinstance(results, ReasoningResultCollection):
            result_list = results.results
        else:
            result_list = results
        
        if not result_list:
            return MetricResult(
                name=self.name,
                value=0.0,
                unit="percentage",
                description=self.description,
                details={"total_problems": 0, "correct": 0}
            )
        
        correct = 0
        total = len(result_list)
        
        for result in result_list:
            if self._is_correct(result):
                correct += 1
        
        accuracy = (correct / total) * 100
        
        return MetricResult(
            name=self.name,
            value=accuracy,
            unit="percentage",
            description=self.description,
            details={
                "total_problems": total,
                "correct": correct,
                "incorrect": total - correct,
                "strict_match": self.strict_match
            }
        )
    
    def _is_correct(self, result: ReasoningResult) -> bool:
        """Check if a result is correct."""
        if result.correct_answer is None:
            return True  # Assume correct if no ground truth
        
        predicted = self._normalize_answer(result.answer)
        correct = self._normalize_answer(result.correct_answer)
        
        if self.strict_match:
            return predicted == correct
        else:
            # Fuzzy matching for numerical answers
            return self._fuzzy_match(predicted, correct)
    
    def _normalize_answer(self, answer: str) -> str:
        """Normalize answer for comparison."""
        if not answer:
            return ""
        
        # Remove extra whitespace and convert to lowercase
        normalized = answer.strip().lower()
        
        # Extract numerical answers
        numbers = re.findall(r'-?\d+(?:\.\d+)?', normalized)
        if numbers:
            # Return the last number found (common pattern in reasoning)
            return numbers[-1]
        
        # For non-numerical answers, remove punctuation
        normalized = re.sub(r'[^\w\s]', '', normalized)
        return normalized
    
    def _fuzzy_match(self, pred: str, correct: str) -> bool:
        """Fuzzy matching for answers."""
        # Try numerical comparison
        try:
            pred_num = float(pred)
            correct_num = float(correct)
            return abs(pred_num - correct_num) < 1e-6
        except ValueError:
            pass
        
        # String similarity
        return pred == correct


class SpeedMetric(BaseMetric):
    """Measures inference speed."""
    
    def __init__(self):
        super().__init__(
            "Speed",
            "Average inference time per problem"
        )
    
    def calculate(
        self,
        results: Union[List[ReasoningResult], ReasoningResultCollection],
        **kwargs
    ) -> MetricResult:
        """Calculate speed metric."""
        if isinstance(results, ReasoningResultCollection):
            result_list = results.results
        else:
            result_list = results
        
        if not result_list:
            return MetricResult(
                name=self.name,
                value=0.0,
                unit="seconds",
                description=self.description
            )
        
        times = [r.reasoning_trace.total_time for r in result_list if r.reasoning_trace.total_time > 0]
        
        if not times:
            return MetricResult(
                name=self.name,
                value=0.0,
                unit="seconds",
                description=self.description,
                details={"note": "No timing data available"}
            )
        
        avg_time = np.mean(times)
        
        return MetricResult(
            name=self.name,
            value=avg_time,
            unit="seconds",
            description=self.description,
            details={
                "total_problems": len(times),
                "min_time": min(times),
                "max_time": max(times),
                "std_time": np.std(times),
                "median_time": np.median(times)
            }
        )


class SpeedupMetric(BaseMetric):
    """Measures speedup compared to baseline."""
    
    def __init__(self):
        super().__init__(
            "Speedup",
            "Average speedup factor compared to baseline"
        )
    
    def calculate(
        self,
        results: Union[List[ReasoningResult], ReasoningResultCollection],
        **kwargs
    ) -> MetricResult:
        """Calculate speedup metric."""
        if isinstance(results, ReasoningResultCollection):
            result_list = results.results
        else:
            result_list = results
        
        if not result_list:
            return MetricResult(
                name=self.name,
                value=1.0,
                unit="factor",
                description=self.description
            )
        
        speedups = [r.speedup for r in result_list if r.speedup != float('inf') and r.speedup > 0]
        
        if not speedups:
            return MetricResult(
                name=self.name,
                value=1.0,
                unit="factor",
                description=self.description,
                details={"note": "No speedup data available"}
            )
        
        avg_speedup = np.mean(speedups)
        
        return MetricResult(
            name=self.name,
            value=avg_speedup,
            unit="factor",
            description=self.description,
            details={
                "total_problems": len(speedups),
                "min_speedup": min(speedups),
                "max_speedup": max(speedups),
                "std_speedup": np.std(speedups),
                "median_speedup": np.median(speedups),
                "problems_with_speedup": len([s for s in speedups if s > 1.0])
            }
        )


class EfficiencyMetric(BaseMetric):
    """Measures reasoning efficiency (accuracy per unit time)."""
    
    def __init__(self):
        super().__init__(
            "Efficiency",
            "Accuracy per second of reasoning time"
        )
    
    def calculate(
        self,
        results: Union[List[ReasoningResult], ReasoningResultCollection],
        **kwargs
    ) -> MetricResult:
        """Calculate efficiency metric."""
        if isinstance(results, ReasoningResultCollection):
            result_list = results.results
        else:
            result_list = results
        
        if not result_list:
            return MetricResult(
                name=self.name,
                value=0.0,
                unit="accuracy/second",
                description=self.description
            )
        
        # Calculate accuracy
        accuracy_metric = AccuracyMetric()
        accuracy_result = accuracy_metric.calculate(result_list)
        accuracy = accuracy_result.value / 100.0  # Convert percentage to fraction
        
        # Calculate average time
        times = [r.reasoning_trace.total_time for r in result_list if r.reasoning_trace.total_time > 0]
        
        if not times:
            return MetricResult(
                name=self.name,
                value=0.0,
                unit="accuracy/second",
                description=self.description,
                details={"note": "No timing data available"}
            )
        
        avg_time = np.mean(times)
        efficiency = accuracy / avg_time if avg_time > 0 else 0.0
        
        return MetricResult(
            name=self.name,
            value=efficiency,
            unit="accuracy/second",
            description=self.description,
            details={
                "accuracy": accuracy,
                "average_time": avg_time,
                "total_problems": len(result_list)
            }
        )


class TokenEfficiencyMetric(BaseMetric):
    """Measures token usage efficiency."""
    
    def __init__(self):
        super().__init__(
            "Token Efficiency",
            "Average tokens per correct answer"
        )
    
    def calculate(
        self,
        results: Union[List[ReasoningResult], ReasoningResultCollection],
        **kwargs
    ) -> MetricResult:
        """Calculate token efficiency metric."""
        if isinstance(results, ReasoningResultCollection):
            result_list = results.results
        else:
            result_list = results
        
        if not result_list:
            return MetricResult(
                name=self.name,
                value=0.0,
                unit="tokens/correct_answer",
                description=self.description
            )
        
        correct_results = [r for r in result_list if r.is_correct]
        
        if not correct_results:
            return MetricResult(
                name=self.name,
                value=float('inf'),
                unit="tokens/correct_answer",
                description=self.description,
                details={"note": "No correct answers found"}
            )
        
        tokens_per_correct = [r.reasoning_trace.total_tokens for r in correct_results]
        avg_tokens = np.mean(tokens_per_correct)
        
        return MetricResult(
            name=self.name,
            value=avg_tokens,
            unit="tokens/correct_answer",
            description=self.description,
            details={
                "correct_answers": len(correct_results),
                "total_problems": len(result_list),
                "min_tokens": min(tokens_per_correct),
                "max_tokens": max(tokens_per_correct),
                "std_tokens": np.std(tokens_per_correct)
            }
        )


class ConsistencyMetric(BaseMetric):
    """Measures consistency across multiple runs."""
    
    def __init__(self):
        super().__init__(
            "Consistency",
            "Standard deviation of accuracy across runs"
        )
    
    def calculate(
        self,
        results: Union[List[ReasoningResult], ReasoningResultCollection],
        **kwargs
    ) -> MetricResult:
        """Calculate consistency metric."""
        # This metric requires multiple runs data
        # For now, we'll calculate based on confidence scores as a proxy
        
        if isinstance(results, ReasoningResultCollection):
            result_list = results.results
        else:
            result_list = results
        
        if not result_list:
            return MetricResult(
                name=self.name,
                value=1.0,
                unit="std_deviation",
                description=self.description
            )
        
        confidences = [r.confidence for r in result_list]
        consistency = 1.0 - np.std(confidences)  # Higher std = lower consistency
        
        return MetricResult(
            name=self.name,
            value=max(0.0, consistency),
            unit="consistency_score",
            description=self.description,
            details={
                "confidence_std": np.std(confidences),
                "confidence_mean": np.mean(confidences),
                "total_problems": len(result_list)
            }
        )


class TaskTypeMetric(BaseMetric):
    """Measures performance by task type."""
    
    def __init__(self):
        super().__init__(
            "Task Type Performance",
            "Accuracy breakdown by task type"
        )
    
    def calculate(
        self,
        results: Union[List[ReasoningResult], ReasoningResultCollection],
        **kwargs
    ) -> MetricResult:
        """Calculate task type performance."""
        if isinstance(results, ReasoningResultCollection):
            result_list = results.results
        else:
            result_list = results
        
        if not result_list:
            return MetricResult(
                name=self.name,
                value=0.0,
                unit="percentage",
                description=self.description
            )
        
        # Group by task type
        task_groups = {}
        for result in result_list:
            task_type = result.task_type or "unknown"
            if task_type not in task_groups:
                task_groups[task_type] = []
            task_groups[task_type].append(result)
        
        # Calculate accuracy for each task type
        task_accuracies = {}
        accuracy_metric = AccuracyMetric()
        
        for task_type, task_results in task_groups.items():
            acc_result = accuracy_metric.calculate(task_results)
            task_accuracies[task_type] = acc_result.value
        
        # Overall weighted accuracy
        total_problems = len(result_list)
        weighted_accuracy = sum(
            len(task_results) / total_problems * task_accuracies[task_type]
            for task_type, task_results in task_groups.items()
        )
        
        return MetricResult(
            name=self.name,
            value=weighted_accuracy,
            unit="percentage",
            description=self.description,
            details={
                "task_accuracies": task_accuracies,
                "task_counts": {task: len(results) for task, results in task_groups.items()},
                "total_problems": total_problems
            }
        )


class MetricsCalculator:
    """Main calculator for all evaluation metrics."""
    
    def __init__(self):
        self.metrics = {
            "accuracy": AccuracyMetric(),
            "speed": SpeedMetric(),
            "speedup": SpeedupMetric(),
            "efficiency": EfficiencyMetric(),
            "token_efficiency": TokenEfficiencyMetric(),
            "consistency": ConsistencyMetric(),
            "task_type_performance": TaskTypeMetric()
        }
    
    def calculate_all_metrics(
        self,
        results: Union[List[ReasoningResult], ReasoningResultCollection],
        metrics_subset: Optional[List[str]] = None
    ) -> Dict[str, MetricResult]:
        """Calculate all or a subset of metrics."""
        if metrics_subset is None:
            metrics_subset = list(self.metrics.keys())
        
        metric_results = {}
        
        for metric_name in metrics_subset:
            if metric_name in self.metrics:
                try:
                    result = self.metrics[metric_name].calculate(results)
                    metric_results[metric_name] = result
                except Exception as e:
                    print(f"Error calculating {metric_name}: {e}")
                    metric_results[metric_name] = MetricResult(
                        name=metric_name,
                        value=0.0,
                        unit="error",
                        description=f"Error: {str(e)}"
                    )
        
        return metric_results
    
    def add_custom_metric(self, name: str, metric: BaseMetric):
        """Add a custom metric."""
        self.metrics[name] = metric
    
    def get_metric_summary(
        self,
        results: Union[List[ReasoningResult], ReasoningResultCollection]
    ) -> Dict[str, Any]:
        """Get a summary of all metrics."""
        metric_results = self.calculate_all_metrics(results)
        
        summary = {
            "total_problems": len(results.results if isinstance(results, ReasoningResultCollection) else results),
            "metrics": {}
        }
        
        for name, result in metric_results.items():
            summary["metrics"][name] = {
                "value": result.value,
                "unit": result.unit,
                "description": result.description
            }
        
        return summary
    
    def compare_results(
        self,
        baseline_results: Union[List[ReasoningResult], ReasoningResultCollection],
        accelerated_results: Union[List[ReasoningResult], ReasoningResultCollection]
    ) -> Dict[str, Any]:
        """Compare baseline vs accelerated results."""
        baseline_metrics = self.calculate_all_metrics(baseline_results)
        accelerated_metrics = self.calculate_all_metrics(accelerated_results)
        
        comparison = {
            "baseline": {name: result.value for name, result in baseline_metrics.items()},
            "accelerated": {name: result.value for name, result in accelerated_metrics.items()},
            "improvements": {},
            "degradations": {}
        }
        
        for name in baseline_metrics.keys():
            if name in accelerated_metrics:
                baseline_val = baseline_metrics[name].value
                accelerated_val = accelerated_metrics[name].value
                
                if name in ["speed", "token_efficiency"]:
                    # Lower is better for these metrics
                    improvement = (baseline_val - accelerated_val) / baseline_val if baseline_val > 0 else 0
                else:
                    # Higher is better for these metrics
                    improvement = (accelerated_val - baseline_val) / baseline_val if baseline_val > 0 else 0
                
                if improvement > 0:
                    comparison["improvements"][name] = improvement
                elif improvement < 0:
                    comparison["degradations"][name] = abs(improvement)
        
        return comparison
