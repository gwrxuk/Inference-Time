"""
Unified Reasoning Engine

Core engine that integrates various reasoning strategies with acceleration modules
to provide efficient inference-time reasoning for LLMs.
"""

import time
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass

from .strategies import ReasoningStrategy, ChainOfThought, TreeOfThought, SelfConsistency
from .result import ReasoningResult, ReasoningTrace, ReasoningStep
from ..models import ModelWrapper
from ..acceleration import AccelerationModule


@dataclass
class EngineConfig:
    """Configuration for the reasoning engine."""
    base_model: str
    quantization: str = "8bit"  # "none", "8bit", "4bit"
    device: str = "auto"
    max_memory: Optional[Dict[str, str]] = None
    cache_dir: Optional[str] = None
    
    # Default reasoning parameters
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    do_sample: bool = True


class UnifiedReasoningEngine:
    """
    Unified reasoning engine that combines various reasoning strategies
    with acceleration modules for efficient inference.
    """
    
    def __init__(
        self,
        base_model: str,
        acceleration_modules: Optional[List[AccelerationModule]] = None,
        config: Optional[EngineConfig] = None
    ):
        """
        Initialize the reasoning engine.
        
        Args:
            base_model: Name or path of the base language model
            acceleration_modules: List of acceleration modules to apply
            config: Engine configuration
        """
        self.config = config or EngineConfig(base_model=base_model)
        self.acceleration_modules = acceleration_modules or []
        
        # Initialize model wrapper
        self.model = ModelWrapper(
            model_name=base_model,
            quantization=self.config.quantization,
            device=self.config.device,
            max_memory=self.config.max_memory,
            cache_dir=self.config.cache_dir
        )
        
        # Apply acceleration modules to the model
        for module in self.acceleration_modules:
            self.model = module.apply(self.model)
        
        # Available reasoning strategies
        self.strategies = {
            "chain_of_thought": ChainOfThought(),
            "tree_of_thought": TreeOfThought(),
            "self_consistency": SelfConsistency(),
        }
        
        # Metrics tracking
        self.total_queries = 0
        self.total_time = 0.0
        self.total_tokens = 0
    
    def solve(
        self,
        question: str,
        strategy: Union[str, ReasoningStrategy] = "chain_of_thought",
        baseline_comparison: bool = True,
        task_type: str = "",
        correct_answer: Optional[str] = None,
        **generation_kwargs
    ) -> ReasoningResult:
        """
        Solve a reasoning problem using the specified strategy.
        
        Args:
            question: The question or problem to solve
            strategy: Reasoning strategy to use
            baseline_comparison: Whether to run baseline comparison
            task_type: Type of task for categorization
            correct_answer: Ground truth answer for evaluation
            **generation_kwargs: Additional generation parameters
            
        Returns:
            ReasoningResult with answer, trace, and performance metrics
        """
        # Get strategy instance
        if isinstance(strategy, str):
            if strategy not in self.strategies:
                raise ValueError(f"Unknown strategy: {strategy}. Available: {list(self.strategies.keys())}")
            strategy_instance = self.strategies[strategy]
        else:
            strategy_instance = strategy
        
        # Merge generation kwargs with defaults
        gen_kwargs = {
            "max_new_tokens": self.config.max_new_tokens,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "do_sample": self.config.do_sample,
        }
        gen_kwargs.update(generation_kwargs)
        
        # Run accelerated inference
        start_time = time.time()
        answer, reasoning_steps, metadata = strategy_instance.generate_reasoning(
            question, self.model, **gen_kwargs
        )
        accelerated_time = time.time() - start_time
        
        # Count tokens in reasoning steps
        accelerated_tokens = sum(len(step.split()) for step in reasoning_steps)
        
        # Create reasoning trace
        trace_steps = []
        for i, step_content in enumerate(reasoning_steps):
            step = ReasoningStep(
                step_id=i,
                content=step_content,
                confidence=0.8,  # Placeholder - could be computed
                tokens_generated=len(step_content.split()),
                time_taken=accelerated_time / len(reasoning_steps),
                model_used=self.model.model_name
            )
            trace_steps.append(step)
        
        reasoning_trace = ReasoningTrace(
            steps=trace_steps,
            total_tokens=accelerated_tokens,
            total_time=accelerated_time,
            strategy_used=strategy_instance.name,
            acceleration_methods=[module.name for module in self.acceleration_modules]
        )
        
        # Run baseline comparison if requested
        baseline_time = None
        baseline_tokens = None
        
        if baseline_comparison and self.acceleration_modules:
            baseline_time, baseline_tokens = self._run_baseline_comparison(
                question, strategy_instance, **gen_kwargs
            )
        
        # Create result
        result = ReasoningResult(
            answer=answer,
            confidence=metadata.get("consensus_confidence", 0.8),
            reasoning_trace=reasoning_trace,
            baseline_time=baseline_time,
            accelerated_time=accelerated_time,
            baseline_tokens=baseline_tokens,
            accelerated_tokens=accelerated_tokens,
            question=question,
            correct_answer=correct_answer,
            task_type=task_type,
            model_config={
                "base_model": self.config.base_model,
                "quantization": self.config.quantization,
                "acceleration_modules": [m.name for m in self.acceleration_modules],
                "strategy": strategy_instance.name,
                **metadata
            }
        )
        
        # Update metrics
        self.total_queries += 1
        self.total_time += accelerated_time
        self.total_tokens += accelerated_tokens
        
        return result
    
    def _run_baseline_comparison(
        self,
        question: str,
        strategy: ReasoningStrategy,
        **generation_kwargs
    ) -> tuple[float, int]:
        """Run baseline comparison without acceleration modules."""
        # Create baseline model (without acceleration)
        baseline_model = ModelWrapper(
            model_name=self.config.base_model,
            quantization=self.config.quantization,
            device=self.config.device,
            max_memory=self.config.max_memory,
            cache_dir=self.config.cache_dir
        )
        
        # Run baseline inference
        start_time = time.time()
        _, baseline_steps, _ = strategy.generate_reasoning(
            question, baseline_model, **generation_kwargs
        )
        baseline_time = time.time() - start_time
        
        # Count baseline tokens
        baseline_tokens = sum(len(step.split()) for step in baseline_steps)
        
        return baseline_time, baseline_tokens
    
    def add_strategy(self, name: str, strategy: ReasoningStrategy):
        """Add a custom reasoning strategy."""
        self.strategies[name] = strategy
    
    def add_acceleration_module(self, module: AccelerationModule):
        """Add an acceleration module to the engine."""
        self.acceleration_modules.append(module)
        self.model = module.apply(self.model)
    
    def get_performance_stats(self) -> Dict[str, Any]:
        """Get overall performance statistics."""
        if self.total_queries == 0:
            return {"message": "No queries processed yet"}
        
        return {
            "total_queries": self.total_queries,
            "average_time_per_query": self.total_time / self.total_queries,
            "average_tokens_per_query": self.total_tokens / self.total_queries,
            "average_tokens_per_second": self.total_tokens / self.total_time if self.total_time > 0 else 0,
            "acceleration_modules": [m.name for m in self.acceleration_modules],
            "available_strategies": list(self.strategies.keys())
        }
    
    def batch_solve(
        self,
        questions: List[str],
        strategy: Union[str, ReasoningStrategy] = "chain_of_thought",
        task_types: Optional[List[str]] = None,
        correct_answers: Optional[List[str]] = None,
        **generation_kwargs
    ) -> List[ReasoningResult]:
        """
        Solve multiple problems in batch.
        
        Args:
            questions: List of questions to solve
            strategy: Reasoning strategy to use
            task_types: List of task types (optional)
            correct_answers: List of correct answers (optional)
            **generation_kwargs: Additional generation parameters
            
        Returns:
            List of ReasoningResults
        """
        results = []
        
        for i, question in enumerate(questions):
            task_type = task_types[i] if task_types else ""
            correct_answer = correct_answers[i] if correct_answers else None
            
            result = self.solve(
                question=question,
                strategy=strategy,
                task_type=task_type,
                correct_answer=correct_answer,
                baseline_comparison=(i == 0),  # Only compare baseline for first query
                **generation_kwargs
            )
            results.append(result)
        
        return results
    
    def optimize_for_task(self, task_type: str, sample_questions: List[str]) -> Dict[str, Any]:
        """
        Optimize engine configuration for a specific task type.
        
        Args:
            task_type: Type of task to optimize for
            sample_questions: Sample questions to test different configurations
            
        Returns:
            Recommended configuration
        """
        # This is a placeholder for automatic optimization
        # In practice, this would test different combinations of strategies
        # and acceleration modules to find the best configuration
        
        configurations = [
            {"strategy": "chain_of_thought", "temperature": 0.3},
            {"strategy": "tree_of_thought", "temperature": 0.7},
            {"strategy": "self_consistency", "temperature": 0.8},
        ]
        
        best_config = None
        best_score = 0.0
        
        for config in configurations:
            total_score = 0.0
            for question in sample_questions[:3]:  # Test on first 3 questions
                result = self.solve(
                    question,
                    strategy=config["strategy"],
                    temperature=config["temperature"],
                    baseline_comparison=False
                )
                # Score based on speed and confidence
                score = result.confidence / (result.reasoning_trace.total_time + 0.1)
                total_score += score
            
            avg_score = total_score / min(len(sample_questions), 3)
            if avg_score > best_score:
                best_score = avg_score
                best_config = config
        
        return best_config or configurations[0]
