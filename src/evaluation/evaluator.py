"""
Reasoning Evaluator

Main evaluation orchestrator that coordinates benchmarks, metrics,
and result analysis for comprehensive evaluation of reasoning systems.
"""

import time
import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import asdict
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

from .benchmarks import BenchmarkSuite, BenchmarkProblem
from .metrics import MetricsCalculator, MetricResult
from .analysis import ResultAnalyzer
from ..reasoning_engine import UnifiedReasoningEngine
from ..reasoning_engine.result import ReasoningResult, ReasoningResultCollection


class ReasoningEvaluator:
    """
    Main evaluator for reasoning systems with acceleration techniques.
    
    Provides comprehensive evaluation across multiple benchmarks with
    detailed performance analysis and comparison capabilities.
    """
    
    def __init__(self, output_dir: str = "results"):
        """
        Initialize the evaluator.
        
        Args:
            output_dir: Directory to save evaluation results
        """
        self.output_dir = output_dir
        self.benchmark_suite = BenchmarkSuite()
        self.metrics_calculator = MetricsCalculator()
        self.result_analyzer = ResultAnalyzer()
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Evaluation history
        self.evaluation_history = []
    
    def evaluate_engine(
        self,
        engine: UnifiedReasoningEngine,
        benchmarks: Optional[List[str]] = None,
        problems_per_benchmark: int = 10,
        strategies: Optional[List[str]] = None,
        save_results: bool = True,
        experiment_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Evaluate a reasoning engine on selected benchmarks.
        
        Args:
            engine: The reasoning engine to evaluate
            benchmarks: List of benchmark names to use (None for all)
            problems_per_benchmark: Number of problems per benchmark
            strategies: List of reasoning strategies to test
            save_results: Whether to save results to disk
            experiment_name: Name for this experiment
            
        Returns:
            Comprehensive evaluation results
        """
        print(f"Starting evaluation of {engine.__class__.__name__}")
        
        if benchmarks is None:
            benchmarks = list(self.benchmark_suite.get_all_benchmarks().keys())
        
        if strategies is None:
            strategies = ["chain_of_thought"]
        
        evaluation_results = {
            "experiment_name": experiment_name or f"eval_{int(time.time())}",
            "engine_config": engine.get_performance_stats(),
            "benchmarks_tested": benchmarks,
            "strategies_tested": strategies,
            "problems_per_benchmark": problems_per_benchmark,
            "results_by_benchmark": {},
            "results_by_strategy": {},
            "overall_metrics": {},
            "timestamp": time.time()
        }
        
        # Evaluate each benchmark
        for benchmark_name in benchmarks:
            print(f"\nEvaluating on {benchmark_name}...")
            
            benchmark = self.benchmark_suite.get_benchmark(benchmark_name)
            if benchmark is None:
                print(f"Warning: Benchmark {benchmark_name} not found")
                continue
            
            problems = benchmark.get_problems(limit=problems_per_benchmark)
            if not problems:
                print(f"Warning: No problems found for {benchmark_name}")
                continue
            
            benchmark_results = self._evaluate_benchmark(
                engine, benchmark_name, problems, strategies
            )
            evaluation_results["results_by_benchmark"][benchmark_name] = benchmark_results
        
        # Aggregate results by strategy
        evaluation_results["results_by_strategy"] = self._aggregate_by_strategy(
            evaluation_results["results_by_benchmark"]
        )
        
        # Calculate overall metrics
        all_results = []
        for benchmark_results in evaluation_results["results_by_benchmark"].values():
            for strategy_results in benchmark_results.values():
                all_results.extend(strategy_results["individual_results"])
        
        if all_results:
            overall_metrics = self.metrics_calculator.calculate_all_metrics(all_results)
            evaluation_results["overall_metrics"] = {
                name: asdict(result) for name, result in overall_metrics.items()
            }
        
        # Save results if requested
        if save_results:
            self._save_evaluation_results(evaluation_results)
        
        # Add to history
        self.evaluation_history.append(evaluation_results)
        
        print(f"\nEvaluation completed. Processed {len(all_results)} problems total.")
        return evaluation_results
    
    def _evaluate_benchmark(
        self,
        engine: UnifiedReasoningEngine,
        benchmark_name: str,
        problems: List[BenchmarkProblem],
        strategies: List[str]
    ) -> Dict[str, Any]:
        """Evaluate engine on a single benchmark with multiple strategies."""
        benchmark_results = {}
        
        for strategy in strategies:
            print(f"  Testing strategy: {strategy}")
            
            strategy_results = []
            start_time = time.time()
            
            for i, problem in enumerate(problems):
                if i % 10 == 0:
                    print(f"    Progress: {i}/{len(problems)}")
                
                try:
                    # Run inference
                    result = engine.solve(
                        question=problem.question,
                        strategy=strategy,
                        task_type=problem.task_type,
                        correct_answer=problem.answer,
                        baseline_comparison=(i == 0)  # Only compare baseline for first problem
                    )
                    
                    strategy_results.append(result)
                    
                except Exception as e:
                    print(f"    Error on problem {problem.id}: {e}")
                    # Create a failure result
                    from ..reasoning_engine.result import ReasoningTrace
                    failure_trace = ReasoningTrace(
                        steps=[],
                        total_tokens=0,
                        total_time=0.0,
                        strategy_used=strategy,
                        acceleration_methods=[]
                    )
                    
                    failure_result = ReasoningResult(
                        answer="",
                        confidence=0.0,
                        reasoning_trace=failure_trace,
                        question=problem.question,
                        correct_answer=problem.answer,
                        task_type=problem.task_type
                    )
                    strategy_results.append(failure_result)
            
            total_time = time.time() - start_time
            
            # Calculate metrics for this strategy
            metrics = self.metrics_calculator.calculate_all_metrics(strategy_results)
            
            benchmark_results[strategy] = {
                "individual_results": strategy_results,
                "metrics": {name: asdict(result) for name, result in metrics.items()},
                "total_evaluation_time": total_time,
                "problems_processed": len(strategy_results)
            }
        
        return benchmark_results
    
    def _aggregate_by_strategy(self, benchmark_results: Dict[str, Any]) -> Dict[str, Any]:
        """Aggregate results across benchmarks by strategy."""
        strategy_aggregates = {}
        
        # Get all strategies
        all_strategies = set()
        for benchmark_data in benchmark_results.values():
            all_strategies.update(benchmark_data.keys())
        
        for strategy in all_strategies:
            strategy_results = []
            
            # Collect all results for this strategy
            for benchmark_data in benchmark_results.values():
                if strategy in benchmark_data:
                    strategy_results.extend(benchmark_data[strategy]["individual_results"])
            
            if strategy_results:
                # Calculate aggregated metrics
                metrics = self.metrics_calculator.calculate_all_metrics(strategy_results)
                
                strategy_aggregates[strategy] = {
                    "total_problems": len(strategy_results),
                    "metrics": {name: asdict(result) for name, result in metrics.items()},
                    "benchmarks_covered": len([
                        b for b in benchmark_results.keys()
                        if strategy in benchmark_results[b]
                    ])
                }
        
        return strategy_aggregates
    
    def compare_engines(
        self,
        engines: List[Tuple[str, UnifiedReasoningEngine]],
        benchmarks: Optional[List[str]] = None,
        problems_per_benchmark: int = 10,
        strategies: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Compare multiple reasoning engines.
        
        Args:
            engines: List of (name, engine) tuples
            benchmarks: Benchmarks to test on
            problems_per_benchmark: Problems per benchmark
            strategies: Strategies to test
            
        Returns:
            Comparison results
        """
        print(f"Comparing {len(engines)} engines...")
        
        engine_results = {}
        
        # Evaluate each engine
        for name, engine in engines:
            print(f"\nEvaluating engine: {name}")
            results = self.evaluate_engine(
                engine=engine,
                benchmarks=benchmarks,
                problems_per_benchmark=problems_per_benchmark,
                strategies=strategies,
                save_results=False,  # We'll save the comparison instead
                experiment_name=f"comparison_{name}"
            )
            engine_results[name] = results
        
        # Create comparison
        comparison = self.result_analyzer.compare_multiple_engines(engine_results)
        
        # Save comparison results
        comparison_file = os.path.join(
            self.output_dir,
            f"engine_comparison_{int(time.time())}.json"
        )
        
        with open(comparison_file, 'w') as f:
            json.dump(comparison, f, indent=2)
        
        print(f"Comparison results saved to {comparison_file}")
        return comparison
    
    def benchmark_acceleration_techniques(
        self,
        base_engine: UnifiedReasoningEngine,
        acceleration_configs: List[Dict[str, Any]],
        benchmark_name: str = "gsm8k",
        num_problems: int = 20
    ) -> Dict[str, Any]:
        """
        Benchmark different acceleration technique configurations.
        
        Args:
            base_engine: Base engine without acceleration
            acceleration_configs: List of acceleration configurations to test
            benchmark_name: Benchmark to use for testing
            num_problems: Number of problems to test
            
        Returns:
            Benchmarking results
        """
        print(f"Benchmarking acceleration techniques on {benchmark_name}")
        
        benchmark = self.benchmark_suite.get_benchmark(benchmark_name)
        if benchmark is None:
            raise ValueError(f"Benchmark {benchmark_name} not found")
        
        problems = benchmark.get_problems(limit=num_problems)
        if not problems:
            raise ValueError(f"No problems found for {benchmark_name}")
        
        results = {
            "benchmark": benchmark_name,
            "num_problems": len(problems),
            "configurations": {}
        }
        
        # Test baseline (no acceleration)
        print("Testing baseline (no acceleration)...")
        baseline_results = []
        
        for problem in problems:
            result = base_engine.solve(
                question=problem.question,
                strategy="chain_of_thought",
                task_type=problem.task_type,
                correct_answer=problem.answer,
                baseline_comparison=False
            )
            baseline_results.append(result)
        
        baseline_metrics = self.metrics_calculator.calculate_all_metrics(baseline_results)
        results["configurations"]["baseline"] = {
            "config": {"acceleration_modules": []},
            "metrics": {name: asdict(result) for name, result in baseline_metrics.items()},
            "results": baseline_results
        }
        
        # Test each acceleration configuration
        for i, config in enumerate(acceleration_configs):
            config_name = config.get("name", f"config_{i}")
            print(f"Testing configuration: {config_name}")
            
            # Create engine with acceleration
            # This is a simplified approach - in practice you'd recreate the engine
            # with the specific acceleration modules
            
            config_results = []
            for problem in problems:
                result = base_engine.solve(
                    question=problem.question,
                    strategy="chain_of_thought",
                    task_type=problem.task_type,
                    correct_answer=problem.answer,
                    baseline_comparison=False
                )
                config_results.append(result)
            
            config_metrics = self.metrics_calculator.calculate_all_metrics(config_results)
            results["configurations"][config_name] = {
                "config": config,
                "metrics": {name: asdict(result) for name, result in config_metrics.items()},
                "results": config_results
            }
        
        # Analyze trade-offs
        from .analysis import TradeoffAnalyzer
        tradeoff_analyzer = TradeoffAnalyzer()
        
        tradeoff_analysis = tradeoff_analyzer.analyze_acceleration_tradeoffs(results)
        results["tradeoff_analysis"] = tradeoff_analysis
        
        return results
    
    def _save_evaluation_results(self, results: Dict[str, Any]):
        """Save evaluation results to disk."""
        # Create filename
        experiment_name = results.get("experiment_name", "evaluation")
        timestamp = int(results.get("timestamp", time.time()))
        filename = f"{experiment_name}_{timestamp}.json"
        filepath = os.path.join(self.output_dir, filename)
        
        # Convert ReasoningResult objects to dictionaries for JSON serialization
        serializable_results = self._make_serializable(results)
        
        # Save to file
        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"Results saved to {filepath}")
    
    def _make_serializable(self, obj: Any) -> Any:
        """Make object JSON serializable."""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, ReasoningResult):
            return obj.to_dict()
        elif hasattr(obj, '__dict__'):
            return self._make_serializable(obj.__dict__)
        else:
            return obj
    
    def load_evaluation_results(self, filepath: str) -> Dict[str, Any]:
        """Load evaluation results from disk."""
        with open(filepath, 'r') as f:
            results = json.load(f)
        return results
    
    def get_evaluation_summary(self) -> Dict[str, Any]:
        """Get summary of all evaluations performed."""
        if not self.evaluation_history:
            return {"message": "No evaluations performed yet"}
        
        summary = {
            "total_evaluations": len(self.evaluation_history),
            "evaluations": []
        }
        
        for eval_result in self.evaluation_history:
            eval_summary = {
                "experiment_name": eval_result.get("experiment_name"),
                "timestamp": eval_result.get("timestamp"),
                "benchmarks_tested": eval_result.get("benchmarks_tested", []),
                "strategies_tested": eval_result.get("strategies_tested", []),
                "overall_accuracy": None,
                "overall_speedup": None
            }
            
            # Extract key metrics if available
            overall_metrics = eval_result.get("overall_metrics", {})
            if "accuracy" in overall_metrics:
                eval_summary["overall_accuracy"] = overall_metrics["accuracy"]["value"]
            if "speedup" in overall_metrics:
                eval_summary["overall_speedup"] = overall_metrics["speedup"]["value"]
            
            summary["evaluations"].append(eval_summary)
        
        return summary
