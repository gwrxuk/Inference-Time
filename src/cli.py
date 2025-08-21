"""
Command Line Interface

CLI for the inference acceleration framework providing easy access
to reasoning engines, evaluation tools, and experiment management.
"""

import argparse
import sys
import json
import os
from typing import List, Optional

from reasoning_engine import UnifiedReasoningEngine
from acceleration import SpeculativeDecoding, ParallelBranches, AdaptiveController, ModelCompression
from evaluation import ReasoningEvaluator, BenchmarkSuite


def create_engine_from_args(args) -> UnifiedReasoningEngine:
    """Create a reasoning engine from command line arguments."""
    acceleration_modules = []
    
    # Add speculative decoding if requested
    if args.speculative_decoding:
        draft_model = args.draft_model or "microsoft/DialoGPT-small"
        speculative_module = SpeculativeDecoding(
            draft_model=draft_model,
            num_speculative_tokens=args.speculative_tokens,
            acceptance_threshold=args.acceptance_threshold
        )
        acceleration_modules.append(speculative_module)
    
    # Add parallel branches if requested
    if args.parallel_branches:
        parallel_module = ParallelBranches(
            num_parallel_branches=args.num_branches,
            max_concurrent_expansions=args.max_expansions
        )
        acceleration_modules.append(parallel_module)
    
    # Add adaptive controller if requested
    if args.adaptive_controller:
        adaptive_module = AdaptiveController(
            learning_rate=args.learning_rate,
            exploration_rate=args.exploration_rate
        )
        acceleration_modules.append(adaptive_module)
    
    # Add model compression if requested
    if args.compression:
        compression_module = ModelCompression(
            compression_method=args.compression_method,
            quantization_bits=args.quantization_bits
        )
        acceleration_modules.append(compression_module)
    
    # Create engine
    engine = UnifiedReasoningEngine(
        base_model=args.model,
        acceleration_modules=acceleration_modules,
        quantization=args.quantization,
        device=args.device
    )
    
    return engine


def solve_command(args):
    """Handle the solve command."""
    print(f"Solving: {args.question}")
    
    # Create engine
    engine = create_engine_from_args(args)
    
    # Solve the problem
    result = engine.solve(
        question=args.question,
        strategy=args.strategy,
        task_type=args.task_type,
        baseline_comparison=args.baseline_comparison,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature
    )
    
    # Display results
    print(f"\nAnswer: {result.answer}")
    print(f"Confidence: {result.confidence:.2f}")
    print(f"Strategy: {result.reasoning_trace.strategy_used}")
    print(f"Reasoning steps: {len(result.reasoning_trace.steps)}")
    print(f"Time taken: {result.reasoning_trace.total_time:.2f}s")
    print(f"Tokens generated: {result.reasoning_trace.total_tokens}")
    
    if result.speedup > 1.0:
        print(f"Speedup: {result.speedup:.2f}x")
    
    if args.show_reasoning:
        print("\nReasoning steps:")
        for i, step in enumerate(result.reasoning_trace.steps):
            print(f"{i+1}. {step.content}")
    
    # Save results if requested
    if args.output:
        output_data = result.to_dict()
        with open(args.output, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"\nResults saved to {args.output}")


def batch_solve_command(args):
    """Handle the batch solve command."""
    # Read questions from file
    if not os.path.exists(args.input_file):
        print(f"Error: Input file {args.input_file} not found")
        return
    
    questions = []
    with open(args.input_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                questions.append(line)
    
    print(f"Processing {len(questions)} questions...")
    
    # Create engine
    engine = create_engine_from_args(args)
    
    # Solve all questions
    results = engine.batch_solve(
        questions=questions,
        strategy=args.strategy,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature
    )
    
    # Display results
    for i, (question, result) in enumerate(zip(questions, results)):
        print(f"\n{i+1}. Q: {question}")
        print(f"   A: {result.answer}")
        print(f"   Time: {result.reasoning_trace.total_time:.2f}s")
    
    # Calculate summary statistics
    total_time = sum(r.reasoning_trace.total_time for r in results)
    avg_time = total_time / len(results)
    avg_tokens = sum(r.reasoning_trace.total_tokens for r in results) / len(results)
    
    print(f"\nSummary:")
    print(f"Total questions: {len(results)}")
    print(f"Total time: {total_time:.2f}s")
    print(f"Average time per question: {avg_time:.2f}s")
    print(f"Average tokens per question: {avg_tokens:.1f}")
    
    # Save results if requested
    if args.output:
        output_data = [result.to_dict() for result in results]
        with open(args.output, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"Results saved to {args.output}")


def evaluate_command(args):
    """Handle the evaluate command."""
    print(f"Running evaluation on benchmarks: {args.benchmarks}")
    
    # Create engine
    engine = create_engine_from_args(args)
    
    # Create evaluator
    evaluator = ReasoningEvaluator(args.output_dir)
    
    # Run evaluation
    results = evaluator.evaluate_engine(
        engine=engine,
        benchmarks=args.benchmarks,
        problems_per_benchmark=args.num_problems,
        strategies=args.strategies,
        save_results=True,
        experiment_name=args.experiment_name
    )
    
    # Display summary
    overall_metrics = results.get("overall_metrics", {})
    
    print(f"\nEvaluation Results:")
    print(f"Experiment: {results['experiment_name']}")
    print(f"Benchmarks: {results['benchmarks_tested']}")
    print(f"Strategies: {results['strategies_tested']}")
    
    if "accuracy" in overall_metrics:
        print(f"Overall accuracy: {overall_metrics['accuracy']['value']:.1f}%")
    
    if "speedup" in overall_metrics:
        print(f"Average speedup: {overall_metrics['speedup']['value']:.2f}x")
    
    if "efficiency" in overall_metrics:
        print(f"Efficiency: {overall_metrics['efficiency']['value']:.3f} acc/sec")
    
    print(f"\nDetailed results saved to {args.output_dir}")


def compare_command(args):
    """Handle the compare command."""
    print("Comparing engine configurations...")
    
    # Create baseline engine
    baseline_engine = UnifiedReasoningEngine(
        base_model=args.model,
        quantization=args.quantization,
        device=args.device
    )
    
    # Create accelerated engine
    accelerated_engine = create_engine_from_args(args)
    
    # Create evaluator
    evaluator = ReasoningEvaluator(args.output_dir)
    
    # Compare engines
    comparison_results = evaluator.compare_engines(
        engines=[
            ("baseline", baseline_engine),
            ("accelerated", accelerated_engine)
        ],
        benchmarks=args.benchmarks,
        problems_per_benchmark=args.num_problems,
        strategies=args.strategies
    )
    
    # Display comparison
    print(f"\nComparison Results:")
    
    if "overall_recommendation" in comparison_results:
        rec = comparison_results["overall_recommendation"]
        print(f"Recommended engine: {rec['recommended_engine']}")
        print(f"Overall score: {rec['overall_score']:.3f}")
    
    # Show metric comparisons
    metrics_comparison = comparison_results.get("metrics_comparison", {})
    for metric_name, values in metrics_comparison.items():
        print(f"\n{metric_name.title()}:")
        for engine_name, value in values.items():
            print(f"  {engine_name}: {value:.3f}")
    
    print(f"\nDetailed comparison saved to {args.output_dir}")


def benchmark_command(args):
    """Handle the benchmark command."""
    print(f"Benchmarking acceleration techniques...")
    
    # Create base engine
    base_engine = UnifiedReasoningEngine(
        base_model=args.model,
        quantization=args.quantization,
        device=args.device
    )
    
    # Create evaluator
    evaluator = ReasoningEvaluator(args.output_dir)
    
    # Define acceleration configurations to test
    acceleration_configs = [
        {
            "name": "speculative_decoding",
            "acceleration_modules": [
                {"type": "speculative_decoding", "draft_model": "microsoft/DialoGPT-small"}
            ]
        },
        {
            "name": "parallel_branches",
            "acceleration_modules": [
                {"type": "parallel_branches", "num_branches": 4}
            ]
        },
        {
            "name": "compression",
            "acceleration_modules": [
                {"type": "model_compression", "quantization_bits": 8}
            ]
        }
    ]
    
    # Run benchmark
    results = evaluator.benchmark_acceleration_techniques(
        base_engine=base_engine,
        acceleration_configs=acceleration_configs,
        benchmark_name=args.benchmark,
        num_problems=args.num_problems
    )
    
    # Display results
    print(f"\nBenchmark Results on {args.benchmark}:")
    
    configurations = results.get("configurations", {})
    for config_name, config_data in configurations.items():
        metrics = config_data.get("metrics", {})
        print(f"\n{config_name}:")
        
        if "accuracy" in metrics:
            print(f"  Accuracy: {metrics['accuracy']['value']:.1f}%")
        
        if "speedup" in metrics:
            print(f"  Speedup: {metrics['speedup']['value']:.2f}x")
        
        if "speed" in metrics:
            print(f"  Avg time: {metrics['speed']['value']:.2f}s")
    
    # Show trade-off analysis
    tradeoff_analysis = results.get("tradeoff_analysis", {})
    if tradeoff_analysis:
        recommendations = tradeoff_analysis.get("recommendations", {})
        if recommendations:
            print(f"\nRecommendations:")
            print(f"  For accuracy: {recommendations.get('for_accuracy_priority')}")
            print(f"  For speed: {recommendations.get('for_speed_priority')}")
            print(f"  For balance: {recommendations.get('for_balanced_performance')}")
    
    print(f"\nDetailed results saved to {args.output_dir}")


def list_benchmarks_command(args):
    """Handle the list benchmarks command."""
    benchmark_suite = BenchmarkSuite()
    stats = benchmark_suite.get_suite_stats()
    
    print("Available Benchmarks:")
    print("=" * 50)
    
    for benchmark_name, benchmark_stats in stats["benchmarks"].items():
        print(f"\n{benchmark_name}:")
        print(f"  Task type: {benchmark_stats.get('task_type', 'unknown')}")
        print(f"  Total problems: {benchmark_stats.get('total_problems', 0)}")
        print(f"  Avg question length: {benchmark_stats.get('average_question_length', 0):.1f} words")
        
        difficulty_dist = benchmark_stats.get("difficulty_distribution", {})
        if difficulty_dist:
            print(f"  Difficulty distribution:")
            for difficulty, count in difficulty_dist.items():
                print(f"    {difficulty}: {count}")
    
    print(f"\nTotal benchmarks: {stats['total_benchmarks']}")
    print(f"Total problems: {stats['total_problems']}")
    print(f"Task types: {', '.join(stats['task_types'])}")


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Inference-Time Acceleration for Reasoning-Centric LLMs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Solve a single question
  inference-accel solve "What is 15 * 23?" --model microsoft/DialoGPT-medium

  # Solve with speculative decoding
  inference-accel solve "Complex math problem" --speculative-decoding --draft-model microsoft/DialoGPT-small

  # Evaluate on benchmarks
  inference-accel evaluate --benchmarks gsm8k strategy_qa --num-problems 10

  # Compare baseline vs accelerated
  inference-accel compare --benchmarks gsm8k --speculative-decoding

  # Benchmark acceleration techniques
  inference-accel benchmark --benchmark gsm8k --num-problems 20
        """
    )
    
    # Global arguments
    parser.add_argument("--model", "-m", default="microsoft/DialoGPT-medium",
                       help="Base model to use")
    parser.add_argument("--device", default="auto",
                       help="Device to use (auto, cpu, cuda, mps)")
    parser.add_argument("--quantization", default="8bit",
                       choices=["none", "8bit", "4bit"],
                       help="Model quantization")
    parser.add_argument("--output-dir", default="results",
                       help="Output directory for results")
    
    # Acceleration options
    parser.add_argument("--speculative-decoding", action="store_true",
                       help="Enable speculative decoding")
    parser.add_argument("--draft-model", 
                       help="Draft model for speculative decoding")
    parser.add_argument("--speculative-tokens", type=int, default=4,
                       help="Number of speculative tokens")
    parser.add_argument("--acceptance-threshold", type=float, default=0.9,
                       help="Acceptance threshold for speculative decoding")
    
    parser.add_argument("--parallel-branches", action="store_true",
                       help="Enable parallel branch exploration")
    parser.add_argument("--num-branches", type=int, default=4,
                       help="Number of parallel branches")
    parser.add_argument("--max-expansions", type=int, default=8,
                       help="Max concurrent expansions")
    
    parser.add_argument("--adaptive-controller", action="store_true",
                       help="Enable adaptive controller")
    parser.add_argument("--learning-rate", type=float, default=1e-3,
                       help="Learning rate for adaptive controller")
    parser.add_argument("--exploration-rate", type=float, default=0.1,
                       help="Exploration rate for adaptive controller")
    
    parser.add_argument("--compression", action="store_true",
                       help="Enable model compression")
    parser.add_argument("--compression-method", default="quantization",
                       help="Compression method")
    parser.add_argument("--quantization-bits", type=int, default=8,
                       help="Quantization bits for compression")
    
    # Create subparsers
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Solve command
    solve_parser = subparsers.add_parser("solve", help="Solve a single reasoning problem")
    solve_parser.add_argument("question", help="Question to solve")
    solve_parser.add_argument("--strategy", default="chain_of_thought",
                             choices=["chain_of_thought", "tree_of_thought", "self_consistency"],
                             help="Reasoning strategy")
    solve_parser.add_argument("--task-type", default="",
                             help="Task type for the question")
    solve_parser.add_argument("--baseline-comparison", action="store_true",
                             help="Compare with baseline performance")
    solve_parser.add_argument("--show-reasoning", action="store_true",
                             help="Show detailed reasoning steps")
    solve_parser.add_argument("--max-tokens", type=int, default=512,
                             help="Maximum tokens to generate")
    solve_parser.add_argument("--temperature", type=float, default=0.7,
                             help="Generation temperature")
    solve_parser.add_argument("--output", "-o",
                             help="Save results to file")
    
    # Batch solve command
    batch_parser = subparsers.add_parser("batch", help="Solve multiple problems from file")
    batch_parser.add_argument("input_file", help="File containing questions (one per line)")
    batch_parser.add_argument("--strategy", default="chain_of_thought",
                             help="Reasoning strategy")
    batch_parser.add_argument("--max-tokens", type=int, default=512,
                             help="Maximum tokens to generate")
    batch_parser.add_argument("--temperature", type=float, default=0.7,
                             help="Generation temperature")
    batch_parser.add_argument("--output", "-o",
                             help="Save results to file")
    
    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate on benchmarks")
    eval_parser.add_argument("--benchmarks", nargs="+", 
                            default=["gsm8k"],
                            help="Benchmarks to evaluate on")
    eval_parser.add_argument("--strategies", nargs="+",
                            default=["chain_of_thought"],
                            help="Reasoning strategies to test")
    eval_parser.add_argument("--num-problems", type=int, default=10,
                            help="Number of problems per benchmark")
    eval_parser.add_argument("--experiment-name",
                            help="Name for this experiment")
    
    # Compare command
    compare_parser = subparsers.add_parser("compare", help="Compare baseline vs accelerated")
    compare_parser.add_argument("--benchmarks", nargs="+",
                               default=["gsm8k"],
                               help="Benchmarks to compare on")
    compare_parser.add_argument("--strategies", nargs="+",
                               default=["chain_of_thought"],
                               help="Strategies to test")
    compare_parser.add_argument("--num-problems", type=int, default=10,
                               help="Number of problems per benchmark")
    
    # Benchmark command
    benchmark_parser = subparsers.add_parser("benchmark", help="Benchmark acceleration techniques")
    benchmark_parser.add_argument("--benchmark", default="gsm8k",
                                 help="Benchmark to use")
    benchmark_parser.add_argument("--num-problems", type=int, default=20,
                                 help="Number of problems to test")
    
    # List benchmarks command
    subparsers.add_parser("list-benchmarks", help="List available benchmarks")
    
    # Parse arguments
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    # Execute command
    try:
        if args.command == "solve":
            solve_command(args)
        elif args.command == "batch":
            batch_solve_command(args)
        elif args.command == "evaluate":
            evaluate_command(args)
        elif args.command == "compare":
            compare_command(args)
        elif args.command == "benchmark":
            benchmark_command(args)
        elif args.command == "list-benchmarks":
            list_benchmarks_command(args)
        else:
            print(f"Unknown command: {args.command}")
    
    except KeyboardInterrupt:
        print("\nOperation cancelled by user")
    except Exception as e:
        print(f"Error: {e}")
        if "--debug" in sys.argv:
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
