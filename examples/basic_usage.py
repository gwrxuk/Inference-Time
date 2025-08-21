"""
Basic Usage Examples

Demonstrates how to use the inference acceleration framework
for reasoning-centric LLMs with various acceleration techniques.
"""

import sys
import os

# Add the src directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from reasoning_engine import UnifiedReasoningEngine
from acceleration import SpeculativeDecoding, ParallelBranches, AdaptiveController, ModelCompression
from evaluation import ReasoningEvaluator, BenchmarkSuite


def basic_reasoning_example():
    """Basic example of using the reasoning engine."""
    print("=== Basic Reasoning Example ===")
    
    # Initialize the reasoning engine with a base model
    engine = UnifiedReasoningEngine(
        base_model="microsoft/DialoGPT-medium",  # Using a smaller model for demo
        quantization="8bit"
    )
    
    # Solve a simple math problem
    question = "If I have 15 apples and give away 7, then buy 12 more, how many apples do I have?"
    
    result = engine.solve(
        question=question,
        strategy="chain_of_thought",
        task_type="arithmetic_reasoning"
    )
    
    print(f"Question: {question}")
    print(f"Answer: {result.answer}")
    print(f"Confidence: {result.confidence:.2f}")
    print(f"Reasoning steps: {len(result.reasoning_trace.steps)}")
    print(f"Time taken: {result.reasoning_trace.total_time:.2f}s")
    print()


def speculative_decoding_example():
    """Example using speculative decoding acceleration."""
    print("=== Speculative Decoding Example ===")
    
    # Create speculative decoding module
    speculative_module = SpeculativeDecoding(
        draft_model="microsoft/DialoGPT-small",  # Smaller draft model
        num_speculative_tokens=4
    )
    
    # Initialize engine with acceleration
    engine = UnifiedReasoningEngine(
        base_model="microsoft/DialoGPT-medium",
        acceleration_modules=[speculative_module],
        quantization="8bit"
    )
    
    # Solve a problem
    question = "A train travels 120 miles in 2 hours. How fast is it going in miles per hour?"
    
    result = engine.solve(
        question=question,
        strategy="chain_of_thought",
        task_type="arithmetic_reasoning",
        baseline_comparison=True  # Compare with baseline
    )
    
    print(f"Question: {question}")
    print(f"Answer: {result.answer}")
    print(f"Speedup: {result.speedup:.2f}x")
    print(f"Acceleration methods: {result.reasoning_trace.acceleration_methods}")
    print()


def parallel_reasoning_example():
    """Example using parallel branch exploration."""
    print("=== Parallel Reasoning Example ===")
    
    # Create parallel branches module
    parallel_module = ParallelBranches(
        num_parallel_branches=3,
        max_concurrent_expansions=4
    )
    
    # Initialize engine
    engine = UnifiedReasoningEngine(
        base_model="microsoft/DialoGPT-medium",
        acceleration_modules=[parallel_module]
    )
    
    # Solve a logic problem that benefits from exploring multiple paths
    question = """
    Three friends Alice, Bob, and Charlie have different favorite colors: red, blue, and green.
    - Alice doesn't like red
    - Bob doesn't like blue
    - Charlie likes green
    What color does Alice like?
    """
    
    result = engine.solve(
        question=question,
        strategy="tree_of_thought",
        task_type="logical_reasoning"
    )
    
    print(f"Question: {question}")
    print(f"Answer: {result.answer}")
    print(f"Strategy used: {result.reasoning_trace.strategy_used}")
    print(f"Total reasoning steps: {len(result.reasoning_trace.steps)}")
    print()


def combined_acceleration_example():
    """Example using multiple acceleration techniques together."""
    print("=== Combined Acceleration Example ===")
    
    # Create multiple acceleration modules
    speculative_module = SpeculativeDecoding(
        draft_model="microsoft/DialoGPT-small",
        num_speculative_tokens=3
    )
    
    compression_module = ModelCompression(
        compression_method="quantization",
        quantization_bits=8
    )
    
    adaptive_controller = AdaptiveController(
        learning_rate=1e-3,
        exploration_rate=0.1
    )
    
    # Initialize engine with all modules
    engine = UnifiedReasoningEngine(
        base_model="microsoft/DialoGPT-medium",
        acceleration_modules=[
            speculative_module,
            compression_module,
            adaptive_controller
        ]
    )
    
    # Solve a complex reasoning problem
    question = """
    A company has 100 employees. 60% work in engineering, 25% in sales, and the rest in marketing.
    If the engineering team grows by 20% and sales team shrinks by 10%, how many total employees
    will the company have if they maintain the same marketing team size?
    """
    
    result = engine.solve(
        question=question,
        strategy="chain_of_thought",
        task_type="arithmetic_reasoning",
        baseline_comparison=True
    )
    
    print(f"Question: {question}")
    print(f"Answer: {result.answer}")
    print(f"Speedup: {result.speedup:.2f}x")
    print(f"Acceleration methods: {result.reasoning_trace.acceleration_methods}")
    print(f"Performance stats: {engine.get_performance_stats()}")
    print()


def batch_processing_example():
    """Example of processing multiple problems in batch."""
    print("=== Batch Processing Example ===")
    
    # Initialize engine
    engine = UnifiedReasoningEngine(
        base_model="microsoft/DialoGPT-medium",
        acceleration_modules=[
            SpeculativeDecoding(draft_model="microsoft/DialoGPT-small")
        ]
    )
    
    # Multiple questions
    questions = [
        "What is 25 * 4?",
        "If a rectangle has length 8 and width 6, what is its area?",
        "How many minutes are in 2.5 hours?",
        "What is 15% of 200?",
        "If I buy 3 items at $12 each, how much do I spend?"
    ]
    
    # Process in batch
    results = engine.batch_solve(
        questions=questions,
        strategy="chain_of_thought",
        task_types=["arithmetic_reasoning"] * len(questions)
    )
    
    print(f"Processed {len(results)} questions:")
    for i, (question, result) in enumerate(zip(questions, results)):
        print(f"{i+1}. Q: {question}")
        print(f"   A: {result.answer}")
        print(f"   Time: {result.reasoning_trace.total_time:.2f}s")
    
    print(f"\nOverall performance: {engine.get_performance_stats()}")
    print()


def evaluation_example():
    """Example of evaluating the system on benchmarks."""
    print("=== Evaluation Example ===")
    
    # Initialize evaluator
    evaluator = ReasoningEvaluator(output_dir="results")
    
    # Create engines to compare
    baseline_engine = UnifiedReasoningEngine(
        base_model="microsoft/DialoGPT-medium"
    )
    
    accelerated_engine = UnifiedReasoningEngine(
        base_model="microsoft/DialoGPT-medium",
        acceleration_modules=[
            SpeculativeDecoding(draft_model="microsoft/DialoGPT-small"),
            ModelCompression(compression_method="quantization", quantization_bits=8)
        ]
    )
    
    # Compare engines
    comparison_results = evaluator.compare_engines(
        engines=[
            ("baseline", baseline_engine),
            ("accelerated", accelerated_engine)
        ],
        benchmarks=["gsm8k"],  # Use GSM8K benchmark
        problems_per_benchmark=5,  # Small sample for demo
        strategies=["chain_of_thought"]
    )
    
    print("Comparison Results:")
    print(f"Engines compared: {comparison_results['engines_compared']}")
    
    if "overall_recommendation" in comparison_results:
        rec = comparison_results["overall_recommendation"]
        print(f"Recommended engine: {rec['recommended_engine']}")
        print(f"Overall score: {rec['overall_score']:.3f}")
    
    print()


def main():
    """Run all examples."""
    print("Inference-Time Acceleration Examples")
    print("=" * 50)
    
    try:
        basic_reasoning_example()
        speculative_decoding_example()
        parallel_reasoning_example()
        combined_acceleration_example()
        batch_processing_example()
        evaluation_example()
        
        print("All examples completed successfully!")
        
    except Exception as e:
        print(f"Error running examples: {e}")
        print("Note: Some examples may fail if models are not available locally.")
        print("Consider using smaller models or mock implementations for testing.")


if __name__ == "__main__":
    main()
