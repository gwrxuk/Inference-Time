# Tutorial: Getting Started with Inference-Time Acceleration

This tutorial will guide you through using the inference-time acceleration framework to speed up reasoning in large language models while maintaining accuracy.

## Table of Contents

1. [Installation](#installation)
2. [Basic Concepts](#basic-concepts)
3. [Quick Start](#quick-start)
4. [Acceleration Techniques](#acceleration-techniques)
5. [Evaluation and Benchmarking](#evaluation-and-benchmarking)
6. [Advanced Usage](#advanced-usage)
7. [Best Practices](#best-practices)
8. [Troubleshooting](#troubleshooting)

## Installation

### Prerequisites

- Python 3.8 or higher
- PyTorch 2.0+
- CUDA-capable GPU (optional but recommended)

### Install from Source

```bash
git clone https://github.com/example/inference-acceleration.git
cd inference-acceleration
pip install -e .
```

### Verify Installation

```python
from src.reasoning_engine import UnifiedReasoningEngine
print("Installation successful!")
```

## Basic Concepts

### Core Components

1. **UnifiedReasoningEngine**: Main interface for reasoning with acceleration
2. **Acceleration Modules**: Techniques to speed up inference
3. **Reasoning Strategies**: Different approaches to problem-solving
4. **Evaluation Framework**: Tools to measure performance and accuracy

### Acceleration Techniques

- **Speculative Decoding**: Uses a smaller draft model to accelerate token generation
- **Parallel Branches**: Explores multiple reasoning paths simultaneously
- **Adaptive Controller**: Learns to optimize reasoning decisions dynamically
- **Model Compression**: Reduces model size through quantization

## Quick Start

### Solving Your First Problem

```python
from src.reasoning_engine import UnifiedReasoningEngine

# Create a basic reasoning engine
engine = UnifiedReasoningEngine(
    base_model="microsoft/DialoGPT-medium"  # Using smaller model for demo
)

# Solve a math problem
question = "If I have 15 apples and give away 7, then buy 12 more, how many apples do I have?"
result = engine.solve(question, strategy="chain_of_thought")

print(f"Question: {question}")
print(f"Answer: {result.answer}")
print(f"Confidence: {result.confidence:.2f}")
print(f"Time taken: {result.reasoning_trace.total_time:.2f} seconds")
```

### Adding Acceleration

```python
from src.acceleration import SpeculativeDecoding

# Create acceleration module
speculative_module = SpeculativeDecoding(
    draft_model="microsoft/DialoGPT-small",
    num_speculative_tokens=4
)

# Create accelerated engine
accelerated_engine = UnifiedReasoningEngine(
    base_model="microsoft/DialoGPT-medium",
    acceleration_modules=[speculative_module]
)

# Solve the same problem with acceleration
result = accelerated_engine.solve(
    question, 
    strategy="chain_of_thought",
    baseline_comparison=True  # Compare with baseline
)

print(f"Accelerated answer: {result.answer}")
print(f"Speedup: {result.speedup:.2f}x")
```

## Acceleration Techniques

### 1. Speculative Decoding

Speculative decoding uses a smaller "draft" model to generate candidate tokens that are then verified by the large model.

```python
from src.acceleration import SpeculativeDecoding

# Basic speculative decoding
speculative = SpeculativeDecoding(
    draft_model="microsoft/DialoGPT-small",
    num_speculative_tokens=4,
    acceptance_threshold=0.9
)

# More aggressive speculation
aggressive_speculative = SpeculativeDecoding(
    draft_model="microsoft/DialoGPT-small",
    num_speculative_tokens=8,
    acceptance_threshold=0.8
)

engine = UnifiedReasoningEngine(
    base_model="microsoft/DialoGPT-medium",
    acceleration_modules=[speculative]
)

# Check performance
result = engine.solve("What is 25 * 16 + 33?")
print(f"Acceptance rate: {speculative.get_acceptance_rate():.2f}")
```

### 2. Parallel Branch Exploration

For problems that benefit from exploring multiple reasoning paths simultaneously.

```python
from src.acceleration import ParallelBranches

# Configure parallel reasoning
parallel = ParallelBranches(
    num_parallel_branches=4,
    max_concurrent_expansions=8
)

engine = UnifiedReasoningEngine(
    base_model="microsoft/DialoGPT-medium",
    acceleration_modules=[parallel]
)

# Use with tree-of-thought strategy
logic_question = """
Three friends Alice, Bob, and Charlie have different favorite colors: red, blue, and green.
- Alice doesn't like red
- Bob doesn't like blue
- Charlie likes green
What color does Alice like?
"""

result = engine.solve(
    logic_question,
    strategy="tree_of_thought"  # Works best with parallel branches
)

print(f"Answer: {result.answer}")
print(f"Reasoning steps: {len(result.reasoning_trace.steps)}")
```

### 3. Adaptive Controller

An RL-based controller that learns to make efficient reasoning decisions.

```python
from src.acceleration import AdaptiveController

# Create adaptive controller
adaptive = AdaptiveController(
    learning_rate=1e-3,
    exploration_rate=0.1,
    discount_factor=0.99
)

engine = UnifiedReasoningEngine(
    base_model="microsoft/DialoGPT-medium",
    acceleration_modules=[adaptive]
)

# The controller learns from multiple problems
questions = [
    "What is 12 + 8?",
    "If a car travels 60 miles in 1 hour, how fast is it going?",
    "What is 15% of 200?",
    "How many minutes are in 2.5 hours?"
]

for question in questions:
    result = engine.solve(question)
    print(f"Q: {question}")
    print(f"A: {result.answer}")

# Check training progress
print(f"Training stats: {adaptive.get_training_stats()}")
```

### 4. Model Compression

Reduce model size and memory usage through quantization.

```python
from src.acceleration import ModelCompression

# 8-bit quantization
compression_8bit = ModelCompression(
    compression_method="quantization",
    quantization_bits=8
)

# 4-bit quantization (more aggressive)
compression_4bit = ModelCompression(
    compression_method="quantization",
    quantization_bits=4
)

engine = UnifiedReasoningEngine(
    base_model="microsoft/DialoGPT-medium",
    acceleration_modules=[compression_8bit],
    quantization="none"  # Handled by compression module
)

result = engine.solve("What is the square root of 144?")
print(f"Answer: {result.answer}")

# Check compression stats
stats = compression_8bit.get_compression_stats()
print(f"Memory saved: {stats['memory_saved_percent']:.1f}%")
print(f"Compression ratio: {stats['compression_ratio']:.2f}x")
```

### 5. Combining Techniques

You can combine multiple acceleration techniques:

```python
from src.acceleration import SpeculativeDecoding, ModelCompression, AdaptiveController

# Combine multiple acceleration techniques
combined_engine = UnifiedReasoningEngine(
    base_model="microsoft/DialoGPT-medium",
    acceleration_modules=[
        SpeculativeDecoding(
            draft_model="microsoft/DialoGPT-small",
            num_speculative_tokens=4
        ),
        ModelCompression(
            compression_method="quantization",
            quantization_bits=8
        ),
        AdaptiveController(
            learning_rate=1e-3,
            exploration_rate=0.1
        )
    ]
)

# Solve complex problem
complex_question = """
A company has 100 employees. 60% work in engineering, 25% in sales, and the rest in marketing.
If the engineering team grows by 20% and sales team shrinks by 10%, how many total employees
will the company have if they maintain the same marketing team size?
"""

result = combined_engine.solve(complex_question)
print(f"Answer: {result.answer}")
print(f"Combined speedup: {result.speedup:.2f}x")
print(f"Acceleration methods: {result.reasoning_trace.acceleration_methods}")
```

## Evaluation and Benchmarking

### Basic Evaluation

```python
from src.evaluation import ReasoningEvaluator

# Create evaluator
evaluator = ReasoningEvaluator(output_dir="my_results")

# Evaluate on benchmarks
results = evaluator.evaluate_engine(
    engine=engine,
    benchmarks=["gsm8k", "strategy_qa"],  # Math and commonsense reasoning
    problems_per_benchmark=10,
    strategies=["chain_of_thought"],
    experiment_name="my_first_evaluation"
)

# View results
overall_metrics = results["overall_metrics"]
print(f"Overall accuracy: {overall_metrics['accuracy']['value']:.1f}%")
print(f"Average speedup: {overall_metrics['speedup']['value']:.2f}x")
print(f"Efficiency: {overall_metrics['efficiency']['value']:.3f} acc/sec")
```

### Comparing Engines

```python
# Create baseline and accelerated engines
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

# Compare them
comparison = evaluator.compare_engines(
    engines=[
        ("baseline", baseline_engine),
        ("accelerated", accelerated_engine)
    ],
    benchmarks=["gsm8k"],
    problems_per_benchmark=15
)

# View comparison
print(f"Best engine: {comparison['overall_recommendation']['recommended_engine']}")

# Detailed metrics comparison
metrics_comparison = comparison["metrics_comparison"]
for metric, values in metrics_comparison.items():
    print(f"\n{metric}:")
    for engine, value in values.items():
        print(f"  {engine}: {value:.3f}")
```

### Benchmarking Acceleration Techniques

```python
# Benchmark different acceleration configurations
benchmark_results = evaluator.benchmark_acceleration_techniques(
    base_engine=baseline_engine,
    acceleration_configs=[
        {
            "name": "speculative_4_tokens",
            "acceleration_modules": [
                {"type": "speculative_decoding", "num_speculative_tokens": 4}
            ]
        },
        {
            "name": "speculative_8_tokens", 
            "acceleration_modules": [
                {"type": "speculative_decoding", "num_speculative_tokens": 8}
            ]
        },
        {
            "name": "parallel_branches",
            "acceleration_modules": [
                {"type": "parallel_branches", "num_parallel_branches": 4}
            ]
        }
    ],
    benchmark_name="gsm8k",
    num_problems=20
)

# Analyze trade-offs
tradeoff_analysis = benchmark_results["tradeoff_analysis"]
recommendations = tradeoff_analysis["recommendations"]

print("Recommendations:")
print(f"  For accuracy: {recommendations['for_accuracy_priority']}")
print(f"  For speed: {recommendations['for_speed_priority']}")  
print(f"  For balance: {recommendations['for_balanced_performance']}")
```

### Available Benchmarks

```python
from src.evaluation import BenchmarkSuite

# List available benchmarks
suite = BenchmarkSuite()
stats = suite.get_suite_stats()

print("Available benchmarks:")
for name, benchmark_stats in stats["benchmarks"].items():
    print(f"  {name}: {benchmark_stats['total_problems']} problems")
    print(f"    Task type: {benchmark_stats.get('task_type', 'unknown')}")
    print(f"    Avg question length: {benchmark_stats.get('average_question_length', 0):.1f} words")
```

## Advanced Usage

### Custom Reasoning Strategies

```python
from src.reasoning_engine.strategies import ReasoningStrategy

class CustomStrategy(ReasoningStrategy):
    def __init__(self, custom_param: str):
        super().__init__("custom_strategy")
        self.custom_param = custom_param
    
    def generate_reasoning(self, question: str, model, **kwargs):
        # Custom reasoning logic here
        prompt = f"Solve step by step with {self.custom_param}: {question}"
        response = model.generate(prompt, **kwargs)
        
        # Parse response into steps and final answer
        steps = [response]  # Simplified
        final_answer = response.split('\n')[-1]
        
        metadata = {"strategy": self.name, "custom_param": self.custom_param}
        
        return final_answer, steps, metadata

# Use custom strategy
engine.add_strategy("custom", CustomStrategy("detailed_analysis"))
result = engine.solve("What is 2 + 2?", strategy="custom")
```

### Custom Acceleration Modules

```python
from src.acceleration.base import AccelerationModule

class CustomAcceleration(AccelerationModule):
    def __init__(self, speedup_factor: float):
        super().__init__("custom_acceleration", {"speedup_factor": speedup_factor})
        self.speedup_factor = speedup_factor
    
    def apply(self, model):
        # Custom acceleration logic
        original_generate = model.generate
        
        def accelerated_generate(*args, **kwargs):
            # Simulate speedup by reducing max_tokens
            kwargs["max_new_tokens"] = int(kwargs.get("max_new_tokens", 100) * 0.8)
            return original_generate(*args, **kwargs)
        
        model.generate = accelerated_generate
        return model

# Use custom acceleration
custom_accel = CustomAcceleration(speedup_factor=1.5)
engine = UnifiedReasoningEngine(
    base_model="microsoft/DialoGPT-medium",
    acceleration_modules=[custom_accel]
)
```

### Batch Processing

```python
# Process multiple questions efficiently
questions = [
    "What is 15 * 23?",
    "If a rectangle has length 8 and width 6, what is its area?",
    "How many minutes are in 2.5 hours?",
    "What is 20% of 150?",
    "If I buy 4 items at $15 each, how much do I spend?"
]

# Batch solve
results = engine.batch_solve(
    questions=questions,
    strategy="chain_of_thought",
    task_types=["arithmetic_reasoning"] * len(questions)
)

# Analyze batch results
total_time = sum(r.reasoning_trace.total_time for r in results)
accuracy = sum(1 for r in results if r.is_correct) / len(results)

print(f"Batch processing results:")
print(f"  Questions processed: {len(results)}")
print(f"  Total time: {total_time:.2f}s")
print(f"  Average time per question: {total_time/len(results):.2f}s")
print(f"  Accuracy: {accuracy:.2%}")
```

### Hardware Optimization

```python
from src.models import DeviceManager

# Check available devices and optimize allocation
device_manager = DeviceManager()
print(f"Available devices: {device_manager.available_devices}")

# Get optimal device for model
optimal_device = device_manager.get_optimal_device()
print(f"Optimal device: {optimal_device}")

# Check memory requirements
model_size_gb = 2.5  # Estimated model size
device_memory = device_manager.device_memory.get(optimal_device, {})
available_memory = device_memory.get("available", 0)

recommendations = device_manager.optimize_memory_allocation(
    model_size_gb=model_size_gb,
    target_device=optimal_device
)

print(f"Memory optimization:")
print(f"  Model size: {model_size_gb:.1f}GB")
print(f"  Available memory: {available_memory:.1f}GB")
print(f"  Feasible: {recommendations['feasible']}")
if recommendations['recommendations']:
    print(f"  Recommendations: {recommendations['recommendations']}")

# Create engine with optimal settings
engine = UnifiedReasoningEngine(
    base_model="microsoft/DialoGPT-medium",
    device=optimal_device,
    quantization="8bit" if not recommendations['feasible'] else "none"
)
```

## Best Practices

### 1. Choosing Acceleration Techniques

**For arithmetic reasoning:**
- Use speculative decoding with 4-6 tokens
- Consider 8-bit quantization for memory efficiency
- Chain-of-thought strategy works best

**For logical reasoning:**
- Use parallel branches with tree-of-thought
- Adaptive controller can help with complex problems
- Consider 3-4 parallel branches

**For large-scale deployment:**
- Combine speculative decoding + compression
- Use adaptive controller for efficiency
- Monitor acceptance rates and adjust parameters

### 2. Performance Optimization

```python
# Good: Start with conservative settings
engine = UnifiedReasoningEngine(
    base_model="microsoft/DialoGPT-medium",
    acceleration_modules=[
        SpeculativeDecoding(
            draft_model="microsoft/DialoGPT-small",
            num_speculative_tokens=4,  # Conservative
            acceptance_threshold=0.9   # High threshold
        )
    ]
)

# Monitor and adjust based on acceptance rate
result = engine.solve("Test question")
speculative_module = engine.acceleration_modules[0]
acceptance_rate = speculative_module.get_acceptance_rate()

if acceptance_rate > 0.8:
    # Good acceptance rate, can be more aggressive
    print("Consider increasing speculative tokens")
elif acceptance_rate < 0.5:
    # Poor acceptance rate, be more conservative
    print("Consider reducing speculative tokens or changing draft model")
```

### 3. Memory Management

```python
# Check memory usage periodically
model_info = engine.model.get_model_info()
memory_usage = model_info["memory_usage_gb"]

print(f"Current memory usage: {memory_usage:.1f}GB")

if memory_usage > 10:  # Threshold for your system
    print("Consider using more aggressive quantization")
    
    # Add compression if not already present
    compression = ModelCompression(
        compression_method="quantization",
        quantization_bits=4  # More aggressive
    )
    engine.add_acceleration_module(compression)
```

### 4. Error Handling

```python
def robust_solve(engine, question, max_retries=3):
    """Robust solving with error handling and retries."""
    
    for attempt in range(max_retries):
        try:
            result = engine.solve(question)
            
            # Validate result
            if not result.answer or result.confidence < 0.1:
                print(f"Low confidence result on attempt {attempt + 1}")
                continue
                
            return result
            
        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            
            if attempt == max_retries - 1:
                # Last attempt, try with simpler configuration
                simple_engine = UnifiedReasoningEngine(
                    base_model="microsoft/DialoGPT-medium"
                )
                return simple_engine.solve(question)
    
    raise RuntimeError("All attempts failed")

# Use robust solving
result = robust_solve(engine, "Complex question here")
```

## Troubleshooting

### Common Issues

**1. Out of Memory Errors**
```python
# Solution: Use more aggressive quantization
engine = UnifiedReasoningEngine(
    base_model="microsoft/DialoGPT-medium",
    quantization="4bit",  # More aggressive
    acceleration_modules=[
        ModelCompression(
            compression_method="quantization",
            quantization_bits=4
        )
    ]
)
```

**2. Low Speedup with Speculative Decoding**
```python
# Check acceptance rate
speculative_module = engine.acceleration_modules[0]
acceptance_rate = speculative_module.get_acceptance_rate()

if acceptance_rate < 0.5:
    # Try different draft model or reduce speculative tokens
    new_speculative = SpeculativeDecoding(
        draft_model="microsoft/DialoGPT-small",  # Different model
        num_speculative_tokens=2,  # Fewer tokens
        acceptance_threshold=0.95  # Higher threshold
    )
```

**3. Poor Accuracy with Acceleration**
```python
# Compare with baseline to identify accuracy loss
result_accelerated = accelerated_engine.solve(question, baseline_comparison=True)

if result_accelerated.speedup > 2.0 and not result_accelerated.is_correct:
    print("High speedup but accuracy loss detected")
    print("Consider reducing acceleration aggressiveness")
    
    # Use more conservative settings
    conservative_engine = UnifiedReasoningEngine(
        base_model="microsoft/DialoGPT-medium",
        acceleration_modules=[
            SpeculativeDecoding(
                draft_model="microsoft/DialoGPT-small",
                num_speculative_tokens=2,  # Reduced
                acceptance_threshold=0.95  # Higher
            )
        ]
    )
```

**4. Slow Parallel Reasoning**
```python
# Check worker utilization
parallel_module = engine.acceleration_modules[0]
worker_stats = parallel_module.get_worker_stats()

for worker_stat in worker_stats:
    utilization = worker_stat["processed_nodes"] / max(worker_stat["total_time"], 1)
    print(f"Worker {worker_stat['worker_id']} utilization: {utilization:.2f} nodes/sec")

# If utilization is low, reduce number of branches
if utilization < 1.0:
    print("Consider reducing number of parallel branches")
```

### Performance Monitoring

```python
# Monitor engine performance over time
performance_stats = engine.get_performance_stats()

print(f"Performance Statistics:")
print(f"  Total queries: {performance_stats['total_queries']}")
print(f"  Average time per query: {performance_stats['average_time_per_query']:.2f}s")
print(f"  Average tokens per second: {performance_stats['average_tokens_per_second']:.1f}")

# Log performance for analysis
import json
with open("performance_log.json", "w") as f:
    json.dump(performance_stats, f, indent=2)
```

### Debug Mode

```python
# Enable detailed logging for debugging
import logging
logging.basicConfig(level=logging.DEBUG)

# Use smaller models for faster debugging
debug_engine = UnifiedReasoningEngine(
    base_model="microsoft/DialoGPT-small",  # Smaller model
    acceleration_modules=[
        SpeculativeDecoding(
            draft_model="microsoft/DialoGPT-small",
            num_speculative_tokens=2
        )
    ]
)

# Test with simple questions first
simple_questions = [
    "What is 2 + 2?",
    "What color is the sky?",
    "How many days are in a week?"
]

for question in simple_questions:
    try:
        result = debug_engine.solve(question)
        print(f"✓ {question} -> {result.answer}")
    except Exception as e:
        print(f"✗ {question} -> Error: {e}")
```

This tutorial covers the essential aspects of using the inference-time acceleration framework. For more advanced topics and detailed API reference, see the [API Reference](API_REFERENCE.md) and [Contributing Guide](CONTRIBUTING.md).
