# API Reference

This document provides a comprehensive reference for the Inference-Time Acceleration API.

## Table of Contents

- [Core Components](#core-components)
  - [UnifiedReasoningEngine](#unifiedreasoningengine)
  - [Reasoning Strategies](#reasoning-strategies)
  - [Reasoning Results](#reasoning-results)
- [Acceleration Modules](#acceleration-modules)
  - [SpeculativeDecoding](#speculativedecoding)
  - [ParallelBranches](#parallelbranches)
  - [AdaptiveController](#adaptivecontroller)
  - [ModelCompression](#modelcompression)
- [Evaluation Framework](#evaluation-framework)
  - [ReasoningEvaluator](#reasoningevaluator)
  - [Benchmarks](#benchmarks)
  - [Metrics](#metrics)
- [Models and Utilities](#models-and-utilities)

## Core Components

### UnifiedReasoningEngine

The main interface for reasoning with acceleration techniques.

```python
class UnifiedReasoningEngine:
    def __init__(
        self,
        base_model: str,
        acceleration_modules: Optional[List[AccelerationModule]] = None,
        config: Optional[EngineConfig] = None
    )
```

#### Parameters

- `base_model`: HuggingFace model name or local path
- `acceleration_modules`: List of acceleration modules to apply
- `config`: Engine configuration object

#### Methods

##### solve()

```python
def solve(
    self,
    question: str,
    strategy: Union[str, ReasoningStrategy] = "chain_of_thought",
    baseline_comparison: bool = True,
    task_type: str = "",
    correct_answer: Optional[str] = None,
    **generation_kwargs
) -> ReasoningResult
```

Solve a reasoning problem using the specified strategy.

**Parameters:**
- `question`: The question or problem to solve
- `strategy`: Reasoning strategy ("chain_of_thought", "tree_of_thought", "self_consistency")
- `baseline_comparison`: Whether to run baseline comparison
- `task_type`: Type of task for categorization
- `correct_answer`: Ground truth answer for evaluation
- `**generation_kwargs`: Additional generation parameters

**Returns:** `ReasoningResult` object with answer, trace, and performance metrics

##### batch_solve()

```python
def batch_solve(
    self,
    questions: List[str],
    strategy: Union[str, ReasoningStrategy] = "chain_of_thought",
    task_types: Optional[List[str]] = None,
    correct_answers: Optional[List[str]] = None,
    **generation_kwargs
) -> List[ReasoningResult]
```

Solve multiple problems in batch.

##### get_performance_stats()

```python
def get_performance_stats(self) -> Dict[str, Any]
```

Get overall performance statistics for the engine.

### Reasoning Strategies

#### ChainOfThought

```python
class ChainOfThought(ReasoningStrategy):
    def __init__(self, max_steps: int = 10, step_delimiter: str = "Step"):
        pass
```

Chain-of-thought reasoning with step-by-step generation.

#### TreeOfThought

```python
class TreeOfThought(ReasoningStrategy):
    def __init__(
        self,
        branching_factor: int = 3,
        max_depth: int = 5,
        search_method: str = "bfs",
        num_candidates: int = 5
    ):
        pass
```

Tree-of-thought reasoning with search algorithms.

#### SelfConsistency

```python
class SelfConsistency(ReasoningStrategy):
    def __init__(
        self,
        num_samples: int = 5,
        base_strategy: ReasoningStrategy = None
    ):
        pass
```

Self-consistency decoding with multiple sampling.

### Reasoning Results

#### ReasoningResult

```python
@dataclass
class ReasoningResult:
    answer: str
    confidence: float
    reasoning_trace: ReasoningTrace
    baseline_time: Optional[float] = None
    accelerated_time: Optional[float] = None
    baseline_tokens: Optional[int] = None
    accelerated_tokens: Optional[int] = None
    question: str = ""
    correct_answer: Optional[str] = None
    task_type: str = ""
    model_config: Dict[str, Any] = None
```

**Properties:**
- `speedup`: Calculate speedup compared to baseline
- `token_efficiency`: Calculate token efficiency ratio
- `is_correct`: Check if answer is correct
- `tokens_per_second`: Get tokens per second from trace

**Methods:**
- `to_dict()`: Convert to dictionary for serialization

#### ReasoningTrace

```python
@dataclass
class ReasoningTrace:
    steps: List[ReasoningStep]
    total_tokens: int
    total_time: float
    strategy_used: str
    acceleration_methods: List[str]
```

## Acceleration Modules

### SpeculativeDecoding

Implements speculative decoding using a smaller draft model.

```python
class SpeculativeDecoding(AccelerationModule):
    def __init__(
        self,
        draft_model: str,
        num_speculative_tokens: int = 4,
        acceptance_threshold: float = 0.9,
        **kwargs
    ):
        pass
```

**Parameters:**
- `draft_model`: Name or path of the draft model
- `num_speculative_tokens`: Number of tokens to speculate ahead
- `acceptance_threshold`: Threshold for accepting speculative tokens

**Methods:**
- `get_acceptance_rate()`: Get current acceptance rate
- `get_detailed_metrics()`: Get detailed performance metrics

### ParallelBranches

Enables parallel exploration of reasoning branches.

```python
class ParallelBranches(AccelerationModule):
    def __init__(
        self,
        num_parallel_branches: int = 4,
        max_concurrent_expansions: int = 8,
        **kwargs
    ):
        pass
```

**Parameters:**
- `num_parallel_branches`: Number of parallel branches to maintain
- `max_concurrent_expansions`: Maximum concurrent node expansions

**Methods:**
- `schedule_parallel_search()`: Schedule complete parallel search
- `get_worker_stats()`: Get statistics for all workers

### AdaptiveController

RL-based adaptive control for reasoning processes.

```python
class AdaptiveController(AccelerationModule):
    def __init__(
        self,
        state_size: int = 70,
        hidden_size: int = 128,
        learning_rate: float = 1e-3,
        discount_factor: float = 0.99,
        exploration_rate: float = 0.1,
        **kwargs
    ):
        pass
```

**Methods:**
- `save_policy(path)`: Save trained policy
- `load_policy(path)`: Load trained policy
- `get_training_stats()`: Get training statistics

### ModelCompression

Various model compression techniques.

```python
class ModelCompression(AccelerationModule):
    def __init__(
        self,
        compression_method: str = "quantization",
        quantization_bits: int = 8,
        pruning_ratio: float = 0.0,
        **kwargs
    ):
        pass
```

**Methods:**
- `estimate_compression_benefits()`: Estimate benefits of compression methods
- `benchmark_compression_methods()`: Benchmark different methods
- `get_compression_stats()`: Get compression statistics

## Evaluation Framework

### ReasoningEvaluator

Main evaluator for reasoning systems.

```python
class ReasoningEvaluator:
    def __init__(self, output_dir: str = "results"):
        pass
```

#### Methods

##### evaluate_engine()

```python
def evaluate_engine(
    self,
    engine: UnifiedReasoningEngine,
    benchmarks: Optional[List[str]] = None,
    problems_per_benchmark: int = 10,
    strategies: Optional[List[str]] = None,
    save_results: bool = True,
    experiment_name: Optional[str] = None
) -> Dict[str, Any]
```

Evaluate a reasoning engine on selected benchmarks.

##### compare_engines()

```python
def compare_engines(
    self,
    engines: List[Tuple[str, UnifiedReasoningEngine]],
    benchmarks: Optional[List[str]] = None,
    problems_per_benchmark: int = 10,
    strategies: Optional[List[str]] = None
) -> Dict[str, Any]
```

Compare multiple reasoning engines.

##### benchmark_acceleration_techniques()

```python
def benchmark_acceleration_techniques(
    self,
    base_engine: UnifiedReasoningEngine,
    acceleration_configs: List[Dict[str, Any]],
    benchmark_name: str = "gsm8k",
    num_problems: int = 20
) -> Dict[str, Any]
```

Benchmark different acceleration technique configurations.

### Benchmarks

#### BenchmarkSuite

```python
class BenchmarkSuite:
    def get_benchmark(self, name: str) -> Optional[BenchmarkDataset]
    def get_all_benchmarks(self) -> Dict[str, BenchmarkDataset]
    def get_mixed_evaluation_set(self, problems_per_benchmark: int = 10) -> List[Tuple[str, BenchmarkProblem]]
```

#### Available Benchmarks

- `GSM8K`: Grade school math word problems
- `MathDataset`: Competition-level mathematics
- `LogicalDeduction`: Logic reasoning problems
- `StrategyQA`: Multi-step commonsense reasoning
- `TowerOfHanoi`: Planning and sequential decision making

### Metrics

#### MetricsCalculator

```python
class MetricsCalculator:
    def calculate_all_metrics(
        self,
        results: Union[List[ReasoningResult], ReasoningResultCollection],
        metrics_subset: Optional[List[str]] = None
    ) -> Dict[str, MetricResult]
```

#### Available Metrics

- `AccuracyMetric`: Percentage of correct answers
- `SpeedMetric`: Average inference time per problem
- `SpeedupMetric`: Average speedup factor compared to baseline
- `EfficiencyMetric`: Accuracy per unit time
- `TokenEfficiencyMetric`: Average tokens per correct answer
- `ConsistencyMetric`: Standard deviation of accuracy across runs
- `TaskTypeMetric`: Accuracy breakdown by task type

## Models and Utilities

### ModelWrapper

Unified interface for different language models.

```python
class ModelWrapper:
    def __init__(
        self,
        model_name: str,
        quantization: str = "none",
        device: str = "auto",
        max_memory: Optional[Dict[str, str]] = None,
        cache_dir: Optional[str] = None,
        **model_kwargs
    ):
        pass
```

**Methods:**
- `generate()`: Generate text from prompt
- `batch_generate()`: Generate text for multiple prompts
- `get_model_info()`: Get model information and statistics

### DeviceManager

Manages device allocation and memory optimization.

```python
class DeviceManager:
    def get_optimal_device(self, preferred_device: str = "auto") -> str
    def get_device_utilization(self, device: str) -> Dict[str, Any]
    def optimize_memory_allocation(self, model_size_gb: float, target_device: str) -> Dict[str, Any]
```

### QuantizationManager

Manages different quantization techniques.

```python
class QuantizationManager:
    def get_quantization_config(self, method: str, **kwargs) -> Union[BitsAndBytesConfig, QuantizationConfig, None]
    def estimate_memory_savings(self, original_size_gb: float, method: str) -> Dict[str, float]
    def get_recommended_quantization(self, model_size_gb: float, available_memory_gb: float, priority: str = "balanced") -> Dict[str, Any]
```

## Configuration Classes

### EngineConfig

```python
@dataclass
class EngineConfig:
    base_model: str
    quantization: str = "8bit"
    device: str = "auto"
    max_memory: Optional[Dict[str, str]] = None
    cache_dir: Optional[str] = None
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.9
    do_sample: bool = True
```

### AccelerationConfig

```python
@dataclass
class AccelerationConfig:
    module_type: str
    parameters: Dict[str, Any]
    enabled: bool = True
```

## Error Handling

The framework defines custom exceptions:

- `ReasoningEngineError`: Base exception for reasoning engine errors
- `AccelerationModuleError`: Errors in acceleration modules
- `BenchmarkError`: Errors in benchmark loading or processing
- `ModelLoadingError`: Errors in model loading or initialization

## Usage Examples

### Basic Usage

```python
from reasoning_engine import UnifiedReasoningEngine
from acceleration import SpeculativeDecoding

# Create engine with acceleration
engine = UnifiedReasoningEngine(
    base_model="microsoft/DialoGPT-medium",
    acceleration_modules=[
        SpeculativeDecoding(draft_model="microsoft/DialoGPT-small")
    ]
)

# Solve a problem
result = engine.solve("What is 15 * 23?")
print(f"Answer: {result.answer}")
print(f"Speedup: {result.speedup:.2f}x")
```

### Evaluation

```python
from evaluation import ReasoningEvaluator

evaluator = ReasoningEvaluator()
results = evaluator.evaluate_engine(
    engine=engine,
    benchmarks=["gsm8k", "strategy_qa"],
    problems_per_benchmark=20
)
```

### Comparison

```python
baseline_engine = UnifiedReasoningEngine("microsoft/DialoGPT-medium")
accelerated_engine = UnifiedReasoningEngine(
    "microsoft/DialoGPT-medium",
    acceleration_modules=[SpeculativeDecoding("microsoft/DialoGPT-small")]
)

comparison = evaluator.compare_engines([
    ("baseline", baseline_engine),
    ("accelerated", accelerated_engine)
])
```
