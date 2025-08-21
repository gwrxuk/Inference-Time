# Inference-Time Acceleration for Reasoning-Centric LLMs

This project implements the techniques described in "Inference-Time Acceleration Techniques for Reasoning-Centric LLMs" to accelerate inference while maintaining robust reasoning performance.

## Overview

Large Language Models (LLMs) with advanced reasoning strategies like chain-of-thought prompting and tree-of-thought search achieve high accuracy on complex tasks but at significant computational cost. This project provides a unified framework to accelerate inference through:

- **Speculative Decoding**: Using smaller draft models to accelerate token generation
- **Parallel Branch Exploration**: Concurrent exploration of reasoning paths in tree structures
- **Adaptive Controllers**: RL-based decision making for efficient reasoning path selection
- **Model Compression**: Quantization techniques to reduce per-token computation

## Key Features

- Modular acceleration components that can be used independently or combined
- Support for various reasoning strategies (CoT, ToT, self-consistency)
- Comprehensive evaluation framework with multiple reasoning benchmarks
- Speed vs. accuracy trade-off analysis
- Hardware-optimized implementations

## Project Structure

```
inference/
├── src/
│   ├── reasoning_engine/     # Core unified reasoning engine
│   ├── acceleration/         # Acceleration modules
│   ├── models/              # Model wrappers and utilities
│   ├── evaluation/          # Benchmarks and evaluation tools
│   └── utils/               # Common utilities
├── experiments/             # Experiment configurations
├── benchmarks/             # Reasoning task datasets
├── configs/                # Configuration files
├── results/                # Experiment results and analysis
├── docs/                   # Documentation
└── tests/                  # Unit tests
```

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd inference

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .
```

## Quick Start

```python
from src.reasoning_engine import UnifiedReasoningEngine
from src.acceleration import SpeculativeDecoding, ParallelBranches

# Initialize the reasoning engine
engine = UnifiedReasoningEngine(
    base_model="llama-2-70b",
    acceleration_modules=[
        SpeculativeDecoding(draft_model="llama-2-7b"),
        ParallelBranches(num_branches=4)
    ]
)

# Run inference on a reasoning task
result = engine.solve("What is 15 * 23 + 47?", strategy="chain_of_thought")
print(f"Answer: {result.answer}")
print(f"Speed-up: {result.speedup:.2f}x")
```

## Benchmarks

The project includes evaluation on multiple reasoning benchmarks:

- **GSM8K**: Grade school math word problems
- **MATH**: Competition-level mathematics
- **LogicalDeduction**: Logic grid puzzles
- **StrategyQA**: Multi-step commonsense reasoning
- **Tower of Hanoi**: Planning and sequential decision making

## Results

Expected performance improvements:
- **Speculative Decoding**: 1.5x - 2.5x speedup
- **Parallel Reasoning**: Up to 4x speedup on tree-based tasks
- **Combined Methods**: 2x - 3x average speedup across tasks
- **Accuracy**: Maintained within 1-2% of baseline

## Contributing

Please see [CONTRIBUTING.md](docs/CONTRIBUTING.md) for guidelines on contributing to this project.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{inference_acceleration_2024,
  title={Inference-Time Acceleration Techniques for Reasoning-Centric LLMs},
  author={[Authors]},
  journal={arXiv preprint},
  year={2024}
}
```

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.
