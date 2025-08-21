# Contributing to Inference-Time Acceleration

Thank you for your interest in contributing to the Inference-Time Acceleration project! This document provides guidelines and instructions for contributing.

## Table of Contents

- [Getting Started](#getting-started)
- [Development Setup](#development-setup)
- [Code Style](#code-style)
- [Testing](#testing)
- [Submitting Changes](#submitting-changes)
- [Reporting Issues](#reporting-issues)
- [Feature Requests](#feature-requests)

## Getting Started

1. Fork the repository on GitHub
2. Clone your fork locally:
   ```bash
   git clone https://github.com/yourusername/inference-acceleration.git
   cd inference-acceleration
   ```
3. Create a new branch for your feature or bugfix:
   ```bash
   git checkout -b feature/your-feature-name
   ```

## Development Setup

1. Install the project in development mode:
   ```bash
   pip install -e .[dev]
   ```

2. Install pre-commit hooks:
   ```bash
   pre-commit install
   ```

3. Verify your setup by running tests:
   ```bash
   pytest tests/
   ```

## Code Style

We follow PEP 8 style guidelines with some modifications:

- Line length: 100 characters
- Use type hints for all function parameters and return values
- Use docstrings for all public functions, classes, and modules
- Use Black for code formatting
- Use isort for import sorting

### Formatting Tools

Before submitting code, run:

```bash
# Format code
black src/ tests/ examples/

# Sort imports
isort src/ tests/ examples/

# Check style
flake8 src/ tests/ examples/

# Type checking
mypy src/
```

### Docstring Style

Use Google-style docstrings:

```python
def function_name(param1: str, param2: int) -> bool:
    """Brief description of the function.
    
    Longer description if needed.
    
    Args:
        param1: Description of param1.
        param2: Description of param2.
        
    Returns:
        Description of return value.
        
    Raises:
        ValueError: When param1 is invalid.
    """
    pass
```

## Testing

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test file
pytest tests/test_reasoning_engine.py

# Run tests with specific marker
pytest -m "not slow"
```

### Writing Tests

- Place tests in the `tests/` directory
- Mirror the source code structure
- Use descriptive test names
- Include both positive and negative test cases
- Use fixtures for common setup
- Mark slow tests with `@pytest.mark.slow`

Example test:

```python
import pytest
from src.reasoning_engine import UnifiedReasoningEngine

class TestUnifiedReasoningEngine:
    
    @pytest.fixture
    def engine(self):
        return UnifiedReasoningEngine(
            base_model="microsoft/DialoGPT-small"
        )
    
    def test_solve_basic_question(self, engine):
        """Test solving a basic arithmetic question."""
        result = engine.solve("What is 2 + 2?")
        assert result.answer is not None
        assert len(result.reasoning_trace.steps) > 0
    
    def test_solve_invalid_question(self, engine):
        """Test handling of invalid input."""
        with pytest.raises(ValueError):
            engine.solve("")
```

## Submitting Changes

1. Make sure all tests pass:
   ```bash
   pytest
   ```

2. Update documentation if needed

3. Add or update tests for your changes

4. Commit your changes with a descriptive message:
   ```bash
   git add .
   git commit -m "Add speculative decoding with multi-candidate support"
   ```

5. Push to your fork:
   ```bash
   git push origin feature/your-feature-name
   ```

6. Create a pull request on GitHub

### Pull Request Guidelines

- Provide a clear description of the changes
- Reference any related issues
- Include screenshots for UI changes
- Ensure all CI checks pass
- Request review from maintainers

## Reporting Issues

When reporting bugs, please include:

1. **Environment information:**
   - Python version
   - Package versions (`pip list`)
   - Operating system
   - Hardware specs (GPU, RAM)

2. **Steps to reproduce:**
   - Minimal code example
   - Expected behavior
   - Actual behavior

3. **Additional context:**
   - Error messages and stack traces
   - Relevant logs
   - Screenshots if applicable

Use the issue template when available.

## Feature Requests

For feature requests:

1. Check if the feature already exists
2. Search existing issues and discussions
3. Provide a clear use case
4. Describe the expected API or behavior
5. Consider implementation complexity

## Development Guidelines

### Adding New Acceleration Modules

When adding a new acceleration module:

1. Inherit from `AccelerationModule`
2. Implement required methods
3. Add comprehensive tests
4. Update documentation
5. Add configuration options
6. Include performance benchmarks

Example structure:

```python
from acceleration.base import AccelerationModule

class NewAccelerationModule(AccelerationModule):
    def __init__(self, param1: str, param2: int = 10):
        super().__init__("new_acceleration", {"param1": param1, "param2": param2})
    
    def apply(self, model: ModelWrapper) -> ModelWrapper:
        # Implementation here
        return model
    
    def validate_config(self) -> bool:
        # Validation logic
        return True
```

### Adding New Benchmarks

When adding new benchmarks:

1. Inherit from `BenchmarkDataset`
2. Implement `load_data` method
3. Provide sample problems as fallback
4. Add to `BenchmarkSuite`
5. Include dataset statistics
6. Add evaluation examples

### Performance Considerations

- Profile code for performance bottlenecks
- Use appropriate data structures
- Consider memory usage for large models
- Implement lazy loading where possible
- Cache expensive computations
- Use parallel processing when beneficial

### Documentation

- Update README.md for new features
- Add docstrings to all public APIs
- Include usage examples
- Update configuration documentation
- Add performance benchmarks

## Code Review Process

1. All submissions require review
2. Reviewers check for:
   - Code quality and style
   - Test coverage
   - Documentation
   - Performance impact
   - API design

3. Address review feedback promptly
4. Update PR description if scope changes

## Release Process

Releases follow semantic versioning:

- **Major** (x.0.0): Breaking changes
- **Minor** (0.x.0): New features, backward compatible
- **Patch** (0.0.x): Bug fixes, backward compatible

## Getting Help

- Check existing documentation
- Search issues and discussions
- Ask questions in discussions
- Join community chat (if available)
- Contact maintainers for urgent issues

## Recognition

Contributors are recognized in:

- CONTRIBUTORS.md file
- Release notes
- Documentation acknowledgments

Thank you for contributing to making inference-time acceleration more accessible and efficient!
