"""
Basic functionality tests for the inference acceleration framework.

These tests verify that the core components can be imported and instantiated
without errors. They serve as smoke tests for the overall project structure.
"""

import pytest
import sys
import os

# Add src to path for testing
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestImports:
    """Test that all core modules can be imported."""
    
    def test_reasoning_engine_import(self):
        """Test importing reasoning engine components."""
        from reasoning_engine import UnifiedReasoningEngine
        from reasoning_engine.strategies import ChainOfThought, TreeOfThought, SelfConsistency
        from reasoning_engine.result import ReasoningResult, ReasoningTrace
        
        # Basic instantiation test
        assert UnifiedReasoningEngine is not None
        assert ChainOfThought is not None
        assert TreeOfThought is not None
        assert SelfConsistency is not None
    
    def test_acceleration_modules_import(self):
        """Test importing acceleration modules."""
        from acceleration import (
            AccelerationModule,
            SpeculativeDecoding, 
            ParallelBranches,
            AdaptiveController,
            ModelCompression
        )
        
        assert AccelerationModule is not None
        assert SpeculativeDecoding is not None
        assert ParallelBranches is not None
        assert AdaptiveController is not None
        assert ModelCompression is not None
    
    def test_evaluation_import(self):
        """Test importing evaluation components."""
        from evaluation import (
            ReasoningEvaluator,
            BenchmarkSuite,
            MetricsCalculator,
            ResultAnalyzer
        )
        
        assert ReasoningEvaluator is not None
        assert BenchmarkSuite is not None
        assert MetricsCalculator is not None
        assert ResultAnalyzer is not None
    
    def test_models_import(self):
        """Test importing model utilities."""
        from models import ModelWrapper, DeviceManager, QuantizationConfig
        
        assert ModelWrapper is not None
        assert DeviceManager is not None
        assert QuantizationConfig is not None


class TestBasicInstantiation:
    """Test basic instantiation of core components."""
    
    def test_reasoning_strategies(self):
        """Test instantiating reasoning strategies."""
        from reasoning_engine.strategies import ChainOfThought, TreeOfThought, SelfConsistency
        
        cot = ChainOfThought()
        assert cot.name == "chain_of_thought"
        
        tot = TreeOfThought(branching_factor=2, max_depth=3)
        assert tot.name == "tree_of_thought"
        assert tot.branching_factor == 2
        
        sc = SelfConsistency(num_samples=3)
        assert sc.name == "self_consistency"
        assert sc.num_samples == 3
    
    def test_acceleration_modules(self):
        """Test instantiating acceleration modules."""
        from acceleration import SpeculativeDecoding, ParallelBranches, ModelCompression
        
        spec = SpeculativeDecoding(
            draft_model="test_model",
            num_speculative_tokens=4
        )
        assert spec.name == "speculative_decoding"
        assert spec.config["draft_model"] == "test_model"
        
        parallel = ParallelBranches(num_parallel_branches=3)
        assert parallel.name == "parallel_branches"
        assert parallel.config["num_parallel_branches"] == 3
        
        compression = ModelCompression(compression_method="quantization")
        assert compression.name == "model_compression"
        assert compression.config["compression_method"] == "quantization"
    
    def test_evaluation_components(self):
        """Test instantiating evaluation components."""
        from evaluation import BenchmarkSuite, MetricsCalculator, ResultAnalyzer
        
        suite = BenchmarkSuite()
        assert len(suite.benchmarks) > 0
        
        metrics = MetricsCalculator()
        assert len(metrics.metrics) > 0
        
        analyzer = ResultAnalyzer()
        assert analyzer is not None
    
    def test_device_manager(self):
        """Test device manager functionality."""
        from models import DeviceManager
        
        device_manager = DeviceManager()
        assert len(device_manager.available_devices) > 0
        assert "cpu" in device_manager.available_devices
        
        optimal_device = device_manager.get_optimal_device()
        assert optimal_device in device_manager.available_devices


class TestConfigurationValidation:
    """Test configuration validation."""
    
    def test_speculative_decoding_config(self):
        """Test speculative decoding configuration validation."""
        from acceleration import SpeculativeDecoding
        
        # Valid configuration
        spec = SpeculativeDecoding(
            draft_model="test_model",
            num_speculative_tokens=4,
            acceptance_threshold=0.9
        )
        assert spec.validate_config()
        
        # Invalid configuration should still create object but fail validation
        spec_invalid = SpeculativeDecoding(
            draft_model="test_model",
            num_speculative_tokens=0,  # Invalid
            acceptance_threshold=1.5   # Invalid
        )
        assert not spec_invalid.validate_config()
    
    def test_parallel_branches_config(self):
        """Test parallel branches configuration."""
        from acceleration import ParallelBranches
        
        parallel = ParallelBranches(
            num_parallel_branches=4,
            max_concurrent_expansions=8
        )
        
        # Check configuration is stored correctly
        assert parallel.config["num_parallel_branches"] == 4
        assert parallel.config["max_concurrent_expansions"] == 8


class TestBenchmarkLoading:
    """Test benchmark dataset loading."""
    
    def test_benchmark_suite_stats(self):
        """Test getting benchmark suite statistics."""
        from evaluation import BenchmarkSuite
        
        suite = BenchmarkSuite()
        stats = suite.get_suite_stats()
        
        assert "total_benchmarks" in stats
        assert "benchmarks" in stats
        assert stats["total_benchmarks"] > 0
    
    def test_individual_benchmarks(self):
        """Test individual benchmark access."""
        from evaluation import BenchmarkSuite
        
        suite = BenchmarkSuite()
        
        # Test getting specific benchmarks
        gsm8k = suite.get_benchmark("gsm8k")
        assert gsm8k is not None
        assert gsm8k.name == "GSM8K"
        
        # Test non-existent benchmark
        nonexistent = suite.get_benchmark("nonexistent")
        assert nonexistent is None


class TestMetricsCalculation:
    """Test metrics calculation with mock data."""
    
    def test_metrics_with_empty_data(self):
        """Test metrics calculation with empty data."""
        from evaluation import MetricsCalculator
        
        calculator = MetricsCalculator()
        
        # Test with empty list
        metrics = calculator.calculate_all_metrics([])
        assert len(metrics) > 0  # Should return metrics with zero values
        
        for metric_result in metrics.values():
            assert hasattr(metric_result, 'value')
            assert hasattr(metric_result, 'unit')
    
    def test_metric_summary(self):
        """Test metric summary generation."""
        from evaluation import MetricsCalculator
        
        calculator = MetricsCalculator()
        summary = calculator.get_metric_summary([])
        
        assert "total_problems" in summary
        assert "metrics" in summary
        assert summary["total_problems"] == 0


if __name__ == "__main__":
    # Run tests if script is executed directly
    pytest.main([__file__, "-v"])
