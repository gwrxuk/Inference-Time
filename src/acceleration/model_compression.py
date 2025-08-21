"""
Model Compression Module

Implements various model compression techniques including quantization,
pruning, and distillation for inference acceleration.
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional, List
import warnings

from .base import AccelerationModule
from ..models import ModelWrapper, quantize_model, QuantizationConfig


class ModelCompression(AccelerationModule):
    """
    Model compression acceleration module.
    
    Applies various compression techniques to reduce model size and
    improve inference speed while maintaining acceptable accuracy.
    """
    
    def __init__(
        self,
        compression_method: str = "quantization",
        quantization_bits: int = 8,
        pruning_ratio: float = 0.0,
        distillation_temperature: float = 4.0,
        **kwargs
    ):
        """
        Initialize model compression module.
        
        Args:
            compression_method: Compression technique ("quantization", "pruning", "distillation")
            quantization_bits: Number of bits for quantization (4, 8, 16)
            pruning_ratio: Fraction of weights to prune (0.0 to 0.9)
            distillation_temperature: Temperature for knowledge distillation
            **kwargs: Additional configuration parameters
        """
        config = {
            "compression_method": compression_method,
            "quantization_bits": quantization_bits,
            "pruning_ratio": pruning_ratio,
            "distillation_temperature": distillation_temperature,
            **kwargs
        }
        
        super().__init__("model_compression", config)
        
        # Compression statistics
        self.original_size = 0
        self.compressed_size = 0
        self.compression_ratio = 1.0
        self.accuracy_impact = 0.0
    
    def apply(self, model: ModelWrapper) -> ModelWrapper:
        """Apply compression to the model."""
        if not self.is_enabled:
            return model
        
        # Store original model size
        self.original_size = self._get_model_size(model.model)
        
        # Apply compression based on method
        method = self.config["compression_method"]
        
        if method == "quantization":
            model = self._apply_quantization(model)
        elif method == "pruning":
            model = self._apply_pruning(model)
        elif method == "distillation":
            model = self._apply_distillation(model)
        elif method == "combined":
            model = self._apply_combined_compression(model)
        else:
            warnings.warn(f"Unknown compression method: {method}")
        
        # Calculate compression statistics
        self.compressed_size = self._get_model_size(model.model)
        self.compression_ratio = self.original_size / max(self.compressed_size, 1)
        
        # Update performance metrics
        self.update_metrics(
            total_speedup=self.compression_ratio,
            memory_savings=(self.original_size - self.compressed_size) / self.original_size,
            compression_ratio=self.compression_ratio
        )
        
        return model
    
    def _apply_quantization(self, model: ModelWrapper) -> ModelWrapper:
        """Apply quantization compression."""
        bits = self.config["quantization_bits"]
        
        if bits == 8:
            quantization_method = "8bit"
        elif bits == 4:
            quantization_method = "4bit"
        else:
            quantization_method = "dynamic"
        
        # Apply quantization
        if hasattr(model, 'model') and model.model is not None:
            try:
                if quantization_method in ["8bit", "4bit"]:
                    # These are handled during model loading in ModelWrapper
                    print(f"Quantization to {bits} bits applied during model loading")
                else:
                    # Apply dynamic quantization
                    model.model = quantize_model(
                        model.model,
                        method="dynamic",
                        dtype=torch.qint8 if bits == 8 else torch.quint8
                    )
                    print(f"Applied dynamic {bits}-bit quantization")
                    
            except Exception as e:
                print(f"Quantization failed: {e}")
                warnings.warn("Falling back to original model")
        
        return model
    
    def _apply_pruning(self, model: ModelWrapper) -> ModelWrapper:
        """Apply weight pruning compression."""
        pruning_ratio = self.config["pruning_ratio"]
        
        if pruning_ratio <= 0 or pruning_ratio >= 1:
            return model
        
        if not hasattr(model, 'model') or model.model is None:
            return model
        
        try:
            # Apply magnitude-based pruning
            self._prune_model_weights(model.model, pruning_ratio)
            print(f"Applied {pruning_ratio:.1%} weight pruning")
            
        except Exception as e:
            print(f"Pruning failed: {e}")
            warnings.warn("Falling back to original model")
        
        return model
    
    def _apply_distillation(self, model: ModelWrapper) -> ModelWrapper:
        """Apply knowledge distillation (placeholder implementation)."""
        # Knowledge distillation requires a teacher-student training process
        # This is a placeholder for the interface
        
        print("Knowledge distillation requires offline training")
        print("This would involve training a smaller student model to match the teacher")
        
        # In practice, this would load a pre-distilled smaller model
        # For now, we just return the original model
        return model
    
    def _apply_combined_compression(self, model: ModelWrapper) -> ModelWrapper:
        """Apply multiple compression techniques."""
        # Apply quantization first
        if self.config.get("quantization_bits", 0) > 0:
            model = self._apply_quantization(model)
        
        # Then apply pruning
        if self.config.get("pruning_ratio", 0) > 0:
            model = self._apply_pruning(model)
        
        print("Applied combined compression (quantization + pruning)")
        return model
    
    def _prune_model_weights(self, model: nn.Module, pruning_ratio: float):
        """Prune model weights using magnitude-based pruning."""
        # Collect all prunable parameters
        parameters_to_prune = []
        
        for module in model.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                parameters_to_prune.append((module, 'weight'))
        
        if not parameters_to_prune:
            print("No prunable layers found")
            return
        
        # Calculate global threshold for pruning
        all_weights = []
        for module, param_name in parameters_to_prune:
            weight = getattr(module, param_name)
            all_weights.append(weight.data.abs().flatten())
        
        all_weights = torch.cat(all_weights)
        threshold = torch.quantile(all_weights, pruning_ratio)
        
        # Apply pruning
        pruned_params = 0
        total_params = 0
        
        for module, param_name in parameters_to_prune:
            weight = getattr(module, param_name)
            mask = weight.data.abs() > threshold
            
            # Create pruned weight
            pruned_weight = weight.data * mask.float()
            
            # Replace the parameter
            setattr(module, param_name, nn.Parameter(pruned_weight))
            
            # Update statistics
            pruned_params += (~mask).sum().item()
            total_params += mask.numel()
        
        actual_pruning_ratio = pruned_params / total_params
        print(f"Pruned {pruned_params}/{total_params} parameters ({actual_pruning_ratio:.2%})")
    
    def _get_model_size(self, model: nn.Module) -> float:
        """Get model size in bytes."""
        if model is None:
            return 0.0
        
        total_size = 0
        for param in model.parameters():
            total_size += param.numel() * param.element_size()
        
        # Add buffer sizes
        for buffer in model.buffers():
            total_size += buffer.numel() * buffer.element_size()
        
        return total_size
    
    def estimate_compression_benefits(
        self,
        model_size_gb: float,
        target_device: str = "cuda"
    ) -> Dict[str, Any]:
        """
        Estimate benefits of different compression methods.
        
        Args:
            model_size_gb: Original model size in GB
            target_device: Target deployment device
            
        Returns:
            Estimated benefits for each compression method
        """
        methods = {
            "quantization_8bit": {
                "size_reduction": 0.5,
                "speed_improvement": 1.8,
                "accuracy_loss": 0.01
            },
            "quantization_4bit": {
                "size_reduction": 0.25,
                "speed_improvement": 2.5,
                "accuracy_loss": 0.03
            },
            "pruning_50": {
                "size_reduction": 0.7,
                "speed_improvement": 1.3,
                "accuracy_loss": 0.02
            },
            "pruning_75": {
                "size_reduction": 0.4,
                "speed_improvement": 1.8,
                "accuracy_loss": 0.05
            },
            "combined": {
                "size_reduction": 0.2,
                "speed_improvement": 3.0,
                "accuracy_loss": 0.04
            }
        }
        
        results = {}
        
        for method_name, benefits in methods.items():
            compressed_size = model_size_gb * benefits["size_reduction"]
            memory_saved = model_size_gb - compressed_size
            
            results[method_name] = {
                "original_size_gb": model_size_gb,
                "compressed_size_gb": compressed_size,
                "memory_saved_gb": memory_saved,
                "memory_saved_percent": (memory_saved / model_size_gb) * 100,
                "estimated_speedup": benefits["speed_improvement"],
                "estimated_accuracy_loss": benefits["accuracy_loss"],
                "compression_ratio": model_size_gb / compressed_size,
                "recommended_for_device": self._is_suitable_for_device(
                    compressed_size, target_device
                )
            }
        
        return results
    
    def _is_suitable_for_device(self, model_size_gb: float, device: str) -> bool:
        """Check if compressed model is suitable for target device."""
        device_limits = {
            "cpu": 32.0,      # 32GB typical RAM limit
            "cuda": 24.0,     # 24GB typical GPU memory
            "mps": 16.0,      # 16GB typical Apple Silicon unified memory
            "mobile": 2.0,    # 2GB typical mobile memory
        }
        
        limit = device_limits.get(device.split(":")[0], 8.0)
        return model_size_gb <= limit
    
    def benchmark_compression_methods(
        self,
        model_size_gb: float,
        accuracy_tolerance: float = 0.05,
        target_device: str = "cuda"
    ) -> Dict[str, Any]:
        """
        Benchmark and recommend compression methods.
        
        Args:
            model_size_gb: Original model size
            accuracy_tolerance: Maximum acceptable accuracy loss
            target_device: Target deployment device
            
        Returns:
            Benchmarking results and recommendations
        """
        estimates = self.estimate_compression_benefits(model_size_gb, target_device)
        
        # Filter methods by accuracy tolerance
        acceptable_methods = {}
        for method, results in estimates.items():
            if results["estimated_accuracy_loss"] <= accuracy_tolerance:
                acceptable_methods[method] = results
        
        # Rank methods by overall score
        ranked_methods = []
        for method, results in acceptable_methods.items():
            # Score based on speedup, memory savings, and accuracy preservation
            speedup_score = min(results["estimated_speedup"] / 3.0, 1.0)
            memory_score = min(results["memory_saved_percent"] / 75.0, 1.0)
            accuracy_score = 1.0 - (results["estimated_accuracy_loss"] / accuracy_tolerance)
            
            overall_score = (speedup_score * 0.4 + memory_score * 0.4 + accuracy_score * 0.2)
            
            ranked_methods.append({
                "method": method,
                "score": overall_score,
                "results": results
            })
        
        ranked_methods.sort(key=lambda x: x["score"], reverse=True)
        
        return {
            "original_size_gb": model_size_gb,
            "accuracy_tolerance": accuracy_tolerance,
            "target_device": target_device,
            "all_methods": estimates,
            "acceptable_methods": acceptable_methods,
            "ranked_recommendations": ranked_methods,
            "best_method": ranked_methods[0] if ranked_methods else None
        }
    
    def get_compression_stats(self) -> Dict[str, Any]:
        """Get compression statistics."""
        return {
            "original_size_bytes": self.original_size,
            "compressed_size_bytes": self.compressed_size,
            "compression_ratio": self.compression_ratio,
            "memory_saved_bytes": self.original_size - self.compressed_size,
            "memory_saved_percent": (
                (self.original_size - self.compressed_size) / max(self.original_size, 1) * 100
            ),
            "estimated_accuracy_impact": self.accuracy_impact,
            "compression_method": self.config["compression_method"]
        }
    
    def get_detailed_metrics(self) -> Dict[str, Any]:
        """Get detailed performance metrics."""
        base_metrics = self.get_metrics()
        compression_stats = self.get_compression_stats()
        
        base_metrics["detailed_metrics"] = compression_stats
        
        return base_metrics
