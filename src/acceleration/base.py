"""
Base Acceleration Module

Abstract base class for all acceleration modules in the inference system.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from ..models import ModelWrapper


class AccelerationModule(ABC):
    """Abstract base class for acceleration modules."""
    
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the acceleration module.
        
        Args:
            name: Name of the acceleration module
            config: Configuration dictionary for the module
        """
        self.name = name
        self.config = config or {}
        self.is_enabled = True
        self.performance_metrics = {
            "total_speedup": 1.0,
            "token_efficiency": 1.0,
            "memory_savings": 0.0,
            "accuracy_impact": 0.0
        }
    
    @abstractmethod
    def apply(self, model: ModelWrapper) -> ModelWrapper:
        """
        Apply the acceleration technique to a model.
        
        Args:
            model: The model wrapper to accelerate
            
        Returns:
            Modified or wrapped model with acceleration applied
        """
        pass
    
    def enable(self):
        """Enable the acceleration module."""
        self.is_enabled = True
    
    def disable(self):
        """Disable the acceleration module."""
        self.is_enabled = False
    
    def get_metrics(self) -> Dict[str, Any]:
        """Get performance metrics for this module."""
        return {
            "name": self.name,
            "enabled": self.is_enabled,
            "config": self.config,
            "metrics": self.performance_metrics
        }
    
    def update_metrics(self, **kwargs):
        """Update performance metrics."""
        self.performance_metrics.update(kwargs)
    
    def reset_metrics(self):
        """Reset performance metrics to default values."""
        self.performance_metrics = {
            "total_speedup": 1.0,
            "token_efficiency": 1.0,
            "memory_savings": 0.0,
            "accuracy_impact": 0.0
        }
    
    def validate_config(self) -> bool:
        """Validate the module configuration."""
        return True  # Override in subclasses for specific validation
    
    def __str__(self) -> str:
        return f"{self.name}(enabled={self.is_enabled}, config={self.config})"
    
    def __repr__(self) -> str:
        return self.__str__()
