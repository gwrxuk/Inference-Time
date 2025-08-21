"""
Experiment Configurations

Pre-defined configurations for running systematic experiments
to evaluate different acceleration techniques and their combinations.
"""

from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict


@dataclass
class AccelerationConfig:
    """Configuration for an acceleration module."""
    module_type: str
    parameters: Dict[str, Any]
    enabled: bool = True


@dataclass
class ExperimentConfig:
    """Configuration for a complete experiment."""
    name: str
    description: str
    base_model: str
    acceleration_configs: List[AccelerationConfig]
    benchmarks: List[str]
    strategies: List[str]
    problems_per_benchmark: int
    quantization: str = "8bit"
    device: str = "auto"
    expected_speedup: float = 1.0
    expected_accuracy_loss: float = 0.0


class ExperimentConfigManager:
    """Manages predefined experiment configurations."""
    
    def __init__(self):
        self.configs = self._create_predefined_configs()
    
    def _create_predefined_configs(self) -> Dict[str, ExperimentConfig]:
        """Create predefined experiment configurations."""
        configs = {}
        
        # Baseline configuration
        configs["baseline"] = ExperimentConfig(
            name="baseline",
            description="Baseline performance without acceleration",
            base_model="microsoft/DialoGPT-medium",
            acceleration_configs=[],
            benchmarks=["gsm8k", "strategy_qa", "logical_deduction"],
            strategies=["chain_of_thought"],
            problems_per_benchmark=20,
            expected_speedup=1.0,
            expected_accuracy_loss=0.0
        )
        
        # Speculative decoding experiments
        configs["speculative_basic"] = ExperimentConfig(
            name="speculative_basic",
            description="Basic speculative decoding with 4 tokens",
            base_model="microsoft/DialoGPT-medium",
            acceleration_configs=[
                AccelerationConfig(
                    module_type="speculative_decoding",
                    parameters={
                        "draft_model": "microsoft/DialoGPT-small",
                        "num_speculative_tokens": 4,
                        "acceptance_threshold": 0.9
                    }
                )
            ],
            benchmarks=["gsm8k", "strategy_qa"],
            strategies=["chain_of_thought"],
            problems_per_benchmark=20,
            expected_speedup=1.8,
            expected_accuracy_loss=0.01
        )
        
        configs["speculative_aggressive"] = ExperimentConfig(
            name="speculative_aggressive",
            description="Aggressive speculative decoding with 8 tokens",
            base_model="microsoft/DialoGPT-medium",
            acceleration_configs=[
                AccelerationConfig(
                    module_type="speculative_decoding",
                    parameters={
                        "draft_model": "microsoft/DialoGPT-small",
                        "num_speculative_tokens": 8,
                        "acceptance_threshold": 0.8
                    }
                )
            ],
            benchmarks=["gsm8k", "math"],
            strategies=["chain_of_thought"],
            problems_per_benchmark=20,
            expected_speedup=2.2,
            expected_accuracy_loss=0.03
        )
        
        # Parallel reasoning experiments
        configs["parallel_basic"] = ExperimentConfig(
            name="parallel_basic",
            description="Basic parallel branch exploration",
            base_model="microsoft/DialoGPT-medium",
            acceleration_configs=[
                AccelerationConfig(
                    module_type="parallel_branches",
                    parameters={
                        "num_parallel_branches": 3,
                        "max_concurrent_expansions": 6
                    }
                )
            ],
            benchmarks=["logical_deduction", "tower_of_hanoi"],
            strategies=["tree_of_thought"],
            problems_per_benchmark=15,
            expected_speedup=2.5,
            expected_accuracy_loss=0.0
        )
        
        configs["parallel_large"] = ExperimentConfig(
            name="parallel_large",
            description="Large-scale parallel reasoning",
            base_model="microsoft/DialoGPT-medium",
            acceleration_configs=[
                AccelerationConfig(
                    module_type="parallel_branches",
                    parameters={
                        "num_parallel_branches": 6,
                        "max_concurrent_expansions": 12,
                        "branch_pruning_threshold": 0.3
                    }
                )
            ],
            benchmarks=["logical_deduction", "tower_of_hanoi", "math"],
            strategies=["tree_of_thought"],
            problems_per_benchmark=15,
            expected_speedup=4.0,
            expected_accuracy_loss=0.02
        )
        
        # Adaptive controller experiments
        configs["adaptive_basic"] = ExperimentConfig(
            name="adaptive_basic",
            description="Basic adaptive controller",
            base_model="microsoft/DialoGPT-medium",
            acceleration_configs=[
                AccelerationConfig(
                    module_type="adaptive_controller",
                    parameters={
                        "learning_rate": 1e-3,
                        "exploration_rate": 0.1,
                        "discount_factor": 0.99
                    }
                )
            ],
            benchmarks=["gsm8k", "strategy_qa", "logical_deduction"],
            strategies=["chain_of_thought"],
            problems_per_benchmark=25,
            expected_speedup=1.3,
            expected_accuracy_loss=0.005
        )
        
        # Model compression experiments
        configs["compression_8bit"] = ExperimentConfig(
            name="compression_8bit",
            description="8-bit quantization compression",
            base_model="microsoft/DialoGPT-medium",
            acceleration_configs=[
                AccelerationConfig(
                    module_type="model_compression",
                    parameters={
                        "compression_method": "quantization",
                        "quantization_bits": 8
                    }
                )
            ],
            benchmarks=["gsm8k", "strategy_qa", "math"],
            strategies=["chain_of_thought"],
            problems_per_benchmark=20,
            quantization="none",  # Handled by compression module
            expected_speedup=1.8,
            expected_accuracy_loss=0.01
        )
        
        configs["compression_4bit"] = ExperimentConfig(
            name="compression_4bit",
            description="4-bit quantization compression",
            base_model="microsoft/DialoGPT-medium",
            acceleration_configs=[
                AccelerationConfig(
                    module_type="model_compression",
                    parameters={
                        "compression_method": "quantization",
                        "quantization_bits": 4
                    }
                )
            ],
            benchmarks=["gsm8k", "strategy_qa"],
            strategies=["chain_of_thought"],
            problems_per_benchmark=20,
            quantization="none",
            expected_speedup=2.5,
            expected_accuracy_loss=0.03
        )
        
        # Combined techniques experiments
        configs["combined_speculative_compression"] = ExperimentConfig(
            name="combined_speculative_compression",
            description="Speculative decoding + 8-bit compression",
            base_model="microsoft/DialoGPT-medium",
            acceleration_configs=[
                AccelerationConfig(
                    module_type="speculative_decoding",
                    parameters={
                        "draft_model": "microsoft/DialoGPT-small",
                        "num_speculative_tokens": 4
                    }
                ),
                AccelerationConfig(
                    module_type="model_compression",
                    parameters={
                        "compression_method": "quantization",
                        "quantization_bits": 8
                    }
                )
            ],
            benchmarks=["gsm8k", "strategy_qa", "math"],
            strategies=["chain_of_thought"],
            problems_per_benchmark=20,
            quantization="none",
            expected_speedup=3.0,
            expected_accuracy_loss=0.02
        )
        
        configs["combined_parallel_adaptive"] = ExperimentConfig(
            name="combined_parallel_adaptive",
            description="Parallel reasoning + adaptive controller",
            base_model="microsoft/DialoGPT-medium",
            acceleration_configs=[
                AccelerationConfig(
                    module_type="parallel_branches",
                    parameters={
                        "num_parallel_branches": 4,
                        "max_concurrent_expansions": 8
                    }
                ),
                AccelerationConfig(
                    module_type="adaptive_controller",
                    parameters={
                        "learning_rate": 1e-3,
                        "exploration_rate": 0.15
                    }
                )
            ],
            benchmarks=["logical_deduction", "tower_of_hanoi"],
            strategies=["tree_of_thought"],
            problems_per_benchmark=15,
            expected_speedup=2.8,
            expected_accuracy_loss=0.01
        )
        
        configs["full_acceleration"] = ExperimentConfig(
            name="full_acceleration",
            description="All acceleration techniques combined",
            base_model="microsoft/DialoGPT-medium",
            acceleration_configs=[
                AccelerationConfig(
                    module_type="speculative_decoding",
                    parameters={
                        "draft_model": "microsoft/DialoGPT-small",
                        "num_speculative_tokens": 4
                    }
                ),
                AccelerationConfig(
                    module_type="parallel_branches",
                    parameters={
                        "num_parallel_branches": 3,
                        "max_concurrent_expansions": 6
                    }
                ),
                AccelerationConfig(
                    module_type="adaptive_controller",
                    parameters={
                        "learning_rate": 1e-3,
                        "exploration_rate": 0.1
                    }
                ),
                AccelerationConfig(
                    module_type="model_compression",
                    parameters={
                        "compression_method": "quantization",
                        "quantization_bits": 8
                    }
                )
            ],
            benchmarks=["gsm8k", "strategy_qa", "logical_deduction"],
            strategies=["chain_of_thought", "tree_of_thought"],
            problems_per_benchmark=15,
            quantization="none",
            expected_speedup=4.5,
            expected_accuracy_loss=0.04
        )
        
        # Strategy comparison experiments
        configs["strategy_comparison"] = ExperimentConfig(
            name="strategy_comparison",
            description="Compare different reasoning strategies",
            base_model="microsoft/DialoGPT-medium",
            acceleration_configs=[
                AccelerationConfig(
                    module_type="speculative_decoding",
                    parameters={
                        "draft_model": "microsoft/DialoGPT-small",
                        "num_speculative_tokens": 4
                    }
                )
            ],
            benchmarks=["gsm8k", "logical_deduction"],
            strategies=["chain_of_thought", "tree_of_thought", "self_consistency"],
            problems_per_benchmark=10,
            expected_speedup=1.8,
            expected_accuracy_loss=0.01
        )
        
        # Ablation studies
        configs["ablation_speculative_tokens"] = ExperimentConfig(
            name="ablation_speculative_tokens",
            description="Ablation study on number of speculative tokens",
            base_model="microsoft/DialoGPT-medium",
            acceleration_configs=[],  # Will be populated dynamically
            benchmarks=["gsm8k"],
            strategies=["chain_of_thought"],
            problems_per_benchmark=15,
            expected_speedup=2.0,
            expected_accuracy_loss=0.02
        )
        
        return configs
    
    def get_config(self, name: str) -> Optional[ExperimentConfig]:
        """Get a configuration by name."""
        return self.configs.get(name)
    
    def get_all_configs(self) -> Dict[str, ExperimentConfig]:
        """Get all configurations."""
        return self.configs.copy()
    
    def get_configs_by_type(self, acceleration_type: str) -> Dict[str, ExperimentConfig]:
        """Get configurations that use a specific acceleration type."""
        filtered_configs = {}
        
        for name, config in self.configs.items():
            for acc_config in config.acceleration_configs:
                if acc_config.module_type == acceleration_type:
                    filtered_configs[name] = config
                    break
        
        return filtered_configs
    
    def create_ablation_study_configs(
        self,
        base_config_name: str,
        parameter_name: str,
        parameter_values: List[Any]
    ) -> Dict[str, ExperimentConfig]:
        """Create configurations for ablation study."""
        base_config = self.get_config(base_config_name)
        if not base_config:
            raise ValueError(f"Base configuration {base_config_name} not found")
        
        ablation_configs = {}
        
        for value in parameter_values:
            # Create modified configuration
            modified_config = ExperimentConfig(
                name=f"{base_config_name}_ablation_{parameter_name}_{value}",
                description=f"Ablation study: {parameter_name} = {value}",
                base_model=base_config.base_model,
                acceleration_configs=[],
                benchmarks=base_config.benchmarks,
                strategies=base_config.strategies,
                problems_per_benchmark=base_config.problems_per_benchmark,
                quantization=base_config.quantization,
                device=base_config.device
            )
            
            # Modify acceleration configs
            for acc_config in base_config.acceleration_configs:
                new_params = acc_config.parameters.copy()
                new_params[parameter_name] = value
                
                modified_acc_config = AccelerationConfig(
                    module_type=acc_config.module_type,
                    parameters=new_params,
                    enabled=acc_config.enabled
                )
                modified_config.acceleration_configs.append(modified_acc_config)
            
            ablation_configs[modified_config.name] = modified_config
        
        return ablation_configs
    
    def create_grid_search_configs(
        self,
        base_config_name: str,
        parameter_grid: Dict[str, List[Any]]
    ) -> Dict[str, ExperimentConfig]:
        """Create configurations for grid search over parameters."""
        base_config = self.get_config(base_config_name)
        if not base_config:
            raise ValueError(f"Base configuration {base_config_name} not found")
        
        import itertools
        
        # Generate all parameter combinations
        param_names = list(parameter_grid.keys())
        param_values = list(parameter_grid.values())
        param_combinations = list(itertools.product(*param_values))
        
        grid_configs = {}
        
        for i, combination in enumerate(param_combinations):
            param_dict = dict(zip(param_names, combination))
            
            # Create configuration name
            param_str = "_".join([f"{k}_{v}" for k, v in param_dict.items()])
            config_name = f"{base_config_name}_grid_{param_str}"
            
            # Create modified configuration
            modified_config = ExperimentConfig(
                name=config_name,
                description=f"Grid search: {param_dict}",
                base_model=base_config.base_model,
                acceleration_configs=[],
                benchmarks=base_config.benchmarks,
                strategies=base_config.strategies,
                problems_per_benchmark=base_config.problems_per_benchmark,
                quantization=base_config.quantization,
                device=base_config.device
            )
            
            # Modify acceleration configs with grid parameters
            for acc_config in base_config.acceleration_configs:
                new_params = acc_config.parameters.copy()
                
                # Update parameters that match grid search parameters
                for param_name, param_value in param_dict.items():
                    if param_name in new_params:
                        new_params[param_name] = param_value
                
                modified_acc_config = AccelerationConfig(
                    module_type=acc_config.module_type,
                    parameters=new_params,
                    enabled=acc_config.enabled
                )
                modified_config.acceleration_configs.append(modified_acc_config)
            
            grid_configs[config_name] = modified_config
        
        return grid_configs
    
    def export_config(self, config_name: str, filepath: str):
        """Export a configuration to JSON file."""
        config = self.get_config(config_name)
        if not config:
            raise ValueError(f"Configuration {config_name} not found")
        
        import json
        
        with open(filepath, 'w') as f:
            json.dump(asdict(config), f, indent=2)
        
        print(f"Configuration exported to {filepath}")
    
    def import_config(self, filepath: str) -> ExperimentConfig:
        """Import a configuration from JSON file."""
        import json
        
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        
        # Convert acceleration configs
        acceleration_configs = []
        for acc_config_dict in config_dict.get("acceleration_configs", []):
            acc_config = AccelerationConfig(**acc_config_dict)
            acceleration_configs.append(acc_config)
        
        config_dict["acceleration_configs"] = acceleration_configs
        
        return ExperimentConfig(**config_dict)
    
    def get_recommended_configs_for_hardware(
        self,
        gpu_memory_gb: float,
        cpu_cores: int
    ) -> List[str]:
        """Get recommended configurations based on hardware specs."""
        recommended = []
        
        # Basic recommendations based on hardware
        if gpu_memory_gb >= 24:
            # High-end GPU
            recommended.extend([
                "full_acceleration",
                "parallel_large",
                "combined_parallel_adaptive"
            ])
        elif gpu_memory_gb >= 12:
            # Mid-range GPU
            recommended.extend([
                "combined_speculative_compression",
                "parallel_basic",
                "speculative_aggressive"
            ])
        elif gpu_memory_gb >= 6:
            # Entry-level GPU
            recommended.extend([
                "compression_8bit",
                "speculative_basic",
                "adaptive_basic"
            ])
        else:
            # CPU-only or very limited GPU
            recommended.extend([
                "compression_4bit",
                "baseline"
            ])
        
        return recommended
