"""
Experiment Runner

Script to run systematic experiments evaluating different acceleration
techniques and their combinations on reasoning benchmarks.
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Any, Optional

# Add the src directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from reasoning_engine import UnifiedReasoningEngine
from acceleration import SpeculativeDecoding, ParallelBranches, AdaptiveController, ModelCompression
from evaluation import ReasoningEvaluator
from experiment_configs import ExperimentConfigManager, ExperimentConfig, AccelerationConfig


class ExperimentRunner:
    """Runs systematic experiments on reasoning acceleration techniques."""
    
    def __init__(self, output_dir: str = "experiment_results"):
        """
        Initialize the experiment runner.
        
        Args:
            output_dir: Directory to save experiment results
        """
        self.output_dir = output_dir
        self.config_manager = ExperimentConfigManager()
        self.evaluator = ReasoningEvaluator(output_dir)
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Experiment tracking
        self.experiment_log = []
    
    def create_acceleration_modules(
        self,
        acceleration_configs: List[AccelerationConfig]
    ) -> List:
        """Create acceleration module instances from configurations."""
        modules = []
        
        for config in acceleration_configs:
            if not config.enabled:
                continue
            
            module_type = config.module_type
            params = config.parameters
            
            try:
                if module_type == "speculative_decoding":
                    module = SpeculativeDecoding(**params)
                elif module_type == "parallel_branches":
                    module = ParallelBranches(**params)
                elif module_type == "adaptive_controller":
                    module = AdaptiveController(**params)
                elif module_type == "model_compression":
                    module = ModelCompression(**params)
                else:
                    print(f"Warning: Unknown acceleration module type: {module_type}")
                    continue
                
                modules.append(module)
                
            except Exception as e:
                print(f"Error creating {module_type} module: {e}")
        
        return modules
    
    def run_single_experiment(
        self,
        config: ExperimentConfig,
        save_results: bool = True
    ) -> Dict[str, Any]:
        """
        Run a single experiment with the given configuration.
        
        Args:
            config: Experiment configuration
            save_results: Whether to save results to disk
            
        Returns:
            Experiment results
        """
        print(f"\n{'='*60}")
        print(f"Running experiment: {config.name}")
        print(f"Description: {config.description}")
        print(f"{'='*60}")
        
        start_time = time.time()
        
        try:
            # Create acceleration modules
            acceleration_modules = self.create_acceleration_modules(config.acceleration_configs)
            
            print(f"Acceleration modules: {[m.name for m in acceleration_modules]}")
            
            # Create reasoning engine
            engine = UnifiedReasoningEngine(
                base_model=config.base_model,
                acceleration_modules=acceleration_modules,
                config=None  # Use default config
            )
            
            # Run evaluation
            results = self.evaluator.evaluate_engine(
                engine=engine,
                benchmarks=config.benchmarks,
                problems_per_benchmark=config.problems_per_benchmark,
                strategies=config.strategies,
                save_results=save_results,
                experiment_name=config.name
            )
            
            # Add configuration metadata to results
            results["experiment_config"] = {
                "name": config.name,
                "description": config.description,
                "acceleration_configs": [
                    {
                        "module_type": acc.module_type,
                        "parameters": acc.parameters,
                        "enabled": acc.enabled
                    }
                    for acc in config.acceleration_configs
                ],
                "expected_speedup": config.expected_speedup,
                "expected_accuracy_loss": config.expected_accuracy_loss
            }
            
            # Calculate experiment duration
            duration = time.time() - start_time
            results["experiment_duration"] = duration
            
            # Compare with expectations
            actual_speedup = results.get("overall_metrics", {}).get("speedup", {}).get("value", 1.0)
            actual_accuracy = results.get("overall_metrics", {}).get("accuracy", {}).get("value", 0.0) / 100.0
            
            # We don't have baseline accuracy in this context, so we'll use a placeholder
            baseline_accuracy = 0.8  # Placeholder
            actual_accuracy_loss = baseline_accuracy - actual_accuracy
            
            results["expectation_analysis"] = {
                "expected_speedup": config.expected_speedup,
                "actual_speedup": actual_speedup,
                "speedup_difference": actual_speedup - config.expected_speedup,
                "expected_accuracy_loss": config.expected_accuracy_loss,
                "actual_accuracy_loss": actual_accuracy_loss,
                "accuracy_difference": actual_accuracy_loss - config.expected_accuracy_loss,
                "meets_expectations": (
                    abs(actual_speedup - config.expected_speedup) <= 0.5 and
                    abs(actual_accuracy_loss - config.expected_accuracy_loss) <= 0.02
                )
            }
            
            print(f"\nExperiment completed in {duration:.2f}s")
            print(f"Expected speedup: {config.expected_speedup:.2f}x, Actual: {actual_speedup:.2f}x")
            print(f"Expected accuracy loss: {config.expected_accuracy_loss:.3f}, Actual: {actual_accuracy_loss:.3f}")
            
            # Log experiment
            self.experiment_log.append({
                "name": config.name,
                "timestamp": time.time(),
                "duration": duration,
                "success": True,
                "speedup": actual_speedup,
                "accuracy": actual_accuracy
            })
            
            return results
            
        except Exception as e:
            print(f"Experiment failed: {e}")
            
            # Log failure
            self.experiment_log.append({
                "name": config.name,
                "timestamp": time.time(),
                "duration": time.time() - start_time,
                "success": False,
                "error": str(e)
            })
            
            return {
                "experiment_config": {"name": config.name},
                "error": str(e),
                "success": False
            }
    
    def run_multiple_experiments(
        self,
        config_names: List[str],
        parallel: bool = False
    ) -> Dict[str, Any]:
        """
        Run multiple experiments.
        
        Args:
            config_names: List of configuration names to run
            parallel: Whether to run experiments in parallel (not implemented)
            
        Returns:
            Combined results from all experiments
        """
        print(f"Running {len(config_names)} experiments...")
        
        all_results = {}
        successful_experiments = 0
        
        for config_name in config_names:
            config = self.config_manager.get_config(config_name)
            if config is None:
                print(f"Warning: Configuration {config_name} not found")
                continue
            
            results = self.run_single_experiment(config)
            all_results[config_name] = results
            
            if results.get("success", True):
                successful_experiments += 1
        
        # Create summary
        summary = {
            "total_experiments": len(config_names),
            "successful_experiments": successful_experiments,
            "failed_experiments": len(config_names) - successful_experiments,
            "experiment_results": all_results,
            "summary_statistics": self._calculate_summary_statistics(all_results)
        }
        
        # Save summary
        summary_file = os.path.join(
            self.output_dir,
            f"experiment_summary_{int(time.time())}.json"
        )
        
        with open(summary_file, 'w') as f:
            # Convert to JSON-serializable format
            serializable_summary = self._make_json_serializable(summary)
            json.dump(serializable_summary, f, indent=2)
        
        print(f"\nExperiment summary saved to {summary_file}")
        return summary
    
    def run_ablation_study(
        self,
        base_config_name: str,
        parameter_name: str,
        parameter_values: List[Any]
    ) -> Dict[str, Any]:
        """
        Run ablation study on a specific parameter.
        
        Args:
            base_config_name: Base configuration name
            parameter_name: Parameter to vary
            parameter_values: Values to test
            
        Returns:
            Ablation study results
        """
        print(f"Running ablation study on {parameter_name}")
        print(f"Base configuration: {base_config_name}")
        print(f"Parameter values: {parameter_values}")
        
        # Create ablation configurations
        ablation_configs = self.config_manager.create_ablation_study_configs(
            base_config_name, parameter_name, parameter_values
        )
        
        # Run experiments
        config_names = list(ablation_configs.keys())
        
        # Add configurations to manager temporarily
        for name, config in ablation_configs.items():
            self.config_manager.configs[name] = config
        
        results = self.run_multiple_experiments(config_names)
        
        # Analyze ablation results
        ablation_analysis = self._analyze_ablation_results(
            results, parameter_name, parameter_values
        )
        
        results["ablation_analysis"] = ablation_analysis
        
        return results
    
    def run_grid_search(
        self,
        base_config_name: str,
        parameter_grid: Dict[str, List[Any]]
    ) -> Dict[str, Any]:
        """
        Run grid search over multiple parameters.
        
        Args:
            base_config_name: Base configuration name
            parameter_grid: Dictionary of parameters and their values to search
            
        Returns:
            Grid search results
        """
        print(f"Running grid search")
        print(f"Base configuration: {base_config_name}")
        print(f"Parameter grid: {parameter_grid}")
        
        # Create grid search configurations
        grid_configs = self.config_manager.create_grid_search_configs(
            base_config_name, parameter_grid
        )
        
        print(f"Generated {len(grid_configs)} configurations")
        
        # Run experiments
        config_names = list(grid_configs.keys())
        
        # Add configurations to manager temporarily
        for name, config in grid_configs.items():
            self.config_manager.configs[name] = config
        
        results = self.run_multiple_experiments(config_names)
        
        # Analyze grid search results
        grid_analysis = self._analyze_grid_search_results(
            results, parameter_grid
        )
        
        results["grid_search_analysis"] = grid_analysis
        
        return results
    
    def _calculate_summary_statistics(
        self,
        experiment_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Calculate summary statistics across experiments."""
        speedups = []
        accuracies = []
        durations = []
        
        for result in experiment_results.values():
            if result.get("success", True):
                # Extract metrics
                overall_metrics = result.get("overall_metrics", {})
                
                if "speedup" in overall_metrics:
                    speedups.append(overall_metrics["speedup"]["value"])
                
                if "accuracy" in overall_metrics:
                    accuracies.append(overall_metrics["accuracy"]["value"])
                
                if "experiment_duration" in result:
                    durations.append(result["experiment_duration"])
        
        import numpy as np
        
        stats = {}
        
        if speedups:
            stats["speedup"] = {
                "mean": np.mean(speedups),
                "std": np.std(speedups),
                "min": min(speedups),
                "max": max(speedups),
                "median": np.median(speedups)
            }
        
        if accuracies:
            stats["accuracy"] = {
                "mean": np.mean(accuracies),
                "std": np.std(accuracies),
                "min": min(accuracies),
                "max": max(accuracies),
                "median": np.median(accuracies)
            }
        
        if durations:
            stats["duration"] = {
                "mean": np.mean(durations),
                "std": np.std(durations),
                "min": min(durations),
                "max": max(durations),
                "total": sum(durations)
            }
        
        return stats
    
    def _analyze_ablation_results(
        self,
        results: Dict[str, Any],
        parameter_name: str,
        parameter_values: List[Any]
    ) -> Dict[str, Any]:
        """Analyze ablation study results."""
        analysis = {
            "parameter_name": parameter_name,
            "parameter_values": parameter_values,
            "results_by_value": {},
            "best_value": None,
            "worst_value": None,
            "trends": {}
        }
        
        # Extract results for each parameter value
        value_results = {}
        
        for config_name, result in results["experiment_results"].items():
            if result.get("success", True):
                # Extract parameter value from config name
                for value in parameter_values:
                    if str(value) in config_name:
                        if value not in value_results:
                            value_results[value] = []
                        
                        overall_metrics = result.get("overall_metrics", {})
                        value_results[value].append({
                            "speedup": overall_metrics.get("speedup", {}).get("value", 1.0),
                            "accuracy": overall_metrics.get("accuracy", {}).get("value", 0.0)
                        })
                        break
        
        # Calculate statistics for each value
        import numpy as np
        
        for value, metrics_list in value_results.items():
            if metrics_list:
                speedups = [m["speedup"] for m in metrics_list]
                accuracies = [m["accuracy"] for m in metrics_list]
                
                analysis["results_by_value"][str(value)] = {
                    "mean_speedup": np.mean(speedups),
                    "mean_accuracy": np.mean(accuracies),
                    "efficiency": np.mean(accuracies) / np.mean(speedups) if np.mean(speedups) > 0 else 0
                }
        
        # Find best and worst values
        if analysis["results_by_value"]:
            best_value = max(
                analysis["results_by_value"].keys(),
                key=lambda v: analysis["results_by_value"][v]["efficiency"]
            )
            worst_value = min(
                analysis["results_by_value"].keys(),
                key=lambda v: analysis["results_by_value"][v]["efficiency"]
            )
            
            analysis["best_value"] = best_value
            analysis["worst_value"] = worst_value
        
        return analysis
    
    def _analyze_grid_search_results(
        self,
        results: Dict[str, Any],
        parameter_grid: Dict[str, List[Any]]
    ) -> Dict[str, Any]:
        """Analyze grid search results."""
        analysis = {
            "parameter_grid": parameter_grid,
            "best_configuration": None,
            "worst_configuration": None,
            "parameter_importance": {}
        }
        
        # Find best and worst configurations
        best_config = None
        worst_config = None
        best_score = -float('inf')
        worst_score = float('inf')
        
        for config_name, result in results["experiment_results"].items():
            if result.get("success", True):
                overall_metrics = result.get("overall_metrics", {})
                speedup = overall_metrics.get("speedup", {}).get("value", 1.0)
                accuracy = overall_metrics.get("accuracy", {}).get("value", 0.0) / 100.0
                
                # Calculate composite score (efficiency)
                score = accuracy / speedup if speedup > 0 else 0
                
                if score > best_score:
                    best_score = score
                    best_config = config_name
                
                if score < worst_score:
                    worst_score = score
                    worst_config = config_name
        
        analysis["best_configuration"] = best_config
        analysis["worst_configuration"] = worst_config
        
        return analysis
    
    def _make_json_serializable(self, obj: Any) -> Any:
        """Make object JSON serializable."""
        if isinstance(obj, dict):
            return {k: self._make_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_json_serializable(item) for item in obj]
        elif hasattr(obj, 'to_dict'):
            return obj.to_dict()
        elif hasattr(obj, '__dict__'):
            return self._make_json_serializable(obj.__dict__)
        else:
            return obj
    
    def get_experiment_log(self) -> List[Dict[str, Any]]:
        """Get the experiment log."""
        return self.experiment_log.copy()


def main():
    """Main function to run experiments from command line."""
    parser = argparse.ArgumentParser(description="Run inference acceleration experiments")
    
    parser.add_argument(
        "--config", "-c",
        type=str,
        help="Single configuration to run"
    )
    
    parser.add_argument(
        "--configs", "-cs",
        nargs="+",
        help="Multiple configurations to run"
    )
    
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run all predefined configurations"
    )
    
    parser.add_argument(
        "--list-configs",
        action="store_true",
        help="List available configurations"
    )
    
    parser.add_argument(
        "--ablation",
        nargs=3,
        metavar=("BASE_CONFIG", "PARAMETER", "VALUES"),
        help="Run ablation study: base_config parameter value1,value2,..."
    )
    
    parser.add_argument(
        "--output-dir", "-o",
        type=str,
        default="experiment_results",
        help="Output directory for results"
    )
    
    args = parser.parse_args()
    
    # Initialize experiment runner
    runner = ExperimentRunner(args.output_dir)
    config_manager = runner.config_manager
    
    if args.list_configs:
        print("Available configurations:")
        for name, config in config_manager.get_all_configs().items():
            print(f"  {name}: {config.description}")
        return
    
    if args.ablation:
        base_config, parameter, values_str = args.ablation
        values = values_str.split(",")
        
        # Try to convert values to appropriate types
        converted_values = []
        for value in values:
            try:
                # Try int first, then float, then keep as string
                if "." in value:
                    converted_values.append(float(value))
                else:
                    converted_values.append(int(value))
            except ValueError:
                converted_values.append(value)
        
        results = runner.run_ablation_study(base_config, parameter, converted_values)
        print(f"Ablation study completed. Results in {args.output_dir}")
        return
    
    if args.config:
        # Run single configuration
        config = config_manager.get_config(args.config)
        if config is None:
            print(f"Configuration {args.config} not found")
            return
        
        results = runner.run_single_experiment(config)
        print(f"Experiment completed. Results in {args.output_dir}")
    
    elif args.configs:
        # Run multiple configurations
        results = runner.run_multiple_experiments(args.configs)
        print(f"Experiments completed. Results in {args.output_dir}")
    
    elif args.all:
        # Run all configurations
        all_config_names = list(config_manager.get_all_configs().keys())
        results = runner.run_multiple_experiments(all_config_names)
        print(f"All experiments completed. Results in {args.output_dir}")
    
    else:
        print("Please specify a configuration to run. Use --help for options.")


if __name__ == "__main__":
    main()
