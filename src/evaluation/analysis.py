"""
Result Analysis Tools

Advanced analysis tools for understanding performance trade-offs,
identifying optimal configurations, and generating insights from evaluation results.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import pandas as pd
from ..reasoning_engine.result import ReasoningResult


@dataclass
class TradeoffPoint:
    """Represents a point in the accuracy-speed trade-off space."""
    name: str
    accuracy: float
    speed: float
    speedup: float
    config: Dict[str, Any]
    efficiency_score: float = 0.0


class ResultAnalyzer:
    """Analyzes evaluation results to extract insights and patterns."""
    
    def __init__(self):
        self.analysis_cache = {}
    
    def analyze_performance_by_task_type(
        self,
        results: List[ReasoningResult]
    ) -> Dict[str, Any]:
        """Analyze performance breakdown by task type."""
        if not results:
            return {"error": "No results provided"}
        
        # Group by task type
        task_groups = {}
        for result in results:
            task_type = result.task_type or "unknown"
            if task_type not in task_groups:
                task_groups[task_type] = []
            task_groups[task_type].append(result)
        
        analysis = {
            "task_types": {},
            "best_performing_task": None,
            "worst_performing_task": None,
            "most_efficient_task": None
        }
        
        task_scores = {}
        
        for task_type, task_results in task_groups.items():
            # Calculate metrics for this task type
            correct = sum(1 for r in task_results if r.is_correct)
            total = len(task_results)
            accuracy = correct / total if total > 0 else 0
            
            avg_time = np.mean([r.reasoning_trace.total_time for r in task_results])
            avg_tokens = np.mean([r.reasoning_trace.total_tokens for r in task_results])
            avg_speedup = np.mean([r.speedup for r in task_results if r.speedup != float('inf')])
            
            efficiency = accuracy / avg_time if avg_time > 0 else 0
            
            analysis["task_types"][task_type] = {
                "total_problems": total,
                "accuracy": accuracy,
                "average_time": avg_time,
                "average_tokens": avg_tokens,
                "average_speedup": avg_speedup,
                "efficiency": efficiency,
                "correct_answers": correct
            }
            
            task_scores[task_type] = accuracy
        
        # Find best and worst performing tasks
        if task_scores:
            analysis["best_performing_task"] = max(task_scores, key=task_scores.get)
            analysis["worst_performing_task"] = min(task_scores, key=task_scores.get)
            
            # Most efficient task (accuracy/time)
            efficiency_scores = {
                task: analysis["task_types"][task]["efficiency"]
                for task in analysis["task_types"]
            }
            analysis["most_efficient_task"] = max(efficiency_scores, key=efficiency_scores.get)
        
        return analysis
    
    def analyze_acceleration_impact(
        self,
        baseline_results: List[ReasoningResult],
        accelerated_results: List[ReasoningResult]
    ) -> Dict[str, Any]:
        """Analyze the impact of acceleration techniques."""
        if not baseline_results or not accelerated_results:
            return {"error": "Need both baseline and accelerated results"}
        
        # Calculate metrics for both sets
        baseline_accuracy = sum(1 for r in baseline_results if r.is_correct) / len(baseline_results)
        accelerated_accuracy = sum(1 for r in accelerated_results if r.is_correct) / len(accelerated_results)
        
        baseline_avg_time = np.mean([r.reasoning_trace.total_time for r in baseline_results])
        accelerated_avg_time = np.mean([r.reasoning_trace.total_time for r in accelerated_results])
        
        baseline_avg_tokens = np.mean([r.reasoning_trace.total_tokens for r in baseline_results])
        accelerated_avg_tokens = np.mean([r.reasoning_trace.total_tokens for r in accelerated_results])
        
        # Calculate improvements
        speedup = baseline_avg_time / accelerated_avg_time if accelerated_avg_time > 0 else 1.0
        accuracy_change = accelerated_accuracy - baseline_accuracy
        token_efficiency = baseline_avg_tokens / accelerated_avg_tokens if accelerated_avg_tokens > 0 else 1.0
        
        analysis = {
            "baseline_metrics": {
                "accuracy": baseline_accuracy,
                "avg_time": baseline_avg_time,
                "avg_tokens": baseline_avg_tokens
            },
            "accelerated_metrics": {
                "accuracy": accelerated_accuracy,
                "avg_time": accelerated_avg_time,
                "avg_tokens": accelerated_avg_tokens
            },
            "improvements": {
                "speedup": speedup,
                "accuracy_change": accuracy_change,
                "token_efficiency": token_efficiency,
                "net_efficiency": (accelerated_accuracy / accelerated_avg_time) / (baseline_accuracy / baseline_avg_time) if baseline_avg_time > 0 and accelerated_avg_time > 0 else 1.0
            },
            "trade_off_analysis": {
                "speed_vs_accuracy": {
                    "speed_gain": speedup - 1.0,
                    "accuracy_loss": -accuracy_change if accuracy_change < 0 else 0,
                    "acceptable_tradeoff": accuracy_change > -0.05  # Less than 5% accuracy loss
                }
            }
        }
        
        # Determine if acceleration is beneficial
        analysis["recommendation"] = self._generate_acceleration_recommendation(analysis)
        
        return analysis
    
    def _generate_acceleration_recommendation(self, analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Generate recommendation based on acceleration analysis."""
        improvements = analysis["improvements"]
        speedup = improvements["speedup"]
        accuracy_change = improvements["accuracy_change"]
        
        if speedup > 1.5 and accuracy_change > -0.03:
            recommendation = "highly_recommended"
            reason = f"Significant speedup ({speedup:.2f}x) with minimal accuracy impact ({accuracy_change:.3f})"
        elif speedup > 1.2 and accuracy_change > -0.05:
            recommendation = "recommended"
            reason = f"Good speedup ({speedup:.2f}x) with acceptable accuracy trade-off ({accuracy_change:.3f})"
        elif speedup > 1.0 and accuracy_change >= 0:
            recommendation = "beneficial"
            reason = f"Some speedup ({speedup:.2f}x) with no accuracy loss"
        elif accuracy_change < -0.1:
            recommendation = "not_recommended"
            reason = f"Significant accuracy loss ({accuracy_change:.3f}) outweighs speedup benefits"
        else:
            recommendation = "neutral"
            reason = "Mixed results - consider specific use case requirements"
        
        return {
            "recommendation": recommendation,
            "reason": reason,
            "speedup": speedup,
            "accuracy_change": accuracy_change
        }
    
    def compare_multiple_engines(
        self,
        engine_results: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Compare results from multiple engines."""
        if len(engine_results) < 2:
            return {"error": "Need at least 2 engines to compare"}
        
        comparison = {
            "engines_compared": list(engine_results.keys()),
            "metrics_comparison": {},
            "rankings": {},
            "best_engine_by_metric": {},
            "overall_recommendation": None
        }
        
        # Extract metrics for comparison
        metrics_data = {}
        for engine_name, results in engine_results.items():
            overall_metrics = results.get("overall_metrics", {})
            metrics_data[engine_name] = {}
            
            for metric_name, metric_data in overall_metrics.items():
                metrics_data[engine_name][metric_name] = metric_data.get("value", 0)
        
        # Compare each metric
        for metric_name in ["accuracy", "speed", "speedup", "efficiency"]:
            if any(metric_name in engine_metrics for engine_metrics in metrics_data.values()):
                metric_values = {
                    engine: metrics.get(metric_name, 0)
                    for engine, metrics in metrics_data.items()
                }
                
                # Determine best engine for this metric
                if metric_name == "speed":
                    # Lower is better for speed (time)
                    best_engine = min(metric_values, key=metric_values.get)
                else:
                    # Higher is better for other metrics
                    best_engine = max(metric_values, key=metric_values.get)
                
                comparison["metrics_comparison"][metric_name] = metric_values
                comparison["best_engine_by_metric"][metric_name] = best_engine
        
        # Calculate overall rankings
        comparison["rankings"] = self._calculate_engine_rankings(metrics_data)
        
        # Overall recommendation
        comparison["overall_recommendation"] = self._recommend_best_engine(
            comparison["rankings"], engine_results
        )
        
        return comparison
    
    def _calculate_engine_rankings(self, metrics_data: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
        """Calculate overall rankings for engines."""
        if not metrics_data:
            return {}
        
        engines = list(metrics_data.keys())
        metrics = ["accuracy", "speedup", "efficiency"]
        
        # Normalize metrics to 0-1 range for fair comparison
        normalized_scores = {}
        
        for metric in metrics:
            metric_values = [metrics_data[engine].get(metric, 0) for engine in engines]
            if max(metric_values) > min(metric_values):
                for engine in engines:
                    if engine not in normalized_scores:
                        normalized_scores[engine] = {}
                    
                    value = metrics_data[engine].get(metric, 0)
                    normalized = (value - min(metric_values)) / (max(metric_values) - min(metric_values))
                    normalized_scores[engine][metric] = normalized
        
        # Calculate weighted overall scores
        weights = {"accuracy": 0.4, "speedup": 0.3, "efficiency": 0.3}
        overall_scores = {}
        
        for engine in engines:
            score = 0
            for metric, weight in weights.items():
                score += normalized_scores.get(engine, {}).get(metric, 0) * weight
            overall_scores[engine] = score
        
        # Rank engines
        ranked_engines = sorted(overall_scores.items(), key=lambda x: x[1], reverse=True)
        
        return {
            "overall_scores": overall_scores,
            "ranking": [engine for engine, score in ranked_engines],
            "normalized_scores": normalized_scores,
            "weights_used": weights
        }
    
    def _recommend_best_engine(
        self,
        rankings: Dict[str, Any],
        engine_results: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Recommend the best engine based on analysis."""
        if not rankings or "ranking" not in rankings:
            return {"recommendation": "insufficient_data"}
        
        best_engine = rankings["ranking"][0]
        best_score = rankings["overall_scores"][best_engine]
        
        # Get configuration details
        best_config = engine_results[best_engine].get("engine_config", {})
        
        return {
            "recommended_engine": best_engine,
            "overall_score": best_score,
            "configuration": best_config,
            "reasons": [
                f"Highest overall score: {best_score:.3f}",
                f"Best balance of accuracy, speed, and efficiency"
            ]
        }


class TradeoffAnalyzer:
    """Analyzes trade-offs between accuracy, speed, and efficiency."""
    
    def __init__(self):
        self.pareto_frontier_cache = {}
    
    def analyze_acceleration_tradeoffs(
        self,
        benchmark_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Analyze trade-offs between different acceleration configurations."""
        configurations = benchmark_results.get("configurations", {})
        
        if len(configurations) < 2:
            return {"error": "Need at least 2 configurations to analyze trade-offs"}
        
        # Extract trade-off points
        tradeoff_points = []
        
        for config_name, config_data in configurations.items():
            metrics = config_data.get("metrics", {})
            config_details = config_data.get("config", {})
            
            accuracy = metrics.get("accuracy", {}).get("value", 0) / 100.0  # Convert to fraction
            speed = metrics.get("speed", {}).get("value", 1.0)  # Time per problem
            speedup = metrics.get("speedup", {}).get("value", 1.0)
            
            # Calculate efficiency score (accuracy per unit time)
            efficiency = accuracy / speed if speed > 0 else 0
            
            point = TradeoffPoint(
                name=config_name,
                accuracy=accuracy,
                speed=speed,
                speedup=speedup,
                config=config_details,
                efficiency_score=efficiency
            )
            tradeoff_points.append(point)
        
        # Find Pareto frontier
        pareto_points = self._find_pareto_frontier(tradeoff_points)
        
        # Analyze trade-offs
        analysis = {
            "total_configurations": len(tradeoff_points),
            "pareto_optimal_configs": [p.name for p in pareto_points],
            "trade_off_analysis": {
                "max_accuracy": max(p.accuracy for p in tradeoff_points),
                "max_speedup": max(p.speedup for p in tradeoff_points),
                "max_efficiency": max(p.efficiency_score for p in tradeoff_points),
                "best_accuracy_config": max(tradeoff_points, key=lambda p: p.accuracy).name,
                "best_speed_config": max(tradeoff_points, key=lambda p: p.speedup).name,
                "best_efficiency_config": max(tradeoff_points, key=lambda p: p.efficiency_score).name
            },
            "recommendations": self._generate_tradeoff_recommendations(tradeoff_points, pareto_points)
        }
        
        return analysis
    
    def _find_pareto_frontier(self, points: List[TradeoffPoint]) -> List[TradeoffPoint]:
        """Find Pareto-optimal points in accuracy-speedup space."""
        pareto_points = []
        
        for point in points:
            is_dominated = False
            
            for other_point in points:
                if other_point != point:
                    # Check if other_point dominates point
                    # (higher accuracy AND higher speedup)
                    if (other_point.accuracy >= point.accuracy and 
                        other_point.speedup >= point.speedup and
                        (other_point.accuracy > point.accuracy or other_point.speedup > point.speedup)):
                        is_dominated = True
                        break
            
            if not is_dominated:
                pareto_points.append(point)
        
        # Sort by accuracy
        pareto_points.sort(key=lambda p: p.accuracy, reverse=True)
        return pareto_points
    
    def _generate_tradeoff_recommendations(
        self,
        all_points: List[TradeoffPoint],
        pareto_points: List[TradeoffPoint]
    ) -> Dict[str, Any]:
        """Generate recommendations based on trade-off analysis."""
        recommendations = {
            "for_accuracy_priority": None,
            "for_speed_priority": None,
            "for_balanced_performance": None,
            "general_insights": []
        }
        
        if not pareto_points:
            return recommendations
        
        # Recommend for different priorities
        recommendations["for_accuracy_priority"] = max(pareto_points, key=lambda p: p.accuracy).name
        recommendations["for_speed_priority"] = max(pareto_points, key=lambda p: p.speedup).name
        recommendations["for_balanced_performance"] = max(pareto_points, key=lambda p: p.efficiency_score).name
        
        # Generate insights
        insights = []
        
        # Check if there's a clear winner
        best_overall = max(all_points, key=lambda p: p.efficiency_score)
        if best_overall.name in [p.name for p in pareto_points]:
            insights.append(f"{best_overall.name} offers the best overall balance")
        
        # Check for significant trade-offs
        max_acc_point = max(all_points, key=lambda p: p.accuracy)
        max_speed_point = max(all_points, key=lambda p: p.speedup)
        
        if max_acc_point != max_speed_point:
            acc_loss = max_acc_point.accuracy - max_speed_point.accuracy
            speed_gain = max_speed_point.speedup - max_acc_point.speedup
            
            insights.append(
                f"Trading {acc_loss:.1%} accuracy can gain {speed_gain:.1f}x speedup"
            )
        
        # Check for dominated configurations
        dominated_configs = [p.name for p in all_points if p not in pareto_points]
        if dominated_configs:
            insights.append(f"Configurations {dominated_configs} are dominated by Pareto-optimal ones")
        
        recommendations["general_insights"] = insights
        
        return recommendations
    
    def plot_tradeoff_analysis(
        self,
        tradeoff_points: List[TradeoffPoint],
        save_path: Optional[str] = None
    ) -> None:
        """Create visualization of accuracy-speed trade-offs."""
        try:
            # Create scatter plot
            plt.figure(figsize=(10, 8))
            
            accuracies = [p.accuracy * 100 for p in tradeoff_points]  # Convert to percentage
            speedups = [p.speedup for p in tradeoff_points]
            names = [p.name for p in tradeoff_points]
            
            # Color by efficiency score
            efficiencies = [p.efficiency_score for p in tradeoff_points]
            
            scatter = plt.scatter(speedups, accuracies, c=efficiencies, 
                                cmap='viridis', s=100, alpha=0.7)
            
            # Add labels for each point
            for i, name in enumerate(names):
                plt.annotate(name, (speedups[i], accuracies[i]), 
                           xytext=(5, 5), textcoords='offset points')
            
            # Find and plot Pareto frontier
            pareto_points = self._find_pareto_frontier(tradeoff_points)
            if len(pareto_points) > 1:
                pareto_speedups = [p.speedup for p in pareto_points]
                pareto_accuracies = [p.accuracy * 100 for p in pareto_points]
                
                # Sort for proper line plotting
                pareto_data = sorted(zip(pareto_speedups, pareto_accuracies))
                pareto_speedups, pareto_accuracies = zip(*pareto_data)
                
                plt.plot(pareto_speedups, pareto_accuracies, 'r--', 
                        linewidth=2, alpha=0.7, label='Pareto Frontier')
            
            plt.xlabel('Speedup Factor')
            plt.ylabel('Accuracy (%)')
            plt.title('Accuracy vs. Speed Trade-off Analysis')
            plt.colorbar(scatter, label='Efficiency Score')
            plt.legend()
            plt.grid(True, alpha=0.3)
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"Trade-off plot saved to {save_path}")
            else:
                plt.show()
            
        except ImportError:
            print("Matplotlib not available. Cannot create plot.")
        except Exception as e:
            print(f"Error creating plot: {e}")
    
    def generate_configuration_recommendations(
        self,
        benchmark_results: Dict[str, Any],
        user_priorities: Dict[str, float] = None
    ) -> Dict[str, Any]:
        """Generate configuration recommendations based on user priorities."""
        if user_priorities is None:
            user_priorities = {"accuracy": 0.4, "speed": 0.3, "efficiency": 0.3}
        
        tradeoff_analysis = self.analyze_acceleration_tradeoffs(benchmark_results)
        configurations = benchmark_results.get("configurations", {})
        
        # Score each configuration based on user priorities
        config_scores = {}
        
        for config_name, config_data in configurations.items():
            metrics = config_data.get("metrics", {})
            
            accuracy = metrics.get("accuracy", {}).get("value", 0) / 100.0
            speedup = metrics.get("speedup", {}).get("value", 1.0)
            efficiency = metrics.get("efficiency", {}).get("value", 0)
            
            # Normalize metrics for scoring
            score = (
                user_priorities.get("accuracy", 0) * accuracy +
                user_priorities.get("speed", 0) * min(speedup / 3.0, 1.0) +  # Cap speedup contribution
                user_priorities.get("efficiency", 0) * min(efficiency * 10, 1.0)  # Scale efficiency
            )
            
            config_scores[config_name] = score
        
        # Rank configurations
        ranked_configs = sorted(config_scores.items(), key=lambda x: x[1], reverse=True)
        
        return {
            "user_priorities": user_priorities,
            "configuration_scores": config_scores,
            "ranked_recommendations": ranked_configs,
            "top_recommendation": ranked_configs[0] if ranked_configs else None,
            "tradeoff_analysis": tradeoff_analysis
        }
