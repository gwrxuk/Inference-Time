"""
Parallel Branch Exploration Module

Implements parallel exploration of reasoning branches for tree-of-thought
and other multi-path reasoning strategies, inspired by the SEED framework.
"""

import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Optional, Tuple, Callable
from dataclasses import dataclass
from queue import Queue, Empty

from .base import AccelerationModule
from ..models import ModelWrapper
from ..reasoning_engine.strategies import ThoughtNode


@dataclass
class ParallelBranchConfig:
    """Configuration for parallel branch exploration."""
    num_parallel_branches: int = 4
    max_concurrent_expansions: int = 8
    synchronization_frequency: int = 3
    branch_pruning_threshold: float = 0.3
    load_balancing: bool = True
    timeout_per_branch: float = 30.0


class BranchWorker:
    """Worker for processing individual branches in parallel."""
    
    def __init__(self, worker_id: int, model: ModelWrapper):
        self.worker_id = worker_id
        self.model = model
        self.processed_nodes = 0
        self.total_time = 0.0
    
    def expand_node(
        self,
        node: ThoughtNode,
        expansion_func: Callable,
        **kwargs
    ) -> List[ThoughtNode]:
        """Expand a single node and return child nodes."""
        start_time = time.time()
        
        try:
            children = expansion_func(node, self.model, **kwargs)
            self.processed_nodes += 1
            self.total_time += time.time() - start_time
            return children
            
        except Exception as e:
            print(f"Worker {self.worker_id} failed to expand node: {e}")
            return []
    
    def get_stats(self) -> Dict[str, Any]:
        """Get worker statistics."""
        return {
            "worker_id": self.worker_id,
            "processed_nodes": self.processed_nodes,
            "total_time": self.total_time,
            "avg_time_per_node": (
                self.total_time / max(self.processed_nodes, 1)
            )
        }


class ParallelBranches(AccelerationModule):
    """
    Parallel branch exploration acceleration module.
    
    Enables concurrent exploration of multiple reasoning paths in tree-based
    strategies, with load balancing and synchronization.
    """
    
    def __init__(
        self,
        num_parallel_branches: int = 4,
        max_concurrent_expansions: int = 8,
        **kwargs
    ):
        """
        Initialize parallel branch exploration.
        
        Args:
            num_parallel_branches: Number of parallel branches to maintain
            max_concurrent_expansions: Maximum concurrent node expansions
            **kwargs: Additional configuration parameters
        """
        config = ParallelBranchConfig(
            num_parallel_branches=num_parallel_branches,
            max_concurrent_expansions=max_concurrent_expansions,
            **kwargs
        )
        
        super().__init__("parallel_branches", config.__dict__)
        
        # Worker management
        self.workers: List[BranchWorker] = []
        self.executor: Optional[ThreadPoolExecutor] = None
        
        # Performance tracking
        self.total_parallel_expansions = 0
        self.total_sync_points = 0
        self.total_pruned_branches = 0
        self.parallel_efficiency = 1.0
    
    def apply(self, model: ModelWrapper) -> ModelWrapper:
        """Apply parallel branch exploration to the model."""
        if not self.is_enabled:
            return model
        
        # Initialize workers
        self._initialize_workers(model)
        
        # Wrap tree-of-thought methods if available
        if hasattr(model, 'expand_thoughts_parallel'):
            # Already has parallel support
            return model
        
        # Add parallel expansion capability
        model.expand_thoughts_parallel = self._parallel_expand_thoughts
        model._parallel_branch_module = self
        
        return model
    
    def _initialize_workers(self, base_model: ModelWrapper):
        """Initialize worker threads with model instances."""
        self.workers = []
        
        # Create worker instances (in practice, might use model replicas)
        for i in range(self.config["num_parallel_branches"]):
            # For simplicity, we'll share the model instance
            # In production, each worker might have its own model instance
            worker = BranchWorker(i, base_model)
            self.workers.append(worker)
        
        # Initialize thread pool
        self.executor = ThreadPoolExecutor(
            max_workers=self.config["max_concurrent_expansions"]
        )
    
    def _parallel_expand_thoughts(
        self,
        nodes_to_expand: List[ThoughtNode],
        expansion_func: Callable,
        evaluator_func: Optional[Callable] = None,
        **kwargs
    ) -> List[ThoughtNode]:
        """
        Expand multiple nodes in parallel.
        
        Args:
            nodes_to_expand: List of nodes to expand
            expansion_func: Function to expand individual nodes
            evaluator_func: Function to evaluate expanded nodes
            **kwargs: Additional parameters for expansion
            
        Returns:
            List of all expanded child nodes
        """
        if not self.is_enabled or not self.executor:
            # Fallback to sequential expansion
            return self._sequential_expand_thoughts(
                nodes_to_expand, expansion_func, **kwargs
            )
        
        start_time = time.time()
        all_children = []
        
        # Submit expansion tasks
        future_to_node = {}
        for i, node in enumerate(nodes_to_expand):
            worker = self.workers[i % len(self.workers)]
            future = self.executor.submit(
                worker.expand_node,
                node,
                expansion_func,
                **kwargs
            )
            future_to_node[future] = node
        
        # Collect results
        completed_expansions = 0
        for future in as_completed(
            future_to_node.keys(),
            timeout=self.config["timeout_per_branch"]
        ):
            try:
                children = future.result()
                if children:
                    all_children.extend(children)
                completed_expansions += 1
                
            except Exception as e:
                print(f"Parallel expansion failed: {e}")
        
        # Evaluate and prune if evaluator provided
        if evaluator_func and all_children:
            all_children = self._evaluate_and_prune(
                all_children, evaluator_func
            )
        
        # Update metrics
        total_time = time.time() - start_time
        self.total_parallel_expansions += len(nodes_to_expand)
        
        # Calculate efficiency (simplified)
        expected_sequential_time = total_time * len(nodes_to_expand)
        self.parallel_efficiency = expected_sequential_time / max(total_time, 0.001)
        
        self.update_metrics(
            total_speedup=self.parallel_efficiency,
            parallel_expansions=completed_expansions,
            pruned_branches=self.total_pruned_branches
        )
        
        return all_children
    
    def _sequential_expand_thoughts(
        self,
        nodes_to_expand: List[ThoughtNode],
        expansion_func: Callable,
        **kwargs
    ) -> List[ThoughtNode]:
        """Fallback sequential expansion."""
        all_children = []
        
        for node in nodes_to_expand:
            try:
                children = expansion_func(node, self.workers[0].model, **kwargs)
                if children:
                    all_children.extend(children)
            except Exception as e:
                print(f"Sequential expansion failed: {e}")
        
        return all_children
    
    def _evaluate_and_prune(
        self,
        nodes: List[ThoughtNode],
        evaluator_func: Callable
    ) -> List[ThoughtNode]:
        """Evaluate nodes and prune low-quality branches."""
        if not nodes:
            return nodes
        
        # Evaluate nodes in parallel
        future_to_node = {}
        for node in nodes:
            future = self.executor.submit(evaluator_func, node)
            future_to_node[future] = node
        
        # Collect evaluations
        evaluated_nodes = []
        for future in as_completed(future_to_node.keys()):
            try:
                score = future.result()
                node = future_to_node[future]
                node.score = score
                evaluated_nodes.append(node)
            except Exception as e:
                print(f"Node evaluation failed: {e}")
        
        # Prune low-scoring nodes
        threshold = self.config["branch_pruning_threshold"]
        if threshold > 0:
            avg_score = sum(node.score for node in evaluated_nodes) / len(evaluated_nodes)
            pruning_threshold = avg_score * threshold
            
            pruned_nodes = [
                node for node in evaluated_nodes
                if node.score >= pruning_threshold
            ]
            
            self.total_pruned_branches += len(evaluated_nodes) - len(pruned_nodes)
            return pruned_nodes
        
        return evaluated_nodes
    
    def schedule_parallel_search(
        self,
        root_node: ThoughtNode,
        search_strategy: str = "bfs",
        max_iterations: int = 10
    ) -> List[ThoughtNode]:
        """
        Schedule a complete parallel search from root node.
        
        Args:
            root_node: Starting node for search
            search_strategy: Search strategy ("bfs", "dfs", "best_first")
            max_iterations: Maximum search iterations
            
        Returns:
            List of promising leaf nodes found
        """
        if search_strategy == "bfs":
            return self._scheduled_bfs(root_node, max_iterations)
        elif search_strategy == "dfs":
            return self._scheduled_dfs(root_node, max_iterations)
        else:  # best_first
            return self._scheduled_best_first(root_node, max_iterations)
    
    def _scheduled_bfs(
        self,
        root_node: ThoughtNode,
        max_iterations: int
    ) -> List[ThoughtNode]:
        """Scheduled breadth-first search with parallel expansion."""
        current_level = [root_node]
        all_leaves = []
        
        for iteration in range(max_iterations):
            if not current_level:
                break
            
            # Expand current level in parallel
            next_level = []
            
            # Group nodes for parallel processing
            batch_size = self.config["num_parallel_branches"]
            for i in range(0, len(current_level), batch_size):
                batch = current_level[i:i + batch_size]
                
                # Expand batch in parallel
                children = self._parallel_expand_thoughts(
                    batch,
                    self._default_expansion_func
                )
                next_level.extend(children)
            
            # Synchronization point
            self.total_sync_points += 1
            
            # Check for terminal nodes
            terminal_nodes = [node for node in next_level if node.is_terminal]
            all_leaves.extend(terminal_nodes)
            
            # Continue with non-terminal nodes
            current_level = [node for node in next_level if not node.is_terminal]
        
        return all_leaves
    
    def _scheduled_dfs(
        self,
        root_node: ThoughtNode,
        max_iterations: int
    ) -> List[ThoughtNode]:
        """Scheduled depth-first search with parallel branch exploration."""
        stack = [root_node]
        all_leaves = []
        iteration = 0
        
        while stack and iteration < max_iterations:
            # Take multiple nodes from stack for parallel processing
            batch_size = min(
                self.config["num_parallel_branches"],
                len(stack)
            )
            current_batch = [stack.pop() for _ in range(batch_size)]
            
            # Expand batch in parallel
            children = self._parallel_expand_thoughts(
                current_batch,
                self._default_expansion_func
            )
            
            # Add children to stack (reverse order for DFS)
            for child in reversed(children):
                if child.is_terminal:
                    all_leaves.append(child)
                else:
                    stack.append(child)
            
            iteration += 1
        
        return all_leaves
    
    def _scheduled_best_first(
        self,
        root_node: ThoughtNode,
        max_iterations: int
    ) -> List[ThoughtNode]:
        """Scheduled best-first search with parallel expansion."""
        import heapq
        
        # Priority queue with negative scores (for max-heap behavior)
        heap = [(-root_node.score, 0, root_node)]  # (neg_score, tie_breaker, node)
        all_leaves = []
        iteration = 0
        tie_breaker = 1
        
        while heap and iteration < max_iterations:
            # Extract best nodes for parallel processing
            current_batch = []
            batch_size = min(
                self.config["num_parallel_branches"],
                len(heap)
            )
            
            for _ in range(batch_size):
                if heap:
                    _, _, node = heapq.heappop(heap)
                    current_batch.append(node)
            
            if not current_batch:
                break
            
            # Expand batch in parallel
            children = self._parallel_expand_thoughts(
                current_batch,
                self._default_expansion_func
            )
            
            # Add children to heap
            for child in children:
                if child.is_terminal:
                    all_leaves.append(child)
                else:
                    heapq.heappush(heap, (-child.score, tie_breaker, child))
                    tie_breaker += 1
            
            iteration += 1
        
        return all_leaves
    
    def _default_expansion_func(
        self,
        node: ThoughtNode,
        model: ModelWrapper,
        **kwargs
    ) -> List[ThoughtNode]:
        """Default node expansion function."""
        # Simple expansion - generate a few child thoughts
        children = []
        
        for i in range(2):  # Generate 2 children per node
            # Create expansion prompt
            prompt = f"Given the thought: {node.content}\nWhat's a logical next step?"
            
            try:
                response = model.generate(prompt, max_new_tokens=50, **kwargs)
                if response.strip():
                    child = ThoughtNode(
                        content=response.strip(),
                        depth=node.depth + 1,
                        score=0.5  # Default score
                    )
                    children.append(child)
            except Exception as e:
                print(f"Expansion failed: {e}")
        
        return children
    
    def get_worker_stats(self) -> List[Dict[str, Any]]:
        """Get statistics for all workers."""
        return [worker.get_stats() for worker in self.workers]
    
    def get_detailed_metrics(self) -> Dict[str, Any]:
        """Get detailed performance metrics."""
        base_metrics = self.get_metrics()
        
        base_metrics["detailed_metrics"] = {
            "total_parallel_expansions": self.total_parallel_expansions,
            "total_sync_points": self.total_sync_points,
            "total_pruned_branches": self.total_pruned_branches,
            "parallel_efficiency": self.parallel_efficiency,
            "worker_stats": self.get_worker_stats(),
            "average_expansions_per_sync": (
                self.total_parallel_expansions / max(self.total_sync_points, 1)
            )
        }
        
        return base_metrics
    
    def shutdown(self):
        """Shutdown the parallel execution environment."""
        if self.executor:
            self.executor.shutdown(wait=True)
            self.executor = None
    
    def __del__(self):
        """Cleanup on deletion."""
        self.shutdown()
