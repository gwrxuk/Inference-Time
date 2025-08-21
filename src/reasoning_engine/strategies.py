"""
Reasoning Strategies

Implementation of various reasoning strategies including Chain-of-Thought,
Tree-of-Thought, and Self-Consistency decoding.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import random
import json
import re


@dataclass
class ThoughtNode:
    """Represents a node in a tree-of-thought structure."""
    content: str
    depth: int
    parent: Optional['ThoughtNode'] = None
    children: List['ThoughtNode'] = None
    score: float = 0.0
    confidence: float = 0.0
    is_terminal: bool = False
    
    def __post_init__(self):
        if self.children is None:
            self.children = []
    
    def add_child(self, child: 'ThoughtNode'):
        """Add a child node."""
        child.parent = self
        self.children.append(child)
    
    def get_path_from_root(self) -> List['ThoughtNode']:
        """Get the path from root to this node."""
        path = []
        current = self
        while current is not None:
            path.append(current)
            current = current.parent
        return path[::-1]


class ReasoningStrategy(ABC):
    """Abstract base class for reasoning strategies."""
    
    def __init__(self, name: str):
        self.name = name
    
    @abstractmethod
    def generate_reasoning(self, question: str, model, **kwargs) -> Tuple[str, List[str], Dict[str, Any]]:
        """
        Generate reasoning for a given question.
        
        Returns:
            Tuple of (final_answer, reasoning_steps, metadata)
        """
        pass


class ChainOfThought(ReasoningStrategy):
    """Chain-of-Thought reasoning strategy."""
    
    def __init__(self, max_steps: int = 10, step_delimiter: str = "Step"):
        super().__init__("chain_of_thought")
        self.max_steps = max_steps
        self.step_delimiter = step_delimiter
    
    def generate_reasoning(self, question: str, model, **kwargs) -> Tuple[str, List[str], Dict[str, Any]]:
        """Generate chain-of-thought reasoning."""
        prompt = self._create_cot_prompt(question)
        
        # Generate the full reasoning chain
        response = model.generate(prompt, **kwargs)
        
        # Parse the response into steps
        steps = self._parse_reasoning_steps(response)
        
        # Extract the final answer
        final_answer = self._extract_final_answer(response)
        
        metadata = {
            "strategy": self.name,
            "total_steps": len(steps),
            "max_steps": self.max_steps,
            "raw_response": response
        }
        
        return final_answer, steps, metadata
    
    def _create_cot_prompt(self, question: str) -> str:
        """Create a chain-of-thought prompt."""
        return f"""Let's think step by step to solve this problem.

Question: {question}

Let me work through this step by step:

Step 1:"""
    
    def _parse_reasoning_steps(self, response: str) -> List[str]:
        """Parse the response into individual reasoning steps."""
        # Split by step delimiter
        steps = []
        lines = response.split('\n')
        current_step = ""
        
        for line in lines:
            if self.step_delimiter in line and line.strip().startswith(self.step_delimiter):
                if current_step.strip():
                    steps.append(current_step.strip())
                current_step = line
            else:
                current_step += "\n" + line
        
        if current_step.strip():
            steps.append(current_step.strip())
        
        return steps[:self.max_steps]
    
    def _extract_final_answer(self, response: str) -> str:
        """Extract the final answer from the response."""
        # Look for common answer patterns
        answer_patterns = [
            r"(?:Therefore|So|Thus|Hence),?\s*(?:the answer is|the final answer is|we get)\s*:?\s*(.+)",
            r"(?:Answer|Final answer)\s*:?\s*(.+)",
            r"(?:The result is|The solution is)\s*:?\s*(.+)",
        ]
        
        for pattern in answer_patterns:
            match = re.search(pattern, response, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        
        # If no pattern found, return the last line that's not empty
        lines = [line.strip() for line in response.split('\n') if line.strip()]
        return lines[-1] if lines else ""


class TreeOfThought(ReasoningStrategy):
    """Tree-of-Thought reasoning strategy with search."""
    
    def __init__(self, branching_factor: int = 3, max_depth: int = 5, 
                 search_method: str = "bfs", num_candidates: int = 5):
        super().__init__("tree_of_thought")
        self.branching_factor = branching_factor
        self.max_depth = max_depth
        self.search_method = search_method  # "bfs", "dfs", "best_first"
        self.num_candidates = num_candidates
    
    def generate_reasoning(self, question: str, model, **kwargs) -> Tuple[str, List[str], Dict[str, Any]]:
        """Generate tree-of-thought reasoning."""
        # Initialize root node
        root = ThoughtNode(content=f"Problem: {question}", depth=0)
        
        # Perform search
        if self.search_method == "bfs":
            best_path = self._breadth_first_search(root, model, **kwargs)
        elif self.search_method == "dfs":
            best_path = self._depth_first_search(root, model, **kwargs)
        else:  # best_first
            best_path = self._best_first_search(root, model, **kwargs)
        
        # Extract reasoning steps and final answer
        steps = [node.content for node in best_path[1:]]  # Skip root
        final_answer = self._extract_answer_from_path(best_path, model)
        
        metadata = {
            "strategy": self.name,
            "search_method": self.search_method,
            "branching_factor": self.branching_factor,
            "max_depth": self.max_depth,
            "path_length": len(best_path),
            "total_nodes_explored": self._count_total_nodes(root)
        }
        
        return final_answer, steps, metadata
    
    def _breadth_first_search(self, root: ThoughtNode, model, **kwargs) -> List[ThoughtNode]:
        """Perform breadth-first search on the thought tree."""
        queue = [root]
        best_terminal = None
        best_score = float('-inf')
        
        while queue:
            current = queue.pop(0)
            
            if current.depth >= self.max_depth or current.is_terminal:
                # Evaluate terminal node
                score = self._evaluate_node(current, model)
                if score > best_score:
                    best_score = score
                    best_terminal = current
                continue
            
            # Generate children
            children = self._generate_children(current, model, **kwargs)
            for child in children:
                current.add_child(child)
                queue.append(child)
        
        return best_terminal.get_path_from_root() if best_terminal else [root]
    
    def _depth_first_search(self, root: ThoughtNode, model, **kwargs) -> List[ThoughtNode]:
        """Perform depth-first search on the thought tree."""
        stack = [root]
        best_terminal = None
        best_score = float('-inf')
        
        while stack:
            current = stack.pop()
            
            if current.depth >= self.max_depth or current.is_terminal:
                score = self._evaluate_node(current, model)
                if score > best_score:
                    best_score = score
                    best_terminal = current
                continue
            
            # Generate children and add to stack (reverse order for DFS)
            children = self._generate_children(current, model, **kwargs)
            for child in reversed(children):
                current.add_child(child)
                stack.append(child)
        
        return best_terminal.get_path_from_root() if best_terminal else [root]
    
    def _best_first_search(self, root: ThoughtNode, model, **kwargs) -> List[ThoughtNode]:
        """Perform best-first search using node scores."""
        import heapq
        
        # Use negative scores for min-heap (to get max scores first)
        heap = [(-self._evaluate_node(root, model), root)]
        best_terminal = None
        best_score = float('-inf')
        
        while heap:
            neg_score, current = heapq.heappop(heap)
            
            if current.depth >= self.max_depth or current.is_terminal:
                score = -neg_score
                if score > best_score:
                    best_score = score
                    best_terminal = current
                continue
            
            # Generate and evaluate children
            children = self._generate_children(current, model, **kwargs)
            for child in children:
                current.add_child(child)
                child_score = self._evaluate_node(child, model)
                heapq.heappush(heap, (-child_score, child))
        
        return best_terminal.get_path_from_root() if best_terminal else [root]
    
    def _generate_children(self, node: ThoughtNode, model, **kwargs) -> List[ThoughtNode]:
        """Generate child nodes for a given node."""
        prompt = self._create_expansion_prompt(node)
        
        children = []
        for i in range(self.branching_factor):
            # Generate diverse thoughts
            response = model.generate(prompt, temperature=0.8, **kwargs)
            thought_content = response.strip()
            
            if thought_content and thought_content not in [child.content for child in children]:
                child = ThoughtNode(
                    content=thought_content,
                    depth=node.depth + 1
                )
                children.append(child)
        
        return children
    
    def _create_expansion_prompt(self, node: ThoughtNode) -> str:
        """Create a prompt for expanding a thought node."""
        path = node.get_path_from_root()
        context = "\n".join([f"Step {i}: {n.content}" for i, n in enumerate(path)])
        
        return f"""Given the following reasoning so far:

{context}

What should be the next step in solving this problem? Provide one clear, logical next step:"""
    
    def _evaluate_node(self, node: ThoughtNode, model) -> float:
        """Evaluate the quality of a thought node."""
        # Simple evaluation based on content analysis
        # In practice, this could use a separate evaluator model
        
        # Check for mathematical expressions, logical connectors, etc.
        score = 0.0
        content = node.content.lower()
        
        # Reward mathematical reasoning
        if any(op in content for op in ['+', '-', '*', '/', '=', '<', '>']):
            score += 0.3
        
        # Reward logical connectors
        if any(word in content for word in ['therefore', 'because', 'since', 'if', 'then']):
            score += 0.2
        
        # Reward specific numbers or concrete values
        if re.search(r'\d+', content):
            score += 0.1
        
        # Penalize very short or very long responses
        word_count = len(content.split())
        if word_count < 3:
            score -= 0.2
        elif word_count > 50:
            score -= 0.1
        
        return score + random.random() * 0.1  # Add small random component
    
    def _extract_answer_from_path(self, path: List[ThoughtNode], model) -> str:
        """Extract the final answer from the reasoning path."""
        if not path:
            return ""
        
        # Use the last node's content as basis for final answer
        final_thought = path[-1].content
        
        # Create a prompt to extract the final answer
        context = "\n".join([f"Step {i}: {node.content}" for i, node in enumerate(path)])
        prompt = f"""Based on this reasoning:

{context}

What is the final answer? Provide only the answer:"""
        
        response = model.generate(prompt, temperature=0.1)
        return response.strip()
    
    def _count_total_nodes(self, root: ThoughtNode) -> int:
        """Count total nodes in the tree."""
        count = 1  # Count root
        for child in root.children:
            count += self._count_total_nodes(child)
        return count


class SelfConsistency(ReasoningStrategy):
    """Self-consistency decoding strategy."""
    
    def __init__(self, num_samples: int = 5, base_strategy: ReasoningStrategy = None):
        super().__init__("self_consistency")
        self.num_samples = num_samples
        self.base_strategy = base_strategy or ChainOfThought()
    
    def generate_reasoning(self, question: str, model, **kwargs) -> Tuple[str, List[str], Dict[str, Any]]:
        """Generate multiple reasoning chains and find consensus."""
        all_results = []
        all_steps = []
        
        # Generate multiple reasoning chains
        for i in range(self.num_samples):
            # Add some randomness to get diverse chains
            sample_kwargs = kwargs.copy()
            sample_kwargs['temperature'] = sample_kwargs.get('temperature', 0.7)
            
            answer, steps, meta = self.base_strategy.generate_reasoning(
                question, model, **sample_kwargs
            )
            
            all_results.append(answer)
            all_steps.extend(steps)
        
        # Find the most consistent answer
        final_answer = self._find_consensus_answer(all_results)
        
        # Combine reasoning steps (could be improved with better merging logic)
        combined_steps = self._combine_reasoning_steps(all_steps)
        
        metadata = {
            "strategy": self.name,
            "base_strategy": self.base_strategy.name,
            "num_samples": self.num_samples,
            "all_answers": all_results,
            "consensus_confidence": self._calculate_consensus_confidence(all_results, final_answer)
        }
        
        return final_answer, combined_steps, metadata
    
    def _find_consensus_answer(self, answers: List[str]) -> str:
        """Find the most frequent answer among the samples."""
        # Normalize answers for comparison
        normalized_answers = [self._normalize_answer(ans) for ans in answers]
        
        # Count frequency
        from collections import Counter
        answer_counts = Counter(normalized_answers)
        
        # Return the most common answer (original form)
        most_common_normalized = answer_counts.most_common(1)[0][0]
        
        # Find the original form of the most common answer
        for i, normalized in enumerate(normalized_answers):
            if normalized == most_common_normalized:
                return answers[i]
        
        return answers[0]  # Fallback
    
    def _normalize_answer(self, answer: str) -> str:
        """Normalize answer for comparison."""
        # Remove punctuation, convert to lowercase, strip whitespace
        normalized = re.sub(r'[^\w\s]', '', answer.lower().strip())
        return ' '.join(normalized.split())
    
    def _calculate_consensus_confidence(self, answers: List[str], final_answer: str) -> float:
        """Calculate confidence based on consensus strength."""
        if not answers:
            return 0.0
        
        normalized_final = self._normalize_answer(final_answer)
        normalized_answers = [self._normalize_answer(ans) for ans in answers]
        
        matches = sum(1 for ans in normalized_answers if ans == normalized_final)
        return matches / len(answers)
    
    def _combine_reasoning_steps(self, all_steps: List[str]) -> List[str]:
        """Combine reasoning steps from multiple chains."""
        # Simple approach: take unique steps in order
        seen_steps = set()
        combined = []
        
        for step in all_steps:
            normalized_step = self._normalize_answer(step)
            if normalized_step not in seen_steps:
                seen_steps.add(normalized_step)
                combined.append(step)
        
        return combined[:10]  # Limit to reasonable number of steps
