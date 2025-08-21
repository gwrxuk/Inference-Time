"""
Benchmark Datasets

Implementation of various reasoning benchmarks for evaluating
inference acceleration techniques on different types of reasoning tasks.
"""

import json
import os
import random
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import requests
from datasets import load_dataset


@dataclass
class BenchmarkProblem:
    """Represents a single problem in a benchmark."""
    id: str
    question: str
    answer: str
    task_type: str
    difficulty: str = "medium"
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class BenchmarkDataset(ABC):
    """Abstract base class for benchmark datasets."""
    
    def __init__(self, name: str, task_type: str):
        self.name = name
        self.task_type = task_type
        self.problems: List[BenchmarkProblem] = []
        self.loaded = False
    
    @abstractmethod
    def load_data(self, split: str = "test", limit: Optional[int] = None) -> List[BenchmarkProblem]:
        """Load benchmark data."""
        pass
    
    def get_problems(self, split: str = "test", limit: Optional[int] = None) -> List[BenchmarkProblem]:
        """Get benchmark problems."""
        if not self.loaded or not self.problems:
            self.problems = self.load_data(split, limit)
            self.loaded = True
        
        if limit:
            return self.problems[:limit]
        return self.problems
    
    def get_random_sample(self, n: int, seed: int = 42) -> List[BenchmarkProblem]:
        """Get a random sample of problems."""
        random.seed(seed)
        return random.sample(self.problems, min(n, len(self.problems)))
    
    def get_by_difficulty(self, difficulty: str) -> List[BenchmarkProblem]:
        """Get problems by difficulty level."""
        return [p for p in self.problems if p.difficulty == difficulty]
    
    def get_stats(self) -> Dict[str, Any]:
        """Get dataset statistics."""
        if not self.problems:
            return {"total": 0}
        
        difficulties = {}
        for problem in self.problems:
            diff = problem.difficulty
            difficulties[diff] = difficulties.get(diff, 0) + 1
        
        return {
            "name": self.name,
            "task_type": self.task_type,
            "total_problems": len(self.problems),
            "difficulty_distribution": difficulties,
            "average_question_length": sum(len(p.question.split()) for p in self.problems) / len(self.problems)
        }


class GSM8K(BenchmarkDataset):
    """GSM8K grade school math word problems."""
    
    def __init__(self):
        super().__init__("GSM8K", "arithmetic_reasoning")
    
    def load_data(self, split: str = "test", limit: Optional[int] = None) -> List[BenchmarkProblem]:
        """Load GSM8K dataset."""
        try:
            # Load from HuggingFace datasets
            dataset = load_dataset("gsm8k", "main", split=split)
            
            problems = []
            for i, example in enumerate(dataset):
                if limit and i >= limit:
                    break
                
                # Extract answer from the solution
                answer = self._extract_numerical_answer(example["answer"])
                
                problem = BenchmarkProblem(
                    id=f"gsm8k_{i}",
                    question=example["question"],
                    answer=answer,
                    task_type=self.task_type,
                    difficulty="elementary",
                    metadata={
                        "full_solution": example["answer"],
                        "source": "GSM8K"
                    }
                )
                problems.append(problem)
            
            print(f"Loaded {len(problems)} GSM8K problems")
            return problems
            
        except Exception as e:
            print(f"Failed to load GSM8K: {e}")
            # Return sample problems as fallback
            return self._get_sample_problems()
    
    def _extract_numerical_answer(self, solution: str) -> str:
        """Extract numerical answer from GSM8K solution."""
        # GSM8K answers typically end with "#### NUMBER"
        if "####" in solution:
            return solution.split("####")[-1].strip()
        
        # Fallback: look for numbers at the end
        import re
        numbers = re.findall(r'-?\d+(?:\.\d+)?', solution)
        return numbers[-1] if numbers else "0"
    
    def _get_sample_problems(self) -> List[BenchmarkProblem]:
        """Get sample problems if dataset loading fails."""
        return [
            BenchmarkProblem(
                id="gsm8k_sample_1",
                question="Janet's ducks lay 16 eggs per day. She eats 3 for breakfast every morning and bakes 4 into muffins for her friends every day. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much money does she make every day at the farmers' market?",
                answer="18",
                task_type=self.task_type,
                difficulty="elementary",
                metadata={"source": "GSM8K_sample"}
            ),
            BenchmarkProblem(
                id="gsm8k_sample_2", 
                question="A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts of fabric does it take to make 3 robes?",
                answer="9",
                task_type=self.task_type,
                difficulty="elementary",
                metadata={"source": "GSM8K_sample"}
            )
        ]


class MathDataset(BenchmarkDataset):
    """MATH dataset with competition-level mathematics problems."""
    
    def __init__(self):
        super().__init__("MATH", "mathematical_reasoning")
    
    def load_data(self, split: str = "test", limit: Optional[int] = None) -> List[BenchmarkProblem]:
        """Load MATH dataset."""
        try:
            # Load from HuggingFace datasets
            dataset = load_dataset("competition_math", split=split)
            
            problems = []
            for i, example in enumerate(dataset):
                if limit and i >= limit:
                    break
                
                problem = BenchmarkProblem(
                    id=f"math_{i}",
                    question=example["problem"],
                    answer=example["solution"],
                    task_type=self.task_type,
                    difficulty=example.get("level", "medium"),
                    metadata={
                        "subject": example.get("type", "unknown"),
                        "source": "MATH"
                    }
                )
                problems.append(problem)
            
            print(f"Loaded {len(problems)} MATH problems")
            return problems
            
        except Exception as e:
            print(f"Failed to load MATH dataset: {e}")
            return self._get_sample_problems()
    
    def _get_sample_problems(self) -> List[BenchmarkProblem]:
        """Get sample problems if dataset loading fails."""
        return [
            BenchmarkProblem(
                id="math_sample_1",
                question="Find the value of $x$ such that $\\sqrt{x+7} = 9$.",
                answer="74",
                task_type=self.task_type,
                difficulty="medium",
                metadata={"subject": "algebra", "source": "MATH_sample"}
            ),
            BenchmarkProblem(
                id="math_sample_2",
                question="What is the sum of the first 10 positive integers?",
                answer="55",
                task_type=self.task_type,
                difficulty="easy",
                metadata={"subject": "arithmetic", "source": "MATH_sample"}
            )
        ]


class LogicalDeduction(BenchmarkDataset):
    """Logical deduction reasoning problems."""
    
    def __init__(self):
        super().__init__("LogicalDeduction", "logical_reasoning")
    
    def load_data(self, split: str = "test", limit: Optional[int] = None) -> List[BenchmarkProblem]:
        """Load logical deduction problems."""
        # Generate synthetic logical deduction problems
        problems = self._generate_logic_problems(limit or 100)
        print(f"Generated {len(problems)} logical deduction problems")
        return problems
    
    def _generate_logic_problems(self, count: int) -> List[BenchmarkProblem]:
        """Generate synthetic logic problems."""
        problems = []
        
        # Simple syllogism problems
        syllogisms = [
            {
                "premises": ["All birds can fly", "Penguins are birds"],
                "question": "Can penguins fly?",
                "answer": "Yes",
                "note": "This is a classic example where the premise is actually false"
            },
            {
                "premises": ["All cats are mammals", "All mammals are animals"],
                "question": "Are cats animals?",
                "answer": "Yes"
            },
            {
                "premises": ["No reptiles are mammals", "All snakes are reptiles"],
                "question": "Are snakes mammals?",
                "answer": "No"
            }
        ]
        
        for i, syll in enumerate(syllogisms):
            if i >= count:
                break
                
            question_text = "\n".join(syll["premises"]) + "\n\nQuestion: " + syll["question"]
            
            problem = BenchmarkProblem(
                id=f"logic_{i}",
                question=question_text,
                answer=syll["answer"],
                task_type=self.task_type,
                difficulty="medium",
                metadata={
                    "type": "syllogism",
                    "premises": syll["premises"],
                    "source": "generated"
                }
            )
            problems.append(problem)
        
        # Add more complex logic problems
        if count > len(syllogisms):
            remaining = count - len(syllogisms)
            problems.extend(self._generate_complex_logic_problems(remaining))
        
        return problems
    
    def _generate_complex_logic_problems(self, count: int) -> List[BenchmarkProblem]:
        """Generate more complex logic problems."""
        problems = []
        
        # Logic grid puzzles
        grid_problems = [
            {
                "question": """Three friends Alice, Bob, and Charlie have different favorite colors: red, blue, and green.
- Alice doesn't like red
- Bob doesn't like blue  
- Charlie likes green

What color does Alice like?""",
                "answer": "blue",
                "difficulty": "medium"
            },
            {
                "question": """Four people live on different floors of a building:
- Ann lives above Bob
- Charlie lives below Bob
- Diana lives above Ann

Who lives on the top floor?""",
                "answer": "Diana",
                "difficulty": "hard"
            }
        ]
        
        for i, prob in enumerate(grid_problems):
            if i >= count:
                break
                
            problem = BenchmarkProblem(
                id=f"logic_complex_{i}",
                question=prob["question"],
                answer=prob["answer"],
                task_type=self.task_type,
                difficulty=prob["difficulty"],
                metadata={"type": "logic_grid", "source": "generated"}
            )
            problems.append(problem)
        
        return problems


class StrategyQA(BenchmarkDataset):
    """StrategyQA multi-step commonsense reasoning."""
    
    def __init__(self):
        super().__init__("StrategyQA", "commonsense_reasoning")
    
    def load_data(self, split: str = "test", limit: Optional[int] = None) -> List[BenchmarkProblem]:
        """Load StrategyQA dataset."""
        try:
            # Load from HuggingFace datasets
            dataset = load_dataset("metaeval/strategy-qa", split="test")
            
            problems = []
            for i, example in enumerate(dataset):
                if limit and i >= limit:
                    break
                
                # StrategyQA answers are boolean
                answer = "Yes" if example.get("answer", False) else "No"
                
                problem = BenchmarkProblem(
                    id=f"strategyqa_{i}",
                    question=example["question"],
                    answer=answer,
                    task_type=self.task_type,
                    difficulty="medium",
                    metadata={
                        "facts": example.get("facts", []),
                        "source": "StrategyQA"
                    }
                )
                problems.append(problem)
            
            print(f"Loaded {len(problems)} StrategyQA problems")
            return problems
            
        except Exception as e:
            print(f"Failed to load StrategyQA: {e}")
            return self._get_sample_problems()
    
    def _get_sample_problems(self) -> List[BenchmarkProblem]:
        """Get sample problems if dataset loading fails."""
        return [
            BenchmarkProblem(
                id="strategyqa_sample_1",
                question="Could a chess game have lasted 3 hours?",
                answer="Yes",
                task_type=self.task_type,
                difficulty="easy",
                metadata={"source": "StrategyQA_sample"}
            ),
            BenchmarkProblem(
                id="strategyqa_sample_2",
                question="Can a giraffe fit through a standard doorway?",
                answer="No",
                task_type=self.task_type,
                difficulty="easy",
                metadata={"source": "StrategyQA_sample"}
            )
        ]


class TowerOfHanoi(BenchmarkDataset):
    """Tower of Hanoi planning problems."""
    
    def __init__(self):
        super().__init__("TowerOfHanoi", "planning_reasoning")
    
    def load_data(self, split: str = "test", limit: Optional[int] = None) -> List[BenchmarkProblem]:
        """Load Tower of Hanoi problems."""
        problems = self._generate_hanoi_problems(limit or 50)
        print(f"Generated {len(problems)} Tower of Hanoi problems")
        return problems
    
    def _generate_hanoi_problems(self, count: int) -> List[BenchmarkProblem]:
        """Generate Tower of Hanoi problems of varying difficulty."""
        problems = []
        
        for i in range(count):
            num_disks = min(3 + (i // 10), 6)  # 3 to 6 disks
            
            # Generate initial and goal configurations
            initial_state = self._generate_hanoi_state(num_disks)
            goal_state = self._generate_hanoi_state(num_disks)
            
            # Ensure they're different
            while initial_state == goal_state:
                goal_state = self._generate_hanoi_state(num_disks)
            
            question = f"""Tower of Hanoi with {num_disks} disks:
Initial state: {initial_state}
Goal state: {goal_state}

What is the minimum number of moves needed to solve this?"""
            
            # Calculate minimum moves (simplified)
            min_moves = str(2**num_disks - 1)
            
            difficulty = "easy" if num_disks <= 3 else "medium" if num_disks <= 4 else "hard"
            
            problem = BenchmarkProblem(
                id=f"hanoi_{i}",
                question=question,
                answer=min_moves,
                task_type=self.task_type,
                difficulty=difficulty,
                metadata={
                    "num_disks": num_disks,
                    "initial_state": initial_state,
                    "goal_state": goal_state,
                    "source": "generated"
                }
            )
            problems.append(problem)
        
        return problems
    
    def _generate_hanoi_state(self, num_disks: int) -> Dict[str, List[int]]:
        """Generate a random Tower of Hanoi state."""
        # Randomly distribute disks across 3 pegs
        pegs = {"A": [], "B": [], "C": []}
        disks = list(range(1, num_disks + 1))
        
        for disk in disks:
            peg = random.choice(["A", "B", "C"])
            pegs[peg].append(disk)
        
        # Sort each peg (larger disks at bottom)
        for peg in pegs.values():
            peg.sort(reverse=True)
        
        return pegs


class BenchmarkSuite:
    """Collection of benchmark datasets for comprehensive evaluation."""
    
    def __init__(self):
        self.benchmarks = {
            "gsm8k": GSM8K(),
            "math": MathDataset(),
            "logical_deduction": LogicalDeduction(),
            "strategy_qa": StrategyQA(),
            "tower_of_hanoi": TowerOfHanoi()
        }
    
    def get_benchmark(self, name: str) -> Optional[BenchmarkDataset]:
        """Get a specific benchmark by name."""
        return self.benchmarks.get(name)
    
    def get_all_benchmarks(self) -> Dict[str, BenchmarkDataset]:
        """Get all available benchmarks."""
        return self.benchmarks.copy()
    
    def load_all_data(self, split: str = "test", limit_per_benchmark: Optional[int] = None):
        """Load data for all benchmarks."""
        for name, benchmark in self.benchmarks.items():
            print(f"Loading {name}...")
            benchmark.get_problems(split, limit_per_benchmark)
    
    def get_mixed_evaluation_set(
        self,
        problems_per_benchmark: int = 10,
        seed: int = 42
    ) -> List[Tuple[str, BenchmarkProblem]]:
        """Get a mixed set of problems from all benchmarks."""
        mixed_problems = []
        
        for name, benchmark in self.benchmarks.items():
            problems = benchmark.get_problems()
            if problems:
                sample = benchmark.get_random_sample(problems_per_benchmark, seed)
                for problem in sample:
                    mixed_problems.append((name, problem))
        
        # Shuffle the mixed set
        random.seed(seed)
        random.shuffle(mixed_problems)
        
        return mixed_problems
    
    def get_suite_stats(self) -> Dict[str, Any]:
        """Get statistics for the entire benchmark suite."""
        stats = {
            "total_benchmarks": len(self.benchmarks),
            "benchmarks": {}
        }
        
        total_problems = 0
        task_types = set()
        
        for name, benchmark in self.benchmarks.items():
            benchmark_stats = benchmark.get_stats()
            stats["benchmarks"][name] = benchmark_stats
            
            total_problems += benchmark_stats.get("total_problems", 0)
            task_types.add(benchmark.task_type)
        
        stats["total_problems"] = total_problems
        stats["task_types"] = list(task_types)
        
        return stats
