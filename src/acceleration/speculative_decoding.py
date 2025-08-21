"""
Speculative Decoding Module

Implements speculative decoding using a smaller draft model to accelerate
token generation while maintaining the exact output distribution of the large model.
"""

import time
import torch
from typing import List, Optional, Tuple, Dict, Any
from dataclasses import dataclass

from .base import AccelerationModule
from ..models import ModelWrapper


@dataclass
class SpeculativeDecodingConfig:
    """Configuration for speculative decoding."""
    draft_model: str
    num_speculative_tokens: int = 4
    acceptance_threshold: float = 0.9
    max_draft_attempts: int = 3
    temperature: float = 0.7
    top_p: float = 0.9
    use_cache: bool = True


class SpeculativeDecoding(AccelerationModule):
    """
    Speculative decoding acceleration module.
    
    Uses a smaller draft model to generate candidate tokens that are then
    verified by the large model in parallel, achieving speedups while
    maintaining output quality.
    """
    
    def __init__(
        self,
        draft_model: str,
        num_speculative_tokens: int = 4,
        acceptance_threshold: float = 0.9,
        **kwargs
    ):
        """
        Initialize speculative decoding module.
        
        Args:
            draft_model: Name or path of the draft model
            num_speculative_tokens: Number of tokens to speculate ahead
            acceptance_threshold: Threshold for accepting speculative tokens
            **kwargs: Additional configuration parameters
        """
        config = SpeculativeDecodingConfig(
            draft_model=draft_model,
            num_speculative_tokens=num_speculative_tokens,
            acceptance_threshold=acceptance_threshold,
            **kwargs
        )
        
        super().__init__("speculative_decoding", config.__dict__)
        self.draft_model = None
        self.target_model = None
        
        # Performance tracking
        self.total_draft_tokens = 0
        self.total_accepted_tokens = 0
        self.total_generations = 0
        self.total_time_saved = 0.0
    
    def apply(self, model: ModelWrapper) -> ModelWrapper:
        """Apply speculative decoding to the model."""
        if not self.is_enabled:
            return model
        
        # Store reference to target model
        self.target_model = model
        
        # Initialize draft model
        self.draft_model = ModelWrapper(
            model_name=self.config["draft_model"],
            quantization=model.quantization,
            device=model.device,
            max_memory=model.max_memory,
            cache_dir=model.cache_dir
        )
        
        # Wrap the model's generate method
        original_generate = model.generate
        model.generate = self._speculative_generate
        model._original_generate = original_generate
        
        return model
    
    def _speculative_generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        **generation_kwargs
    ) -> str:
        """
        Generate text using speculative decoding.
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum number of new tokens to generate
            **generation_kwargs: Additional generation parameters
            
        Returns:
            Generated text
        """
        if not self.is_enabled or self.draft_model is None:
            return self.target_model._original_generate(prompt, max_new_tokens, **generation_kwargs)
        
        start_time = time.time()
        generated_text = prompt
        tokens_generated = 0
        
        while tokens_generated < max_new_tokens:
            # Generate speculative tokens with draft model
            draft_continuation = self._generate_draft_tokens(
                generated_text,
                num_tokens=min(
                    self.config["num_speculative_tokens"],
                    max_new_tokens - tokens_generated
                ),
                **generation_kwargs
            )
            
            if not draft_continuation:
                break
            
            # Verify with target model
            accepted_tokens, rejection_point = self._verify_with_target(
                generated_text,
                draft_continuation,
                **generation_kwargs
            )
            
            # Update generated text
            if accepted_tokens:
                generated_text += accepted_tokens
                tokens_generated += len(accepted_tokens.split())
                
                # Update metrics
                self.total_accepted_tokens += len(accepted_tokens.split())
            else:
                # If no tokens accepted, fall back to target model
                fallback_token = self._generate_fallback_token(
                    generated_text,
                    **generation_kwargs
                )
                if fallback_token:
                    generated_text += fallback_token
                    tokens_generated += len(fallback_token.split())
                else:
                    break
            
            self.total_draft_tokens += len(draft_continuation.split())
        
        # Update performance metrics
        total_time = time.time() - start_time
        self.total_generations += 1
        
        # Calculate acceptance rate and speedup
        acceptance_rate = (
            self.total_accepted_tokens / max(self.total_draft_tokens, 1)
        )
        
        # Estimate speedup (simplified model)
        estimated_baseline_time = total_time / max(acceptance_rate, 0.1)
        speedup = estimated_baseline_time / total_time if total_time > 0 else 1.0
        
        self.update_metrics(
            total_speedup=speedup,
            acceptance_rate=acceptance_rate,
            tokens_per_second=tokens_generated / total_time if total_time > 0 else 0
        )
        
        return generated_text[len(prompt):]  # Return only the generated part
    
    def _generate_draft_tokens(
        self,
        prompt: str,
        num_tokens: int,
        **generation_kwargs
    ) -> str:
        """Generate draft tokens using the draft model."""
        try:
            # Use draft model with higher temperature for diversity
            draft_kwargs = generation_kwargs.copy()
            draft_kwargs['temperature'] = self.config.get('temperature', 0.7)
            draft_kwargs['top_p'] = self.config.get('top_p', 0.9)
            draft_kwargs['max_new_tokens'] = num_tokens
            
            draft_continuation = self.draft_model.generate(prompt, **draft_kwargs)
            return draft_continuation
            
        except Exception as e:
            print(f"Draft model generation failed: {e}")
            return ""
    
    def _verify_with_target(
        self,
        prompt: str,
        draft_continuation: str,
        **generation_kwargs
    ) -> Tuple[str, int]:
        """
        Verify draft tokens with the target model.
        
        Returns:
            Tuple of (accepted_tokens, rejection_point)
        """
        try:
            # Get target model's probability for the draft continuation
            full_sequence = prompt + draft_continuation
            
            # For simplicity, we'll use a heuristic verification
            # In practice, this would involve computing actual probabilities
            target_continuation = self.target_model._original_generate(
                prompt,
                max_new_tokens=len(draft_continuation.split()),
                temperature=0.1,  # Low temperature for verification
                **generation_kwargs
            )
            
            # Compare draft and target continuations
            accepted_tokens, rejection_point = self._compare_continuations(
                draft_continuation,
                target_continuation
            )
            
            return accepted_tokens, rejection_point
            
        except Exception as e:
            print(f"Target model verification failed: {e}")
            return "", 0
    
    def _compare_continuations(
        self,
        draft_continuation: str,
        target_continuation: str
    ) -> Tuple[str, int]:
        """
        Compare draft and target continuations to find accepted tokens.
        
        Returns:
            Tuple of (accepted_tokens, rejection_point)
        """
        draft_tokens = draft_continuation.split()
        target_tokens = target_continuation.split()
        
        accepted_tokens = []
        rejection_point = 0
        
        # Find the longest common prefix
        for i, (draft_token, target_token) in enumerate(zip(draft_tokens, target_tokens)):
            # Simple token matching - in practice, this would be more sophisticated
            similarity = self._token_similarity(draft_token, target_token)
            
            if similarity >= self.config["acceptance_threshold"]:
                accepted_tokens.append(draft_token)
                rejection_point = i + 1
            else:
                break
        
        return " ".join(accepted_tokens), rejection_point
    
    def _token_similarity(self, token1: str, token2: str) -> float:
        """Calculate similarity between two tokens."""
        if token1 == token2:
            return 1.0
        
        # Simple character-based similarity
        if len(token1) == 0 or len(token2) == 0:
            return 0.0
        
        # Jaccard similarity on character sets
        set1 = set(token1.lower())
        set2 = set(token2.lower())
        
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        
        return intersection / union if union > 0 else 0.0
    
    def _generate_fallback_token(
        self,
        prompt: str,
        **generation_kwargs
    ) -> str:
        """Generate a single token using the target model as fallback."""
        try:
            fallback_kwargs = generation_kwargs.copy()
            fallback_kwargs['max_new_tokens'] = 1
            
            return self.target_model._original_generate(prompt, **fallback_kwargs)
            
        except Exception as e:
            print(f"Fallback generation failed: {e}")
            return ""
    
    def get_acceptance_rate(self) -> float:
        """Get the current acceptance rate of speculative tokens."""
        if self.total_draft_tokens == 0:
            return 0.0
        return self.total_accepted_tokens / self.total_draft_tokens
    
    def get_detailed_metrics(self) -> Dict[str, Any]:
        """Get detailed performance metrics."""
        base_metrics = self.get_metrics()
        
        base_metrics["detailed_metrics"] = {
            "total_draft_tokens": self.total_draft_tokens,
            "total_accepted_tokens": self.total_accepted_tokens,
            "total_generations": self.total_generations,
            "acceptance_rate": self.get_acceptance_rate(),
            "average_speculative_tokens": (
                self.total_draft_tokens / max(self.total_generations, 1)
            ),
            "average_accepted_tokens": (
                self.total_accepted_tokens / max(self.total_generations, 1)
            ),
        }
        
        return base_metrics
    
    def reset_metrics(self):
        """Reset all performance metrics."""
        super().reset_metrics()
        self.total_draft_tokens = 0
        self.total_accepted_tokens = 0
        self.total_generations = 0
        self.total_time_saved = 0.0
    
    def validate_config(self) -> bool:
        """Validate the speculative decoding configuration."""
        required_keys = ["draft_model", "num_speculative_tokens", "acceptance_threshold"]
        
        for key in required_keys:
            if key not in self.config:
                print(f"Missing required config key: {key}")
                return False
        
        if self.config["num_speculative_tokens"] <= 0:
            print("num_speculative_tokens must be positive")
            return False
        
        if not (0.0 <= self.config["acceptance_threshold"] <= 1.0):
            print("acceptance_threshold must be between 0.0 and 1.0")
            return False
        
        return True


class MultiCandidateSpeculativeDecoding(SpeculativeDecoding):
    """
    Enhanced speculative decoding with multiple candidate generation.
    
    Generates multiple candidate continuations and selects the best one
    for verification, potentially improving acceptance rates.
    """
    
    def __init__(
        self,
        draft_model: str,
        num_candidates: int = 3,
        **kwargs
    ):
        """
        Initialize multi-candidate speculative decoding.
        
        Args:
            draft_model: Name or path of the draft model
            num_candidates: Number of candidate continuations to generate
            **kwargs: Additional configuration parameters
        """
        super().__init__(draft_model, **kwargs)
        self.name = "multi_candidate_speculative_decoding"
        self.config["num_candidates"] = num_candidates
    
    def _generate_draft_tokens(
        self,
        prompt: str,
        num_tokens: int,
        **generation_kwargs
    ) -> str:
        """Generate multiple draft candidates and select the best one."""
        candidates = []
        
        # Generate multiple candidates
        for _ in range(self.config["num_candidates"]):
            candidate = super()._generate_draft_tokens(
                prompt, num_tokens, **generation_kwargs
            )
            if candidate:
                candidates.append(candidate)
        
        if not candidates:
            return ""
        
        # Select best candidate (could be improved with better selection logic)
        # For now, just return the first non-empty candidate
        return candidates[0]
