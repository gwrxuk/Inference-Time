"""
Adaptive Controller Module

Implements reinforcement learning-based adaptive control for reasoning processes,
inspired by RL-of-Thoughts (RLoT) to optimize computation allocation dynamically.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
import pickle
import os
from collections import deque
import random

from .base import AccelerationModule
from ..models import ModelWrapper


@dataclass
class ControllerState:
    """State representation for the adaptive controller."""
    question_embedding: torch.Tensor
    current_step: int
    reasoning_history: List[str]
    confidence_scores: List[float]
    time_elapsed: float
    tokens_used: int
    current_strategy: str
    
    def to_tensor(self, device: str = "cpu") -> torch.Tensor:
        """Convert state to tensor representation."""
        # Simplified state encoding - in practice this would be more sophisticated
        features = [
            float(self.current_step),
            float(len(self.reasoning_history)),
            np.mean(self.confidence_scores) if self.confidence_scores else 0.0,
            self.time_elapsed,
            float(self.tokens_used),
            hash(self.current_strategy) % 1000 / 1000.0,  # Normalized strategy hash
        ]
        
        # Add question embedding features (truncated/padded to fixed size)
        embedding_features = self.question_embedding.flatten()[:64]  # Take first 64 dims
        if len(embedding_features) < 64:
            embedding_features = torch.cat([
                embedding_features,
                torch.zeros(64 - len(embedding_features))
            ])
        
        all_features = torch.cat([
            torch.tensor(features, dtype=torch.float32),
            embedding_features
        ])
        
        return all_features.to(device)


@dataclass
class ControllerAction:
    """Action representation for the adaptive controller."""
    action_type: str  # "continue", "stop", "switch_strategy", "use_draft_model"
    parameters: Dict[str, Any]
    confidence: float


class PolicyNetwork(nn.Module):
    """Neural network for the adaptive policy."""
    
    def __init__(self, state_size: int = 70, hidden_size: int = 128, num_actions: int = 4):
        super().__init__()
        
        self.state_size = state_size
        self.hidden_size = hidden_size
        self.num_actions = num_actions
        
        self.network = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_actions)
        )
        
        # Value head for actor-critic
        self.value_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )
    
    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning action logits and state value."""
        features = self.network[:-1](state)  # All layers except the last
        action_logits = self.network[-1](features)
        state_value = self.value_head(features)
        
        return action_logits, state_value


class ReplayBuffer:
    """Experience replay buffer for training."""
    
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """Add experience to buffer."""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> List[Tuple]:
        """Sample batch from buffer."""
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))
    
    def __len__(self) -> int:
        return len(self.buffer)


class AdaptiveController(AccelerationModule):
    """
    Adaptive controller using reinforcement learning to optimize reasoning processes.
    
    Learns to make decisions about when to continue reasoning, when to stop,
    which strategy to use, and when to invoke different acceleration techniques.
    """
    
    def __init__(
        self,
        state_size: int = 70,
        hidden_size: int = 128,
        learning_rate: float = 1e-3,
        discount_factor: float = 0.99,
        exploration_rate: float = 0.1,
        **kwargs
    ):
        """
        Initialize adaptive controller.
        
        Args:
            state_size: Size of state representation
            hidden_size: Hidden layer size in neural network
            learning_rate: Learning rate for training
            discount_factor: Discount factor for future rewards
            exploration_rate: Epsilon for epsilon-greedy exploration
            **kwargs: Additional configuration parameters
        """
        config = {
            "state_size": state_size,
            "hidden_size": hidden_size,
            "learning_rate": learning_rate,
            "discount_factor": discount_factor,
            "exploration_rate": exploration_rate,
            **kwargs
        }
        
        super().__init__("adaptive_controller", config)
        
        # Neural network components
        self.policy_net = PolicyNetwork(state_size, hidden_size)
        self.target_net = PolicyNetwork(state_size, hidden_size)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=learning_rate)
        
        # Training components
        self.replay_buffer = ReplayBuffer()
        self.episode_rewards = []
        self.training_step = 0
        
        # Action mapping
        self.action_map = {
            0: "continue",
            1: "stop", 
            2: "switch_strategy",
            3: "use_draft_model"
        }
        
        # Performance tracking
        self.decisions_made = 0
        self.correct_decisions = 0
        self.total_reward = 0.0
        
        # Model wrapper reference
        self.model_wrapper = None
    
    def apply(self, model: ModelWrapper) -> ModelWrapper:
        """Apply adaptive controller to the model."""
        if not self.is_enabled:
            return model
        
        self.model_wrapper = model
        
        # Wrap reasoning methods with adaptive control
        if hasattr(model, 'generate'):
            original_generate = model.generate
            model.generate = lambda *args, **kwargs: self._adaptive_generate(
                original_generate, *args, **kwargs
            )
        
        return model
    
    def _adaptive_generate(
        self,
        original_generate,
        prompt: str,
        **generation_kwargs
    ) -> str:
        """Generate with adaptive control."""
        if not self.is_enabled:
            return original_generate(prompt, **generation_kwargs)
        
        # Initialize reasoning episode
        episode_states = []
        episode_actions = []
        episode_rewards = []
        
        current_text = prompt
        reasoning_history = []
        confidence_scores = []
        total_tokens = 0
        start_time = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
        
        if start_time:
            start_time.record()
        
        max_steps = generation_kwargs.get('max_reasoning_steps', 10)
        
        for step in range(max_steps):
            # Create state representation
            state = self._create_state(
                prompt, step, reasoning_history, confidence_scores,
                self._get_elapsed_time(start_time), total_tokens, "chain_of_thought"
            )
            
            # Get action from policy
            action = self._select_action(state)
            
            # Execute action
            if action.action_type == "stop":
                break
            elif action.action_type == "continue":
                # Generate next reasoning step
                step_result = original_generate(
                    current_text,
                    max_new_tokens=50,
                    **generation_kwargs
                )
                current_text += step_result
                reasoning_history.append(step_result)
                confidence_scores.append(action.confidence)
                total_tokens += len(step_result.split())
                
            elif action.action_type == "switch_strategy":
                # Switch reasoning strategy (simplified)
                generation_kwargs['temperature'] = action.parameters.get('temperature', 0.7)
                
            elif action.action_type == "use_draft_model":
                # Use draft model if available (placeholder)
                pass
            
            # Calculate reward for this step
            reward = self._calculate_reward(action, step, total_tokens, confidence_scores)
            
            # Store experience
            episode_states.append(state)
            episode_actions.append(action)
            episode_rewards.append(reward)
            
            self.decisions_made += 1
        
        # Store episode for training
        if episode_states:
            self._store_episode(episode_states, episode_actions, episode_rewards)
        
        # Train if enough experience
        if len(self.replay_buffer) > 100:
            self._train_step()
        
        return current_text[len(prompt):]  # Return generated part
    
    def _create_state(
        self,
        question: str,
        step: int,
        history: List[str],
        confidence_scores: List[float],
        time_elapsed: float,
        tokens_used: int,
        strategy: str
    ) -> ControllerState:
        """Create state representation."""
        # Simple question embedding (in practice, use proper embeddings)
        question_embedding = torch.tensor([
            hash(word) % 1000 / 1000.0 for word in question.split()[:32]
        ], dtype=torch.float32)
        
        if len(question_embedding) < 32:
            question_embedding = torch.cat([
                question_embedding,
                torch.zeros(32 - len(question_embedding))
            ])
        
        return ControllerState(
            question_embedding=question_embedding,
            current_step=step,
            reasoning_history=history.copy(),
            confidence_scores=confidence_scores.copy(),
            time_elapsed=time_elapsed,
            tokens_used=tokens_used,
            current_strategy=strategy
        )
    
    def _select_action(self, state: ControllerState) -> ControllerAction:
        """Select action using epsilon-greedy policy."""
        if random.random() < self.config["exploration_rate"]:
            # Random action
            action_idx = random.randint(0, len(self.action_map) - 1)
            confidence = random.random()
        else:
            # Policy action
            state_tensor = state.to_tensor()
            with torch.no_grad():
                action_logits, _ = self.policy_net(state_tensor.unsqueeze(0))
                action_probs = torch.softmax(action_logits, dim=-1)
                action_idx = torch.argmax(action_probs).item()
                confidence = action_probs[0, action_idx].item()
        
        action_type = self.action_map[action_idx]
        parameters = self._get_action_parameters(action_type, state)
        
        return ControllerAction(
            action_type=action_type,
            parameters=parameters,
            confidence=confidence
        )
    
    def _get_action_parameters(self, action_type: str, state: ControllerState) -> Dict[str, Any]:
        """Get parameters for specific action type."""
        if action_type == "switch_strategy":
            return {"temperature": 0.3 if state.current_step > 3 else 0.8}
        elif action_type == "use_draft_model":
            return {"num_tokens": min(5, 10 - state.current_step)}
        else:
            return {}
    
    def _calculate_reward(
        self,
        action: ControllerAction,
        step: int,
        total_tokens: int,
        confidence_scores: List[float]
    ) -> float:
        """Calculate reward for an action."""
        # Reward function balancing accuracy and efficiency
        base_reward = 0.0
        
        # Reward for confidence
        if confidence_scores:
            avg_confidence = np.mean(confidence_scores)
            base_reward += avg_confidence * 0.5
        
        # Penalty for excessive tokens
        token_penalty = min(total_tokens / 1000.0, 0.3)
        base_reward -= token_penalty
        
        # Reward for efficient stopping
        if action.action_type == "stop" and step > 2:
            base_reward += 0.3
        elif action.action_type == "continue" and step < 8:
            base_reward += 0.1
        
        # Penalty for very early stopping
        if action.action_type == "stop" and step < 2:
            base_reward -= 0.5
        
        return base_reward
    
    def _store_episode(
        self,
        states: List[ControllerState],
        actions: List[ControllerAction],
        rewards: List[float]
    ):
        """Store episode experience in replay buffer."""
        # Calculate discounted rewards
        discounted_rewards = []
        cumulative_reward = 0
        
        for reward in reversed(rewards):
            cumulative_reward = reward + self.config["discount_factor"] * cumulative_reward
            discounted_rewards.insert(0, cumulative_reward)
        
        # Store transitions
        for i in range(len(states) - 1):
            state_tensor = states[i].to_tensor()
            action_idx = self._action_to_index(actions[i])
            reward = discounted_rewards[i]
            next_state_tensor = states[i + 1].to_tensor()
            done = False
            
            self.replay_buffer.push(
                state_tensor, action_idx, reward, next_state_tensor, done
            )
        
        # Store final transition
        if states:
            final_state = states[-1].to_tensor()
            final_action = self._action_to_index(actions[-1])
            final_reward = discounted_rewards[-1]
            
            self.replay_buffer.push(
                final_state, final_action, final_reward, 
                torch.zeros_like(final_state), True
            )
        
        # Update episode reward tracking
        self.episode_rewards.append(sum(rewards))
        self.total_reward += sum(rewards)
    
    def _action_to_index(self, action: ControllerAction) -> int:
        """Convert action to index."""
        for idx, action_type in self.action_map.items():
            if action_type == action.action_type:
                return idx
        return 0
    
    def _train_step(self):
        """Perform one training step."""
        if len(self.replay_buffer) < 32:
            return
        
        # Sample batch
        batch = self.replay_buffer.sample(32)
        states = torch.stack([item[0] for item in batch])
        actions = torch.tensor([item[1] for item in batch], dtype=torch.long)
        rewards = torch.tensor([item[2] for item in batch], dtype=torch.float32)
        next_states = torch.stack([item[3] for item in batch])
        dones = torch.tensor([item[4] for item in batch], dtype=torch.bool)
        
        # Current Q values
        current_q_values, current_values = self.policy_net(states)
        current_q_values = current_q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Next Q values from target network
        with torch.no_grad():
            next_q_values, next_values = self.target_net(next_states)
            next_q_values = next_q_values.max(1)[0]
            target_q_values = rewards + (self.config["discount_factor"] * next_q_values * ~dones)
        
        # Compute loss
        q_loss = nn.MSELoss()(current_q_values, target_q_values)
        value_loss = nn.MSELoss()(current_values.squeeze(1), rewards)
        total_loss = q_loss + 0.5 * value_loss
        
        # Optimize
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        
        # Update target network periodically
        self.training_step += 1
        if self.training_step % 100 == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
        
        # Decay exploration rate
        if self.config["exploration_rate"] > 0.01:
            self.config["exploration_rate"] *= 0.999
    
    def _get_elapsed_time(self, start_event) -> float:
        """Get elapsed time since start."""
        if start_event is None:
            return 0.0
        
        try:
            if torch.cuda.is_available():
                end_event = torch.cuda.Event(enable_timing=True)
                end_event.record()
                torch.cuda.synchronize()
                return start_event.elapsed_time(end_event) / 1000.0  # Convert to seconds
        except Exception:
            pass
        
        return 0.0
    
    def save_policy(self, path: str):
        """Save the trained policy."""
        save_dict = {
            "policy_state_dict": self.policy_net.state_dict(),
            "target_state_dict": self.target_net.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config,
            "training_step": self.training_step,
            "episode_rewards": self.episode_rewards,
        }
        
        torch.save(save_dict, path)
        print(f"Policy saved to {path}")
    
    def load_policy(self, path: str):
        """Load a trained policy."""
        if not os.path.exists(path):
            print(f"Policy file not found: {path}")
            return
        
        try:
            save_dict = torch.load(path, map_location="cpu")
            
            self.policy_net.load_state_dict(save_dict["policy_state_dict"])
            self.target_net.load_state_dict(save_dict["target_state_dict"])
            self.optimizer.load_state_dict(save_dict["optimizer_state_dict"])
            self.training_step = save_dict.get("training_step", 0)
            self.episode_rewards = save_dict.get("episode_rewards", [])
            
            print(f"Policy loaded from {path}")
            
        except Exception as e:
            print(f"Failed to load policy: {e}")
    
    def get_training_stats(self) -> Dict[str, Any]:
        """Get training statistics."""
        return {
            "training_steps": self.training_step,
            "total_episodes": len(self.episode_rewards),
            "average_episode_reward": (
                np.mean(self.episode_rewards) if self.episode_rewards else 0.0
            ),
            "recent_average_reward": (
                np.mean(self.episode_rewards[-100:]) if len(self.episode_rewards) >= 100 else 0.0
            ),
            "exploration_rate": self.config["exploration_rate"],
            "replay_buffer_size": len(self.replay_buffer),
            "decisions_made": self.decisions_made,
            "total_reward": self.total_reward,
        }
    
    def get_detailed_metrics(self) -> Dict[str, Any]:
        """Get detailed performance metrics."""
        base_metrics = self.get_metrics()
        training_stats = self.get_training_stats()
        
        base_metrics["detailed_metrics"] = {
            **training_stats,
            "policy_parameters": sum(p.numel() for p in self.policy_net.parameters()),
            "average_reward_per_decision": (
                self.total_reward / max(self.decisions_made, 1)
            ),
        }
        
        return base_metrics
    
    def reset_metrics(self):
        """Reset all metrics and training state."""
        super().reset_metrics()
        self.decisions_made = 0
        self.correct_decisions = 0
        self.total_reward = 0.0
        self.episode_rewards = []
        self.replay_buffer = ReplayBuffer()
        self.training_step = 0
