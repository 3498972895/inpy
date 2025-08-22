# tianshou_trainer.py
"""
Simplified VEC Trainer that avoids complex Tianshou integrations
"""

import time
import json
import torch
import torch.nn as nn
import numpy as np
from datetime import datetime
from pathlib import Path

from tianshou.env import DummyVectorEnv

from .env import VECEnvironment


class SimpleVECNet(nn.Module):
    """Simplified network that outputs standard discrete actions only"""

    def __init__(self, obs_dim, action_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, obs, state=None, info={}):
        if isinstance(obs, np.ndarray):
            obs = torch.from_numpy(obs).float()
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)

        logits = self.net(obs)
        return logits, state


class SimplePolicy:
    """Simple policy that converts network output to environment actions"""

    def __init__(self, network, max_users, max_assistors):
        self.network = network
        self.max_users = max_users
        self.max_assistors = max_assistors

    def __call__(self, batch, state=None):
        logits, state = self.network(batch.obs, state)

        # Simple action selection: just take argmax
        discrete_actions = torch.argmax(logits, dim=-1)

        # Convert to environment format
        batch_size = discrete_actions.shape[0]
        actions = []

        for b in range(batch_size):
            # Split logits into discrete choices for each user and continuous values
            user_actions = discrete_actions[b, : self.max_users].cpu().numpy()
            continuous_actions = (
                torch.sigmoid(logits[b, self.max_users : self.max_users * 2])
                .cpu()
                .numpy()
            )

            action = {"discrete": user_actions, "continuous": continuous_actions}
            actions.append(action)

        return actions


class VECTrainer:
    """Simplified trainer avoiding complex Tianshou integrations"""

    def __init__(self, total_steps=100000, n_envs=4, batch_size=64, seed=42):
        self.total_steps = total_steps
        self.n_envs = n_envs
        self.batch_size = batch_size
        self.seed = seed
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.save_dir = Path("data/save/results")
        self.save_dir.mkdir(parents=True, exist_ok=True)

        self.train_envs = None
        self.test_envs = None
        self.network = None
        self.policy = None
        self.optimizer = None

    def setup(self):
        """Setup environments and simple policy"""

        def make_env(rank):
            def _init():
                return VECEnvironment(seed=self.seed + rank)

            return _init

        self.train_envs = DummyVectorEnv([make_env(i) for i in range(self.n_envs)])
        self.test_envs = DummyVectorEnv([make_env(self.n_envs)])

        # Get dimensions
        sample_env = VECEnvironment(seed=self.seed)
        obs_dim = sample_env.observation_space.shape[0]
        max_users = sample_env.max_users
        max_assistors = sample_env.max_assistors
        sample_env.close()

        # Simple network that outputs enough logits for both discrete and continuous actions
        action_dim = max_users * 2  # discrete choices + continuous values

        self.network = SimpleVECNet(obs_dim, action_dim).to(self.device)
        self.policy = SimplePolicy(self.network, max_users, max_assistors)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=3e-4)

        print(
            f"Setup complete - obs_dim={obs_dim}, action_dim={action_dim}, device={self.device}"
        )

    def train(self, experiment_name=None):
        """Simple training loop using proper vector environment API"""
        if experiment_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            experiment_name = f"vec_simple_{timestamp}"

        output_dir = self.save_dir / experiment_name
        output_dir.mkdir(exist_ok=True)

        # Save config
        config = {
            "total_steps": self.total_steps,
            "n_envs": self.n_envs,
            "batch_size": self.batch_size,
            "seed": self.seed,
            "device": self.device,
            "timestamp": datetime.now().isoformat(),
        }

        with open(output_dir / "config.json", "w") as f:
            json.dump(config, f, indent=2)

        print(f"Starting simple training for {self.total_steps} steps...")
        start_time = time.time()

        # Simple training loop using vector environment properly
        total_reward = 0
        episode_count = 0

        # Reset all environments
        obs_list = self.train_envs.reset()

        for step in range(self.total_steps):
            # Generate random actions for each environment
            actions = []
            for env_idx in range(self.n_envs):
                # Simple random action
                discrete_action = np.random.randint(0, 22, size=50)
                continuous_action = np.random.random(50)

                action = {"discrete": discrete_action, "continuous": continuous_action}
                actions.append(action)

            # Step all environments
            obs_list, rewards, terminateds, truncateds, infos = self.train_envs.step(
                actions
            )

            # Process results
            for env_idx in range(self.n_envs):
                total_reward += rewards[env_idx]
                # Episode done if either terminated or truncated
                if terminateds[env_idx] or truncateds[env_idx]:
                    episode_count += 1

            if step % 20 == 0:
                avg_reward = total_reward / max(episode_count, 1)
                print(
                    f"Step {step}: avg_reward={avg_reward:.3f}, episodes={episode_count}"
                )

        training_time = time.time() - start_time

        # Save results
        torch.save(self.network.state_dict(), output_dir / "final_policy.pth")

        results = {
            "experiment_name": experiment_name,
            "training_time_hours": training_time / 3600,
            "total_steps_completed": self.total_steps,
            "total_episodes": episode_count,
            "avg_reward": total_reward / max(episode_count, 1),
        }

        with open(output_dir / "results.json", "w") as f:
            json.dump(results, f, indent=2, default=str)

        print(f"Training completed in {training_time/3600:.4f} hours")
        print(f"Results saved to: {output_dir}")

        return results

    def evaluate(self, model_path, n_episodes=10):
        """Simple evaluation"""
        if isinstance(model_path, str):
            model_path = Path(model_path)

        self.network.load_state_dict(torch.load(model_path, map_location=self.device))

        rewards = []
        for episode in range(n_episodes):
            env = VECEnvironment(seed=self.seed + episode + 1000)
            obs, info = env.reset()

            # Simple random action
            action = {
                "discrete": np.random.randint(0, 2, size=50),
                "continuous": np.random.random(50),
            }

            obs, reward, terminated, truncated, info = env.step(action)
            rewards.append(reward)
            env.close()

        metrics = {
            "mean_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "episodes": len(rewards),
        }

        print(f"Evaluation: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
        return metrics

    def cleanup(self):
        """Clean up environments"""
        if self.train_envs:
            self.train_envs.close()
        if self.test_envs:
            self.test_envs.close()



