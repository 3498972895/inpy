# vec_env_refactored.py
"""
Refactored VEC Environment with Proper Manager Architecture
Handles publisher-subscriber relationships between managers
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np

# Import managers
from .data_manager import DataManager
from .curriculum_manager import CurriculumManager
from .metrics_manager import MetricsManager

# from .reward_manager import RewardManager

# Import parameters
from ..base.formulas import (
    calculate_transmission_time,
    calculate_execution_time,
    calculate_transmission_cost,
    calculate_execution_cost,
)
from ..base.parameters import (
    USER_NUM,
    ASSISTOR_NUM,
    TASK_COMPLEXITY,
    SERVER_TRANSMITION_POWER,
    ELECTRICITY_UNIT_PRICE,
    POWER_CONSUMPTION_FACTOR,
    SERVER_COMPUTATION_RESOURCE,
)


class VECEnvironment(gym.Env):
    """
    VEC Environment with Manager Architecture

    Manager Relationships:
    - CurriculumManager: ConfigPublisher & MetricsObserver
    - MetricsManager: MetricsPublisher & ConfigObserver
    - DataManager: ConfigObserver
    - RewardManager: ConfigObserver

    Flow:
    1. CurriculumManager publishes config to all observers
    2. MetricsManager tracks performance and notifies advancement
    3. CurriculumManager advances stage and publishes new config
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, seed=None):
        """
        Initialize VEC environment with manager architecture

        Args:
            initial_stage: Starting curriculum stage
            evaluation_window: Episodes for metrics evaluation
            seed: Random seed for reproducibility
        """
        super().__init__()

        # Set seed if provided
        if seed is not None:
            np.random.seed(seed)
            self.seed = seed

        # Initialize all managers

        self.curriculum_manager = CurriculumManager()
        self.metrics_manager = MetricsManager()
        self.data_manager = DataManager()
        # self.reward_manager = RewardManager()
        self._initialize_managers()

        # Define action and observation spaces
        self._setup_spaces()

        # Environment state
        self.current_episode = None
        self.episode_count = 0
        self.total_steps = 0

    def _initialize_managers(self):
        """
        Initialize all manager instances
        """
        # Core managers
        self.metrics_manager.register_metrics_observer(self.curriculum_manager)
        self.curriculum_manager.register_config_observer(
            self.metrics_manager, "metrics"
        )
        self.curriculum_manager.register_config_observer(self.data_manager, "data")
        # self.curriculum_manager.register_config_observer(self.reward_manager, "data")

    def _setup_spaces(self):
        """
        Setup action and observation spaces based on max dimensions
        """
        # Get max dimensions from parameters
        self.max_users = max(USER_NUM)
        self.max_assistors = max(ASSISTOR_NUM)

        # Calculate observation dimension
        # 5 features per user + 2 features per assistor
        obs_dim = self.max_users * 5 + self.max_assistors * 2

        # Define observation space
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

        # Define mixed action space
        self.action_space = spaces.Dict(
            {
                "discrete": spaces.MultiDiscrete(
                    [self.max_assistors + 2] * self.max_users
                ),
                "continuous": spaces.Box(
                    low=0.0, high=1.0, shape=(self.max_users,), dtype=np.float32
                ),
            }
        )

        print(
            f"Spaces configured: obs_dim={obs_dim}, max_users={self.max_users}, max_assistors={self.max_assistors}"
        )

    def reset(self, seed=None, options=None):
        """
        Reset environment and generate new MINLP problem instance

        Returns:
            observation: Padded observation array
            info: Episode information including masks
        """
        if seed is not None:
            np.random.seed(seed)

        # Generate new episode using data manager
        self.current_episode = self.data_manager.generate_episode()
        self.episode_count += 1

        # Extract observation
        observation = self.current_episode["padded_observation"]

        # Create info dictionary
        info = {
            "num_users": self.current_episode["constants"]["num_users"],
            "num_assistors": self.current_episode["constants"]["num_assistors"],
            "episode_id": self.episode_count,
            "current_stage": self.curriculum_manager.current_stage.name,
            "stage_value": self.curriculum_manager.current_stage.value,
        }

        return observation, info

    # env.py 中的 step 方法修改版本
    # env.py 中的 step 方法修改版本

    def step(self, action):
        """
        Execute MINLP decision (single-step environment) with simplified reward

        Args:
            action: Dict with 'discrete' and 'continuous' components

        Returns:
            observation: Current observation
            reward: Direct social welfare calculation
            terminated: Always True (single-step)
            truncated: Always False
            info: Decision statistics
        """
        # Parse action into MINLP decision variables
        decisions = self._parse_action(action)

        # Calculate reward directly using social welfare formula
        reward, reward_info = self._calculate_social_welfare(
            decisions, self.current_episode
        )

        # Single-step environment: always terminates
        terminated = True
        truncated = False

        # Prepare info
        info = {
            "decisions": decisions,
            "num_executed": reward_info["executed_tasks"],
            "total_welfare": reward,
            "constraint_violations": reward_info["constraint_violations"],
            "num_users": self.current_episode["constants"]["num_users"],
            "num_assistors": self.current_episode["constants"]["num_assistors"],
            "episode_id": self.episode_count,
        }

        # Record episode results in metrics manager (对齐版本)
        self.metrics_manager.record_episode_result(
            {
                "total_welfare": reward,
                "executed_tasks": reward_info["executed_tasks"],
                "total_tasks": reward_info["total_tasks"],
                "constraint_violations": reward_info["constraint_violations"],
                "task_num": reward_info["task_num"],
                "assistor_num": reward_info["assistor_num"],
                "server_used_resource_ratio": reward_info["server_used_resource_ratio"],
            }
        )

        # Increment step counter
        self.total_steps += 1

        # Return current observation
        observation = self.current_episode["padded_observation"]

        return observation, reward, terminated, truncated, info

    # env.py 中的 step 方法修改版本

    def _calculate_social_welfare(self, decisions, episode_data):
        """
        Calculate social welfare with constraint filtering - optimized for lower complexity
        """

        x, y, z, f = decisions["x"], decisions["y"], decisions["z"], decisions["f"]
        raw_data = episode_data["essential_raw"]
        num_users = episode_data["constants"]["num_users"]
        num_assistors = episode_data["constants"]["num_assistors"]

        reward = 0.0
        executed_tasks = 0
        has_violation = 0
        valid_tasks = [True] * num_users

        # Check server constraint e
        server_total_usage = sum(f[i] * y[i] for i in range(num_users))
        if server_total_usage > SERVER_COMPUTATION_RESOURCE:
            has_violation = 1
            for i in range(num_users):
                if y[i] == 1:
                    valid_tasks[i] = False

        # Check assistor constraints d & f
        for j in range(num_assistors):
            assistor_task_indices = [i for i in range(num_users) if z[i, j] == 1]

            # Constraint d: at most one task per assistor
            if len(assistor_task_indices) > 1:
                has_violation = 1
                for i in assistor_task_indices:
                    valid_tasks[i] = False
                continue

            # Constraint f: resource limit
            if len(assistor_task_indices) == 1:
                assistor_usage = sum(f[i] * z[i, j] for i in range(num_users))
                if assistor_usage > raw_data["assistor_resources"][j]:
                    has_violation = 1
                    valid_tasks[assistor_task_indices[0]] = False

        # Calculate welfare for valid executed tasks
        for i in range(num_users):
            if x[i] == 0 or not valid_tasks[i]:
                continue

            executed_tasks += 1

            task_value = raw_data["task_values"][i]
            delay_tolerance = raw_data["task_delay_tolerances"][i]
            decay_factor = raw_data["task_decay_factors"][i]
            data_size = raw_data["task_data_sizes"][i]

            # Calculate times and costs based on execution location
            if y[i] == 1:  # Server execution
                transmission_time = calculate_transmission_time(
                    data_size, raw_data["user_transmission_rates"][i]
                )
                execution_time = calculate_execution_time(
                    data_size, TASK_COMPLEXITY, f[i]
                )
                total_time = transmission_time + execution_time

                transmission_cost = calculate_transmission_cost(
                    data_size,
                    raw_data["user_transmission_rates"][i],
                    SERVER_TRANSMITION_POWER / num_users,
                    ELECTRICITY_UNIT_PRICE,
                )
                execution_cost = calculate_execution_cost(
                    data_size,
                    TASK_COMPLEXITY,
                    f[i],
                    POWER_CONSUMPTION_FACTOR,
                    ELECTRICITY_UNIT_PRICE,
                )
            else:  # Assistor execution
                assistor_idx = next(
                    (j for j in range(num_assistors) if z[i, j] == 1), None
                )
                if assistor_idx is None:
                    continue

                transmission_time1 = calculate_transmission_time(
                    data_size, raw_data["user_transmission_rates"][i]
                )
                transmission_time2 = calculate_transmission_time(
                    data_size, raw_data["assistor_transmission_rates"][assistor_idx]
                )
                execution_time = calculate_execution_time(
                    data_size, TASK_COMPLEXITY, f[i]
                )
                total_time = transmission_time1 + transmission_time2 + execution_time

                transmission_cost = calculate_transmission_cost(
                    data_size,
                    raw_data["user_transmission_rates"][i],
                    SERVER_TRANSMITION_POWER / num_users,
                    ELECTRICITY_UNIT_PRICE,
                ) + calculate_transmission_cost(
                    data_size,
                    raw_data["assistor_transmission_rates"][assistor_idx],
                    SERVER_TRANSMITION_POWER / num_assistors,
                    ELECTRICITY_UNIT_PRICE,
                )
                execution_cost = calculate_execution_cost(
                    data_size,
                    TASK_COMPLEXITY,
                    f[i],
                    POWER_CONSUMPTION_FACTOR,
                    ELECTRICITY_UNIT_PRICE,
                )

            # Apply social welfare formula
            deadline_met = 1.0 if total_time <= delay_tolerance else 0.0
            task_welfare = (
                task_value * deadline_met
                - transmission_cost
                - execution_cost
                - decay_factor * total_time
            )
            if task_welfare >= 0:
                reward += task_welfare

        server_used_resource_ratio = (
            server_total_usage / SERVER_COMPUTATION_RESOURCE
            if SERVER_COMPUTATION_RESOURCE > 0
            else 0
        )

        return reward, {
            "executed_tasks": executed_tasks,
            "total_tasks": num_users,
            "constraint_violations": has_violation,
            "task_num": num_users,
            "assistor_num": num_assistors,
            "server_used_resource_ratio": server_used_resource_ratio,
        }

    def _parse_action(self, action):
        """
        Parse agent action into MINLP decision variables

        Args:
            action: Dictionary with 'discrete' and 'continuous' components

        Returns:
            Dictionary containing x, y, z, f decision variables
        """
        # Extract dimensions
        num_users = self.current_episode["constants"]["num_users"]
        num_assistors = self.current_episode["constants"]["num_assistors"]

        # Extract actions (only for valid tasks)
        discrete = action["discrete"][:num_users]
        continuous = action["continuous"][:num_users]

        # Initialize decision variables
        x = np.zeros(num_users, dtype=np.int8)
        y = np.zeros(num_users, dtype=np.int8)
        z = np.zeros((num_users, num_assistors), dtype=np.int8)
        f = np.zeros(num_users, dtype=np.float32)

        # Get assistor resources
        assistor_resources = self.current_episode["essential_raw"]["assistor_resources"]

        # Parse each task's decision
        for i in range(num_users):
            location = discrete[i]
            resource_ratio = continuous[i]

            if location == 0:
                # Do not execute
                x[i] = 0

            elif location == 1:
                # Execute on server
                x[i] = 1
                y[i] = 1
                f[i] = resource_ratio * SERVER_COMPUTATION_RESOURCE

            elif 2 <= location < 2 + num_assistors:
                # Execute on assistor
                assistor_idx = location - 2
                x[i] = 1
                z[i, assistor_idx] = 1
                f[i] = resource_ratio * assistor_resources[assistor_idx]
            else:
                # Invalid location
                x[i] = 0

        return {"x": x, "y": y, "z": z, "f": f}

    def render(self, mode="human"):
        """
        Render environment state (optional)
        """
        if mode == "human":
            pass

    def close(self):
        """
        Clean up resources
        """
        self.current_episode = None
        self.managers = None

