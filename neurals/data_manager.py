"""
Refactored DataManager - Simple and Focused on Data Generation
"""

import random
import numpy as np

# Import existing utilities and parameters
from ..base.generators import random_between
from .curriculum_manager import DataConfig, ConfigObserver
from ..base.formulas import (
    calculate_transmission_time,
    calculate_channel_gain,
    calculate_interference,
    calculate_sinr,
    calculate_transmission_rate,
)
import uuid
from ..base.parameters import (
    DATA_SIZE_RANGE,
    TASK_VALUE_RANGE,
    DELAY_TOLERANCE_RANGE,
    TASK_VALUE_DECAY_FACTOR_RANGE,
    ASSISTED_VEHICLE_COMPUTATION_RESOURCE_RANGE,
    USER_NUM,
    ASSISTOR_NUM,
    SERVER_TRANSMITION_POWER,
    WHITE_GAUSSIAN_NOISE,
    PATH_LOSS_EXPONENT,
    BANDWIDTH,
    TASK_COMPLEXITY,
)


class DataGenerationUtils:
    """Static utility class for data generation functions"""

    @staticmethod
    def generate_transmission_rates(count, distance_range):
        """Generate transmission rates for users or assistors"""

        if count == 0:
            return []

        # Generate distances
        distances = [random_between(False, *distance_range) for _ in range(count)]

        # Calculate channel gains
        channel_gains = [
            calculate_channel_gain(dist, PATH_LOSS_EXPONENT) for dist in distances
        ]

        # Calculate transmission rates
        avg_power = SERVER_TRANSMITION_POWER / count
        transmission_rates = []

        for i, channel_gain in enumerate(channel_gains):
            interference = calculate_interference(
                channel_gains, channel_gain, avg_power
            )
            sinr = calculate_sinr(
                channel_gain, avg_power, interference, WHITE_GAUSSIAN_NOISE
            )
            rate = calculate_transmission_rate(BANDWIDTH, sinr)
            transmission_rates.append(rate)

        return transmission_rates

    @staticmethod
    def generate_single_task(config):
        """Generate single task with variance"""

        def apply_variance_with_generator(base_range, variance_factor):
            if variance_factor <= 0:
                return (base_range[0] + base_range[1]) / 2

            center = (base_range[0] + base_range[1]) / 2
            range_size = (base_range[1] - base_range[0]) * variance_factor
            new_min = max(base_range[0], center - range_size / 2)
            new_max = min(base_range[1], center + range_size / 2)
            return random_between(False, new_min, new_max)

        return {
            "data_size": apply_variance_with_generator(
                DATA_SIZE_RANGE, config["task_variance"]
            ),
            "complexity": TASK_COMPLEXITY,
            "delay_tolerance": apply_variance_with_generator(
                DELAY_TOLERANCE_RANGE, config["task_variance"]
            ),
            "value": apply_variance_with_generator(
                TASK_VALUE_RANGE, config["task_variance"]
            ),
            "decay_factor": apply_variance_with_generator(
                TASK_VALUE_DECAY_FACTOR_RANGE, config["task_variance"]
            ),
        }

    @staticmethod
    def normalize_list(values, value_range):
        """Normalize values to [0,1] using parameter range"""
        if not values:
            return []
        min_val, max_val = value_range
        if max_val == min_val:
            return [0.5] * len(values)
        return [(v - min_val) / (max_val - min_val) for v in values]

    @staticmethod
    def normalize_transmission_rates(rates):
        """Normalize transmission rates using actual min/max from current batch"""
        if not rates:
            return []
        min_rate, max_rate = min(rates), max(rates)
        if min_rate == max_rate:
            return [0.5] * len(rates)
        return [(r - min_rate) / (max_rate - min_rate) for r in rates]


class DataManager(ConfigObserver):
    """Simple data manager focused on episode generation with feature-wise padding"""

    def __init__(self):
        """Initialize data manager"""
        # Get max dimensions from parameters
        self.max_users = max(USER_NUM)
        self.max_assistors = max(ASSISTOR_NUM)
        self.config = None

    def on_config_changed(self, config: dict[str, any], role: str) -> None:
        self._update_config(config)

    def _update_config(self, data_config: DataConfig):
        """Update data configuration"""
        self.config = data_config

    def generate_episode(self):
        """Generate single episode with padded observation data"""
        # Sample problem scale from config
        num_users = random.randint(*self.config["users_range"])
        num_assistors = random.randint(*self.config["assistors_range"])

        # Generate valid users using batch retry logic
        users_data = self._generate_users(num_users)

        # Generate assistor vehicles
        assistors_data = self._generate_assistors(num_assistors)

        # Package episode data with padding
        return self._package_episode_data(users_data, assistors_data)

    def _generate_users(self, target_num_users):
        """Generate valid users using batch generation and validation"""
        max_attempts = 50
        attempt = 0

        # Convert config to dict format for existing utilities
        config_dict = {
            "distance_range": self.config["distance_range"],
            "task_variance": self.config["task_variance"],
        }

        while attempt < max_attempts:
            # Generate transmission rates
            user_transmission_rates = DataGenerationUtils.generate_transmission_rates(
                target_num_users, self.config["distance_range"]
            )

            # Generate tasks
            tasks = [
                DataGenerationUtils.generate_single_task(config_dict)
                for _ in range(target_num_users)
            ]

            # Check validity for each pair
            valid_users = []
            for i in range(target_num_users):
                task = tasks[i]
                rate = user_transmission_rates[i]

                # Check feasibility
                transmission_time = calculate_transmission_time(task["data_size"], rate)

                if transmission_time <= task["delay_tolerance"]:
                    valid_users.append(
                        {
                            "user_id": str(uuid.uuid4()),
                            "task": task,
                            "transmission_rate": rate,
                        }
                    )

            # Check if enough valid users
            if len(valid_users) >= target_num_users:
                return valid_users[:target_num_users]

            attempt += 1

        # If failed after max attempts
        raise RuntimeError(
            f"Failed to generate {target_num_users} valid users after {max_attempts} attempts"
        )

    def _generate_assistors(self, num_assistors):
        """Generate assistor vehicles"""
        if num_assistors == 0:
            return []

        # Generate transmission rates
        assistor_rates = DataGenerationUtils.generate_transmission_rates(
            num_assistors, self.config["distance_range"]
        )

        assistors = []
        for i in range(num_assistors):
            # Generate computation resource with variance
            if self.config["resource_variance"] > 0:
                base_resource = (
                    ASSISTED_VEHICLE_COMPUTATION_RESOURCE_RANGE[0]
                    + ASSISTED_VEHICLE_COMPUTATION_RESOURCE_RANGE[1]
                ) / 2
                variance_factor = (
                    1
                    + (random_between(False, -0.5, 0.5))
                    * self.config["resource_variance"]
                )
                resource = base_resource * variance_factor
                resource = max(
                    ASSISTED_VEHICLE_COMPUTATION_RESOURCE_RANGE[0],
                    min(resource, ASSISTED_VEHICLE_COMPUTATION_RESOURCE_RANGE[1]),
                )
            else:
                resource = random_between(
                    False, *ASSISTED_VEHICLE_COMPUTATION_RESOURCE_RANGE
                )

            assistors.append(
                {
                    "assistor_id": str(uuid.uuid4()),
                    "computation_resource": resource,
                    "transmission_rate": assistor_rates[i],
                }
            )

        return assistors

    def _package_episode_data(self, users_data, assistors_data):
        """Package data into final episode format with padded observation"""
        # Extract task and user information
        tasks = [user["task"] for user in users_data]
        user_rates = [user["transmission_rate"] for user in users_data]
        assistor_rates = [assistor["transmission_rate"] for assistor in assistors_data]
        assistor_resources = [
            assistor["computation_resource"] for assistor in assistors_data
        ]

        # Extract individual task attributes
        task_data_sizes = [t["data_size"] for t in tasks]
        task_values = [t["value"] for t in tasks]
        task_delay_tolerances = [t["delay_tolerance"] for t in tasks]
        task_decay_factors = [t["decay_factor"] for t in tasks]

        # Create padded observation directly
        padded_observation = self._create_padded_observation(
            task_data_sizes,
            task_values,
            task_delay_tolerances,
            task_decay_factors,
            user_rates,
            assistor_rates,
            assistor_resources,
            len(users_data),
            len(assistors_data),
        )

        # Constants for this episode
        constants = {
            "num_users": len(users_data),
            "num_assistors": len(assistors_data),
        }

        # Essential raw data for calculations
        essential_raw = {
            "assistor_resources": assistor_resources,
            "user_transmission_rates": user_rates,
            "assistor_transmission_rates": assistor_rates,
            "task_data_sizes": task_data_sizes,
            "task_values": task_values,
            "task_delay_tolerances": task_delay_tolerances,
            "task_decay_factors": task_decay_factors,
        }

        return {
            "padded_observation": padded_observation,
            "constants": constants,
            "essential_raw": essential_raw,
        }

    def _create_padded_observation(
        self,
        task_data_sizes,
        task_values,
        task_delay_tolerances,
        task_decay_factors,
        user_rates,
        assistor_rates,
        assistor_resources,
        num_users,
        num_assistors,
    ):
        """Create padded observation with feature-wise padding"""
        # Normalize data
        normalized_task_data_sizes = DataGenerationUtils.normalize_list(
            task_data_sizes, DATA_SIZE_RANGE
        )
        normalized_task_values = DataGenerationUtils.normalize_list(
            task_values, TASK_VALUE_RANGE
        )
        normalized_task_delay_tolerances = DataGenerationUtils.normalize_list(
            task_delay_tolerances, DELAY_TOLERANCE_RANGE
        )
        normalized_task_decay_factors = DataGenerationUtils.normalize_list(
            task_decay_factors, TASK_VALUE_DECAY_FACTOR_RANGE
        )
        normalized_user_rates = DataGenerationUtils.normalize_transmission_rates(
            user_rates
        )
        normalized_assistor_rates = DataGenerationUtils.normalize_transmission_rates(
            assistor_rates
        )
        normalized_assistor_resources = DataGenerationUtils.normalize_list(
            assistor_resources, ASSISTED_VEHICLE_COMPUTATION_RESOURCE_RANGE
        )

        # Pad each feature group to max length
        observation_parts = []

        # 1. Task data sizes (pad to max_users)
        padded_data_sizes = self._pad_feature_group(
            normalized_task_data_sizes, self.max_users
        )
        observation_parts.extend(padded_data_sizes)

        # 2. Task values (pad to max_users)
        padded_values = self._pad_feature_group(normalized_task_values, self.max_users)
        observation_parts.extend(padded_values)

        # 3. Task delay tolerances (pad to max_users)
        padded_delays = self._pad_feature_group(
            normalized_task_delay_tolerances, self.max_users
        )
        observation_parts.extend(padded_delays)

        # 4. Task decay factors (pad to max_users)
        padded_decays = self._pad_feature_group(
            normalized_task_decay_factors, self.max_users
        )
        observation_parts.extend(padded_decays)

        # 5. User transmission rates (pad to max_users)
        padded_user_rates = self._pad_feature_group(
            normalized_user_rates, self.max_users
        )
        observation_parts.extend(padded_user_rates)

        # 6. Assistor transmission rates (pad to max_assistors)
        padded_assistor_rates = self._pad_feature_group(
            normalized_assistor_rates, self.max_assistors
        )
        observation_parts.extend(padded_assistor_rates)

        # 7. Assistor computation resources (pad to max_assistors)
        padded_assistor_resources = self._pad_feature_group(
            normalized_assistor_resources, self.max_assistors
        )
        observation_parts.extend(padded_assistor_resources)

        # Convert to numpy array
        return np.array(observation_parts, dtype=np.float32)

    def _pad_feature_group(self, feature_list, max_length):
        """Pad a feature group to max length with zeros"""
        if len(feature_list) >= max_length:
            return feature_list[:max_length]

        padded = feature_list + [0.0] * (max_length - len(feature_list))
        return padded

    def validate_episode_feasibility(self, episode):
        """Validate that all tasks in episode are feasible"""
        raw = episode["essential_raw"]
        feasible_count = 0

        for i in range(len(raw["task_data_sizes"])):
            transmission_time = calculate_transmission_time(
                raw["task_data_sizes"][i], raw["user_transmission_rates"][i]
            )
            if transmission_time <= raw["task_delay_tolerances"][i]:
                feasible_count += 1

        return feasible_count, len(raw["task_data_sizes"])

    def get_config_info(self):
        """Get current configuration information"""
        return {
            "users_range": self.config["users_range"],
            "assistors_range": self.config["assistors_range"],
            "task_variance": self.config["task_variance"],
            "resource_variance": self.config["resource_variance"],
            "distance_range": self.config["distance_range"],
        }


# Example usage and testing
def test_data_manager():
    """Test the data manager with feature-wise padding"""

    # Create data config for early curriculum stage
    stage1_config: DataConfig = {
        "users_range": (3, 5),
        "assistors_range": (2, 3),
        "task_variance": 0.1,
        "resource_variance": 0.1,
        "distance_range": (50, 150),
    }

    # Initialize data manager (no max_observation_dim needed)
    data_manager = DataManager(stage1_config)

    print(f"Max users from parameters: {data_manager.max_users}")
    print(f"Max assistors from parameters: {data_manager.max_assistors}")

    # Calculate expected observation dimension
    expected_obs_dim = data_manager.max_users * 5 + data_manager.max_assistors * 2
    print(f"Expected observation dimension: {expected_obs_dim}")

    # Generate episode with padded observation
    episode = data_manager.generate_episode()
    print(
        f"\nGenerated episode with {episode['constants']['num_users']} users "
        f"and {episode['constants']['num_assistors']} assistors"
    )

    # Check padded observation
    padded_obs = episode["padded_observation"]
    print(f"Padded observation shape: {padded_obs.shape}")

    # Show feature group structure
    num_users = episode["constants"]["num_users"]
    num_assistors = episode["constants"]["num_assistors"]

    print("\n7 Feature Groups (actual vs padded):")
    print(f"1. Task data sizes: {num_users} → {data_manager.max_users}")
    print(f"2. Task values: {num_users} → {data_manager.max_users}")
    print(f"3. Task delay tolerances: {num_users} → {data_manager.max_users}")
    print(f"4. Task decay factors: {num_users} → {data_manager.max_users}")
    print(f"5. User transmission rates: {num_users} → {data_manager.max_users}")
    print(
        f"6. Assistor transmission rates: {num_assistors} → {data_manager.max_assistors}"
    )
    print(
        f"7. Assistor computation resources: {num_assistors} → {data_manager.max_assistors}"
    )

    # Show padding positions
    pos = 0
    print("\nFeature positions in observation:")
    print(f"Task data sizes: {pos} - {pos + data_manager.max_users - 1}")
    pos += data_manager.max_users
    print(f"Task values: {pos} - {pos + data_manager.max_users - 1}")
    pos += data_manager.max_users
    print(f"Task delays: {pos} - {pos + data_manager.max_users - 1}")
    pos += data_manager.max_users
    print(f"Task decays: {pos} - {pos + data_manager.max_users - 1}")
    pos += data_manager.max_users
    print(f"User rates: {pos} - {pos + data_manager.max_users - 1}")
    pos += data_manager.max_users
    print(f"Assistor rates: {pos} - {pos + data_manager.max_assistors - 1}")
    pos += data_manager.max_assistors
    print(f"Assistor resources: {pos} - {pos + data_manager.max_assistors - 1}")

    # Test feasibility
    feasible, total = data_manager.validate_episode_feasibility(episode)
    print(f"\nEpisode feasibility: {feasible}/{total} tasks are feasible")

    # Test config update
    stage2_config: DataConfig = {
        "users_range": (3, 7),
        "assistors_range": (2, 4),
        "task_variance": 0.2,
        "resource_variance": 0.2,
        "distance_range": (30, 200),
    }

    data_manager.update_config(stage2_config)
    print("\nUpdated config to stage 2")

    # Generate episode with new config
    episode2 = data_manager.generate_episode()
    print(
        f"New episode with {episode2['constants']['num_users']} users "
        f"and {episode2['constants']['num_assistors']} assistors"
    )
    print(f"Observation shape remains: {episode2['padded_observation'].shape}")

