"""
Refactored Curriculum Learning Manager with Protocol-based Interfaces
"""

from typing import Protocol
from dataclasses import dataclass
from enum import Enum


class CurriculumStage(Enum):
    """8 curriculum stages enumeration"""

    FOUNDATION = 1
    TIME_AWARE = 2
    CONSTRAINT_STRONG = 3
    WELFARE_INTRO = 4
    COMPLEXITY_UP = 5
    SCALE_UP = 6
    NEAR_TARGET = 7
    FINAL_TARGET = 8


@dataclass
class StageConfig:
    """Complete configuration for a single curriculum stage"""

    stage_id: int
    name: str
    target_episodes: int
    users_range: tuple[int, int]
    assistors_range: tuple[int, int]
    task_variance: float
    resource_variance: float
    distance_range: tuple[int, int]
    target_violation_rate: float
    target_task_completion_rate: float


# =============================================================================
# Role-Specific Configuration TypedDicts
# =============================================================================


class DataConfig(dict):
    """Configuration for data manager"""

    users_range: tuple[int, int]
    assistors_range: tuple[int, int]
    task_variance: float
    resource_variance: float
    distance_range: tuple[int, int]


class PenaltyConfig(dict):
    """Configuration for constraint manager"""

    location_penalty: float
    resource_penalty: float
    time_penalty: float
    welfare_penalty: float


class MetricsConfig(dict):
    """Configuration for metrics manager"""

    target_violation_rate: float
    target_task_completion_rate: float


# =============================================================================
# Protocol Interfaces
# =============================================================================


class ConfigObserver(Protocol):
    """Protocol for receiving role-specific configurations"""

    def on_config_changed(self, config: dict[str, any], role: str) -> None:
        """Handle configuration update for specific role"""
        ...


class ConfigPublisher(Protocol):
    """Protocol for publishing configuration updates"""

    def register_config_observer(self, observer: ConfigObserver, role: str) -> None:
        """Register a configuration observer for specific role"""
        ...

    def notify_config_observers(self) -> None:
        """Notify all configuration observers"""
        ...


# =============================================================================
# Curriculum Manager Implementation
# =============================================================================


class CurriculumManager:
    """Concise Curriculum Learning Manager"""

    STAGES = {
        CurriculumStage.FOUNDATION: StageConfig(
            stage_id=1,
            name="Foundation",
            target_episodes=1000,
            users_range=(3, 5),
            assistors_range=(2, 3),
            task_variance=0.1,
            resource_variance=0.1,
            distance_range=(50, 150),
            target_violation_rate=0.10,
            target_task_completion_rate=0.90,
        ),
        CurriculumStage.TIME_AWARE: StageConfig(
            stage_id=2,
            name="TimeAware",
            target_episodes=1200,
            users_range=(3, 7),
            assistors_range=(2, 4),
            task_variance=0.2,
            resource_variance=0.2,
            distance_range=(30, 200),
            target_violation_rate=0.085,
            target_task_completion_rate=0.85,
        ),
        CurriculumStage.CONSTRAINT_STRONG: StageConfig(
            stage_id=3,
            name="ConstraintStrong",
            target_episodes=1400,
            users_range=(3, 10),
            assistors_range=(2, 5),
            # 其他参数
            task_variance=0.3,
            resource_variance=0.3,
            distance_range=(20, 250),
            target_violation_rate=0.07,
            target_task_completion_rate=0.80,
        ),
        CurriculumStage.WELFARE_INTRO: StageConfig(
            stage_id=4,
            name="WelfareIntro",
            target_episodes=1600,
            users_range=(3, 13),
            assistors_range=(2, 7),
            task_variance=0.4,
            resource_variance=0.4,
            distance_range=(10, 300),
            target_violation_rate=0.06,
            target_task_completion_rate=0.75,
        ),
        CurriculumStage.COMPLEXITY_UP: StageConfig(
            stage_id=5,
            name="ComplexityUp",
            target_episodes=1800,
            users_range=(3, 17),
            assistors_range=(2, 9),
            task_variance=0.6,
            resource_variance=0.6,
            distance_range=(5, 350),
            target_violation_rate=0.05,
            target_task_completion_rate=0.70,
        ),
        CurriculumStage.SCALE_UP: StageConfig(
            stage_id=6,
            name="ScaleUp",
            target_episodes=2000,
            users_range=(3, 25),
            assistors_range=(2, 12),
            task_variance=0.8,
            resource_variance=0.8,
            distance_range=(2, 400),
            target_violation_rate=0.045,
            target_task_completion_rate=0.65,
        ),
        CurriculumStage.NEAR_TARGET: StageConfig(
            stage_id=7,
            name="NearTarget",
            target_episodes=2000,
            users_range=(3, 35),
            assistors_range=(2, 16),
            task_variance=0.9,
            resource_variance=0.9,
            distance_range=(1, 450),
            target_violation_rate=0.04,
            target_task_completion_rate=0.61,
        ),
        CurriculumStage.FINAL_TARGET: StageConfig(
            stage_id=8,
            name="FinalTarget",
            target_episodes=1000,
            users_range=(3, 50),
            assistors_range=(2, 20),
            task_variance=1.0,
            resource_variance=1.0,
            distance_range=(0, 500),
            target_violation_rate=0.03,
            target_task_completion_rate=0.57,
        ),
    }

    def __init__(self, initial_stage: CurriculumStage = CurriculumStage.FOUNDATION):
        """Initialize curriculum manager"""
        self.current_stage = initial_stage
        self.registered_managers: dict[str, ConfigObserver] = {}

        print(
            f"Starting Stage {initial_stage.value}: {self.STAGES[initial_stage].name}"
        )

    # =============================================================================
    # MetricsObserver Interface Implementation
    # =============================================================================

    def on_advancement_notification(
        self,
    ) -> None:
        """Handle advancement notification - always advance when called"""
        old_stage = self.current_stage
        old_config = self.STAGES[old_stage]

        print(f"Completed Stage {old_stage.value}: {old_config.name}")

        # Advance stage
        if self.current_stage != CurriculumStage.FINAL_TARGET:
            self.current_stage = CurriculumStage(self.current_stage.value + 1)
            new_config = self.STAGES[self.current_stage]
            print(f"Starting Stage {self.current_stage.value}: {new_config.name}")
            self.notify_config_observers()

    # =============================================================================
    # ConfigPublisher Interface Implementation
    # =============================================================================

    def register_config_observer(self, observer: ConfigObserver, role: str) -> None:
        """Register configuration observer and immediately send config"""
        self.registered_managers[role] = observer
        config = self._create_role_config(self.get_current_stage_config(), role)
        observer.on_config_changed(config, role)

    def notify_config_observers(self) -> None:
        """Notify all registered managers with their role-specific configurations"""
        stage_config = self.get_current_stage_config()
        for role, manager in self.registered_managers.items():
            config = self._create_role_config(stage_config, role)
            manager.on_config_changed(config, role)

    # =============================================================================
    # Configuration Creation
    # =============================================================================

    def _create_role_config(
        self, stage_config: StageConfig, role: str
    ) -> dict[str, any]:
        """Create role-specific configuration from stage config"""

        if role == "data":
            return DataConfig(
                {
                    "users_range": stage_config.users_range,
                    "assistors_range": stage_config.assistors_range,
                    "task_variance": stage_config.task_variance,
                    "resource_variance": stage_config.resource_variance,
                    "distance_range": stage_config.distance_range,
                }
            )

        elif role == "penalty":
            return PenaltyConfig(
                {
                    "location": stage_config.location_penalty,
                    "resource": stage_config.resource_penalty,
                    "time": stage_config.time_penalty,
                    "welfare": stage_config.welfare_penalty,
                }
            )
        elif role == "metrics":
            return MetricsConfig(
                {
                    "target_violation_rate": stage_config.target_violation_rate,
                    "target_task_completion_rate": stage_config.target_task_completion_rate,
                    "stage_id": stage_config.stage_id,
                }
            )

        else:
            raise ValueError(f"Unknown role: {role}")

    # =============================================================================
    # Basic Properties and Data Access
    # =============================================================================

    def get_current_stage_config(self) -> StageConfig:
        """Get current stage configuration"""
        return self.STAGES[self.current_stage]

    def set_stage(self, stage: CurriculumStage) -> None:
        """Manually set curriculum stage"""
        self.current_stage = stage
        print(f"Set to Stage {stage.value}: {self.STAGES[stage].name}")
        self.notify_config_observers()
