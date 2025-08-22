"""
VEC Task Offloading Metrics Manager
Handles performance tracking and advancement decisions with automatic logging
"""

import json
import numpy as np
from datetime import datetime
from pathlib import Path
import os
from typing import Protocol


class StagePerformance(dict):
    """Stage performance type definition"""

    avg_welfare: float
    avg_task_ratio: float
    violation_ratio: float
    episodes_count: int


class EpisodeMetrics(dict):
    """Episode metrics type definition"""

    social_welfare: float
    task_ratio: float
    has_violation: int
    episode_number: int
    task_num: int
    assistor_num: int
    server_used_resource_ratio: float


class WindowResult(dict):
    """Evaluation window result type definition"""

    window_id: int
    stage: str
    stage_value: int
    episodes_count: int
    timestamp: str
    performance: StagePerformance
    advancement_criteria_met: bool
    advancement_decision: str


class MetricsObserver(Protocol):
    """Protocol for receiving advancement notifications from metrics manager"""

    def on_advancement_notification(self) -> None:
        """Handle advancement notification from metrics manager"""
        ...


class MetricsPublisher(Protocol):
    """Protocol for publishing advancement notifications"""

    def register_metrics_observer(self, observer: MetricsObserver) -> None:
        """Register a metrics observer"""
        ...

    def notify_metrics_observers(self) -> None:
        """Notify all metrics observers of advancement decision"""
        ...


class MetricsManager:
    """
    Metrics Manager for VEC Task Offloading

    Roles:
    - ConfigObserver: Receives stage configurations from curriculum manager
    - MetricsPublisher: Publishes advancement decisions to curriculum manager
    - Auto-logging: Saves evaluation window results to metrics.json
    """

    def __init__(self, evaluation_window: int = 400):
        """
        Initialize metrics manager

        Args:
            evaluation_window: Number of recent episodes to evaluate for advancement
        """
        self.evaluation_window = evaluation_window

        # Current stage configuration
        self.current_stage_config: dict[str, any] = {}

        # Episode tracking
        self.episode_metrics: list[EpisodeMetrics] = []
        self.episodes_in_current_stage = 0
        self.evaluation_windows_in_stage = 0

        # Window results history
        self.window_results: list[WindowResult] = []
        self.total_windows_completed = 0

        # Registered observers for advancement notifications
        self._metrics_observers: list[MetricsObserver] = []

        # Setup save path - 修正路径处理，确保在脚本同级目录创建data文件夹
        # 获取当前脚本所在目录
        current_dir = Path(os.path.dirname(os.path.abspath(__file__)))
        self.data_dir = current_dir / "data"
        self.data_dir.mkdir(exist_ok=True)  # 确保目录存在
        self.metrics_file = self.data_dir / "metrics.json"

    # =============================================================================
    # ConfigObserver Interface Implementation
    # =============================================================================

    def on_config_changed(self, config: dict[str, any], role: str) -> None:
        """Handle stage configuration update from curriculum manager"""
        self.current_stage_config = config
        self.episodes_in_current_stage = 0  # Reset episode count for new stage
        self.evaluation_windows_in_stage = 0  # Reset window count for new stage

    # =============================================================================
    # MetricsPublisher Interface Implementation
    # =============================================================================

    def register_metrics_observer(self, observer: MetricsObserver) -> None:
        """Register a metrics observer (curriculum manager)"""
        if observer not in self._metrics_observers:
            self._metrics_observers.append(observer)

    def notify_metrics_observers(self) -> None:
        """Notify all metrics observers of advancement decision"""
        for observer in self._metrics_observers:
            observer.on_advancement_notification()

    # =============================================================================
    # Core Metrics Functionality
    # =============================================================================

    def record_episode_result(self, episode_result: dict[str, any]) -> None:
        """
        Record episode result and check for advancement

        Args:
            episode_result: Dictionary containing episode outcomes
                - total_welfare: Social welfare achieved
                - executed_tasks: Number of executed tasks
                - total_tasks: Total number of tasks
                - constraint_violations: Number of constraint violations
                - task_num: Number of tasks in episode
                - assistor_num: Number of assistor vehicles
                - server_used_resource_ratio: Server resource utilization ratio
        """
        # Calculate and store episode metrics
        metrics = EpisodeMetrics(
            {
                "social_welfare": episode_result.get("total_welfare", 0.0),
                "task_ratio": episode_result.get("executed_tasks", 0)
                / max(episode_result.get("total_tasks", 1), 1),
                "has_violation": (
                    1 if episode_result.get("constraint_violations", 0) > 0 else 0
                ),
                "episode_number": len(self.episode_metrics) + 1,
                "task_num": episode_result.get("task_num", 0),
                "assistor_num": episode_result.get("assistor_num", 0),
                "server_used_resource_ratio": episode_result.get(
                    "server_used_resource_ratio", 0.0
                ),
            }
        )

        self.episode_metrics.append(metrics)
        self.episodes_in_current_stage += 1

        # Check advancement criteria only when we have enough episodes
        if (
            not self.current_stage_config
            or self.episodes_in_current_stage < self.evaluation_window
        ):
            return

        # Start evaluation window processing
        self.evaluation_windows_in_stage += 1
        self.total_windows_completed += 1

        # Calculate current performance from recent episodes
        recent_episodes = self.episode_metrics[
            -min(self.evaluation_window, len(self.episode_metrics)) :
        ]
        performance = StagePerformance(
            {
                "avg_welfare": float(
                    np.mean([ep["social_welfare"] for ep in recent_episodes])
                ),
                "avg_task_ratio": float(
                    np.mean([ep["task_ratio"] for ep in recent_episodes])
                ),
                "violation_ratio": float(
                    np.mean([ep["has_violation"] for ep in recent_episodes])
                ),
                "episodes_count": len(recent_episodes),
            }
        )

        # Get target criteria from current stage config
        target_violation_rate = self.current_stage_config.get(
            "target_violation_rate", 0.1
        )
        target_completion_rate = self.current_stage_config.get(
            "target_task_completion_rate", 0.8
        )

        # Check all advancement criteria
        violation_criteria_met = performance["violation_ratio"] <= target_violation_rate
        completion_criteria_met = (
            performance["avg_task_ratio"] >= target_completion_rate
        )

        # Check performance stability (low variance)
        stability_met = False
        if len(recent_episodes) >= self.evaluation_window:
            violation_variance = np.var([ep["has_violation"] for ep in recent_episodes])
            task_ratio_variance = np.var([ep["task_ratio"] for ep in recent_episodes])
            stability_met = violation_variance < 0.05 and task_ratio_variance < 0.01

        # Final advancement decision
        advancement_criteria_met = (
            violation_criteria_met and completion_criteria_met and stability_met
        )

        # Create window result
        window_result = WindowResult(
            {
                "window_id": self.total_windows_completed,
                "stage_id": self.current_stage_config.get("stage_id", "Unknown"),
                "episodes_count": self.evaluation_window,
                "timestamp": datetime.now().isoformat(),
                "performance": performance,
                "advancement_criteria_met": advancement_criteria_met,
                "advancement_decision": (
                    "advance" if advancement_criteria_met else "continue"
                ),
            }
        )

        self.window_results.append(window_result)
        self._save_window_result(window_result)

        # Print evaluation status
        print(
            f"Stage Evaluation (Episode {self.episodes_in_current_stage}) window(round) times {self.evaluation_windows_in_stage}"
        )
        print(f"  Welfare: {performance['avg_welfare']:.2f}")
        print(
            f"  Task Ratio: {performance['avg_task_ratio']:.3f} (target: ≥{target_completion_rate:.3f})"
        )
        print(
            f"  Violation Ratio: {performance['violation_ratio']:.3f} (target: ≤{target_violation_rate:.3f})"
        )
        print(f"  Window ID: {self.total_windows_completed}")

        if advancement_criteria_met:
            print("  → Advancement criteria met - notifying curriculum manager")
            self.notify_metrics_observers()
        else:
            print("  → Continuing current stage")

    def _save_window_result(self, window_result: WindowResult) -> None:
        """
        将窗口结果保存到JSON文件

        Args:
            window_result: 要保存的窗口结果数据
        """
        try:
            # 读取现有数据
            if self.metrics_file.exists():
                with open(self.metrics_file, "r") as f:
                    data = json.load(f)
            else:
                data = []

            # 添加新结果
            data.append(window_result)

            # 写入文件
            with open(self.metrics_file, "w") as f:
                json.dump(data, f, indent=2, default=self._serialize_dict)

        except Exception as e:
            print(f"保存指标数据时出错: {str(e)}")

    def _serialize_dict(self, obj):
        """
        辅助JSON序列化函数，处理特殊类型

        Args:
            obj: 需要序列化的对象

        Returns:
            可序列化的对象表示
        """
        if isinstance(obj, (StagePerformance, EpisodeMetrics, WindowResult)):
            return dict(obj)
        return obj
