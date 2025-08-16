from .types import (
    Task,
    TaskRequest,
    UpdateCallback,
    ApplicantDetail,
    MotoristFeedback,
    ComputationVehicle,
    CommunicationVehicle,
    MotoristSubmissionWithMotoristId,
    MotoristSubmissionWithMotoristIdList,
)


class Gamer:

    def __init__(self):
        self.income: float = 0.0
        self.cost: float = 0.0

        self.utility: float = 0.0

    def update(self, income: float, cost: float, utility: float) -> None:
        self.income = income
        self.cost = cost
        self.utility = utility


class Motorist(Gamer):

    def __init__(self, motorist_id: str, cv: CommunicationVehicle):
        super().__init__()
        self.motorist_id = motorist_id
        self.cv = cv

    def create_update_callback(self) -> UpdateCallback:
        def callback(data: MotoristFeedback):
            self.update(data["income"], data["cost"], data["utility"])

        return callback


class User(Motorist):

    def __init__(self, motorist_id: str, cv: CommunicationVehicle, task: Task):
        super().__init__(motorist_id, cv)
        self.task = task

    def send_request(self) -> MotoristSubmissionWithMotoristId:
        request: TaskRequest = {
            "task": self.task,
            "transmission_rate": self.cv["transmission_rate"],
            "update_callback": self.create_update_callback,
        }

        return (self.motorist_id, request)

    def __repr__(self) -> str:
        return (
            f"User(id={self.motorist_id!r}, "
            f"task={self.task}, "
            f"income={self.income:.3f}, "
            f"cost={self.cost:.3f}, "
            f"utility={self.utility:.3f})"
        )


class Assistor(Motorist):

    def __init__(self, motorist_id: str, cv: ComputationVehicle):
        super().__init__(motorist_id, cv)

    def submit(self) -> MotoristSubmissionWithMotoristId:

        application_detail: ApplicantDetail = {
            "transmission_rate": self.cv["transmission_rate"],
            "computation_resource": self.cv["computation_resource"],
            "update_callback": self.create_update_callback,
        }

        return (self.motorist_id, application_detail)

    def __repr__(self) -> str:
        return (
            f"Assistor(id={self.motorist_id!r}, "
            f"cv={self.cv}, "
            f"income={self.income:.3f}, "
            f"cost={self.cost:.3f}, "
            f"utility={self.utility:.3f})"
        )


class Server(Gamer):

    def __init__(self, transmission_power: float, computation_resource: float):
        super().__init__()
        self.transmission_power = transmission_power
        self.computation_resource = computation_resource
        self.used_computation_resource = 0
        self.msl: MotoristSubmissionWithMotoristIdList = {}

    def receive(self, submission: MotoristSubmissionWithMotoristId) -> None:
        motorist_id, submission_data = submission
        self.msl[motorist_id] = submission_data

    def notify(self, motorist_id: str, feedback: MotoristFeedback) -> None:
        if motorist_id in self.msl:
            callback = self.msl[motorist_id]["updateCallback"]
            if callable(callback):
                callback(feedback)

    def __repr__(self) -> str:
        return (
            f"Server(tx_pow={self.transmission_power}, "
            f"cpu={self.computation_resource:.2e}, "
            f"msl_len={len(self.msl)}, "
            f"income={self.income:.3f}, "
            f"cost={self.cost:.3f}, "
            f"utility={self.utility:.3f})"
        )
