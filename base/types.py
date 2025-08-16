from typing import TypedDict, Callable, Literal, Protocol, TypeAlias


class Task(TypedDict):
    data_size: float
    complexity: float
    delay_tolerance: float
    value: float
    decay_factor: float


class CommunicationVehicle(TypedDict):
    transmission_rate: float


class ComputationVehicle(CommunicationVehicle):
    computation_resource: float


ExecutionLocation: TypeAlias = Literal["NOWHERE", "SERVER", "ASSISTOR"]
MotoristType: TypeAlias = Literal["USER", "ASSISTOR"]


class MotoristFeedback(TypedDict):
    income: float
    cost: float
    utility: float


class UpdateCallback(Protocol):
    def __call__(self, data: MotoristFeedback) -> None:
        pass


class MotoristBaseSubmission(TypedDict):
    transmission_rate: float
    update_callback: Callable[[MotoristFeedback], None]


class TaskRequest(MotoristBaseSubmission):
    task: Task


class ApplicantDetail(MotoristBaseSubmission):
    computation_resource: float


MotoristSubmission = TaskRequest | ApplicantDetail
MotoristSubmissionWithMotoristId = tuple[str, MotoristSubmission]
MotoristSubmissionWithMotoristIdList = dict[str, MotoristSubmission]


class Algorithm(Protocol):
    def __call__(
        self,
        msl: MotoristSubmissionWithMotoristIdList,
        server_computation_resource: float,
    ):
        pass
