from typing import TypedDict, Callable, Literal, Protocol, TypeAlias


class Task(TypedDict):
    dataSize: float
    complexity: float
    delayTolerance: float
    value: float
    decayFactor: float


class CommunicationVehicle(TypedDict):
    transmissionRate: float


class ComputationVehicle(CommunicationVehicle):
    computationResource: float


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
    transmissionRate: float
    updateCallback: Callable[[MotoristFeedback], None]


class TaskRequest(MotoristBaseSubmission):
    task: Task


class ApplicantDetail(MotoristBaseSubmission):
    computationResource: float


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
