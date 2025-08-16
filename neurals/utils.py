import random
import os
import pickle
import time
from typing import Literal, overload, cast
from ..base.entities import User, Assistor
from ..base.generators import random_between, seeded_random_uuid
from ..base.types import Task, MotoristType
from ..base.parameters import (
    BANDWIDTH,
    DISTANCE_RANGE,
    DATA_SIZE_RANGE,
    TASK_COMPLEXITY,
    TASK_VALUE_RANGE,
    PATH_LOSS_EXPONENT,
    WHITE_GAUSSIAN_NOISE,
    DELAY_TOLERANCE_RANGE,
    TASK_VALUE_DECAY_FACTOR_RANGE,
    ASSISTED_VEHICLE_COMPUTATION_RESOURCE_RANGE,
    SERVER_COMPUTATION_RESOURCE,
    SERVER_TRANSMITION_POWER,
    USER_NUM,
    ASSISTOR_NUM,
)
from ..base.formulas import (
    compute_channel_gain,
    compute_interference,
    compute_sinr,
    compute_transmission_rate,
)


@overload
def generate_motorist(
    n: int, server_transmission_power: float, motorist_type: Literal["USER"]
) -> list[User]:
    pass


@overload
def generate_motorist(
    n: int, server_transmission_power: float, motorist_type: Literal["ASSISTOR"]
) -> list[Assistor]:
    pass


def generate_motorist(
    n: int,
    server_transmission_power: float,
    motorist_type: MotoristType,
    isRandom: bool,
) -> list[User] | list[Assistor]:
    motorist_avg_transmission_power = server_transmission_power / n
    distances: list[float] = []
    channel_gains: list[float] = []
    transmission_rates: list[float] = []
    motorist_ids: list[str] = []
    result: list[User] | list[Assistor] = []

    if motorist_type == "USER":
        result: cast(list[User], [])
    elif motorist_type == "ASSISTOR":
        result: cast(list[Assistor], [])

    motorist_num = 0

    for _ in range(n):
        distance = random_between(isRandom, *DISTANCE_RANGE)
        channel_gain = compute_channel_gain(distance, PATH_LOSS_EXPONENT)
        distances.append(distance)
        channel_gains.append(channel_gain)

    for i in range(n):
        interference = compute_interference(
            channel_gains, channel_gains[i], motorist_avg_transmission_power
        )
        sinr = compute_sinr(
            channel_gains[i],
            motorist_avg_transmission_power,
            interference,
            WHITE_GAUSSIAN_NOISE,
        )
        transmission_rate = compute_transmission_rate(BANDWIDTH, sinr)
        motorist_id = seeded_random_uuid()
        transmission_rates.append(transmission_rate)
        motorist_ids.append(motorist_id)

    if motorist_type == "USER":
        while motorist_num < n:
            data_size = random_between(isRandom, *DATA_SIZE_RANGE)
            delay_tolerance = random_between(isRandom, *DELAY_TOLERANCE_RANGE)
            value = random_between(isRandom, *TASK_VALUE_RANGE)
            decay_factor = random_between(isRandom, *TASK_VALUE_DECAY_FACTOR_RANGE)

            task: Task = {
                "data_size": data_size,
                "complexity": TASK_COMPLEXITY,
                "delay_tolerance": delay_tolerance,
                "value": value,
                "decay_factor": decay_factor,
            }

            transmission_time = data_size / transmission_rates[motorist_num]
            if transmission_time <= delay_tolerance:
                user = User(
                    motorist_id=motorist_ids[motorist_num],
                    cv={"transmission_rate": transmission_rates[motorist_num]},
                    task=task,
                )
                result.append(user)
                motorist_num += 1
    else:
        while motorist_num < n:
            computation_resource = random_between(
                isRandom, *ASSISTED_VEHICLE_COMPUTATION_RESOURCE_RANGE
            )
            assistor = Assistor(
                motorist_id=motorist_ids[motorist_num],
                cv={
                    "computation_resource": computation_resource,
                    "transmission_rate": transmission_rates[motorist_num],
                },
            )
            result.append(assistor)
            motorist_num += 1

    return result


def generate_training_data(num_samples: int):
    training_data = []
    for i in range(num_samples):

        user_num = random.choice(USER_NUM)
        assistor_num = random.choice(ASSISTOR_NUM)

        users = generate_motorist(user_num, SERVER_TRANSMITION_POWER, "USER", False)
        tasks = [user.task for user in users]
        user_rates = [user.cv["transmission_rate"] for user in users]

        assistors = generate_motorist(
            assistor_num, SERVER_TRANSMITION_POWER, "ASSISTOR", False
        )
        assistor_resources = [
            assistor.cv["computation_resource"] for assistor in assistors
        ]
        assistor_rates = [assistor.cv["transmission_rate"] for assistor in assistors]

        all_transmission_rates = user_rates + assistor_rates

        server_computation_resource = SERVER_COMPUTATION_RESOURCE

        training_data.append(
            {
                "tasks": tasks,
                "all_transmission_rates": all_transmission_rates,
                "server_computation_resource": server_computation_resource,
                "assistor_resources": assistor_resources,
            }
        )

    return training_data


def save_training_data(data, file_name):

    current_utils_dir = os.path.dirname(os.path.abspath(__file__))

    save_data_dir = os.path.join(os.path.dirname(current_utils_dir), "data")

    os.makedirs(save_data_dir, exist_ok=True)

    save_path = os.path.join(save_data_dir, file_name)

    start_time = time.time()
    with open(save_path, "wb") as f:
        pickle.dump(data, f)
    end_time = time.time()

    print(f"complete! time cost: {end_time - start_time:.2f} s")
