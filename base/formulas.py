import math
from .generators import generate_rayleigh_distributed_small_scale_fading


def compute_channel_gain(distance: float, path_loss_exponent: float) -> complex:
    fading = generate_rayleigh_distributed_small_scale_fading()
    denominator = distance ** (path_loss_exponent / 2)
    return fading / denominator


def compute_interference(
    channel_gains: list[complex],
    current_channel_gain: complex,
    allocated_transmission_power: float,
) -> float:
    interference = 0.0
    current_magnitude = abs(current_channel_gain)

    for channel_gain in channel_gains:
        if channel_gain == current_channel_gain:
            continue

        chan_magnitude = abs(channel_gain)

        if chan_magnitude < current_magnitude:
            interference += (chan_magnitude**2) * allocated_transmission_power

    return interference


def compute_sinr(
    channel_gain: complex,
    allocated_transmission_power: float,
    interference: float,
    white_gaussian_noise: float,
) -> float:
    magnitude = abs(channel_gain)
    numerator = (magnitude**2) * allocated_transmission_power
    denominator = interference + white_gaussian_noise
    return numerator / denominator


def compute_transmission_rate(bandwidth: float, sinr: float) -> float:
    return bandwidth * math.log2(1 + sinr)


def compute_task_execution_duration(
    data_size: int, complexity: int, computation_resource: int
) -> float:
    return (data_size * complexity) / computation_resource


def compute_task_execution_energy_consumption(
    power_consumption_factor: int,
    computation_resource: int,
    data_size: int,
    complexity: int,
) -> float:
    return power_consumption_factor * (computation_resource**2) * data_size * complexity


def compute_energy_cost(
    electricity_unit_price: float, energy_consumption: float
) -> float:
    return electricity_unit_price * energy_consumption


def compute_task_transmission_duration(data_size: int, transmission_rate: int) -> float:
    return data_size / transmission_rate


def compute_task_transmission_energy_consumption(
    allocated_transmission_power: int, transmission_duration: float
) -> float:
    return allocated_transmission_power * transmission_duration
