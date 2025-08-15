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
