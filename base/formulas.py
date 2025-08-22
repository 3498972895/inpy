"""
Physical and utility calculation formulas for VEC system
All functions are organized as standalone functions without class structure
"""

import math
from .generators import generate_rayleigh_distributed_small_scale_fading


# ============================================================================
# Channel and Communication Formulas
# ============================================================================


def calculate_channel_gain(distance, path_loss_exponent):
    """
    Calculate channel gain considering path loss and fading

    Args:
        distance: Distance between transmitter and receiver
        path_loss_exponent: Path loss exponent

    Returns:
        channel_gain: Complex channel gain value
    """
    fading = generate_rayleigh_distributed_small_scale_fading()
    denominator = distance ** (path_loss_exponent / 2)
    return fading / denominator


def calculate_interference(channel_gains, current_channel_gain, allocated_power):
    """
    Calculate interference from other transmissions

    Args:
        channel_gains: List of all channel gains
        current_channel_gain: Current channel gain
        allocated_power: Allocated transmission power

    Returns:
        interference: Total interference value
    """
    interference = 0.0
    current_magnitude = abs(current_channel_gain)

    for channel_gain in channel_gains:
        if channel_gain == current_channel_gain:
            continue

        chan_magnitude = abs(channel_gain)

        if chan_magnitude < current_magnitude:
            interference += (chan_magnitude**2) * allocated_power

    return interference


def calculate_sinr(channel_gain, allocated_power, interference, noise):
    """
    Calculate Signal-to-Interference-plus-Noise Ratio

    Args:
        channel_gain: Channel gain (complex)
        allocated_power: Allocated transmission power
        interference: Total interference
        noise: White Gaussian noise

    Returns:
        sinr: SINR value
    """
    magnitude = abs(channel_gain)
    numerator = (magnitude**2) * allocated_power
    denominator = interference + noise

    if denominator <= 0:
        return 1e9

    return numerator / denominator


def calculate_transmission_rate(bandwidth, sinr):
    """
    Calculate transmission rate using Shannon capacity formula

    Args:
        bandwidth: Channel bandwidth (Hz)
        sinr: Signal-to-Interference-plus-Noise Ratio

    Returns:
        rate: Transmission rate (bits/second)
    """
    if sinr <= 0:
        return 0
    return bandwidth * math.log2(1 + sinr)


# ============================================================================
# Time Calculation Formulas
# ============================================================================


def calculate_transmission_time(data_size, transmission_rate):
    """
    Calculate time needed for data transmission

    Args:
        data_size: Size of data to transmit (bits)
        transmission_rate: Transmission rate (bits/second)

    Returns:
        time: Transmission time (seconds)
    """
    if transmission_rate <= 0:
        return 1e9
    return data_size / transmission_rate


def calculate_execution_time(data_size, complexity, computation_resource):
    """
    Calculate task execution time

    Args:
        data_size: Task data size (bits)
        complexity: Task complexity (CPU cycles per bit)
        computation_resource: Allocated computational resource (CPU cycles/second)

    Returns:
        time: Execution time (seconds)
    """
    if computation_resource <= 0:
        # Return a very large but finite execution time
        # This represents "task never completes in practical time"
        return 1e9  # ~31.7 years - effectively infinite for our purposes

    return (data_size * complexity) / computation_resource


# ============================================================================
# Energy and Cost Formulas
# ============================================================================


def calculate_transmission_energy(transmission_power, transmission_time):
    """
    Calculate energy consumption for transmission

    Args:
        transmission_power: Transmission power (watts)
        transmission_time: Transmission duration (seconds)

    Returns:
        energy: Energy consumption (joules)
    """
    return transmission_power * transmission_time


def calculate_execution_energy(
    power_factor, computation_resource, data_size, complexity
):
    """
    Calculate energy consumption for task execution

    Args:
        power_factor: Power consumption factor
        computation_resource: Computational resource (CPU cycles/second)
        data_size: Task data size (bits)
        complexity: Task complexity (CPU cycles per bit)

    Returns:
        energy: Execution energy consumption (joules)
    """
    return power_factor * (computation_resource**2) * data_size * complexity


def calculate_energy_cost(electricity_price, energy_consumption):
    """
    Calculate monetary cost of energy consumption

    Args:
        electricity_price: Unit price of electricity
        energy_consumption: Energy consumption (joules)

    Returns:
        cost: Monetary cost
    """
    return electricity_price * energy_consumption


def calculate_transmission_cost(
    data_size, transmission_rate, transmission_power, electricity_price
):
    """
    Calculate total cost for data transmission

    Args:
        data_size: Size of data to transmit
        transmission_rate: Transmission rate
        transmission_power: Transmission power
        electricity_price: Unit price of electricity

    Returns:
        cost: Total transmission cost
    """
    transmission_time = calculate_transmission_time(data_size, transmission_rate)
    energy_consumption = calculate_transmission_energy(
        transmission_power, transmission_time
    )
    return calculate_energy_cost(electricity_price, energy_consumption)


def calculate_execution_cost(
    data_size, complexity, computation_resource, power_factor, electricity_price
):
    """
    Calculate total cost for task execution

    Args:
        data_size: Task data size
        complexity: Task complexity
        computation_resource: Computational resource
        power_factor: Power consumption factor
        electricity_price: Unit price of electricity

    Returns:
        cost: Total execution cost
    """
    energy_consumption = calculate_execution_energy(
        power_factor, computation_resource, data_size, complexity
    )
    return calculate_energy_cost(electricity_price, energy_consumption)


# ============================================================================
# Utility Formulas
# ============================================================================


def calculate_user_utility(task_value, total_time, deadline, decay_factor, total_cost):
    """
    Calculate utility for user vehicle

    Args:
        task_value: Value of the task
        total_time: Total completion time
        deadline: Task deadline
        decay_factor: Value decay factor
        total_cost: Total cost

    Returns:
        utility: User utility value
    """
    deadline_met = 1 if total_time <= deadline else 0
    return task_value * deadline_met - total_cost - decay_factor * total_time


def calculate_server_utility(
    task_revenues,
    local_execution_costs,
    outsourcing_costs,
    task_execution_flags,
    local_execution_flags,
    outsourcing_flags,
):
    """
    Calculate utility for edge server

    Args:
        task_revenues: Revenue from each task
        local_execution_costs: Cost for local execution
        outsourcing_costs: Cost for outsourcing tasks
        task_execution_flags: Which tasks are executed
        local_execution_flags: Which tasks executed locally
        outsourcing_flags: Which tasks outsourced

    Returns:
        utility: Server utility value
    """
    total_revenue = sum(
        revenue * executed
        for revenue, executed in zip(task_revenues, task_execution_flags)
    )

    total_local_cost = sum(
        cost * local
        for cost, local in zip(local_execution_costs, local_execution_flags)
    )

    total_outsourcing_cost = sum(
        cost * outsourced
        for cost, outsourced in zip(outsourcing_costs, outsourcing_flags)
    )

    return total_revenue - total_local_cost - total_outsourcing_cost


def calculate_assistor_utility(
    received_payments, execution_costs, task_assignment_flags
):
    """
    Calculate utility for assistor vehicle

    Args:
        received_payments: Payments received for tasks
        execution_costs: Costs for executing tasks
        task_assignment_flags: Which tasks assigned to this assistor

    Returns:
        utility: Assistor utility value
    """
    total_revenue = sum(
        payment * assigned
        for payment, assigned in zip(received_payments, task_assignment_flags)
    )

    total_cost = sum(
        cost * assigned
        for cost, assigned in zip(execution_costs, task_assignment_flags)
    )

    return total_revenue - total_cost


# ============================================================================
# Social Welfare Formulas
# ============================================================================


def calculate_task_welfare(
    task_value,
    total_time,
    deadline,
    decay_factor,
    total_transmission_cost,
    execution_cost,
):
    """
    Calculate social welfare for a single task

    Args:
        task_value: Value of the task
        total_time: Total completion time
        deadline: Task deadline
        decay_factor: Value decay factor
        total_transmission_cost: Total transmission cost
        execution_cost: Execution cost

    Returns:
        welfare: Task social welfare value
    """
    deadline_met = 1.0 if total_time <= deadline else 0.0
    total_energy_costs = total_transmission_cost + execution_cost

    return task_value * deadline_met - total_energy_costs - decay_factor * total_time


def calculate_social_welfare(task_welfares):
    """
    Calculate total system social welfare
    Formula 19: P1: max ∑(i=1 to I) xi * Wi
    Since xi (execution decision) is already baked into Wi calculation,
    we just sum all task social welfares directly

    Args:
        task_welfares: List of individual task welfare values

    Returns:
        total_welfare: Total social welfare
    """
    return sum(task_welfares)
