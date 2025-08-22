import random
import math
import cmath
import uuid
from .parameters import SEED

random.seed(SEED)


def seeded_random() -> float:
    return random.random()


def seeded_random_uuid() -> str:
    return str(uuid.UUID(int=random.getrandbits(128)))


def generate_rayleigh_distributed_small_scale_fading() -> complex:
    u1 = random.random()
    u2 = random.random()
    while u1 == 0:
        u1 = random.random()
    while u2 == 0:
        u2 = random.random()

    r = math.sqrt(-2.0 * math.log(u1))
    theta = 2.0 * math.pi * u2
    return cmath.rect(r, theta)


def random_between(is_fixed: bool, min_val: float, max_val: float) -> float:
    if not math.isfinite(min_val):
        raise ValueError(f"Cannot generate random number: min_val cannot be {min_val}")
    if not math.isfinite(max_val):
        raise ValueError(f"Cannot generate random number: max_val cannot be {max_val}")
    if max_val < min_val:
        raise ValueError(
            f"Cannot generate random number: max_val must be >= min_val: "
            f"max_val={max_val}, min_val={min_val}"
        )
    if min_val == max_val:
        return min_val

    rand_func = seeded_random if is_fixed else random.random
    return min_val + rand_func() * (max_val - min_val)

