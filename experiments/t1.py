from .utils import generate_motorist
from ..base import parameters

n = 50
users = generate_motorist(n, parameters.SERVER_TRANSMITION_POWER, "ASSISTOR")

for user in users:
    print(user)
