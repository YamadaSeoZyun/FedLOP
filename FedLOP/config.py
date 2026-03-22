# config.py
import torch
import numpy as np

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLIENTS = 20
ROUNDS = 2000
LOCAL_EPOCHS = 1
BATCH_SIZE = 10
ALPHA = 0.1

PSO_PARTICLES = 10
PSO_ITERATIONS = 20

PSO_SWARM_SIZE = 8
PSO_MAXITER = 8

LAMBDA_PENALTY = 0.1

AGG_WEIGHT_ACC = 0.5
AGG_WEIGHT_VAR = 0.5
VARIANCE_NORM_FACTOR = 100.0
