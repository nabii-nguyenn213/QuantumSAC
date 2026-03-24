import numpy as np
import torch 
import torch.optim as optim
from agents.BaseQSAC import QSACAgent

class FullQSACAgent(QSACAgent): 
    def __init__(self, config): 
        super().__init__(config)
