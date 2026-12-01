"""Pointwise Small-to-Base sensory mapping shared by all registered objects."""
from torch import nn


class SensoryTranslator(nn.Conv2d):
    def __init__(self):
        super().__init__(256, 256, kernel_size=1, bias=True)

    def translate_state(self, memory):
        for obj, hidden in memory.sensory.items():
            memory.sensory[obj] = self(hidden)
