import numpy as np

class DigitalTwin:
    def __init__(self):
        self.t = 0

    def generate(self):
        """
        Simulates motor temperature + vibration signals
        """
        temp = 0.05 * np.sin(self.t / 10) + np.random.normal(0, 0.01)
        vib = 0.03 * np.cos(self.t / 8) + np.random.normal(0, 0.01)

        self.t += 1

        return np.array([temp, vib])