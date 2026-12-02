import unittest

import numpy as np

from pytagi import cuda
from pytagi.nn import LSTM, Sequential


class TestGateVariance(unittest.TestCase):
    def check_gate_variance(self, device):
        model = Sequential(LSTM(1, 1, last_timestep=False, seq_len=2))
        model.to_device(device)
        x = np.zeros((1, 2, 1), dtype=np.float32)
        model(x, x)
        name, = model.state_dict()
        # Only the candidate and output gate biases have uncertainty.
        # At zero, their activation means are 0 and 1/2, respectively.
        weights = np.zeros(8, dtype=np.float32)
        biases = np.zeros(4, dtype=np.float32)
        for bias_variance in (0.1, 100.0):
            vb = np.array([0, 0, bias_variance, bias_variance], dtype=np.float32)
            model.load_state_dict({name: (weights, weights, biases, vb)})
            model.reset_lstm_states()
            _, variance = model(x, x)
            candidate_variance = min(bias_variance, 1.0)
            output_gate_variance = min(bias_variance / 16, 0.25)
            expected = 0.25 * candidate_variance * (0.25 + output_gate_variance)
            self.assertAlmostEqual(np.ravel(variance)[0], expected, places=6)

    def test_cpu(self):
        self.check_gate_variance('cpu')

    def test_cuda(self):
        try:
            available = cuda.is_available()
        except RuntimeError as exc:
            if 'no CUDA-capable device' not in str(exc):
                raise
            available = False
        if not available:
            self.skipTest('CUDA required')
        self.check_gate_variance('cuda')
