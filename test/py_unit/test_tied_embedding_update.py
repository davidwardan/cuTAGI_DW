import os
import unittest

import numpy as np

from experiments.utils import forecast_with_embeddings, tied_embedding_deltas
from pytagi.nn import EvenExp, LSTM, Linear, OutputUpdater, Sequential


class TestTiedEmbeddingUpdate(unittest.TestCase):
    def test_scalar_gaussian_posterior(self):
        device = os.getenv("CUTAGI_TEST_DEVICE", "cpu")
        x = np.zeros((1, 2, 1), dtype=np.float32)
        prior = 0.1
        for weights in ([1, -1], [0, 1], [1, 1]):
            with self.subTest(weights=weights):
                net = Sequential(Linear(2, 1))
                if device == "cuda":
                    net.to_device(device)
                net.input_state_update = True
                net(x.reshape(1, 2))
                key, (w, v, b, vb) = next(iter(net.state_dict().items()))
                net.load_state_dict({key: (weights, np.zeros_like(v), np.zeros_like(b), np.zeros_like(vb))})
                if device == "cuda":
                    net.params_to_device()
                _, v, cov = forecast_with_embeddings(
                    net, x, np.full_like(x, prior), 1, flatten_window=True
                )
                slope = sum(weights)
                innovation = 1 + prior * slope**2
                np.testing.assert_allclose(v, prior * slope**2, atol=1e-7)
                for residual in (0, 1):
                    OutputUpdater(net.device).update(
                        output_states=net.output_z_buffer,
                        mu_obs=np.array([residual], dtype=np.float32),
                        var_obs=np.ones(1, dtype=np.float32),
                        delta_states=net.input_delta_z_buffer,
                    )
                    dm, dv = tied_embedding_deltas(cov, *net.get_output_deltas())
                    np.testing.assert_allclose(dm, prior * slope * residual / innovation, rtol=1e-6)
                    np.testing.assert_allclose(dv, -(prior * slope)**2 / innovation, rtol=1e-6)

    def test_heteroscedastic_output(self):
        device = os.getenv("CUTAGI_TEST_DEVICE", "cpu")
        net = Sequential(Linear(2, 2), EvenExp())
        if device == "cuda":
            net.to_device(device)
        net.input_state_update = True
        x = np.zeros((1, 2, 1), dtype=np.float32)
        net(x.reshape(1, 2))
        state = net.state_dict()
        key = next(k for k in state if "linear" in k.lower())
        w, v, b, vb = state[key]
        # First channel cancels, second adds. Softplus has slope 1/2 at zero.
        state[key] = ([1, -1, 1, 1], np.zeros_like(v), np.zeros_like(b), np.zeros_like(vb))
        net.load_state_dict(state)
        if device == "cuda":
            net.params_to_device()
        _, base_var = net(x.reshape(1, 2))
        _, variance, cov = forecast_with_embeddings(
            net, x, np.full_like(x, 0.1), 1, flatten_window=True
        )
        np.testing.assert_allclose(variance - base_var, [0, 0.1], atol=1e-6)
        np.testing.assert_allclose(cov.ravel(), [0, 0.2], atol=1e-6)
        OutputUpdater(net.device).update_heteros(
            output_states=net.output_z_buffer,
            mu_obs=np.array([2.0], dtype=np.float32),
            delta_states=net.input_delta_z_buffer,
        )
        mu, var = net.get_output_deltas()
        dm, dv = tied_embedding_deltas(cov, mu, var)
        self.assertTrue(np.isfinite([dm, dv]).all())
        self.assertNotEqual(dm.item(), 0)
        np.testing.assert_allclose(dm, 0.2 * mu[1])
        np.testing.assert_allclose(dv, 0.04 * var[1], rtol=1e-6)

    def test_two_step_lstm_cell_path(self):
        device = os.getenv("CUTAGI_TEST_DEVICE", "cpu")
        net = Sequential(LSTM(1, 1, last_timestep=True, seq_len=2), Linear(1, 1))
        if device == "cuda":
            net.to_device(device)
        net.input_state_update = True
        # More batch rows than timesteps also exercises the compact CUDA output.
        x = np.linspace(-0.2, 0.2, 128, dtype=np.float32).reshape(64, 2, 1)
        prior = np.zeros_like(x)
        net(x, prior)
        state = net.state_dict()
        for k, (w, v, b, vb) in state.items():
            w = np.zeros_like(w)
            # All recurrent weights are zero. Only the direct cell path can
            # carry the first input's influence into the second timestep.
            w[4 if "lstm" in k.lower() else 0] = 1
            state[k] = (w, np.full_like(v, 1e-7), np.zeros_like(b), np.full_like(vb, 1e-7))
        net.load_state_dict(state)
        if device == "cuda":
            net.params_to_device()
        c = 0.25 * np.tanh(x[:, 0, 0]) + 0.5 * np.tanh(x[:, 1, 0])
        np.testing.assert_allclose(net(x, prior)[0], 0.5 * np.tanh(c), atol=1e-6)
        slopes = []
        for t in range(2):
            dx = np.zeros_like(x)
            dx[:, t] = 0.001
            slopes.append((net(x + dx, prior)[0] - net(x - dx, prior)[0]) / 0.002)
        slopes = np.stack(slopes, axis=1)
        m, v, cov = forecast_with_embeddings(net, x, np.full_like(x, 0.1), 1)
        np.testing.assert_allclose(cov[:, 0, 0], 0.1 * slopes.sum(axis=1), rtol=1e-4)
        obs = m + 1
        obs[0] = np.nan
        OutputUpdater(net.device).update(
            output_states=net.output_z_buffer, mu_obs=obs, var_obs=np.ones_like(m),
            delta_states=net.input_delta_z_buffer,
        )
        dm, dv = tied_embedding_deltas(cov, *net.get_output_deltas())
        np.testing.assert_allclose(dm[1:, 0], cov[1:, 0, 0] / (1 + v[1:]), rtol=1e-5)
        np.testing.assert_allclose(dv[1:, 0], -cov[1:, 0, 0]**2 / (1 + v[1:]), rtol=1e-5)
        np.testing.assert_array_equal([dm[0, 0], dv[0, 0]], 0)
        net.backward()
        native, _ = net.get_input_states()
        np.testing.assert_allclose(native.reshape(-1, 2)[1:] * (1 + v[1:, None]), slopes[1:], rtol=2e-4)


    def test_cell_memory_updates_candidate_weight_and_bias(self):
        device = os.getenv("CUTAGI_TEST_DEVICE", "cpu")
        net = Sequential(LSTM(1, 1, last_timestep=True, seq_len=2), Linear(1, 1))
        if device == "cuda":
            net.to_device(device)
        # Only the first timestep sees a nonzero x, so the candidate weight's
        # entire update has to travel through the cell memory.
        x = np.array([[[1], [0]]], dtype=np.float32)
        net(x)
        state = net.state_dict()
        for k, (w, v, b, vb) in state.items():
            w = np.zeros_like(w)
            if "lstm" in k.lower():
                recurrent = k
            else:
                w[0] = 1
            state[k] = (w, np.full_like(v, 1e-6), np.zeros_like(b), np.full_like(vb, 1e-6))
        net.load_state_dict(state)
        if device == "cuda":
            net.params_to_device()
        mean, variance = net(x)
        OutputUpdater(device).update(
            output_states=net.output_z_buffer, mu_obs=mean + 1,
            var_obs=np.ones_like(mean), delta_states=net.input_delta_z_buffer,
        )
        net.backward()
        net.step()
        if device == "cuda":
            net.params_to_host()
        w, _, b, _ = net.state_dict()[recurrent]
        np.testing.assert_allclose(w[4], 0.125e-6 / (1 + variance[0]), rtol=1e-4)
        np.testing.assert_allclose(b[2], 0.375e-6 / (1 + variance[0]), rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
