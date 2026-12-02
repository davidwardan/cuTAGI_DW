import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.embedding_loader import EmbeddingLayer, MappedTimeSeriesEmbeddings
from experiments.utils import forecast_with_embeddings, tied_embedding_deltas
from pytagi.nn import Linear, OutputUpdater, Sequential


class TestEmbeddingEvidence(unittest.TestCase):
    def test_scalar_measurements_match_closed_form_across_batch_partitions(self):
        # Different slopes, noise levels and frequencies for each entity.
        # Each coordinate is measured independently in this model.
        rng = np.random.default_rng(37)
        ids = rng.choice(6, size=100, p=[.42, .25, .15, .10, .06, .02])
        slopes = rng.uniform(-2, 2, (len(ids), 3))
        noise_var = rng.uniform(.2, 1.8, slopes.shape)
        y = slopes * rng.normal(size=(6, 3))[ids] + rng.normal(size=slopes.shape) * np.sqrt(noise_var)
        mean = rng.normal(size=(6, 3)).astype(np.float32)
        var = rng.uniform(.1, 1, mean.shape).astype(np.float32)
        precision = 1. / var.astype(float)
        information = mean * precision
        np.add.at(precision, ids, slopes**2 / noise_var)
        np.add.at(information, ids, slopes * y / noise_var)
        for batch, deferred, reverse in ((100, False, False), (7, False, True),
                                          (1, False, False), (7, True, True)):
            with self.subTest(batch=batch, deferred=deferred, reverse=reverse):
                layer = EmbeddingLayer(6, 3)
                layer.mu[:], layer.var[:] = mean, var
                order = np.arange(len(ids))[::-1] if reverse else np.arange(len(ids))
                for start in range(0, len(ids), batch):
                    rows = order[start:start+batch]
                    mu, v = layer(ids[rows])
                    h = slopes[rows]
                    gain = v * h / (noise_var[rows] + v * h**2)
                    layer.update(ids[rows], gain * (y[rows] - h * mu), -gain * h * v,
                                 accumulate=deferred)
                if deferred:
                    np.testing.assert_array_equal(layer.mu, mean)
                    layer.apply_accumulated_updates()
                    layer.apply_accumulated_updates()
                np.testing.assert_allclose(layer.mu, information / precision, atol=4e-7)
                np.testing.assert_allclose(layer.var, 1. / precision, atol=1e-7)

    def test_mapped_ids_padding_and_deferred_message_after_immediate_update(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "map.csv"
            path.write_text("ts_id,category\n10,0\n11,0\n12,1\n")
            mapped = MappedTimeSeriesEmbeddings(str(path), {"category": 1})
        layer = mapped.embeddings["category"]
        layer.mu.fill(0)
        # Two groups produce messages against the same unit prior before flush.
        mapped.update(np.array([10, -1]), np.array([[.5], [np.nan]]),
                      np.array([[-.5], [np.nan]]), accumulate=True)
        mapped.update(np.array([11]), np.array([[1.5]]), np.array([[-.5]]))
        mapped.apply_accumulated_updates()
        np.testing.assert_allclose(layer.mu[:, 0], [4 / 3, 0])
        np.testing.assert_allclose(layer.var[:, 0], [1 / 3, 1])

    def test_singleton_damping_and_improper_approximate_messages(self):
        layer = EmbeddingLayer(3, 1)
        layer.mu.fill(0)
        layer.var.fill(.2)
        layer.update(np.array([1]), np.array([.4]), np.array([.4]), lr=.5)
        np.testing.assert_allclose(layer.mu[1], [.2])
        np.testing.assert_allclose(layer.var[1], [.4])
        # Positive variance deltas are possible in the learned-noise model.
        # Three such projected marginals have a nonnormalizable product here.
        layer.update(np.zeros(3, dtype=int), np.ones((3, 1)), np.full((3, 1), .4))
        np.testing.assert_array_equal(layer.mu[:, 0], np.array([3, .2, 0], dtype=np.float32))
        np.testing.assert_array_equal(layer.var[:, 0], np.array([1, .4, .2], dtype=np.float32))

    def test_native_observations_reuse_a_shared_id(self):
        device = os.environ.get("CUTAGI_TEST_DEVICE", "cpu")
        net = Sequential(Linear(2, 1))
        if device == "cuda":
            net.to_device(device)
        net.input_state_update = True
        layer = EmbeddingLayer(1, 1)
        layer.mu.fill(0)
        ids = np.array([0, 0, 0])
        x = np.zeros((len(ids), 2, 1), dtype=np.float32)
        net(x.reshape(len(ids), 2))
        key, (w, v, b, vb) = next(iter(net.state_dict().items()))
        net.load_state_dict({key: ([.5, .5], np.zeros_like(v), np.zeros_like(b), np.zeros_like(vb))})
        if device == "cuda":
            net.params_to_device()
        _, _, cov = forecast_with_embeddings(net, x, np.ones_like(x), 1, flatten_window=True)
        OutputUpdater(device).update(
            output_states=net.output_z_buffer, mu_obs=np.array([1, 3, np.nan], dtype=np.float32),
            var_obs=np.ones(3, dtype=np.float32), delta_states=net.input_delta_z_buffer,
        )
        layer.update(ids, *tied_embedding_deltas(cov, *net.get_output_deltas()))
        np.testing.assert_allclose(layer.mu, [[4 / 3]])
        np.testing.assert_allclose(layer.var, [[1 / 3]])


if __name__ == "__main__":
    unittest.main()
