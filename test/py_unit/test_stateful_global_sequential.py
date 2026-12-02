import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from experiments import stateful_global_sequential as experiment
from experiments.config import Config
from experiments.data_loader import BatchLoader
from experiments.utils import build_model, prepare_data
from pytagi import Normalizer


class TestStatefulGlobalSequential(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(directory.name)

    def make_config(self, lengths, series_ids, window_len, sequential=True):
        targets = {
            i: pd.Series(100 * i + np.arange(length))
            for i, length in enumerate(lengths)
        }
        dates = pd.date_range("2020-01-01", periods=max(lengths), freq="7D")
        pd.DataFrame(targets).to_csv("values.csv", index=False)
        pd.DataFrame({"date": dates}).to_csv("dates.csv", index=False)
        return Config(
            seed=17,
            data={
                "paths": {"x_full": "values.csv", "dates_full": "dates.csv"},
                "loader": {
                    "nb_ts": len(lengths),
                    "ts_to_use": series_ids,
                    "time_covariates": ["week_of_year", "month_of_year"],
                    "input_seq_len": window_len if sequential else window_len + 1,
                    "look_back_len": 1 if sequential else window_len,
                    "covariate_window_mode": "all_steps" if sequential else "last_step",
                    "carry_split_context": True,
                    "order_mode": "shuffled",
                    "batch_size": 4,
                    "split_train_ratio": 0.5,
                    "split_val_ratio": 0.2,
                },
            },
            model={
                "device": "cpu",
                "hidden_sizes": [3, 3],
                "sequential_model": sequential,
                "Sigma_v_bounds": [0.8, 0.8],
            },
            training={"num_epochs": 1, "early_stopping_criteria": "rmse"},
        )

    def test_evaluation_aligns_reordered_forecasts_and_uses_training_scalers(self):
        config = self.make_config((26, 14, 7), [2, 0], 5)
        run_dir = Path("out/evaluation")
        run_dir.mkdir(parents=True)
        means = np.full((3, 26), np.nan, dtype=np.float32)
        stds = np.ones_like(means)
        for split in ("train", "val"):
            np.savez(run_dir / f"{split}_states.npz", mu=means, std=stds)
        # Series 2 has four prior observations and needs five. The first
        # forecast is for 205, one step after its test split starts.
        means[2, :2] = [204, 205]
        means[0, :8] = np.arange(18, 26) - 2
        np.savez(run_dir / "test_states.npz", mu=means, std=stds)

        presplit = config.model_copy(deep=True)
        presplit.data.paths.x_full = presplit.data.paths.dates_full = None
        starts_and_ends = {
            "train": ((0, 13), (0, 7), (0, 3)),
            "val": ((13, 18), (7, 9), (3, 4)),
            "test": ((18, 26), (9, 14), (4, 7)),
        }
        dates = pd.read_csv("dates.csv")["date"]
        for split, ranges in starts_and_ends.items():
            values_path, dates_path = f"{split}_values.csv", f"{split}_dates.csv"
            values = {
                i: pd.Series(100 * i + np.arange(start, end))
                for i, (start, end) in enumerate(ranges)
            }
            timestamps = {
                i: dates.iloc[start:end].reset_index(drop=True)
                for i, (start, end) in enumerate(ranges)
            }
            pd.DataFrame(values).to_csv(values_path, index=False)
            pd.DataFrame(timestamps).to_csv(dates_path, index=False)
            setattr(presplit.data.paths, f"x_{split}", values_path)
            setattr(presplit.data.paths, f"dates_{split}", dates_path)

        for split_config in (config, presplit):
            with self.subTest(full_dataset=split_config.use_full_dataset_split):
                experiment.eval_model(split_config, "evaluation")
                with (run_dir / "evaluation_metrics.txt").open() as report:
                    rows = list(csv.DictReader(report))
                self.assertEqual([row["Series_ID"] for row in rows[:2]], ["2", "0"])
                self.assertAlmostEqual(
                    float(rows[0]["RMSE"]), 1 / np.std([200, 201, 202]), places=4
                )
                self.assertAlmostEqual(
                    float(rows[1]["RMSE"]), 2 / np.std(np.arange(13)), places=4
                )
                self.assertAlmostEqual(float(rows[0]["P50"]), 2 / (205 + 206), places=4)

    def test_one_step_lstm_starts_each_series_and_rolling_origin_from_reset_state(self):
        for sequential, window_len in ((True, 1), (False, 2)):
            with self.subTest(sequential=sequential):
                config = self.make_config((18, 24, 26), [2, 0], window_len, sequential)
                config.forecasting.rolling_window = True
                config.forecasting.rolling_window_size = 2
                name = f"recurrent_{sequential}"
                experiment.train_model(config, name)

                net, _ = build_model(
                    input_size=config.input_size,
                    use_AGVI=config.use_AGVI,
                    seed=config.seed,
                    device="cpu",
                    hidden_sizes=config.model.hidden_sizes,
                    input_seq_len=config.data.loader.input_seq_len,
                    sequential_model=sequential,
                )
                run_dir = Path("out") / name
                net.load(str(run_dir / "param/model.bin"))
                net.eval()
                # Allocate the native one-step state before resetting it.
                net(np.zeros(config.input_size, dtype=np.float32))
                train, val, test = prepare_data(**config.prepare_data_kwargs())
                series_columns = {
                    series_id: i for i, series_id in enumerate(train.series_ids)
                }
                for split, data in (("val", val), ("test", test)):
                    with np.load(run_dir / f"{split}_states.npz") as states:
                        saved_means = states["mu"]
                    batches = BatchLoader.create_data_loader(
                        data.dataset, "by_series", 1
                    )
                    for (x, _), (series_id,), (window_id,) in batches:
                        if window_id and (split == "val" or window_id % 2):
                            continue
                        net.reset_lstm_states()
                        flat_x = x.reshape(-1)
                        mean, _ = net(flat_x, np.full_like(flat_x, 1e-6))
                        column = series_columns[series_id]
                        expected = Normalizer.unstandardize(
                            mean[0], train.x_mean[column][0], train.x_std[column][0]
                        )
                        self.assertAlmostEqual(
                            saved_means[series_id, window_id], expected, places=5
                        )
