import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import Any, Optional

from experiments.wandb_helpers import (
    log_model_parameters,
    init_run,
    log_data,
    finish_run,
)
from experiments.config import Config

from experiments.embedding_loader import EmbeddingLayer, MappedTimeSeriesEmbeddings
from experiments.data_loader import BatchLoader
from experiments.utils import (
    prepare_data,
    build_model,
    prepare_input,
    forecast_with_embeddings,
    tied_embedding_deltas,
    update_output_messages,
    extract_target_history,
    plot_series,
    plot_embeddings,
    bhattacharyya_distance_matrix,
    cosine_similarity_matrix,
    plot_similarity,
    States,
    EarlyStopping,
    LookBackBuffer,
)


from pytagi import Normalizer as normalizer
from pytagi import cuda
import pytagi.metric as metric

# Plotting defaults
import matplotlib as mpl
import plotly.graph_objects as go

# Update matplotlib parameters in a single dictionary
mpl.rcParams.update(
    {
        "pgf.texsystem": "pdflatex",
        "font.family": "serif",
        "text.usetex": False,
        "pgf.rcfonts": False,
        "pgf.preamble": r"\usepackage{amsfonts}\usepackage{amssymb}\usepackage{amsmath}",
        "lines.linewidth": 1,  # Set line width to 1
    }
)


def train_model(
    config,
    experiment_name: Optional[str] = None,
    wandb_run=None,
    *,
    train_embeddings: bool = True,
):

    # Create output directory
    output_dir = f"out/{experiment_name}/"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Display and save configuration
    config.to_yaml(os.path.join(output_dir, "config.yaml"))

    # Prepare data loaders
    train_data, val_data, test_data = prepare_data(**config.prepare_data_kwargs())
    window_len = config.window_len
    covariate_window_mode = train_data.covariate_window_mode
    carries_recurrent_state = not config.sequential_model or window_len == 1
    forecast_batch_size = 1
    if config.model.device == "cuda" and not carries_recurrent_state:
        forecast_batch_size = config.data.loader.batch_size
    recursive_val = config.forecasting.recursive_val
    recursive_test = config.forecasting.recursive_test
    val_batch_size = 1 if recursive_val else forecast_batch_size
    test_batch_size = 1 if recursive_test else forecast_batch_size

    # Embeddings
    embedding_dir = os.path.join(output_dir, "embeddings")

    if config.use_mapped_embeddings:
        print(
            f"Using MappedTimeSeriesEmbeddings. Total embedding size: {config.total_embedding_size}"
        )
        embeddings = MappedTimeSeriesEmbeddings(
            map_file_path=config.embeddings.mapped.embedding_map_dir,
            embedding_sizes=config.embeddings.mapped.embedding_map_sizes,
            encoding_types=config.embeddings.mapped.embedding_map_initializer,
            seed=config.seed,
        )
        if not os.path.exists(embedding_dir):
            os.makedirs(embedding_dir, exist_ok=True)
        # Mapped save uses a file prefix
        embeddings.save(os.path.join(embedding_dir, "embeddings_start"))

    elif config.use_standard_embeddings:
        print(
            f"Using standard EmbeddingLayer. Embedding size: {config.total_embedding_size}"
        )
        embeddings = EmbeddingLayer(
            num_embeddings=config.data.loader.nb_ts,
            embedding_size=config.embeddings.standard.embedding_size,
            encoding_type=config.embeddings.standard.embedding_initializer,
            seed=config.seed,
            init_file=config.embeddings.standard.embedding_init_file,
        )
        if not os.path.exists(embedding_dir):
            os.makedirs(embedding_dir, exist_ok=True)
        # Standard save uses a full file name
        embeddings.save(os.path.join(embedding_dir, "embeddings_start.npz"))

    else:
        embeddings = None
        print("No embeddings will be used.")

    # Build model
    net, output_updater = build_model(
        input_size=config.input_size,
        use_AGVI=config.use_AGVI,
        seed=config.seed,
        device=config.model.device,
        cpu_threads=config.model.cpu_threads,
        hidden_sizes=config.model.hidden_sizes,
        input_seq_len=config.data.loader.input_seq_len,
        shift_biases=False,
        sequential_model=config.model.sequential_model,
    )

    update_embeddings = train_embeddings and embeddings is not None
    flatten_window = not carries_recurrent_state and not config.model.hidden_sizes
    tied_size = config.total_embedding_size if not carries_recurrent_state else 0
    net.input_state_update = update_embeddings or bool(tied_size)

    # Initalize states
    train_states = States(
        nb_ts=config.data.loader.nb_ts, total_time_steps=train_data.max_len
    )
    val_states = States(
        nb_ts=config.data.loader.nb_ts, total_time_steps=val_data.max_len
    )
    test_states = States(
        nb_ts=config.data.loader.nb_ts, total_time_steps=test_data.max_len
    )

    # Create progress bar
    pbar = tqdm(range(config.training.num_epochs), desc="Epochs")

    # Initialize early stopping
    early_stopping = EarlyStopping(
        criteria=config.training.early_stopping_criteria,
        patience=config.training.patience,
        min_delta=config.training.min_delta,
        warmup_epochs=config.training.warmup_epochs,
    )

    # Prepare decaying sigma_v if not using AGVI
    if not config.use_AGVI:
        sigma_start, sigma_end = config.model.Sigma_v_bounds
        if sigma_start is None or sigma_end is None:
            raise ValueError("Sigma_v_bounds must be defined when AGVI is disabled.")
        sigma_start = float(sigma_start)
        sigma_end = float(sigma_end)
        if config.training.num_epochs <= 1:
            decaying_sigma_v = [sigma_start]
        else:
            decay_factor = float(config.model.decaying_factor)
            exponents = decay_factor ** np.arange(
                config.training.num_epochs, dtype=np.float32
            )
            if np.isclose(exponents[0], exponents[-1]) or decay_factor <= 0.0:
                weights = np.linspace(
                    1.0, 0.0, config.training.num_epochs, dtype=np.float32
                )
            else:
                weights = (exponents - exponents[-1]) / (exponents[0] - exponents[-1])
            decaying_sigma_v = (
                sigma_end + (sigma_start - sigma_end) * weights
            ).tolist()

    # --- Training loop ---
    for epoch in pbar:
        net.train()
        train_mse = []
        train_log_lik = []

        epoch_seed = None if config.seed is None else int(config.seed) + int(epoch)
        train_batch_iter = BatchLoader.create_data_loader(
            dataset=train_data.dataset,
            order_mode=config.data.loader.order_mode,
            batch_size=config.data.loader.batch_size,
            shuffle=config.training.shuffle,
            seed=epoch_seed,
        )

        # Initialize look-back buffer and LSTM state container
        look_back_buffer = LookBackBuffer(
            input_seq_len=window_len,
            nb_ts=config.data.loader.nb_ts,
        )

        # get current sigma_v if not using AGVI
        if not config.use_AGVI:
            sigma_v = decaying_sigma_v[epoch]

        # log current model parameters
        if wandb_run is not None:
            log_payload = log_model_parameters(
                model=net,
                epoch=epoch,
                total_epochs=config.training.num_epochs,
                logging_frequency=2,
            )

        m_preds = []
        std_preds = []
        y_trues = []

        for (x, y), ts_id, w_id in train_batch_iter:

            # get current batch size and indices
            B = x.shape[0]
            indices = ts_id
            time_steps = w_id

            # prepare obsevation noise matrix
            if not config.use_AGVI:
                var_y = np.full(
                    (B * len(config.data.loader.output_col),),
                    sigma_v**2,
                    dtype=np.float32,
                )

            # prepare input
            x, var_x = prepare_input(
                x=x,
                var_x=None,
                look_back_mu=None,
                look_back_var=None,
                indices=ts_id,
                embeddings=embeddings,  # Pass the object directly
                input_seq_len=window_len,
                sequential_model=config.model.sequential_model,
            )

            # Feedforward
            m_pred, v_pred, covariance = forecast_with_embeddings(
                net, x, var_x, tied_size, flatten_window
            )
            # Specific to AGVI
            if config.use_AGVI:
                flat_m = np.ravel(m_pred)
                flat_v = np.ravel(v_pred)

                m_pred = flat_m[::2]  # even indices
                v_pred = flat_v[::2]  # even indices
                var_y = flat_m[1::2]  # odd indices var_v

            s_pred_total = np.sqrt(v_pred + var_y)

            # Compute metrics
            mask = ~np.isnan(y.flatten())
            y_masked = y.flatten()[mask]
            m_pred_masked = m_pred[mask]
            s_pred_masked = s_pred_total[mask]

            m_preds.append(m_pred_masked)
            std_preds.append(s_pred_masked)
            y_trues.append(y_masked)

            # Store predictions
            train_states.update(
                new_mu=m_pred.reshape(B, -1),
                new_std=s_pred_total.reshape(B, -1),
                indices=indices,
                time_step=time_steps,
            )

            update_output_messages(net, output_updater, y.flatten(), config.use_AGVI, var_y)
            if update_embeddings and tied_size:
                dm, dv = tied_embedding_deltas(covariance, *net.get_output_deltas())

            net.backward()
            net.step()
            if update_embeddings:
                if not tied_size:
                    # Single occurrence: the native backward messages are diagonal.
                    input_dm, input_dv = net.get_input_states()
                    size = config.total_embedding_size
                    prior = var_x.reshape(B, -1)[:, -size:]
                    dm = input_dm.reshape(B, -1)[:, -size:] * prior
                    dv = input_dv.reshape(B, -1)[:, -size:] * prior**2
                embeddings.update(indices, dm, dv)

            # reset LSTM states
            net.reset_lstm_states()

        # End of epoch
        train_mse = metric.rmse(np.concatenate(m_preds), np.concatenate(y_trues))
        train_log_lik = metric.log_likelihood(
            np.concatenate(m_preds), np.concatenate(y_trues), np.concatenate(std_preds)
        )

        # Validation
        # Tied-input sensitivities use cached gates during inference.
        if not tied_size:
            net.eval()
        m_preds = []
        std_preds = []
        y_trues = []

        # reset look-back buffer
        look_back_buffer.reset()

        val_batch_iter = BatchLoader.create_data_loader(
            dataset=val_data.dataset,
            order_mode="by_window" if val_batch_size > 1 else "by_series",
            batch_size=val_batch_size,
            shuffle=False,
        )

        for (x, y), ts_id, w_id in val_batch_iter:

            # get current batch size and indices
            B = x.shape[0]
            indices = ts_id
            time_steps = w_id
            if carries_recurrent_state and time_steps[0] == 0:
                net.reset_lstm_states()

            # prepare obsevation noise matrix
            if not config.use_AGVI:
                var_y = np.full(
                    (B * len(config.data.loader.output_col),),
                    sigma_v**2,
                    dtype=np.float32,
                )

            if recursive_val and look_back_buffer.needs_initialization[indices[0]]:
                initial_mu = extract_target_history(
                    x, window_len, covariate_window_mode
                )
                look_back_buffer.initialize(
                    initial_mu=initial_mu,
                    initial_var=np.zeros_like(initial_mu, dtype=np.float32),
                    indices=indices,
                )

            # prepare input
            x, var_x = prepare_input(
                x=x.copy() if recursive_val else x,
                var_x=None,
                look_back_mu=look_back_buffer.mu if recursive_val else None,
                look_back_var=look_back_buffer.var if recursive_val else None,
                indices=indices,
                embeddings=embeddings,  # Pass the object directly
                input_seq_len=window_len,
                sequential_model=config.model.sequential_model,
                covariate_window_mode=covariate_window_mode,
            )

            # Feedforward
            m_pred, v_pred, _ = forecast_with_embeddings(
                net, x, var_x, tied_size, flatten_window
            )

            # Specific to AGVI
            if config.use_AGVI:
                flat_m = np.ravel(m_pred)
                flat_v = np.ravel(v_pred)

                m_pred = flat_m[::2]  # even indices
                v_pred = flat_v[::2]  # even indices
                var_y = flat_m[1::2]  # odd indices var_v

            s_pred_total = np.sqrt(v_pred + var_y)

            # Store metrics
            mask = ~np.isnan(y.flatten())
            y_masked = y.flatten()[mask]
            m_pred_masked = m_pred[mask]
            s_pred_masked = s_pred_total[mask]

            m_preds.append(m_pred_masked)
            std_preds.append(s_pred_masked)
            y_trues.append(y_masked)

            # Store predictions
            val_states.update(
                new_mu=m_pred.reshape(B, -1),
                new_std=s_pred_total.reshape(B, -1),
                indices=indices,
                time_step=time_steps,
            )

            if recursive_val:
                look_back_buffer.update(
                    new_mu=m_pred.reshape(B, -1),
                    new_var=v_pred.reshape(B, -1),
                    indices=indices,
                )

        # End of epoch
        net.reset_lstm_states()

        # Calculate micro metrics for early stopping
        val_mse = metric.rmse(np.concatenate(m_preds), np.concatenate(y_trues))
        val_log_lik = metric.log_likelihood(
            np.concatenate(m_preds), np.concatenate(y_trues), np.concatenate(std_preds)
        )

        # Update progress bar
        pbar.set_postfix(
            {
                "Train RMSE": f"{train_mse:.4f}",
                "Val RMSE": f"{val_mse:.4f}",
                "Train LogLik": f"{train_log_lik:.4f}",
                "Val LogLik": f"{val_log_lik:.4f}",
                "Sigma_v": f"{sigma_v:.4f}" if not config.use_AGVI else "",
            }
        )

        if wandb_run:
            # Log metrics
            metrics_payload = {
                "epoch": epoch,
                "train_rmse": train_mse,
                "train_log_lik": train_log_lik,
                "val_rmse": val_mse,
                "val_log_lik": val_log_lik,
            }
            if log_payload is None:
                log_payload = metrics_payload
            else:
                log_payload.update(metrics_payload)
            if not config.use_AGVI:
                log_payload["sigma_v"] = sigma_v

            # Send all logs for this epoch
            log_data(log_payload, wandb_run=wandb_run)

        # Check for early stopping
        val_score = (
            val_log_lik
            if config.training.early_stopping_criteria == "loglik"
            else val_mse
        )
        if early_stopping(
            val_score,
            net,
            look_back_buffer,
            None,
            train_states,
            val_states,
            sigma_v if not config.use_AGVI else None,
            embeddings,  # Pass the object directly
        ):
            print(f"Early stopping at epoch {epoch+1}")
            net.load_state_dict(early_stopping.best_state)
            look_back_buffer = early_stopping.best_look_back_buffer
            train_states = early_stopping.train_states
            val_states = early_stopping.val_states
            if not config.use_AGVI:
                sigma_v = early_stopping.best_sigma_v

            # Restore best embeddings
            embeddings = early_stopping.best_embeddings

            break

    else:
        # If loop finished without early stopping, load the best model found
        if early_stopping.best_state is not None:
            print("Training finished. Loading best model from early stopping tracker.")
            net.load_state_dict(early_stopping.best_state)
            look_back_buffer = early_stopping.best_look_back_buffer
            train_states = early_stopping.train_states
            val_states = early_stopping.val_states
            if not config.use_AGVI:
                sigma_v = early_stopping.best_sigma_v

            # Restore best embeddings
            embeddings = early_stopping.best_embeddings

    # Save best model
    net.save(os.path.join(output_dir, "param/model.bin"))

    # Save best embeddings based on type
    if embeddings is not None:
        if config.use_mapped_embeddings:
            embeddings.save(os.path.join(embedding_dir, "embeddings_final"))
        elif config.use_standard_embeddings:
            embeddings.save(os.path.join(embedding_dir, "embeddings_final.npz"))

    # --- Testing ---
    if not tied_size:
        net.eval()

    # reset look-back buffer
    look_back_buffer.reset()

    test_batch_iter = BatchLoader.create_data_loader(
        dataset=test_data.dataset,
        order_mode="by_window" if test_batch_size > 1 else "by_series",
        batch_size=test_batch_size,
        shuffle=False,
    )

    for (x, y), ts_id, w_id in test_batch_iter:

        # get current batch size and indices
        B = x.shape[0]
        indices = ts_id
        time_steps = w_id

        # prepare obsevation noise matrix
        if not config.use_AGVI:
            var_y = np.full(
                (B * len(config.data.loader.output_col),), sigma_v**2, dtype=np.float32
            )

        # rolling window mechanism for traffic and electricity datasets
        rolling_origin = (
            config.forecasting.rolling_window
            and (recursive_test or carries_recurrent_state)
            and time_steps[0] % config.forecasting.rolling_window_size == 0
        )
        if recursive_test and rolling_origin:
            look_back_buffer.needs_initialization[indices[0]] = True
        if carries_recurrent_state and (time_steps[0] == 0 or rolling_origin):
            net.reset_lstm_states()

        if recursive_test and look_back_buffer.needs_initialization[indices[0]]:
            initial_mu = extract_target_history(x, window_len, covariate_window_mode)
            look_back_buffer.initialize(
                initial_mu=initial_mu,
                initial_var=np.zeros_like(initial_mu, dtype=np.float32),
                indices=indices,
            )

        # prepare input
        x, var_x = prepare_input(
            x=x.copy() if recursive_test else x,
            var_x=None,
            look_back_mu=look_back_buffer.mu if recursive_test else None,
            look_back_var=look_back_buffer.var if recursive_test else None,
            indices=indices,
            embeddings=embeddings,  # Pass the object directly
            input_seq_len=window_len,
            sequential_model=config.model.sequential_model,
            covariate_window_mode=covariate_window_mode,
        )

        # Feedforward
        m_pred, v_pred, _ = forecast_with_embeddings(
            net, x, var_x, tied_size, flatten_window
        )

        # Specific to AGVI
        if config.use_AGVI:
            flat_m = np.ravel(m_pred)
            flat_v = np.ravel(v_pred)

            m_pred = flat_m[::2]  # even indices
            v_pred = flat_v[::2]  # even indices
            var_y = flat_m[1::2]  # odd indices var_v

        s_pred_total = np.sqrt(v_pred + var_y)

        # Store predictions
        test_states.update(
            new_mu=m_pred.reshape(B, -1),
            new_std=s_pred_total.reshape(B, -1),
            indices=indices,
            time_step=time_steps,
        )

        if recursive_test:
            look_back_buffer.update(
                new_mu=m_pred.reshape(B, -1),
                new_var=v_pred.reshape(B, -1),
                indices=indices,
            )

    # Run over each time series and re_scale it
    if config.data.loader.scale_method == "standard":
        for column, series_id in enumerate(train_data.series_ids):
            mean = train_data.x_mean[column][0]
            std = train_data.x_std[column][0]
            for states in (train_states, val_states, test_states):
                states.mu[series_id] = normalizer.unstandardize(
                    states.mu[series_id], mean, std
                )
                states.std[series_id] = normalizer.unstandardize_std(
                    states.std[series_id], std
                )

    # Save results
    np.savez(
        os.path.join(output_dir, "train_states.npz"),
        mu=train_states.mu,
        std=train_states.std,
    )
    np.savez(
        os.path.join(output_dir, "val_states.npz"),
        mu=val_states.mu,
        std=val_states.std,
    )
    np.savez(
        os.path.join(output_dir, "test_states.npz"),
        mu=test_states.mu,
        std=test_states.std,
    )


def _forecast_metrics(stand_true, stand_pred, stand_std, y_true, y_pred, pred_std):
    if not y_true.size:
        return (np.nan,) * 5
    valid_std = np.isfinite(stand_std) & (stand_std > 0)
    log_lik = p90 = np.nan
    if valid_std.any():
        log_lik = metric.log_likelihood(
            stand_pred[valid_std], stand_true[valid_std], stand_std[valid_std]
        )
        p90 = metric.Np90(y_true[valid_std], y_pred[valid_std], pred_std[valid_std])
    return (
        metric.rmse(stand_pred, stand_true),
        log_lik,
        metric.mae(stand_pred, stand_true),
        metric.Np50(y_true, y_pred),
        p90,
    )


def eval_model(
    config,
    experiment_name: Optional[str] = None,
    wandb_run: Optional[Any] = None,
):
    """Evaluates forecasts stored in the .npz format."""

    from pathlib import Path

    input_dir = Path(f"out/{experiment_name}/")

    data_kwargs = config.prepare_data_kwargs()
    data_kwargs["plot_distributions"] = False
    split_data = prepare_data(**data_kwargs)
    train_data = split_data[0]
    split_states = []
    for name, data in zip(("train", "val", "test"), split_data):
        with np.load(input_dir / f"{name}_states.npz") as states:
            split_states.append((data, states["mu"], states["std"]))

    def series_forecast(data, state_mu, state_std, column, series_id):
        target_start = data.target_start_indices[column]
        y_true = data.raw_target_values[target_start:, column]
        observed = np.flatnonzero(~np.isnan(y_true))
        count = observed[-1] + 1 if observed.size else 0
        return y_true[:count], state_mu[series_id, :count], state_std[series_id, :count]

    test_metrics = []
    all_test_values = []

    # create wandb metrics to log
    if wandb_run is not None:
        wandb_run.define_metric("rmse", summary="last")
        wandb_run.define_metric("mae", summary="last")
        wandb_run.define_metric("log_lik", summary="last")
        wandb_run.define_metric("p50", summary="last")
        wandb_run.define_metric("p90", summary="last")

    for column, series_id in enumerate(
        tqdm(train_data.series_ids, desc="Evaluating series")
    ):
        yt, ypred, spred = zip(
            *(series_forecast(*split, column, series_id) for split in split_states)
        )
        yt_test, ypred_test, spred_test = yt[-1], ypred[-1], spred[-1]

        # Forecast Plotting
        if config.evaluation.eval_plots:
            plot_series(
                ts_idx=series_id,
                y_true=np.concatenate(yt),
                y_pred=np.concatenate(ypred),
                s_pred=np.concatenate(spred),
                out_dir=input_dir / "figures",
                val_test_indices=(len(yt[0]), len(yt[0]) + len(yt[1])),
                std_factor=1,
            )

        # Metrics
        if config.evaluation.eval_metrics:
            valid = np.isfinite(yt_test) & np.isfinite(ypred_test)
            yt_test = yt_test[valid]
            ypred_test = ypred_test[valid]
            spred_test = spred_test[valid]
            if config.data.loader.scale_method == "standard":
                train_mean = train_data.x_mean[column][0]
                train_std = train_data.x_std[column][0]
            else:
                # manual standardization
                train_mean = 0.0
                train_std = 1.0

            stand_y_true = normalizer.standardize(yt_test, train_mean, train_std)
            stand_y_pred = normalizer.standardize(ypred_test, train_mean, train_std)
            stand_s_pred = normalizer.standardize_std(spred_test, train_std)

            test_values = (
                stand_y_true,
                stand_y_pred,
                stand_s_pred,
                yt_test,
                ypred_test,
                spred_test,
            )
            test_metrics.append(_forecast_metrics(*test_values))
            all_test_values.append(test_values)

    # Calculate overall metrics
    if config.evaluation.eval_metrics:
        macro = np.ma.masked_invalid(test_metrics).mean(axis=0).filled(np.nan)
        micro = _forecast_metrics(
            *(np.concatenate(values) for values in zip(*all_test_values))
        )

        # save metrics to a table per series and overall
        with open(input_dir / "evaluation_metrics.txt", "w") as f:
            f.write("Series_ID,RMSE,LogLik,MAE,P50,P90\n")
            for label, values in zip(
                [*train_data.series_ids, "Macro_Average", "Micro_Average"],
                [*test_metrics, macro, micro],
            ):
                scores = ",".join(f"{value:.4f}" for value in values)
                f.write(f"{label},{scores}\n")

        if wandb_run is not None:
            metric_names = ("rmse", "log_lik", "mae", "p50", "p90")
            payload = dict(zip(metric_names, macro))
            payload.update(
                {f"micro_{name}": value for name, value in zip(metric_names, micro)}
            )
            log_data(payload, wandb_run=wandb_run)

    # Embedding plots
    if config.total_embedding_size > 0:
        embedding_dir = input_dir / "embeddings"

        if config.use_standard_embeddings:
            print("Plotting standard (one-per-series) embeddings...")
            try:
                start_data = np.load(embedding_dir / "embeddings_start.npz")
                final_data = np.load(embedding_dir / "embeddings_final.npz")

                start_embeddings_mu = start_data["mu"][config.ts_to_use]
                start_embeddings_var = start_data["var"][config.ts_to_use]
                final_embeddings_mu = final_data["mu"][config.ts_to_use]
                final_embeddings_var = final_data["var"][config.ts_to_use]

                # Labels for standard embeddings are the time series IDs
                labels = [str(ts_id) for ts_id in config.ts_to_use]

                start_similarity = cosine_similarity_matrix(start_embeddings_mu)
                final_similarity = cosine_similarity_matrix(final_embeddings_mu)

                start_bhattacharyya = bhattacharyya_distance_matrix(
                    start_embeddings_mu, start_embeddings_var
                )
                final_bhattacharyya = bhattacharyya_distance_matrix(
                    final_embeddings_mu, final_embeddings_var
                )

                bhatt_vmax = float(
                    max(
                        np.nanmax(start_bhattacharyya),
                        np.nanmax(final_bhattacharyya),
                        1e-12,
                    )
                )

                if wandb_run is not None:
                    fig = go.Figure(
                        data=go.Heatmap(
                            z=final_similarity,
                            x=labels,
                            y=labels,
                            colorscale="RdBu",
                            zmin=-1.0,
                            zmax=1.0,
                        )
                    )
                    fig.update_layout(title=f"Cosine similarity", yaxis_scaleanchor="x")
                    log_data({f"embeddings/similarity": fig}, wandb_run=wandb_run)

                if config.evaluation.embed_plots:
                    plot_embeddings(
                        start_embeddings_mu,
                        len(labels),
                        input_dir,
                        "embeddings/embeddings_mu_pca_start.svg",
                        labels=labels,
                    )
                    plot_embeddings(
                        final_embeddings_mu,
                        len(labels),
                        input_dir,
                        "embeddings/embeddings_mu_pca_final.svg",
                        labels=labels,
                    )
                    if config.total_embedding_size <= 1:
                        print(
                            "  Skipping embedding PCA plots since embedding size <= 1."
                        )
                    else:
                        plot_similarity(
                            start_similarity,
                            embedding_dir / "embeddings_cosine_similarity_start.svg",
                            "Cosine Similarity (Start)",
                        )
                        plot_similarity(
                            final_similarity,
                            embedding_dir / "embeddings_cosine_similarity_final.svg",
                            "Cosine Similarity (Final)",
                        )
                        plot_similarity(
                            start_bhattacharyya,
                            embedding_dir
                            / "embeddings_bhattacharyya_distance_start.svg",
                            "Bhattacharyya Distance (Start)",
                            vmin=0.0,
                            vmax=bhatt_vmax,
                        )
                        plot_similarity(
                            final_bhattacharyya,
                            embedding_dir
                            / "embeddings_bhattacharyya_distance_final.svg",
                            "Bhattacharyya Distance (Final)",
                            vmin=0.0,
                            vmax=bhatt_vmax,
                        )
            except FileNotFoundError as e:
                print(
                    f"Warning: Could not plot standard embeddings. File not found: {e}"
                )
            except Exception as e:
                print(f"Warning: Failed to plot standard embeddings. Error: {e}")

        elif config.use_mapped_embeddings:
            print("Plotting mapped (categorical) embeddings...")

            # Plot per-category embeddings
            categories = sorted(
                list(config.embeddings.mapped.embedding_map_sizes.keys())
            )

            # Store loaded embeddings to use for stitching
            loaded_start_mus = {}
            loaded_start_vars = {}
            loaded_final_mus = {}
            loaded_final_vars = {}

            for category in categories:
                print(f"  Plotting for category: {category}")
                try:
                    start_data = np.load(
                        embedding_dir / f"embeddings_start_{category}.npz"
                    )
                    final_data = np.load(
                        embedding_dir / f"embeddings_final_{category}.npz"
                    )

                    start_mu = start_data["mu"]
                    start_var = start_data["var"]
                    final_mu = final_data["mu"]
                    final_var = final_data["var"]

                    # Store for stitching
                    loaded_start_mus[category] = start_mu
                    loaded_start_vars[category] = start_var
                    loaded_final_mus[category] = final_mu
                    loaded_final_vars[category] = final_var

                    n_entities = start_mu.shape[0]
                    labels = config.embeddings.mapped.embedding_map_labels[category]

                    # Create sub-directory
                    category_plot_dir = embedding_dir / category
                    category_plot_dir.mkdir(parents=True, exist_ok=True)

                    # Plot Cosine Similarity
                    start_similarity = cosine_similarity_matrix(start_mu)
                    final_similarity = cosine_similarity_matrix(final_mu)

                    # Plot Bhattacharyya Distance
                    start_bhat = bhattacharyya_distance_matrix(start_mu, start_var)
                    final_bhat = bhattacharyya_distance_matrix(final_mu, final_var)
                    bhat_vmax = float(
                        max(np.nanmax(start_bhat), np.nanmax(final_bhat), 1e-12)
                    )

                    if wandb_run is not None:
                        fig = go.Figure(
                            data=go.Heatmap(
                                z=final_similarity,
                                x=labels,
                                y=labels,
                                colorscale="RdBu",
                                zmin=-1.0,
                                zmax=1.0,
                            )
                        )
                        fig.update_layout(
                            title=f"Cosine similarity {category}", yaxis_scaleanchor="x"
                        )
                        log_data(
                            {f"embeddings/similarity_{category}": fig},
                            wandb_run=wandb_run,
                        )

                    if config.evaluation.embed_plots:
                        # Plot PCA
                        plot_embeddings(
                            start_mu,
                            n_entities,
                            input_dir,  # base dir
                            f"embeddings/{category}/pca_start.svg",
                            labels=labels,
                        )
                        plot_embeddings(
                            final_mu,
                            n_entities,
                            input_dir,  # base dir
                            f"embeddings/{category}/pca_final.svg",
                            labels=labels,
                        )

                        plot_similarity(
                            start_similarity,
                            category_plot_dir / "cosine_similarity_start.svg",
                            f"Cosine Similarity (Start) - {category}",
                            labels=labels,
                        )
                        plot_similarity(
                            final_similarity,
                            category_plot_dir / "cosine_similarity_final.svg",
                            f"Cosine Similarity (Final) - {category}",
                            labels=labels,
                        )
                        plot_similarity(
                            start_bhat,
                            category_plot_dir / "bhattacharyya_distance_start.svg",
                            f"Bhattacharyya Distance (Start) - {category}",
                            vmin=0.0,
                            vmax=bhat_vmax,
                            labels=labels,
                        )
                        plot_similarity(
                            final_bhat,
                            category_plot_dir / "bhattacharyya_distance_final.svg",
                            f"Bhattacharyya Distance (Final) - {category}",
                            vmin=0.0,
                            vmax=bhat_vmax,
                            labels=labels,
                        )
                except FileNotFoundError as e:
                    print(
                        f"  Warning: Could not plot category {category}. File not found: {e}"
                    )
                    continue  # Skip to next category
                except Exception as e:
                    print(f"  Warning: Failed to plot category {category}. Error: {e}")
                    continue

            # Stitch Embeddings
            print("Stitching full time series embeddings for plotting...")
            try:
                # Load and filter map to the series we used, in the correct order
                if not os.path.exists(config.embeddings.mapped.embedding_map_dir):
                    raise FileNotFoundError(
                        f"Map file not found: {config.embeddings.mapped.embedding_map_dir}"
                    )

                map_df = pd.read_csv(
                    config.embeddings.mapped.embedding_map_dir
                ).set_index("ts_id")

                if config.ts_to_use is None:
                    raise ValueError(
                        "config.ts_to_use is None, cannot stitch embeddings."
                    )

                # Re-order map based on ts_to_use
                map_df_ordered = map_df.loc[config.ts_to_use]

                # Initialize stitched matrices
                mu_stitched_start = np.zeros(
                    (len(config.ts_to_use), config.total_embedding_size),
                    dtype=np.float32,
                )
                var_stitched_start = np.zeros_like(mu_stitched_start)
                mu_stitched_final = np.zeros_like(mu_stitched_start)
                var_stitched_final = np.zeros_like(mu_stitched_start)

                current_offset = 0
                for category in categories:  # categories is already sorted
                    if category not in loaded_start_mus:
                        print(
                            f"  Skipping category {category} in stitching (was not loaded)."
                        )
                        # Need to advance offset!
                        current_offset += config.embeddings.mapped.embedding_map_sizes[
                            category
                        ]
                        continue

                    cat_size = config.embeddings.mapped.embedding_map_sizes[category]

                    # Get indices from the ordered map
                    cat_indices = map_df_ordered[category].values

                    # Pull embeddings using the indices
                    mu_stitched_start[:, current_offset : current_offset + cat_size] = (
                        loaded_start_mus[category][cat_indices]
                    )
                    var_stitched_start[
                        :, current_offset : current_offset + cat_size
                    ] = loaded_start_vars[category][cat_indices]
                    mu_stitched_final[:, current_offset : current_offset + cat_size] = (
                        loaded_final_mus[category][cat_indices]
                    )
                    var_stitched_final[
                        :, current_offset : current_offset + cat_size
                    ] = loaded_final_vars[category][cat_indices]

                    current_offset += cat_size

                # Plot Stitched Embeddings
                print("Plotting stitched (full) time series embeddings...")
                labels = [str(ts_id) for ts_id in config.ts_to_use]

                # Plot Cosine Similarity
                start_similarity = cosine_similarity_matrix(mu_stitched_start)
                final_similarity = cosine_similarity_matrix(mu_stitched_final)

                # Plot Bhattacharyya Distance
                start_bhat = bhattacharyya_distance_matrix(
                    mu_stitched_start, var_stitched_start
                )
                final_bhat = bhattacharyya_distance_matrix(
                    mu_stitched_final, var_stitched_final
                )
                bhat_vmax = float(
                    max(np.nanmax(start_bhat), np.nanmax(final_bhat), 1e-12)
                )

                if wandb_run is not None:
                    fig = go.Figure(
                        data=go.Heatmap(
                            z=final_similarity,
                            x=labels,
                            y=labels,
                            colorscale="RdBu",
                            zmin=-1.0,
                            zmax=1.0,
                        )
                    )
                    fig.update_layout(title=f"Cosine similarity", yaxis_scaleanchor="x")
                    log_data({f"embeddings/similarity": fig}, wandb_run=wandb_run)

                if config.evaluation.embed_plots:
                    # Plot PCA
                    plot_embeddings(
                        mu_stitched_start,
                        len(labels),
                        input_dir,
                        "embeddings/embeddings_mu_pca_start_stitched.svg",
                        labels=labels,
                    )
                    plot_embeddings(
                        mu_stitched_final,
                        len(labels),
                        input_dir,
                        "embeddings/embeddings_mu_pca_final_stitched.svg",
                        labels=labels,
                    )

                    plot_similarity(
                        start_similarity,
                        embedding_dir
                        / "embeddings_cosine_similarity_start_stitched.svg",
                        "Cosine Similarity (Start) - Stitched",
                    )
                    plot_similarity(
                        final_similarity,
                        embedding_dir
                        / "embeddings_cosine_similarity_final_stitched.svg",
                        "Cosine Similarity (Final) - Stitched",
                    )

                    plot_similarity(
                        start_bhat,
                        embedding_dir
                        / "embeddings_bhattacharyya_distance_start_stitched.svg",
                        "Bhattacharyya Distance (Start) - Stitched",
                        vmin=0.0,
                        vmax=bhat_vmax,
                    )
                    plot_similarity(
                        final_bhat,
                        embedding_dir
                        / "embeddings_bhattacharyya_distance_final_stitched.svg",
                        "Bhattacharyya Distance (Final) - Stitched",
                        vmin=0.0,
                        vmax=bhat_vmax,
                    )

            except Exception as e:
                print(
                    f"  Warning: Failed to stitch and plot full embeddings. Error: {e}"
                )


def main(Train=True, Eval=True, log_wandb=False):

    list_of_seeds = [100]
    list_of_experiments = ["train100"]

    # Iterate over experiments and seeds
    for seed in list_of_seeds:
        for exp in list_of_experiments:
            print(f"Running experiment: {exp} with seed {seed}")

            # Model category
            model_category = "sequential-global"
            embed_category = "simple-embeddings"

            # Define experiment name
            experiment_name = (
                f"seed{seed}/{exp}/Shuffled_{model_category}_{embed_category}"
            )

            # Load configuration
            config = Config.from_yaml(
                f"experiments/config/{model_category}_{embed_category}_HQ127.yaml"
            )

            config.seed = seed
            try:
                config.model.device = "cuda" if cuda.is_available() else "cpu"
            except RuntimeError as error:
                print(f"CUDA availability check failed ({error}). Using CPU.")
                config.model.device = "cpu"
            config.data.paths.x_train = f"data/hq/{exp}/split_train_values.csv"
            config.data.paths.dates_train = f"data/hq/{exp}/split_train_datetimes.csv"
            config.data.loader.order_mode = "shuffled_filtered"  # forced

            # Convert config object to a dictionary for W&B
            config_dict = config.wandb_dict()
            config_dict["model_type"] = f"{model_category}_{embed_category}"

            # Display config
            config.display()

            if log_wandb:
                # Initialize W&B run
                run_id = f"{model_category}_{embed_category}_{exp}_seed{seed}".replace(
                    " ", ""
                )
                run = init_run(
                    project="tracking_weights_lstm",
                    name=run_id,
                    group=f"{model_category}_Seed{embed_category}",
                    tags=["normal"],
                    config=config_dict,
                    reinit=True,
                    save_code=True,
                )
            else:
                run = None

            if Train:
                # Train model
                train_model(config, experiment_name=experiment_name, wandb_run=run)

            if Eval:
                # Evaluate model
                eval_model(config, experiment_name=experiment_name, wandb_run=run)

            # Finish the W&B run
            if log_wandb:
                finish_run(run)


if __name__ == "__main__":
    main(True, True)
