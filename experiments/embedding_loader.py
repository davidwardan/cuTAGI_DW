import numpy as np
import pandas as pd
import os
from typing import Dict, Tuple, Optional


class EmbeddingLayer:
    """
    Class to handle a single embedding matrix (mu and var) for one category.
    This is a refactor of your original TimeSeriesEmbeddings class.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_size: int,
        encoding_type: str = None,
        seed: int = None,
        init_file: str = None,
        init_var: float = 0.1,
    ):
        """
        Initializes the embedding matrix.

        Args:
            num_embeddings (int): The number of unique items to embed (e.g., max(dam_id) + 1).
            embedding_size (int): The dimensionality of the embedding vector.
            encoding_type (str, optional): Initialization strategy.
            seed (int, optional): Random seed.
        """
        if seed is not None:
            np.random.seed(seed)

        self.embedding_dim = (num_embeddings, embedding_size)

        if encoding_type == "normal":
            self.mu = np.random.randn(*self.embedding_dim)
            self.var = np.full(self.embedding_dim, 1.0)
        elif encoding_type == "onehot":
            epsilon = 1e-6
            if num_embeddings != embedding_size:
                raise ValueError(
                    "For 'onehot' encoding, num_embeddings must equal embedding_size."
                )
            self.mu = np.full(self.embedding_dim, epsilon)
            np.fill_diagonal(self.mu, 1.0)
            self.var = np.ones(self.embedding_dim)
        elif encoding_type == "uniform":
            self.mu = np.full(self.embedding_dim, 1.0)
            self.var = np.ones(self.embedding_dim)
        elif encoding_type == "sphere":
            radius = 3
            vecs = np.random.randn(*self.embedding_dim)
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
            self.mu = radius * vecs
            self.var = np.full(self.embedding_dim, 1.0)
        elif encoding_type == "pca_inspired":
            # 1. Define the decay rate
            alpha = 0.5

            # 2. Get the embedding length (assuming the last dimension is the embedding size)
            L = self.embedding_dim[-1]

            # 3. Create the variance profile: sigma_k^2 = (k+1)^-alpha
            k = np.arange(L)
            variance_profile = (k + 1.0) ** (-alpha)

            # 4. Sample Mean: mu ~ N(0, Sigma)
            # We generate standard normal noise and scale it by standard deviation (sqrt of var)
            standard_noise = np.random.randn(*self.embedding_dim)
            self.mu = standard_noise * np.sqrt(variance_profile)

            # 5. Set Variance
            self.var = np.tile(variance_profile, (num_embeddings, 1))
        else:
            self.mu = np.full(self.embedding_dim, 1.0, dtype=np.float32)
            self.var = np.ones(self.embedding_dim, dtype=np.float32)

        # 6. Override with file initialization if provided
        if init_file:
            if not os.path.exists(init_file):
                raise FileNotFoundError(f"Initialization file not found: {init_file}")
            print(f"Loading initialization from {init_file}...")
            loaded_mu = np.load(init_file)["embeddings"]

            # Check shape
            if loaded_mu.shape != self.embedding_dim:
                raise ValueError(
                    f"Shape mismatch in {init_file}. Expected {self.embedding_dim}, "
                    f"got {loaded_mu.shape}"
                )

            self.mu = loaded_mu.astype(np.float32)
            # Set variance to specified init_var
            self.var = np.ones(self.embedding_dim, dtype=np.float32) * init_var

        self.mu = self.mu.astype(np.float32)
        self.var = self.var.astype(np.float32)

        # Buffers for accumulating updates
        self._pending_messages = None

    def __call__(self, idx: np.ndarray) -> tuple:
        """
        Fetches the embeddings for the given indices.

        Args:
            idx (np.ndarray): An array of indices to fetch.

        Returns:
            tuple: (mu[idx], var[idx])
        """
        return self.mu[idx], self.var[idx]

    def update(
        self,
        idx: np.array,
        mu_delta: np.ndarray,
        var_delta: np.ndarray,
        lr: float = 1.0,
        skip_update: bool = False,
        accumulate: bool = False,
    ):
        """Fuse per-observation Gaussian posterior changes for shared IDs.

        Each observation was evaluated against the embedding prior at lookup.
        Its likelihood message is the ratio of its diagonal posterior to that
        prior. Independent messages add in natural parameters. The learning
        rate damps each observation's moment change before taking the ratio.
        Negative IDs mark padding. Deferred messages are applied on flush.
        """
        if skip_update or lr == 0:
            return
        idx = np.atleast_1d(idx)
        if idx.ndim != 1:
            raise ValueError("Expected one embedding index per observation.")
        active = idx >= 0
        if not active.any():
            return
        ids = idx[active]
        prior_var = np.maximum(self.var[ids].astype(np.float64), 1e-6)
        prior_mu = self.mu[ids].astype(np.float64)

        def active_deltas(deltas):
            values = np.asarray(deltas, dtype=np.float64)
            if values.ndim == 1:
                values = values[None, :] if len(idx) == 1 else values[:, None]
            if values.ndim != 2 or len(values) != len(idx):
                raise ValueError("Expected one row of embedding deltas per observation.")
            return np.broadcast_to(values[active], prior_mu.shape) * lr

        dm, dv = active_deltas(mu_delta), active_deltas(var_delta)
        if not (np.isfinite(dm).all() and np.isfinite(dv).all()):
            raise ValueError("Embedding updates must be finite.")
        # Keep the existing variance floor when a local approximation overshoots.
        post_var = np.maximum(prior_var + dv, 1e-6)
        delta_precision = (prior_var - post_var) / (prior_var * post_var)
        delta_information = dm / post_var + prior_mu * delta_precision
        messages = np.stack((delta_precision, delta_information, dm, dv), axis=1)
        if accumulate:
            if self._pending_messages is None:
                self._pending_messages = np.zeros(
                    (len(self.mu), 4, self.mu.shape[1]), dtype=np.float64
                )
            np.add.at(self._pending_messages, ids, messages)
            return

        unique_ids, inverse = np.unique(ids, return_inverse=True)
        totals = np.zeros((len(unique_ids), 4, self.mu.shape[1]), dtype=np.float64)
        np.add.at(totals, inverse, messages)
        self._apply_messages(unique_ids, totals)

    def _apply_messages(self, ids, totals):
        dp, di, dm, dv = totals.transpose(1, 0, 2)
        prior_var = np.maximum(self.var[ids].astype(np.float64), 1e-6)
        prior_mu = self.mu[ids].astype(np.float64)
        precision = 1.0 / prior_var + dp
        # Variance-increasing approximate messages can give an improper product.
        # For those coordinates retain the existing bounded moment update.
        proper = precision > 0
        variance = np.divide(1.0, precision, out=prior_var + dv, where=proper)
        mean = np.where(proper, prior_mu + variance * (di - prior_mu * dp), prior_mu + dm)
        self.mu[ids] = mean
        self.var[ids] = np.clip(variance, 1e-6, 1.0)

    def apply_accumulated_updates(self):
        """Consume all pending likelihood messages exactly once."""
        if self._pending_messages is not None:
            ids = np.flatnonzero(np.any(self._pending_messages, axis=(1, 2)))
            self._apply_messages(ids, self._pending_messages[ids])
            self._pending_messages = None

    def save(self, out_file: str):
        """Saves embeddings to a .npz file."""
        np.savez(
            out_file,
            mu=self.mu,
            var=self.var,
        )

    def load(self, in_file: str):
        """Loads embeddings from a .npz file."""
        data = np.load(in_file)
        self.mu = data["mu"]
        self.var = data["var"]
        # Update embedding_dim based on loaded data
        self.embedding_dim = self.mu.shape
        # Reset buffers on load
        self._pending_messages = None

    def as_coordinates(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns PCA-reduced embedding coordinates for the requested number of
        principal components.

        Args:
            n (int): Number of principal components (coordinates) to return.

        Returns:
            Tuple[np.ndarray, np.ndarray]: Projected (mu, var) with shape
            (num_embeddings, n).
        """
        _, embedding_size = self.embedding_dim
        if not 0 < n <= embedding_size:
            raise ValueError(
                "Requested coordinate dimensionality must be positive and <= "
                f"embedding_size ({embedding_size})."
            )

        # Center mu before computing PCA
        mu_centered = self.mu - self.mu.mean(axis=0, keepdims=True)

        # Compute principal axes via SVD
        _, _, vt = np.linalg.svd(mu_centered, full_matrices=False)
        components = vt[:n]  # shape: (n, embedding_size)

        # Project means
        mu_coords = mu_centered @ components.T  # (num_embeddings, n)

        # Project variances assuming diagonal covariance per dimension
        comp_sq = components**2
        var_coords = self.var @ comp_sq.T  # (num_embeddings, n)

        return mu_coords.astype(np.float32), var_coords.astype(np.float32)


class MappedTimeSeriesEmbeddings:
    """
    Manages multiple, shared EmbeddingLayers based on a time series map.
    """

    def __init__(
        self,
        map_file_path: str,
        embedding_sizes: Dict[str, int],
        encoding_types: Optional[Dict[str, str]] = None,
        seed: int = None,
        init_files: Optional[Dict[str, str]] = None,
    ):
        """
        Initializes the mapped embeddings manager.

        Args:
            map_file_path (str): Path to the 'ts_embedding_map.csv' file.
            embedding_sizes (Dict[str, int]): A dictionary mapping category names
                (e.g., 'dam_id') to their desired embedding size (e.g., 10).
            encoding_types (Optional[Dict[str, str]], optional): A dictionary
                mapping category names to initialization types. Defaults to None.
            seed (int, optional): Random seed.
        """
        self.ts_map = None
        self.embedding_categories = []
        self.ts_map_info = {}
        self.embeddings = {}

        # Load the map and discover categories
        self._load_map(map_file_path)

        if encoding_types is None:
            encoding_types = {}

        if init_files is None:
            init_files = {}

        # Check if all required embedding sizes are provided
        for category in self.embedding_categories:
            if category not in embedding_sizes:
                raise ValueError(
                    f"Missing embedding_size for category: '{category}'. "
                    f"Please provide it in the embedding_sizes dictionary."
                )

        # Check category order consistency
        print(f"Using category order from CSV: {self.embedding_categories}")

        # Initialize an EmbeddingLayer for each category
        for category in self.embedding_categories:
            num_embeddings = self.ts_map_info[category]["num_embeddings"]
            embedding_size = embedding_sizes[category]
            encoding_type = encoding_types.get(category, None)  # Default to None
            init_file = init_files.get(category, None)

            self.embeddings[category] = EmbeddingLayer(
                num_embeddings=num_embeddings,
                embedding_size=embedding_size,
                encoding_type=encoding_type,
                seed=seed,
                init_file=init_file,
            )

    def _load_map(self, map_file_path: str):
        """Loads the ts_embedding_map.csv and infers embedding categories."""
        if not os.path.exists(map_file_path):
            raise FileNotFoundError(f"Map file not found at: {map_file_path}")

        map_df = pd.read_csv(map_file_path)

        if "ts_id" not in map_df.columns:
            raise ValueError("Map file must contain a 'ts_id' column.")

        # Ensure ts_id is integer before setting as index
        try:
            map_df["ts_id"] = map_df["ts_id"].astype(int)
        except ValueError:
            print(
                f"Warning: Could not cast 'ts_id' column in {map_file_path} to integer. This may cause lookup errors."
            )

        # Set ts_id as index for fast lookups
        self.ts_map = map_df.set_index("ts_id")

        # All other columns are assumed to be embedding categories
        self.embedding_categories = [
            col for col in self.ts_map.columns if col != "ts_id"
        ]

        self.ts_map_info = {}
        for category in self.embedding_categories:
            max_id = self.ts_map[category].max()
            num_embeddings = int(max_id + 1)  # Ensure it's a plain int
            self.ts_map_info[category] = {"num_embeddings": num_embeddings}

        print(f"Loaded map. Found categories: {self.embedding_categories}")
        print(f"Map info: {self.ts_map_info}")

    def __call__(self, ts_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Constructs the combined embeddings for a batch of time series IDs.
        Concatenation order is determined by self.embedding_categories.

        Args:
            ts_ids (np.ndarray): A 1D array of time series IDs.

        Returns:
            Tuple[np.ndarray, np.ndarray]:
                - mu_combined: (batch_size, total_embedding_dim)
                - var_combined: (batch_size, total_embedding_dim)
        """
        ts_ids = np.atleast_1d(ts_ids)

        # Ensure ts_ids are int for lookup
        ts_ids_int = ts_ids.astype(int)

        # Get the categorical indices for all ts_ids in the batch
        try:
            batch_map = self.ts_map.loc[ts_ids_int]
        except KeyError as e:
            print(f"Error: One or more ts_ids not found in the map: {e}")
            print(f"Attempted to find: {ts_ids_int}")
            print(f"Available map index: {self.ts_map.index.values}")
            raise

        mus = []
        vars_ = []

        # Fetch and collect embeddings for each category
        # The order of this loop determines the concatenation order
        for category in self.embedding_categories:
            cat_indices = batch_map[category].values
            cat_mu, cat_var = self.embeddings[category](cat_indices)
            mus.append(cat_mu)
            vars_.append(cat_var)

        # Concatenate along the feature dimension
        mu_combined = np.concatenate(mus, axis=1)
        var_combined = np.concatenate(vars_, axis=1)

        return mu_combined, var_combined

    def set_category_order(self, category_order: list):
        """
        Updates the concatenation order of the embedding categories.

        The new order MUST contain the exact same categories as the original map.

        Args:
            category_order (list): A list of category name strings in the
                                   desired new order.
        """
        print(f"Attempting to set new category order: {category_order}")

        # Validate that the new order contains the same categories
        original_categories = set(self.embeddings.keys())
        new_categories = set(category_order)

        if new_categories != original_categories:
            raise ValueError(
                f"New category order {new_categories} does not match "
                f"original categories {original_categories}"
            )

        # All checks passed, update the order
        self.embedding_categories = category_order
        print(f"Successfully set category order to: {self.embedding_categories}")

    def update_map(self, new_map_file_path: str):
        """
        Updates the internal ts_id-to-category mapping from a new CSV file.

        This is intended for scenarios (like testing) where the ts_id-to-category
        relationship might change, but the underlying categorical embeddings
        (e.g., 'wave', 'amplitude') are the same and have already been trained.

        The new map MUST be compatible:
        1. It must contain the exact same category columns as the original map.
        2. The maximum ID for each category in the new map must be LESS THAN
           the 'num_embeddings' the class was initialized with (i.e., no
           out-of-bounds indices).

        Args:
            new_map_file_path (str): Path to the new mapping CSV file.
        """
        print(f"Attempting to update map from: {new_map_file_path}")
        if not os.path.exists(new_map_file_path):
            raise FileNotFoundError(f"New map file not found at: {new_map_file_path}")

        map_df = pd.read_csv(new_map_file_path)

        # Validation Check 1: 'ts_id' column
        if "ts_id" not in map_df.columns:
            raise ValueError("New map file must contain a 'ts_id' column.")

        # Validation Check 2: Category columns
        # TODO: A more robust check might be against self.embeddings.keys()
        new_categories = [col for col in map_df.columns if col != "ts_id"]
        if set(new_categories) != set(self.embedding_categories):
            raise ValueError(
                f"New map categories {set(new_categories)} do not match "
                f"original categories {set(self.embedding_categories)}"
            )

        # Validation Check 3: Max IDs (Index Bounds)
        for category in self.embedding_categories:
            new_max_id = map_df[category].max()
            original_num_embeddings = self.ts_map_info[category]["num_embeddings"]

            # new_max_id must be < original_num_embeddings (since num_embeddings = max_id + 1)
            if new_max_id >= original_num_embeddings:
                raise ValueError(
                    f"Category '{category}': new max_id ({new_max_id}) is "
                    f"out of bounds for original num_embeddings ({original_num_embeddings})."
                )

        # All checks passed, update the map
        try:
            map_df["ts_id"] = map_df["ts_id"].astype(int)
        except ValueError:
            print(
                f"Warning: Could not cast 'ts_id' column in new map to integer. "
                "This may cause lookup errors."
            )

        self.ts_map = map_df.set_index("ts_id")
        print(f"Successfully updated ts_map from {new_map_file_path}")

    def update(
        self,
        ts_ids: np.ndarray,
        mu_deltas_combined: np.ndarray,
        var_deltas_combined: np.ndarray,
        accumulate: bool = False,
    ):
        """
        Fuses observation messages for each shared categorical embedding
        through its EmbeddingLayer.
        This method respects the order set in self.embedding_categories.

        Args:
            ts_ids (np.ndarray): 1D array of ts_ids in the batch.
                Shape: (batch_size,)
            mu_deltas_combined (np.ndarray): Deltas for the combined mu vectors.
                Shape: (batch_size, total_embedding_dim)
            var_deltas_combined (np.ndarray): Deltas for the combined var vectors.
                Shape: (batch_size, total_embedding_dim)
            accumulate (bool): If True, accumulate updates instead of applying immediately.
        """
        ts_ids = np.atleast_1d(ts_ids)

        # Ensure ts_ids are int for lookup
        ts_ids_int = ts_ids.astype(int)

        # Filter out dummy samples (ts_id = -1)
        valid_mask = ts_ids_int != -1
        ts_ids_int = ts_ids_int[valid_mask]

        # Also filter the deltas to match
        if not np.all(valid_mask):
            mu_deltas_combined = mu_deltas_combined[valid_mask]
            var_deltas_combined = var_deltas_combined[valid_mask]

        if ts_ids_int.size == 0:
            return

        # Get the categorical indices for all ts_ids in the batch
        try:
            batch_map = self.ts_map.loc[ts_ids_int]
        except KeyError as e:
            print(f"Error: One or more ts_ids not found in the map: {e}")
            print(f"Attempted to find: {ts_ids_int}")
            print(f"Available map index: {self.ts_map.index.values}")
            raise
        except pd.errors.InvalidIndexError as e:
            # This can happen if ts_ids has duplicates and is not sorted
            # .loc is faster but can be picky. Fallback to reindex.
            print(f"Warning: ts_ids index error ({e}). Falling back to reindex.")
            batch_map = self.ts_map.reindex(ts_ids_int)

        current_offset = 0
        # The order of this loop is critical and matches __call__
        for category in self.embedding_categories:
            embedding_layer = self.embeddings[category]
            embedding_size = embedding_layer.embedding_dim[1]

            # Slice the deltas for the current category
            # Shape: (batch_size, embedding_size)
            mu_delta_cat = mu_deltas_combined[
                :, current_offset : current_offset + embedding_size
            ]
            var_delta_cat = var_deltas_combined[
                :, current_offset : current_offset + embedding_size
            ]
            current_offset += embedding_size

            # Get the corresponding embedding indices for the batch
            # Shape: (batch_size,)
            cat_indices = batch_map[category].values

            # Apply the updates directly
            embedding_layer.update(
                cat_indices, mu_delta_cat, var_delta_cat, accumulate=accumulate
            )

    def apply_accumulated_updates(self):
        """
        Applies accumulated updates for all managed embedding layers.
        """
        for embedding_layer in self.embeddings.values():
            embedding_layer.apply_accumulated_updates()

    def save(self, out_dir_prefix: str):
        """
        Saves all managed embeddings.

        Args:
            out_dir_prefix (str): A prefix for the output files.
                (e.g., 'my_model/embeddings')
        """
        print(f"Saving embeddings with prefix: {out_dir_prefix}")
        for category, embedding_layer in self.embeddings.items():
            out_file = f"{out_dir_prefix}_{category}.npz"
            embedding_layer.save(out_file)
            print(f"Saved {category} embeddings to {out_file}")

    def load(self, in_dir_prefix: str):
        """
        Loads all managed embeddings. Assumes class was initialized with
        the *same* map and embedding_sizes.

        Args:
            in_dir_prefix (str): The prefix used during saving.
        """
        print(f"Loading embeddings from prefix: {in_dir_prefix}")
        for category, embedding_layer in self.embeddings.items():
            in_file = f"{in_dir_prefix}_{category}.npz"
            if not os.path.exists(in_file):
                print(f"Warning: Could not find embedding file: {in_file}")
                continue

            embedding_layer.load(in_file)
            print(f"Loaded {category} embeddings from {in_file}")
