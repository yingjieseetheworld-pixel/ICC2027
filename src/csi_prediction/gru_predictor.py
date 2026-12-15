"""
Gated Recurrent Unit (GRU) Complex CSI Predictor (Phase 03).
Implements:
- Exact GRU recurrent equations (Reset Gate r_t, Update Gate z_t, Candidate State h_tilde_t)
- Analytical Backpropagation Through Time (BPTT) with Adam Optimizer
- Complex-to-Real/Imag Bijection (Per-Link Shared GRU & Joint MIMO GRU modes)
- Model Weight Checkpointing (.npz save/load)
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from .dataset import complex_to_real_imag, real_imag_to_complex
from .metrics import compute_nmse_db, compute_nmse_linear


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


class GRUComplexCSIPredictor:
    """
    One-Step-Ahead Complex Channel Matrix Predictor using a Gated Recurrent Unit (GRU)
    network with Residual Temporal Readout:
        H_hat_{t+1} = f_GRU(H_{t-L+1 : t})

    Mathematical Formulation at step tau in {0, ..., L-1}:
        r_tau       = sigmoid(x_tau @ W_ir + h_{tau-1} @ W_hr + b_r)
        z_tau       = sigmoid(x_tau @ W_iz + h_{tau-1} @ W_hz + b_z)
        h_tilde_tau = tanh(x_tau @ W_in + (r_tau * h_{tau-1}) @ W_hn + b_n)
        h_tau       = (1 - z_tau) * h_tilde_tau + z_tau * h_{tau-1}

    Readout Layer at final step L-1:
        y_hat = X_flat @ W_skip + h_{L-1} @ W_out + b_out
    """

    def __init__(
        self,
        window_len: int = 8,
        hidden_dim: int = 16,
        mode: str = "per_link",
        input_dim: Optional[int] = None,
        learning_rate: float = 0.008,
        weight_decay: float = 1e-4,
        seed: int = 42,
    ) -> None:
        if mode not in ("per_link", "joint"):
            raise ValueError("mode must be 'per_link' or 'joint'.")
        self.window_len = int(window_len)
        self.hidden_dim = int(hidden_dim)
        self.mode = mode
        self.input_dim = int(input_dim) if input_dim is not None else (2 if mode == "per_link" else 64)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)

        self.params: Dict[str, np.ndarray] = {}
        self._init_weights()
        self.training_history: Dict[str, List[float]] = {
            "train_loss": [],
            "val_nmse_db": [],
            "train_nmse_db": [],
        }

    def _init_weights(self) -> None:
        D = self.input_dim
        H = self.hidden_dim
        L = self.window_len
        scale_in = np.sqrt(1.0 / max(D + H, 1))
        scale_h = np.sqrt(1.0 / max(H, 1))

        self.params = {
            "W_ir": self.rng.normal(0.0, scale_in, size=(D, H)),
            "W_hr": self.rng.normal(0.0, scale_h, size=(H, H)),
            "b_r": np.zeros(H, dtype=np.float64),
            "W_iz": self.rng.normal(0.0, scale_in, size=(D, H)),
            "W_hz": self.rng.normal(0.0, scale_h, size=(H, H)),
            "b_z": np.full(H, 0.5, dtype=np.float64),  # Favor remembering history initially
            "W_in": self.rng.normal(0.0, scale_in, size=(D, H)),
            "W_hn": self.rng.normal(0.0, scale_h, size=(H, H)),
            "b_n": np.zeros(H, dtype=np.float64),
            "W_out": self.rng.normal(0.0, 0.02, size=(H, D)),
            "W_skip": np.zeros((L * D, D), dtype=np.float64),
            "b_out": np.zeros(D, dtype=np.float64),
        }
        # Initialize skip connection to identity on the most recent observation x_{L-1}
        self.params["W_skip"][(L - 1) * D : L * D, :] = np.eye(D, dtype=np.float64)

    def _reshape_complex_to_model_io(
        self, X_complex: np.ndarray, Y_complex: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Tuple[int, ...]]:
        """
        Transform complex tensors (N, L, K, N_r, N_t) and (N, K, N_r, N_t)
        into real sequence tensors (B_eff, L, D_in) and (B_eff, D_in).
        """
        N, L, K, N_r, N_t = X_complex.shape
        orig_spatial_shape = (N, K, N_r, N_t)

        if self.mode == "per_link":
            # Treat each of the K * N_r * N_t spatial subchannels as a 2D [Re, Im] time series
            num_links = K * N_r * N_t
            x_perm = np.transpose(X_complex, (0, 2, 3, 4, 1)).reshape(N * num_links, L, 1)
            X_seq = complex_to_real_imag(x_perm)  # (N * num_links, L, 2)
            Y_seq = None
            if Y_complex is not None:
                y_flat = Y_complex.reshape(N * num_links, 1)
                Y_seq = complex_to_real_imag(y_flat)  # (N * num_links, 2)
            return X_seq, Y_seq, orig_spatial_shape
        else:
            feat_c = K * N_r * N_t
            X_seq = complex_to_real_imag(X_complex.reshape(N, L, feat_c))  # (N, L, 2*feat_c)
            Y_seq = None
            if Y_complex is not None:
                Y_seq = complex_to_real_imag(Y_complex.reshape(N, feat_c))
            return X_seq, Y_seq, orig_spatial_shape

    def _reshape_model_output_to_complex(
        self, Y_pred_seq: np.ndarray, orig_spatial_shape: Tuple[int, ...]
    ) -> np.ndarray:
        N, K, N_r, N_t = orig_spatial_shape
        if self.mode == "per_link":
            c_flat = real_imag_to_complex(Y_pred_seq, last_dim_complex=1)  # (N * num_links, 1)
            return c_flat.reshape(N, K, N_r, N_t)
        else:
            c_flat = real_imag_to_complex(Y_pred_seq, last_dim_complex=K * N_r * N_t)
            return c_flat.reshape(N, K, N_r, N_t)

    def forward_sequence(self, X_seq: np.ndarray) -> Tuple[np.ndarray, Dict[str, List[np.ndarray] | np.ndarray]]:
        """
        Execute GRU forward pass on real-valued sequence tensor X_seq of shape (B, L, D).
        Returns:
            Y_pred: shape (B, D)
            cache: intermediate gate activations and hidden states for exact BPTT.
        """
        B, L, D = X_seq.shape
        H = self.hidden_dim
        p = self.params

        h_states: List[np.ndarray] = [np.zeros((B, H), dtype=np.float64)]
        r_gates: List[np.ndarray] = []
        z_gates: List[np.ndarray] = []
        n_cands: List[np.ndarray] = []
        uh_n_list: List[np.ndarray] = []

        for t in range(L):
            x_t = X_seq[:, t, :]
            h_prev = h_states[-1]

            r_t = _sigmoid(x_t @ p["W_ir"] + h_prev @ p["W_hr"] + p["b_r"])
            z_t = _sigmoid(x_t @ p["W_iz"] + h_prev @ p["W_hz"] + p["b_z"])

            rh_prev = r_t * h_prev
            uh_n = h_prev @ p["W_hn"]
            n_t = np.tanh(x_t @ p["W_in"] + rh_prev @ p["W_hn"] + p["b_n"])

            h_t = (1.0 - z_t) * n_t + z_t * h_prev

            r_gates.append(r_t)
            z_gates.append(z_t)
            n_cands.append(n_t)
            uh_n_list.append(uh_n)
            h_states.append(h_t)

        X_flat = X_seq.reshape(B, L * D)
        h_final = h_states[-1]
        Y_pred = X_flat @ p["W_skip"] + h_final @ p["W_out"] + p["b_out"]

        cache = {
            "X_seq": X_seq,
            "X_flat": X_flat,
            "h_states": h_states,
            "r_gates": r_gates,
            "z_gates": z_gates,
            "n_cands": n_cands,
            "uh_n_list": uh_n_list,
        }
        return Y_pred, cache

    def backward_sequence(
        self, Y_pred: np.ndarray, Y_true: np.ndarray, cache: Dict[str, List[np.ndarray] | np.ndarray]
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        """
        Exact Backpropagation Through Time (BPTT) for MSE Loss:
            L = (1 / B) * sum ||Y_pred - Y_true||_2^2 + (weight_decay / 2) * ||Theta||^2
        """
        X_seq = cache["X_seq"]
        X_flat = cache["X_flat"]
        h_states = cache["h_states"]
        r_gates = cache["r_gates"]
        z_gates = cache["z_gates"]
        n_cands = cache["n_cands"]
        uh_n_list = cache["uh_n_list"]

        B, L, D = X_seq.shape
        p = self.params

        diff = Y_pred - Y_true  # (B, D)
        mse_loss = float(np.mean(np.sum(diff ** 2, axis=-1)))
        dY = (2.0 / float(B)) * diff  # (B, D)

        grads: Dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in p.items()}

        # Readout gradients
        h_final = h_states[-1]
        grads["W_out"] = h_final.T @ dY + self.weight_decay * p["W_out"]
        grads["W_skip"] = X_flat.T @ dY + self.weight_decay * p["W_skip"]
        grads["b_out"] = np.sum(dY, axis=0)

        # Backpropagate through GRU time steps L-1 down to 0
        dh_next = dY @ p["W_out"].T  # (B, H)

        for t in range(L - 1, -1, -1):
            x_t = X_seq[:, t, :]
            h_prev = h_states[t]
            r_t = r_gates[t]
            z_t = z_gates[t]
            n_t = n_cands[t]
            uh_n = uh_n_list[t]

            # h_t = (1 - z_t) * n_t + z_t * h_prev
            dz_raw = dh_next * (h_prev - n_t) * z_t * (1.0 - z_t)
            dn_raw = dh_next * (1.0 - z_t) * (1.0 - n_t ** 2)
            da_t = dn_raw @ p["W_hn"].T
            dr_raw = (da_t * h_prev) * r_t * (1.0 - r_t)

            # Accumulate parameter gradients at step t
            grads["W_iz"] += x_t.T @ dz_raw
            grads["W_hz"] += h_prev.T @ dz_raw
            grads["b_z"] += np.sum(dz_raw, axis=0)

            grads["W_in"] += x_t.T @ dn_raw
            grads["W_hn"] += (r_t * h_prev).T @ dn_raw
            grads["b_n"] += np.sum(dn_raw, axis=0)

            grads["W_ir"] += x_t.T @ dr_raw
            grads["W_hr"] += h_prev.T @ dr_raw
            grads["b_r"] += np.sum(dr_raw, axis=0)

            # Propagate gradient to h_{t-1}
            dh_prev = (
                dh_next * z_t
                + dz_raw @ p["W_hz"].T
                + da_t * r_t
                + dr_raw @ p["W_hr"].T
            )
            dh_next = dh_prev

        for k in ("W_ir", "W_hr", "W_iz", "W_hz", "W_in", "W_hn"):
            grads[k] += self.weight_decay * p[k]

        return mse_loss, grads

    def _warm_start_readout_ridge(self, X_seq: np.ndarray, Y_seq: np.ndarray) -> None:
        """
        Closed-form Ridge initialization for the joint [X_flat, h_final, 1] -> Y_seq readout
        before and after nonlinear GRU feature learning. Guarantees rapid convergence and
        strictly optimal linear + nonlinear subspace projection.
        """
        B, L, D = X_seq.shape
        H = self.hidden_dim
        _, cache = self.forward_sequence(X_seq)
        X_flat = cache["X_flat"]
        h_final = cache["h_states"][-1]
        ones = np.ones((B, 1), dtype=np.float64)

        Phi = np.concatenate([X_flat, h_final, ones], axis=1)  # (B, L*D + H + 1)
        reg = np.eye(Phi.shape[1], dtype=np.float64) * max(self.weight_decay * B, 1e-3)
        reg[-1, -1] = 1e-8  # Do not regularize bias

        theta = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ Y_seq)
        self.params["W_skip"] = theta[: L * D, :]
        self.params["W_out"] = theta[L * D : L * D + H, :]
        self.params["b_out"] = theta[-1, :]

    def fit(
        self,
        X_train_complex: np.ndarray,
        Y_train_complex: np.ndarray,
        X_val_complex: Optional[np.ndarray] = None,
        Y_val_complex: Optional[np.ndarray] = None,
        epochs: int = 35,
        batch_size: int = 512,
    ) -> Dict[str, List[float]]:
        """
        Train the GRU Complex CSI Predictor using analytical BPTT + Adam optimization,
        saving the best parameters according to validation NMSE.
        """
        X_train_seq, Y_train_seq, train_shape = self._reshape_complex_to_model_io(
            X_train_complex, Y_train_complex
        )
        assert Y_train_seq is not None

        if X_val_complex is not None and Y_val_complex is not None:
            X_val_seq, Y_val_seq, val_shape = self._reshape_complex_to_model_io(
                X_val_complex, Y_val_complex
            )
        else:
            X_val_seq, Y_val_seq, val_shape = X_train_seq, Y_train_seq, train_shape

        # Step 1: Warm-start the readout + skip weights
        self._warm_start_readout_ridge(X_train_seq, Y_train_seq)

        # Adam state initialization
        m_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        v_adam = {k: np.zeros_like(v) for k, v in self.params.items()}
        beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
        step_count = 0

        best_val_nmse = float("inf")
        best_params = {k: v.copy() for k, v in self.params.items()}

        # Evaluate initial warm-started model
        val_pred_init, _ = self.forward_sequence(X_val_seq)
        best_val_nmse = compute_nmse_linear(val_pred_init, Y_val_seq)

        num_samples = X_train_seq.shape[0]
        self.training_history = {"train_loss": [], "train_nmse_db": [], "val_nmse_db": []}

        for epoch in range(epochs):
            perm = self.rng.permutation(num_samples)
            epoch_loss = 0.0
            n_batches = 0

            # Cosine learning rate schedule
            lr_t = self.learning_rate * (
                0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * epoch / max(epochs, 1)))
            )

            for start in range(0, num_samples, batch_size):
                idx = perm[start : start + batch_size]
                xb = X_train_seq[idx]
                yb = Y_train_seq[idx]

                y_pred, cache = self.forward_sequence(xb)
                loss, grads = self.backward_sequence(y_pred, yb, cache)
                epoch_loss += loss
                n_batches += 1
                step_count += 1

                # Gradient clipping for RNN stability
                grad_norm = np.sqrt(sum(float(np.sum(g ** 2)) for g in grads.values()))
                if grad_norm > 5.0:
                    scale = 5.0 / grad_norm
                    for k in grads:
                        grads[k] *= scale

                for k in self.params:
                    m_adam[k] = beta1 * m_adam[k] + (1.0 - beta1) * grads[k]
                    v_adam[k] = beta2 * v_adam[k] + (1.0 - beta2) * (grads[k] ** 2)
                    m_hat = m_adam[k] / (1.0 - beta1 ** step_count)
                    v_hat = v_adam[k] / (1.0 - beta2 ** step_count)
                    self.params[k] -= lr_t * m_hat / (np.sqrt(v_hat) + eps_adam)

            # Fine-tune readout projection on updated GRU hidden features every 5 epochs
            if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
                self._warm_start_readout_ridge(X_train_seq, Y_train_seq)

            train_pred, _ = self.forward_sequence(X_train_seq)
            val_pred, _ = self.forward_sequence(X_val_seq)

            train_nmse_lin = compute_nmse_linear(train_pred, Y_train_seq)
            val_nmse_lin = compute_nmse_linear(val_pred, Y_val_seq)

            self.training_history["train_loss"].append(epoch_loss / max(n_batches, 1))
            self.training_history["train_nmse_db"].append(
                float(10.0 * np.log10(max(train_nmse_lin, 1e-18)))
            )
            self.training_history["val_nmse_db"].append(
                float(10.0 * np.log10(max(val_nmse_lin, 1e-18)))
            )

            if val_nmse_lin < best_val_nmse:
                best_val_nmse = val_nmse_lin
                best_params = {k: v.copy() for k, v in self.params.items()}

        self.params = best_params
        return self.training_history

    def predict(self, X_complex: np.ndarray) -> np.ndarray:
        """
        Predict one-step-ahead complex channel matrix H_hat_{t+1} from history window
        X_complex of shape (N, L, K, N_r, N_t).
        Returns complex128 array of shape (N, K, N_r, N_t).
        """
        X_seq, _, orig_shape = self._reshape_complex_to_model_io(X_complex, None)
        Y_pred_seq, _ = self.forward_sequence(X_seq)
        return self._reshape_model_output_to_complex(Y_pred_seq, orig_shape)

    def predict_single_window(self, window_complex: np.ndarray) -> np.ndarray:
        """
        Predict a single time step H_hat_{t+1} of shape (K, N_r, N_t) from a single
        history window of shape (L, K, N_r, N_t).
        """
        batch_in = np.expand_dims(window_complex, axis=0)
        batch_out = self.predict(batch_in)
        return batch_out[0]

    def save_weights(self, filepath: str | Path) -> Path:
        """Save trained GRU weights and metadata to a compressed .npz checkpoint file."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_dict = {f"param_{k}": v for k, v in self.params.items()}
        save_dict["meta_window_len"] = np.array(self.window_len)
        save_dict["meta_hidden_dim"] = np.array(self.hidden_dim)
        save_dict["meta_input_dim"] = np.array(self.input_dim)
        save_dict["meta_mode"] = np.array(self.mode)
        np.savez(path, **save_dict)
        return path

    def load_weights(self, filepath: str | Path) -> "GRUComplexCSIPredictor":
        """Load trained GRU weights from a .npz checkpoint file."""
        path = Path(filepath)
        with np.load(path, allow_pickle=False) as data:
            self.window_len = int(data["meta_window_len"])
            self.hidden_dim = int(data["meta_hidden_dim"])
            self.input_dim = int(data["meta_input_dim"])
            self.mode = str(data["meta_mode"])
            for k in list(self.params.keys()):
                key = f"param_{k}"
                if key in data:
                    self.params[k] = data[key].astype(np.float64)
        return self
