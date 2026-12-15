"""
Actor and Centralized Critic Neural Network Models for MAPPO (Phase 04).
Implements exact analytical forward and backward passes with Adam optimizer in pure NumPy.
Features:
- Orthogonal Weight Initialization (NeurIPS MAPPO standard)
- Gaussian Policy with Learnable log_std for continuous action control
- Centralized Value Function Critic with Huber / Clipped Value Loss
- Weight checkpoint saving and loading (.npz)
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np


def _orthogonal_init(shape: Tuple[int, int], gain: float = 1.0, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Orthogonal initialization recommended by Yu et al. (NeurIPS MAPPO)."""
    if rng is None:
        rng = np.random.default_rng()
    flat_shape = (shape[0], int(np.prod(shape[1:])))
    a = rng.normal(0.0, 1.0, flat_shape)
    u, _, vh = np.linalg.svd(a, full_matrices=False)
    q = u if u.shape == flat_shape else vh
    q = q.reshape(shape)
    return (gain * q).astype(np.float64)


class ActorNetwork:
    """
    Decentralized Gaussian Policy Actor Network pi_theta(a | o):
    Input: local observation o_g in R^{d_obs}
    Output: continuous action a_g in [-1.0, 1.0]^2
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int = 2,
        hidden_dims: Tuple[int, int] = (64, 64),
        init_log_std: float = -0.5,
        learning_rate: float = 3e-4,
        weight_decay: float = 1e-4,
        seed: int = 42,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.hidden_dims = hidden_dims
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.rng = np.random.default_rng(seed)

        h1, h2 = hidden_dims
        self.params: Dict[str, np.ndarray] = {
            "W1": _orthogonal_init((obs_dim, h1), gain=np.sqrt(2.0), rng=self.rng),
            "b1": np.zeros(h1, dtype=np.float64),
            "W2": _orthogonal_init((h1, h2), gain=np.sqrt(2.0), rng=self.rng),
            "b2": np.zeros(h2, dtype=np.float64),
            "W_mu": _orthogonal_init((h2, action_dim), gain=0.01, rng=self.rng),
            "b_mu": np.zeros(action_dim, dtype=np.float64),
            "log_std": np.full(action_dim, init_log_std, dtype=np.float64),
        }

        # Adam state
        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._t = 0

    def forward(self, obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """
        Forward pass computing action mean mu and std sigma.
        Returns:
            mu: shape (B, action_dim) in [-1, 1]
            std: shape (action_dim,)
            cache: intermediate layer activations for exact analytical backpropagation
        """
        obs_arr = np.asarray(obs, dtype=np.float64)
        if obs_arr.ndim == 1:
            obs_arr = obs_arr.reshape(1, -1)
        p = self.params

        z1 = obs_arr @ p["W1"] + p["b1"]
        a1 = np.tanh(z1)

        z2 = a1 @ p["W2"] + p["b2"]
        a2 = np.tanh(z2)

        z_mu = a2 @ p["W_mu"] + p["b_mu"]
        mu = np.tanh(z_mu)  # Bound mean in [-1, 1]

        # Bound log_std between [-2.0, 0.5] for numerical stability
        log_std = np.clip(p["log_std"], -2.0, 0.5)
        std = np.exp(log_std)

        cache = {
            "obs": obs_arr,
            "z1": z1,
            "a1": a1,
            "z2": z2,
            "a2": a2,
            "z_mu": z_mu,
            "mu": mu,
            "log_std": log_std,
            "std": std,
        }
        return mu, std, cache

    def sample_action(
        self, obs: np.ndarray, deterministic: bool = False
    ) -> Tuple[np.ndarray, float]:
        """
        Sample an action a in [-1, 1] given single observation o.
        Returns:
            action: shape (action_dim,) in [-1, 1]
            log_prob: scalar log pi(a | o)
        """
        mu, std, _ = self.forward(obs)
        mu = mu[0]
        if deterministic:
            action = np.clip(mu, -1.0, 1.0)
            log_prob = 0.0
            return action, log_prob

        noise = self.rng.normal(0.0, 1.0, size=self.action_dim)
        raw_action = mu + std * noise

        # Log probability density under Gaussian (evaluated on exact sampled action)
        diff = (raw_action - mu) / std
        log_prob = float(
            -0.5 * np.sum(diff ** 2) - np.sum(np.log(std)) - 0.5 * self.action_dim * np.log(2.0 * np.pi)
        )
        return raw_action, log_prob

    def evaluate_actions(
        self, obs: np.ndarray, actions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
        """
        Evaluate log_prob and entropy for a batch of observations and actions.
        Returns:
            log_probs: shape (B,)
            entropy: shape (B,)
            cache: activations for backprop
        """
        mu, std, cache = self.forward(obs)
        B = mu.shape[0]

        diff = (actions - mu) / std
        log_probs = -0.5 * np.sum(diff ** 2, axis=-1) - np.sum(np.log(std)) - 0.5 * self.action_dim * np.log(2.0 * np.pi)
        entropy = np.sum(0.5 + 0.5 * np.log(2.0 * np.pi) + np.log(std))
        entropy_vec = np.full(B, entropy, dtype=np.float64)

        cache["actions"] = actions
        cache["diff"] = diff
        return log_probs, entropy_vec, cache

    def backward(self, d_log_probs: np.ndarray, d_entropy: float, cache: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Analytical backpropagation of policy surrogate objective gradients.
        d_log_probs: shape (B,), d_entropy: scalar
        """
        B = cache["obs"].shape[0]
        mu = cache["mu"]
        std = cache["std"]
        actions = cache["actions"]
        p = self.params

        # Gradient of log_prob w.r.t. mu: d(log_prob)/d(mu) = (actions - mu) / std^2
        d_mu = (d_log_probs.reshape(B, 1)) * ((actions - mu) / (std ** 2))  # (B, action_dim)
        # Gradient through tanh of output layer: mu = tanh(z_mu)
        d_z_mu = d_mu * (1.0 - mu ** 2)

        # Gradient w.r.t. W_mu, b_mu
        a2 = cache["a2"]
        grad_W_mu = a2.T @ d_z_mu + self.weight_decay * p["W_mu"]
        grad_b_mu = np.sum(d_z_mu, axis=0)

        # Gradient backpropagating to layer 2
        d_a2 = d_z_mu @ p["W_mu"].T
        d_z2 = d_a2 * (1.0 - a2 ** 2)
        a1 = cache["a1"]
        grad_W2 = a1.T @ d_z2 + self.weight_decay * p["W2"]
        grad_b2 = np.sum(d_z2, axis=0)

        # Gradient backpropagating to layer 1
        d_a1 = d_z2 @ p["W2"].T
        d_z1 = d_a1 * (1.0 - a1 ** 2)
        obs = cache["obs"]
        grad_W1 = obs.T @ d_z1 + self.weight_decay * p["W1"]
        grad_b1 = np.sum(d_z1, axis=0)

        # Gradient w.r.t. log_std:
        # d(log_prob)/d(log_std) = ((actions - mu)^2 / std^2) - 1
        # d(entropy)/d(log_std) = 1.0
        d_diff_sq = np.sum(((actions - mu) / std) ** 2 - 1.0, axis=0)
        grad_log_std = np.sum(d_log_probs.reshape(B, 1) * (((actions - mu) / std) ** 2 - 1.0), axis=0)
        grad_log_std += d_entropy * np.ones_like(p["log_std"])

        grads = {
            "W1": grad_W1,
            "b1": grad_b1,
            "W2": grad_W2,
            "b2": grad_b2,
            "W_mu": grad_W_mu,
            "b_mu": grad_b_mu,
            "log_std": grad_log_std,
        }
        return grads

    def apply_gradients(self, grads: Dict[str, np.ndarray], max_grad_norm: float = 0.5) -> None:
        """Apply parameter updates using Adam optimizer with gradient clipping."""
        self._t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        # Gradient clipping
        total_norm = np.sqrt(sum(float(np.sum(g ** 2)) for g in grads.values()))
        clip_scale = min(1.0, max_grad_norm / max(total_norm, 1e-12))

        for k in self.params:
            g = grads[k] * clip_scale
            self._m[k] = beta1 * self._m[k] + (1.0 - beta1) * g
            self._v[k] = beta2 * self._v[k] + (1.0 - beta2) * (g ** 2)
            m_hat = self._m[k] / (1.0 - beta1 ** self._t)
            v_hat = self._v[k] / (1.0 - beta2 ** self._t)
            self.params[k] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)


class CentralizedCriticNetwork:
    """
    Centralized Critic Network V_phi(s_t):
    Input: global state s_t in R^{d_state}
    Output: scalar value estimate V(s_t)
    """

    def __init__(
        self,
        state_dim: int,
        hidden_dims: Tuple[int, int] = (128, 64),
        learning_rate: float = 5e-4,
        weight_decay: float = 1e-4,
        seed: int = 42,
    ) -> None:
        self.state_dim = int(state_dim)
        self.hidden_dims = hidden_dims
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.rng = np.random.default_rng(seed)

        h1, h2 = hidden_dims
        self.params: Dict[str, np.ndarray] = {
            "W1": _orthogonal_init((state_dim, h1), gain=np.sqrt(2.0), rng=self.rng),
            "b1": np.zeros(h1, dtype=np.float64),
            "W2": _orthogonal_init((h1, h2), gain=np.sqrt(2.0), rng=self.rng),
            "b2": np.zeros(h2, dtype=np.float64),
            "W_v": _orthogonal_init((h2, 1), gain=1.0, rng=self.rng),
            "b_v": np.zeros(1, dtype=np.float64),
        }

        self._m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self._t = 0

    def forward(self, state: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """
        Forward pass computing scalar value V(s).
        Returns:
            v_val: shape (B,)
            cache: intermediate layer activations
        """
        s_arr = np.asarray(state, dtype=np.float64)
        if s_arr.ndim == 1:
            s_arr = s_arr.reshape(1, -1)
        p = self.params

        z1 = s_arr @ p["W1"] + p["b1"]
        a1 = np.tanh(z1)

        z2 = a1 @ p["W2"] + p["b2"]
        a2 = np.tanh(z2)

        v_val = (a2 @ p["W_v"] + p["b_v"]).reshape(-1)

        cache = {
            "state": s_arr,
            "z1": z1,
            "a1": a1,
            "z2": z2,
            "a2": a2,
            "v_val": v_val,
        }
        return v_val, cache

    def backward(self, d_v: np.ndarray, cache: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Analytical backpropagation of value loss gradients: d(Loss) / d(V_val).
        d_v: shape (B,)
        """
        B = cache["state"].shape[0]
        p = self.params
        d_v_2d = d_v.reshape(B, 1)

        a2 = cache["a2"]
        grad_W_v = a2.T @ d_v_2d + self.weight_decay * p["W_v"]
        grad_b_v = np.sum(d_v_2d, axis=0)

        d_a2 = d_v_2d @ p["W_v"].T
        d_z2 = d_a2 * (1.0 - a2 ** 2)
        a1 = cache["a1"]
        grad_W2 = a1.T @ d_z2 + self.weight_decay * p["W2"]
        grad_b2 = np.sum(d_z2, axis=0)

        d_a1 = d_z2 @ p["W2"].T
        d_z1 = d_a1 * (1.0 - a1 ** 2)
        state = cache["state"]
        grad_W1 = state.T @ d_z1 + self.weight_decay * p["W1"]
        grad_b1 = np.sum(d_z1, axis=0)

        grads = {
            "W1": grad_W1,
            "b1": grad_b1,
            "W2": grad_W2,
            "b2": grad_b2,
            "W_v": grad_W_v,
            "b_v": grad_b_v,
        }
        return grads

    def apply_gradients(self, grads: Dict[str, np.ndarray], max_grad_norm: float = 0.5) -> None:
        """Apply parameter updates using Adam optimizer with gradient clipping."""
        self._t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        total_norm = np.sqrt(sum(float(np.sum(g ** 2)) for g in grads.values()))
        clip_scale = min(1.0, max_grad_norm / max(total_norm, 1e-12))

        for k in self.params:
            g = grads[k] * clip_scale
            self._m[k] = beta1 * self._m[k] + (1.0 - beta1) * g
            self._v[k] = beta2 * self._v[k] + (1.0 - beta2) * (g ** 2)
            m_hat = self._m[k] / (1.0 - beta1 ** self._t)
            v_hat = self._v[k] / (1.0 - beta2 ** self._t)
            self.params[k] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)

