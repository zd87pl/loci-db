"""Pure-NumPy parallel PPO trainer for the LOCI-Fitness quadruped navigation demo.

Trains an ablation of 8 seeds x 2 conditions ("baseline" sparse reward only vs.
"loci_fitness" sparse reward + real LOCI PredictThenRetrieve novelty bonus)
using multiprocessing ("spawn") with single-threaded BLAS per worker.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ROLLING_WINDOW = 15
FINAL_WINDOW = 20
LATENCY_SAMPLE_CAP = 2000
_THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def _import_env_classes() -> tuple[type[Any], type[Any]]:
    """Lazily import sibling env and LOCI config modules for both package and CLI runs."""
    if __package__:
        from .env import QuadrupedMazeEnv
        from .loci_fitness import LociNoveltyConfig
    else:
        repo_root = Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from examples.walking_fitness_demo.env import QuadrupedMazeEnv
        from examples.walking_fitness_demo.loci_fitness import LociNoveltyConfig
    return QuadrupedMazeEnv, LociNoveltyConfig


def _worker_init() -> None:
    """Keep BLAS/OpenMP single-threaded inside each spawned training worker."""
    for key in _THREAD_ENV_KEYS:
        os.environ[key] = "1"


def _orthogonal_init(
    rng: np.random.Generator,
    rows: int,
    cols: int,
    gain: float = 1.0,
) -> np.ndarray:
    """Orthogonal matrix initialization matching standard PPO conventions."""
    mat = rng.standard_normal((rows, cols), dtype=np.float64)
    if rows < cols:
        mat = mat.T
    q, r = np.linalg.qr(mat, mode="reduced")
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    q = q * signs
    if rows < cols:
        q = q.T
    return np.ascontiguousarray(gain * q, dtype=np.float64)


def _softmax(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Numerically stable softmax returning (probs, log_probs)."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_shifted = np.exp(shifted)
    sum_exp = np.sum(exp_shifted, axis=-1, keepdims=True)
    log_probs = shifted - np.log(sum_exp)
    probs = exp_shifted / sum_exp
    return probs, log_probs


@dataclass
class PPOConfig:
    """Hyperparameters and execution configuration for multi-seed PPO training."""

    seeds: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)
    episodes: int = 320
    update_every_episodes: int = 4
    ppo_epochs: int = 4
    minibatch_size: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.010
    value_coef: float = 0.5
    lr: float = 4.5e-3
    lr_end_scale: float = 0.30
    max_grad_norm: float = 0.5
    hidden_dim: int = 64
    max_steps: int = 120
    control_substeps: int = 90
    loci_beta: float = 0.25
    loci_search_radius: float | None = None
    loci_revisit_merge_dist_m: float | None = None
    num_workers: int = 16
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-5
    obs_clip: float = 5.0
    rolling_window: int = ROLLING_WINDOW
    final_window: int = FINAL_WINDOW
    target_kl: float | None = None


@dataclass
class RunningObsNorm:
    """Welford online observation normalizer clipped to [-clip, clip]."""

    obs_dim: int
    clip: float = 5.0
    eps: float = 1e-6
    count: float = 0.0
    _mean: np.ndarray = field(init=False, repr=False)
    _m2: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._mean = np.zeros(self.obs_dim, dtype=np.float64)
        self._m2 = np.zeros(self.obs_dim, dtype=np.float64)

    @property
    def mean(self) -> np.ndarray:
        return self._mean.astype(np.float32)

    @property
    def var(self) -> np.ndarray:
        if self.count <= 1.0:
            return np.ones(self.obs_dim, dtype=np.float64)
        return np.maximum(self._m2 / self.count, self.eps)

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.var).astype(np.float32)

    def update(self, obs_batch: np.ndarray) -> None:
        """Update running mean and variance with a single obs (D,) or batch (B, D)."""
        arr = np.asarray(obs_batch, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        batch_count = float(arr.shape[0])
        if batch_count == 0.0:
            return
        batch_mean = np.mean(arr, axis=0)
        batch_m2 = np.sum((arr - batch_mean) ** 2, axis=0)

        if self.count == 0.0:
            self._mean = batch_mean
            self._m2 = batch_m2
            self.count = batch_count
            return

        total_count = self.count + batch_count
        delta = batch_mean - self._mean
        self._mean = self._mean + delta * (batch_count / total_count)
        self._m2 = self._m2 + batch_m2 + (delta**2) * (self.count * batch_count / total_count)
        self.count = total_count

    def normalize(self, obs: np.ndarray) -> np.ndarray:
        """Normalize an observation vector or batch using current running stats."""
        arr = np.asarray(obs, dtype=np.float64)
        if self.count <= 1.0:
            return np.clip(arr, -self.clip, self.clip).astype(np.float32)
        normed = (arr - self._mean) / np.sqrt(self.var)
        return np.clip(normed, -self.clip, self.clip).astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return {
            "obs_dim": self.obs_dim,
            "clip": self.clip,
            "eps": self.eps,
            "count": self.count,
            "mean": self._mean.copy(),
            "m2": self._m2.copy(),
        }

    @classmethod
    def from_mean_std(
        cls,
        obs_mean: np.ndarray,
        obs_std: np.ndarray,
        clip: float = 5.0,
        eps: float = 1e-6,
    ) -> RunningObsNorm:
        mean_arr = np.asarray(obs_mean, dtype=np.float64)
        std_arr = np.asarray(obs_std, dtype=np.float64)
        norm = cls(obs_dim=int(mean_arr.shape[0]), clip=clip, eps=eps)
        norm._mean = mean_arr.copy()
        norm.count = 1000.0
        norm._m2 = np.maximum(std_arr**2, eps) * norm.count
        return norm


class ActorCriticMLP:
    """Two-hidden-layer tanh Actor-Critic MLP with exact analytical PPO backprop and Adam."""

    PARAM_NAMES = ("w1", "b1", "w2", "b2", "w_pi", "b_pi", "w_v", "b_v")

    def __init__(
        self,
        obs_dim: int,
        num_actions: int = 5,
        hidden_dim: int = 64,
        seed: int = 0,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.num_actions = int(num_actions)
        self.hidden_dim = int(hidden_dim)

        rng = np.random.default_rng(seed)
        sqrt2 = float(np.sqrt(2.0))
        self.params: dict[str, np.ndarray] = {
            "w1": _orthogonal_init(rng, self.obs_dim, self.hidden_dim, gain=sqrt2),
            "b1": np.zeros(self.hidden_dim, dtype=np.float64),
            "w2": _orthogonal_init(rng, self.hidden_dim, self.hidden_dim, gain=sqrt2),
            "b2": np.zeros(self.hidden_dim, dtype=np.float64),
            "w_pi": _orthogonal_init(rng, self.hidden_dim, self.num_actions, gain=0.01),
            "b_pi": np.zeros(self.num_actions, dtype=np.float64),
            "w_v": _orthogonal_init(rng, self.hidden_dim, 1, gain=1.0),
            "b_v": np.zeros(1, dtype=np.float64),
        }
        self._adam_m: dict[str, np.ndarray] = {
            name: np.zeros_like(arr) for name, arr in self.params.items()
        }
        self._adam_v: dict[str, np.ndarray] = {
            name: np.zeros_like(arr) for name, arr in self.params.items()
        }
        self._adam_step = 0

    def forward(
        self,
        obs_batch: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Run forward pass returning (action_probs, values, cache)."""
        x = np.asarray(obs_batch, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        p = self.params
        z1 = x @ p["w1"] + p["b1"]
        h1 = np.tanh(z1)
        z2 = h1 @ p["w2"] + p["b2"]
        h2 = np.tanh(z2)
        logits = h2 @ p["w_pi"] + p["b_pi"]
        probs, log_probs = _softmax(logits)
        values = (h2 @ p["w_v"] + p["b_v"]).reshape(-1)
        cache = {
            "x": x,
            "h1": h1,
            "h2": h2,
            "logits": logits,
            "probs": probs,
            "log_probs": log_probs,
            "values": values,
        }
        return probs, values, cache

    def act(
        self,
        obs: np.ndarray,
        rng: np.random.Generator | None = None,
        deterministic: bool = False,
    ) -> tuple[int, float, float]:
        """Select an action and return (action, log_prob, value)."""
        probs, values, cache = self.forward(obs)
        p_row = probs[0]
        lp_row = cache["log_probs"][0]
        if deterministic:
            action = int(np.argmax(p_row))
        else:
            generator = rng if rng is not None else np.random.default_rng()
            action = int(generator.choice(self.num_actions, p=p_row))
        return action, float(lp_row[action]), float(values[0])

    def evaluate_and_grad(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        old_log_probs: np.ndarray,
        advantages: np.ndarray,
        returns: np.ndarray,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.015,
        value_coef: float = 0.5,
    ) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        """Compute exact analytical gradients and PPO loss metrics for a minibatch."""
        x = np.asarray(obs, dtype=np.float64)
        acts = np.asarray(actions, dtype=np.int64)
        old_lp = np.asarray(old_log_probs, dtype=np.float64)
        adv = np.asarray(advantages, dtype=np.float64)
        ret = np.asarray(returns, dtype=np.float64)
        batch_size = x.shape[0]
        inv_b = 1.0 / float(batch_size)

        probs, values, cache = self.forward(x)
        log_probs = cache["log_probs"]
        h1 = cache["h1"]
        h2 = cache["h2"]
        idx = np.arange(batch_size)

        chosen_lp = log_probs[idx, acts]
        log_ratio = chosen_lp - old_lp
        ratio = np.exp(np.clip(log_ratio, -20.0, 20.0))

        unclipped = ratio * adv
        clipped_ratio = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
        clipped = clipped_ratio * adv
        policy_loss = float(-np.mean(np.minimum(unclipped, clipped)))

        # Active region of min(ratio * A, clip(ratio) * A)
        active = ((adv >= 0.0) & (ratio <= 1.0 + clip_eps)) | (
            (adv < 0.0) & (ratio >= 1.0 - clip_eps)
        )
        d_chosen_lp = -inv_b * np.where(active, ratio * adv, 0.0)

        # Entropy bonus H = -sum(p * log p)
        entropy_per_row = -np.sum(probs * log_probs, axis=-1)
        entropy = float(np.mean(entropy_per_row))

        # Combine policy and entropy gradients with respect to logits
        d_logits = -d_chosen_lp[:, None] * probs
        d_logits[idx, acts] += d_chosen_lp
        d_logits += (entropy_coef * inv_b) * probs * (log_probs + entropy_per_row[:, None])

        # Value loss = 0.5 * MSE(V, returns)
        val_err = values - ret
        value_loss = float(0.5 * np.mean(val_err**2))
        d_values = (value_coef * inv_b) * val_err

        total_loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

        p = self.params
        grads: dict[str, np.ndarray] = {}
        grads["w_pi"] = h2.T @ d_logits
        grads["b_pi"] = np.sum(d_logits, axis=0)
        grads["w_v"] = h2.T @ d_values[:, None]
        grads["b_v"] = np.array([np.sum(d_values)], dtype=np.float64)

        d_h2 = d_logits @ p["w_pi"].T + d_values[:, None] @ p["w_v"].T
        d_z2 = d_h2 * (1.0 - h2 * h2)
        grads["w2"] = h1.T @ d_z2
        grads["b2"] = np.sum(d_z2, axis=0)

        d_h1 = d_z2 @ p["w2"].T
        d_z1 = d_h1 * (1.0 - h1 * h1)
        grads["w1"] = x.T @ d_z1
        grads["b1"] = np.sum(d_z1, axis=0)

        approx_kl = float(np.mean((ratio - 1.0) - log_ratio))
        clip_frac = float(np.mean(np.abs(ratio - 1.0) > clip_eps))
        metrics = {
            "total_loss": float(total_loss),
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy,
            "clip_frac": clip_frac,
            "approx_kl": approx_kl,
        }
        return grads, metrics

    def _adam_update(
        self,
        grads: dict[str, np.ndarray],
        lr: float,
        max_grad_norm: float,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-5,
    ) -> float:
        total_sq = sum(float(np.sum(grads[name] ** 2)) for name in self.PARAM_NAMES)
        grad_norm = float(np.sqrt(total_sq))
        scale = 1.0
        if max_grad_norm > 0.0 and grad_norm > max_grad_norm:
            scale = max_grad_norm / (grad_norm + 1e-12)

        self._adam_step += 1
        bc1 = 1.0 - beta1**self._adam_step
        bc2 = 1.0 - beta2**self._adam_step
        for name in self.PARAM_NAMES:
            g = grads[name] * scale
            m = beta1 * self._adam_m[name] + (1.0 - beta1) * g
            v = beta2 * self._adam_v[name] + (1.0 - beta2) * (g * g)
            self._adam_m[name] = m
            self._adam_v[name] = v
            m_hat = m / bc1
            v_hat = v / bc2
            self.params[name] = self.params[name] - lr * m_hat / (np.sqrt(v_hat) + eps)
        return grad_norm

    def ppo_update(
        self,
        rollout_batch: dict[str, np.ndarray],
        config: PPOConfig,
        rng: np.random.Generator | None = None,
        lr: float | None = None,
    ) -> dict[str, float]:
        """Run PPO epochs over a collected rollout batch and return mean update stats."""
        obs = np.asarray(rollout_batch["obs"], dtype=np.float64)
        actions = np.asarray(rollout_batch["actions"], dtype=np.int64)
        old_log_probs = np.asarray(rollout_batch["log_probs"], dtype=np.float64)
        advantages = np.asarray(rollout_batch["advantages"], dtype=np.float64)
        returns = np.asarray(rollout_batch["returns"], dtype=np.float64)

        num_samples = obs.shape[0]
        if num_samples == 0:
            return {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "clip_frac": 0.0,
                "approx_kl": 0.0,
            }

        generator = rng if rng is not None else np.random.default_rng()
        mb_size = max(1, min(config.minibatch_size, num_samples))

        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        clip_fracs: list[float] = []
        approx_kls: list[float] = []

        stop_early = False
        for _epoch in range(config.ppo_epochs):
            perm = generator.permutation(num_samples)
            for start in range(0, num_samples, mb_size):
                mb_idx = perm[start : start + mb_size]
                mb_adv = advantages[mb_idx]
                if mb_adv.size > 1:
                    adv_std = float(np.std(mb_adv))
                    mb_adv = (mb_adv - float(np.mean(mb_adv))) / (adv_std + 1e-8)

                grads, stats = self.evaluate_and_grad(
                    obs=obs[mb_idx],
                    actions=actions[mb_idx],
                    old_log_probs=old_log_probs[mb_idx],
                    advantages=mb_adv,
                    returns=returns[mb_idx],
                    clip_eps=config.clip_eps,
                    entropy_coef=config.entropy_coef,
                    value_coef=config.value_coef,
                )
                self._adam_update(
                    grads=grads,
                    lr=config.lr if lr is None else lr,
                    max_grad_norm=config.max_grad_norm,
                    beta1=config.adam_beta1,
                    beta2=config.adam_beta2,
                    eps=config.adam_eps,
                )
                policy_losses.append(stats["policy_loss"])
                value_losses.append(stats["value_loss"])
                entropies.append(stats["entropy"])
                clip_fracs.append(stats["clip_frac"])
                approx_kls.append(stats["approx_kl"])
                if config.target_kl is not None and stats["approx_kl"] > 1.5 * config.target_kl:
                    stop_early = True
                    break
            if stop_early:
                break

        return {
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "entropy": float(np.mean(entropies)),
            "clip_frac": float(np.mean(clip_fracs)),
            "approx_kl": float(np.mean(approx_kls)),
        }

    def copy_params(self) -> dict[str, np.ndarray]:
        return {name: self.params[name].copy() for name in self.PARAM_NAMES}

    def save_npz(
        self,
        path: str | Path,
        obs_mean: np.ndarray,
        obs_std: np.ndarray,
        meta: dict[str, Any] | None = None,
    ) -> Path:
        """Save policy weights, observation normalizer stats, and metadata to .npz."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "obs_dim": np.array(self.obs_dim, dtype=np.int64),
            "num_actions": np.array(self.num_actions, dtype=np.int64),
            "hidden_dim": np.array(self.hidden_dim, dtype=np.int64),
            "obs_mean": np.asarray(obs_mean, dtype=np.float32),
            "obs_std": np.asarray(obs_std, dtype=np.float32),
            "meta_json": np.array(json.dumps(meta or {})),
        }
        for name in self.PARAM_NAMES:
            payload[name] = self.params[name].astype(np.float32)
        np.savez_compressed(out_path, **payload)
        return out_path

    @classmethod
    def load_npz(
        cls,
        path: str | Path,
    ) -> tuple[ActorCriticMLP, np.ndarray, np.ndarray, dict[str, Any]]:
        """Load policy, (obs_mean, obs_std), and metadata saved by save_npz."""
        with np.load(Path(path), allow_pickle=False) as data:
            obs_dim = int(data["obs_dim"])
            num_actions = int(data["num_actions"])
            hidden_dim = int(data["hidden_dim"])
            model = cls(obs_dim=obs_dim, num_actions=num_actions, hidden_dim=hidden_dim, seed=0)
            for name in cls.PARAM_NAMES:
                model.params[name] = data[name].astype(np.float64)
            obs_mean = data["obs_mean"].astype(np.float32)
            obs_std = data["obs_std"].astype(np.float32)
            meta_raw = str(data["meta_json"].item()) if "meta_json" in data else "{}"
            meta = json.loads(meta_raw)
        return model, obs_mean, obs_std, meta


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    next_values: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimation with proper truncation bootstrapping."""
    n = rewards.shape[0]
    advantages = np.zeros(n, dtype=np.float64)
    gae = 0.0
    for t in range(n - 1, -1, -1):
        not_done = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_values[t] - values[t]
        gae = delta + gamma * gae_lambda * not_done * gae
        advantages[t] = gae
    returns = advantages + values
    return advantages, returns


def finite_diff_grad_check(
    seed: int = 42,
    eps: float = 1e-6,
    rtol: float = 1e-5,
) -> dict[str, float]:
    """Verify ActorCriticMLP analytical PPO gradients against central finite differences."""
    rng = np.random.default_rng(seed)
    obs_dim, num_actions, hidden_dim, batch_size = 6, 5, 8, 10
    model = ActorCriticMLP(
        obs_dim=obs_dim, num_actions=num_actions, hidden_dim=hidden_dim, seed=seed
    )
    obs = rng.normal(size=(batch_size, obs_dim))
    actions = rng.integers(0, num_actions, size=batch_size)
    # Use slight perturbations around current log-probs while staying away from clip kinks.
    _, _, cache = model.forward(obs)
    cur_lp = cache["log_probs"][np.arange(batch_size), actions]
    old_lp = cur_lp + rng.uniform(-0.08, 0.08, size=batch_size)
    adv = rng.normal(size=batch_size)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    ret = rng.normal(size=batch_size)

    ana_grads, _ = model.evaluate_and_grad(
        obs=obs,
        actions=actions,
        old_log_probs=old_lp,
        advantages=adv,
        returns=ret,
        clip_eps=0.2,
        entropy_coef=0.015,
        value_coef=0.5,
    )

    max_rel_err = 0.0
    max_abs_err = 0.0
    checked = 0
    for name in model.PARAM_NAMES:
        param = model.params[name]
        grad = ana_grads[name]
        for idx in np.ndindex(param.shape):
            orig = float(param[idx])
            param[idx] = orig + eps
            _, m_pos = model.evaluate_and_grad(
                obs, actions, old_lp, adv, ret, clip_eps=0.2, entropy_coef=0.015, value_coef=0.5
            )
            param[idx] = orig - eps
            _, m_neg = model.evaluate_and_grad(
                obs, actions, old_lp, adv, ret, clip_eps=0.2, entropy_coef=0.015, value_coef=0.5
            )
            param[idx] = orig
            num_grad = (m_pos["total_loss"] - m_neg["total_loss"]) / (2.0 * eps)
            ana_val = float(grad[idx])
            abs_err = abs(num_grad - ana_val)
            denom = max(1e-8, abs(num_grad) + abs(ana_val))
            rel_err = abs_err / denom
            max_abs_err = max(max_abs_err, abs_err)
            max_rel_err = max(max_rel_err, rel_err)
            checked += 1

    if max_rel_err > rtol:
        raise AssertionError(
            f"Gradient check failed: max_rel_err={max_rel_err:.3e} > rtol={rtol:.3e} "
            f"(max_abs_err={max_abs_err:.3e})"
        )
    return {
        "max_rel_err": float(max_rel_err),
        "max_abs_err": float(max_abs_err),
        "checked_params": float(checked),
    }


@dataclass
class SeedResult:
    """Complete per-seed training history, LOCI telemetry, and final policy snapshot."""

    condition: str
    seed: int
    solved: list[int]
    fell: list[int]
    rooms_visited: list[int]
    room_coverage: list[float]
    task_return: list[float]
    intrinsic_return: list[float]
    total_return: list[float]
    steps: list[int]
    wall_time_s: list[float]
    mean_novelty: list[float]
    mean_latency_ms: list[float]
    queries: list[int]
    stored_states: list[int]
    total_wall_time_s: float
    obs_dim: int
    num_actions: int
    hidden_dim: int
    params: dict[str, np.ndarray]
    obs_mean: np.ndarray
    obs_std: np.ndarray
    loci_total_queries: int = 0
    loci_total_stored_states: int = 0
    loci_total_candidates: int = 0
    loci_peak_client_states: int = 0
    loci_mean_episode_states: float = 0.0
    loci_latencies_ms: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float32))
    update_stats: dict[str, float] = field(default_factory=dict)


def _build_loci_config(config: PPOConfig, loci_config_cls: type[Any]) -> Any:
    kwargs: dict[str, Any] = {"beta": config.loci_beta}
    if config.loci_search_radius is not None:
        kwargs["spatial_search_radius"] = config.loci_search_radius
    if config.loci_revisit_merge_dist_m is not None:
        kwargs["revisit_merge_dist_m"] = config.loci_revisit_merge_dist_m
    return loci_config_cls(**kwargs)


def _extract_tracker_latencies(env: Any) -> list[float]:
    """Read per-query latency samples from the real LociNoveltyTracker if present."""
    tracker = getattr(env, "tracker", None) or getattr(env, "loci_tracker", None)
    if tracker is None:
        return []
    raw = getattr(tracker, "latencies_ms", None) or getattr(tracker, "_latencies_ms", None)
    if raw is None:
        return []
    return [float(v) for v in raw]


def _extract_tracker_summary(env: Any) -> dict[str, Any]:
    tracker = getattr(env, "tracker", None) or getattr(env, "loci_tracker", None)
    if tracker is None or not hasattr(tracker, "summary"):
        return {}
    return dict(tracker.summary())


def train_single_seed(condition: str, seed: int, config: PPOConfig) -> SeedResult:
    """Train one condition/seed pair end-to-end with pure NumPy PPO and MuJoCo."""
    if condition not in ("baseline", "loci_fitness"):
        raise ValueError(f"Unsupported condition: {condition!r}")
    _worker_init()
    quad_env_cls, loci_config_cls = _import_env_classes()
    use_loci = condition == "loci_fitness"
    loci_cfg = _build_loci_config(config, loci_config_cls) if use_loci else None

    env = quad_env_cls(
        use_loci=use_loci,
        variant="loci" if use_loci else "baseline",
        loci_config=loci_cfg,
        control_substeps=config.control_substeps,
        max_steps=config.max_steps,
    )
    obs_dim = int(env.observation_space.shape[0])
    num_actions = int(env.action_space.n)

    # Identical initialization & RNG seed schedule for both conditions.
    policy = ActorCriticMLP(
        obs_dim=obs_dim,
        num_actions=num_actions,
        hidden_dim=config.hidden_dim,
        seed=seed * 1009 + 7,
    )
    obs_norm = RunningObsNorm(obs_dim=obs_dim, clip=config.obs_clip)
    rng = np.random.default_rng(seed * 7919 + 13)

    solved_hist: list[int] = []
    fell_hist: list[int] = []
    rooms_hist: list[int] = []
    coverage_hist: list[float] = []
    task_ret_hist: list[float] = []
    intr_ret_hist: list[float] = []
    total_ret_hist: list[float] = []
    steps_hist: list[int] = []
    wall_hist: list[float] = []
    novelty_hist: list[float] = []
    latency_hist: list[float] = []
    queries_hist: list[int] = []
    stored_hist: list[int] = []

    all_latencies: list[float] = []
    buf_obs: list[np.ndarray] = []
    buf_actions: list[int] = []
    buf_log_probs: list[float] = []
    buf_rewards: list[float] = []
    buf_values: list[float] = []
    buf_dones: list[float] = []
    buf_next_values: list[float] = []

    last_update_stats: dict[str, float] = {}
    t_seed_start = time.perf_counter()

    prev_total_stored = 0
    prev_total_queries = 0

    for ep in range(config.episodes):
        progress = ep / max(1, config.episodes - 1)
        cur_lr = config.lr * (1.0 - (1.0 - config.lr_end_scale) * progress)
        t_ep_start = time.perf_counter()
        obs, _info = env.reset(seed=seed * 10000 + ep)
        ep_task_ret = 0.0
        ep_intr_ret = 0.0
        ep_total_ret = 0.0
        ep_novelties: list[float] = []
        ep_latencies: list[float] = []
        ep_steps = 0
        ep_solved = 0
        ep_fell = 0
        ep_rooms = 1
        ep_stored = 0
        ep_queries = 0

        for _step in range(config.max_steps):
            obs_norm.update(obs)
            norm_obs = obs_norm.normalize(obs)
            action, log_prob, value = policy.act(norm_obs, rng=rng, deterministic=False)

            next_obs, reward, terminated, truncated, info = env.step(action)
            ep_steps += 1
            ep_task_ret += float(info.get("sparse_reward", reward if not use_loci else 0.0))
            ep_intr_ret += float(info.get("intrinsic_reward", 0.0))
            ep_total_ret += float(reward)
            ep_solved = int(bool(info.get("solved", False)))
            if terminated and not ep_solved:
                ep_fell = 1
            ep_rooms = int(info.get("rooms_visited_count", ep_rooms))

            if use_loci:
                ep_novelties.append(float(info.get("novelty", 0.0)))
                lat_ms = float(info.get("retrieval_latency_ms", 0.0))
                ep_latencies.append(lat_ms)
                all_latencies.append(lat_ms)
                ep_stored = int(info.get("stored_states_episode", ep_stored))

            # Bootstrap value only on time-limit truncation, never on true termination.
            if terminated:
                next_val = 0.0
                done_flag = 1.0
            elif truncated:
                next_norm = obs_norm.normalize(next_obs)
                _, next_vals, _ = policy.forward(next_norm)
                next_val = float(next_vals[0])
                done_flag = 1.0
            else:
                next_norm = obs_norm.normalize(next_obs)
                _, next_vals, _ = policy.forward(next_norm)
                next_val = float(next_vals[0])
                done_flag = 0.0

            buf_obs.append(norm_obs)
            buf_actions.append(action)
            buf_log_probs.append(log_prob)
            buf_rewards.append(float(reward))
            buf_values.append(value)
            buf_dones.append(done_flag)
            buf_next_values.append(next_val)

            obs = next_obs
            if terminated or truncated:
                break

        if use_loci:
            summary = _extract_tracker_summary(env)
            cur_total_queries = int(summary.get("total_queries", prev_total_queries + ep_steps))
            cur_total_stored = int(summary.get("total_stored_states", prev_total_stored + ep_steps))
            ep_queries = max(0, cur_total_queries - prev_total_queries)
            if ep_stored == 0:
                ep_stored = max(0, cur_total_stored - prev_total_stored)
            prev_total_queries = cur_total_queries
            prev_total_stored = cur_total_stored

        ep_wall = time.perf_counter() - t_ep_start
        solved_hist.append(ep_solved)
        fell_hist.append(ep_fell)
        rooms_hist.append(ep_rooms)
        coverage_hist.append(float(ep_rooms) / 4.0)
        task_ret_hist.append(ep_task_ret)
        intr_ret_hist.append(ep_intr_ret)
        total_ret_hist.append(ep_total_ret)
        steps_hist.append(ep_steps)
        wall_hist.append(ep_wall)
        novelty_hist.append(float(np.mean(ep_novelties)) if ep_novelties else 0.0)
        latency_hist.append(float(np.mean(ep_latencies)) if ep_latencies else 0.0)
        queries_hist.append(ep_queries)
        stored_hist.append(ep_stored)

        should_update = (ep + 1) % config.update_every_episodes == 0 or (ep + 1) == config.episodes
        if should_update and buf_obs:
            advantages, returns = compute_gae(
                rewards=np.asarray(buf_rewards, dtype=np.float64),
                values=np.asarray(buf_values, dtype=np.float64),
                dones=np.asarray(buf_dones, dtype=np.float64),
                next_values=np.asarray(buf_next_values, dtype=np.float64),
                gamma=config.gamma,
                gae_lambda=config.gae_lambda,
            )
            rollout_batch = {
                "obs": np.asarray(buf_obs, dtype=np.float64),
                "actions": np.asarray(buf_actions, dtype=np.int64),
                "log_probs": np.asarray(buf_log_probs, dtype=np.float64),
                "advantages": advantages,
                "returns": returns,
            }
            last_update_stats = policy.ppo_update(rollout_batch, config=config, rng=rng, lr=cur_lr)
            buf_obs.clear()
            buf_actions.clear()
            buf_log_probs.clear()
            buf_rewards.clear()
            buf_values.clear()
            buf_dones.clear()
            buf_next_values.clear()

    total_wall = time.perf_counter() - t_seed_start
    loci_summary = _extract_tracker_summary(env) if use_loci else {}
    if use_loci and not all_latencies:
        all_latencies = _extract_tracker_latencies(env)
    env.close()

    return SeedResult(
        condition=condition,
        seed=seed,
        solved=solved_hist,
        fell=fell_hist,
        rooms_visited=rooms_hist,
        room_coverage=coverage_hist,
        task_return=task_ret_hist,
        intrinsic_return=intr_ret_hist,
        total_return=total_ret_hist,
        steps=steps_hist,
        wall_time_s=wall_hist,
        mean_novelty=novelty_hist,
        mean_latency_ms=latency_hist,
        queries=queries_hist,
        stored_states=stored_hist,
        total_wall_time_s=total_wall,
        obs_dim=obs_dim,
        num_actions=num_actions,
        hidden_dim=config.hidden_dim,
        params=policy.copy_params(),
        obs_mean=obs_norm.mean,
        obs_std=obs_norm.std,
        loci_total_queries=int(loci_summary.get("total_queries", sum(queries_hist))),
        loci_total_stored_states=int(loci_summary.get("total_stored_states", sum(stored_hist))),
        loci_total_candidates=int(loci_summary.get("total_candidates", 0)),
        loci_peak_client_states=int(
            loci_summary.get("peak_client_states", max(stored_hist) if stored_hist else 0)
        ),
        loci_mean_episode_states=float(
            loci_summary.get("mean_episode_states", np.mean(stored_hist) if stored_hist else 0.0)
        ),
        loci_latencies_ms=np.asarray(all_latencies, dtype=np.float32),
        update_stats=last_update_stats,
    )


def _train_worker_entry(args: tuple[str, int, PPOConfig]) -> SeedResult:
    condition, seed, config = args
    return train_single_seed(condition, seed, config)


def _rolling_mean_2d(matrix: np.ndarray, window: int) -> np.ndarray:
    """Compute trailing rolling mean along axis=1 for shape (num_seeds, num_episodes)."""
    if window <= 1:
        return matrix.copy()
    w = min(window, matrix.shape[1])
    out = np.empty_like(matrix, dtype=np.float64)
    csum = np.cumsum(matrix, axis=1, dtype=np.float64)
    for i in range(matrix.shape[1]):
        start = i - w + 1
        if start <= 0:
            out[:, i] = csum[:, i] / float(i + 1)
        else:
            out[:, i] = (csum[:, i] - csum[:, start - 1]) / float(w)
    return out


def _select_representative_seed(results: list[SeedResult], final_window: int) -> SeedResult:
    """Pick the honest median seed by final-window solve rate (tie-break by median coverage)."""
    final_rates = np.array(
        [float(np.mean(res.solved[-min(final_window, len(res.solved)) :])) for res in results],
        dtype=np.float64,
    )
    final_covs = np.array(
        [
            float(np.mean(res.room_coverage[-min(final_window, len(res.room_coverage)) :]))
            for res in results
        ],
        dtype=np.float64,
    )
    median_rate = float(np.median(final_rates))
    median_cov = float(np.median(final_covs))
    best_idx = min(
        range(len(results)),
        key=lambda i: (
            round(abs(final_rates[i] - median_rate), 9),
            round(abs(final_covs[i] - median_cov), 9),
            results[i].seed,
        ),
    )
    return results[best_idx]


def _aggregate_condition(
    condition: str,
    results: list[SeedResult],
    output_dir: Path,
    config: PPOConfig,
) -> dict[str, Any]:
    ordered = sorted(results, key=lambda r: r.seed)
    fw = min(config.final_window, len(ordered[0].solved))
    rw = config.rolling_window

    solved_mat = np.asarray([r.solved for r in ordered], dtype=np.float64)
    fell_mat = np.asarray([r.fell for r in ordered], dtype=np.float64)
    cov_mat = np.asarray([r.room_coverage for r in ordered], dtype=np.float64)
    task_mat = np.asarray([r.task_return for r in ordered], dtype=np.float64)
    intr_mat = np.asarray([r.intrinsic_return for r in ordered], dtype=np.float64)
    nov_mat = np.asarray([r.mean_novelty for r in ordered], dtype=np.float64)
    steps_mat = np.asarray([r.steps for r in ordered], dtype=np.float64)

    solved_roll = _rolling_mean_2d(solved_mat, rw)
    cov_roll = _rolling_mean_2d(cov_mat, rw)
    task_roll = _rolling_mean_2d(task_mat, rw)
    intr_roll = _rolling_mean_2d(intr_mat, rw)
    nov_roll = _rolling_mean_2d(nov_mat, rw)
    steps_roll = _rolling_mean_2d(steps_mat, rw)

    seed_final_solve = [float(np.mean(row[-fw:])) for row in solved_mat]
    seed_final_fall = [float(np.mean(row[-fw:])) for row in fell_mat]
    seed_final_cov = [float(np.mean(row[-fw:])) for row in cov_mat]
    seed_final_task = [float(np.mean(row[-fw:])) for row in task_mat]
    seed_final_intr = [float(np.mean(row[-fw:])) for row in intr_mat]
    seed_final_steps = [float(np.mean(row[-fw:])) for row in steps_mat]

    rep = _select_representative_seed(ordered, final_window=fw)
    rep_final_solve = float(np.mean(rep.solved[-fw:]))
    ckpt_name = "baseline_policy.npz" if condition == "baseline" else "loci_fitness_policy.npz"
    ckpt_path = output_dir / ckpt_name

    rep_model = ActorCriticMLP(
        obs_dim=rep.obs_dim,
        num_actions=rep.num_actions,
        hidden_dim=rep.hidden_dim,
        seed=0,
    )
    rep_model.params = {k: v.copy() for k, v in rep.params.items()}
    rep_model.save_npz(
        ckpt_path,
        obs_mean=rep.obs_mean,
        obs_std=rep.obs_std,
        meta={
            "condition": condition,
            "representative_seed": rep.seed,
            "representative_final_solve_rate": rep_final_solve,
            "episodes": config.episodes,
            "loci_beta": config.loci_beta if condition == "loci_fitness" else 0.0,
            "max_steps": config.max_steps,
            "control_substeps": config.control_substeps,
        },
    )

    payload: dict[str, Any] = {
        "condition": condition,
        "checkpoint_path": str(ckpt_path),
        "representative_seed": rep.seed,
        "representative_final_solve_rate": rep_final_solve,
        "final_solve_rate_mean": float(np.mean(seed_final_solve)),
        "final_solve_rate_std": float(np.std(seed_final_solve)),
        "final_fall_rate_mean": float(np.mean(seed_final_fall)),
        "final_fall_rate_std": float(np.std(seed_final_fall)),
        "final_room_coverage_mean": float(np.mean(seed_final_cov)),
        "final_room_coverage_std": float(np.std(seed_final_cov)),
        "final_task_return_mean": float(np.mean(seed_final_task)),
        "final_task_return_std": float(np.std(seed_final_task)),
        "final_intrinsic_return_mean": float(np.mean(seed_final_intr)),
        "final_intrinsic_return_std": float(np.std(seed_final_intr)),
        "final_steps_mean": float(np.mean(seed_final_steps)),
        "final_steps_std": float(np.std(seed_final_steps)),
        "seed_final_solve_rates": seed_final_solve,
        "seed_final_room_coverage": seed_final_cov,
        "seed_final_task_returns": seed_final_task,
        "curves": {
            "solve_rate_raw_mean": np.mean(solved_mat, axis=0).tolist(),
            "solve_rate_raw_std": np.std(solved_mat, axis=0).tolist(),
            "solve_rate_mean": np.mean(solved_roll, axis=0).tolist(),
            "solve_rate_std": np.std(solved_roll, axis=0).tolist(),
            "room_coverage_raw_mean": np.mean(cov_mat, axis=0).tolist(),
            "room_coverage_raw_std": np.std(cov_mat, axis=0).tolist(),
            "room_coverage_mean": np.mean(cov_roll, axis=0).tolist(),
            "room_coverage_std": np.std(cov_roll, axis=0).tolist(),
            "task_return_raw_mean": np.mean(task_mat, axis=0).tolist(),
            "task_return_raw_std": np.std(task_mat, axis=0).tolist(),
            "task_return_mean": np.mean(task_roll, axis=0).tolist(),
            "task_return_std": np.std(task_roll, axis=0).tolist(),
            "intrinsic_return_mean": np.mean(intr_roll, axis=0).tolist(),
            "intrinsic_return_std": np.std(intr_roll, axis=0).tolist(),
            "episode_novelty_mean": np.mean(nov_roll, axis=0).tolist(),
            "episode_novelty_std": np.std(nov_roll, axis=0).tolist(),
            "steps_mean": np.mean(steps_roll, axis=0).tolist(),
            "steps_std": np.std(steps_roll, axis=0).tolist(),
        },
        "per_seed": [
            {
                "seed": r.seed,
                "final_solve_rate": float(np.mean(r.solved[-fw:])),
                "final_fall_rate": float(np.mean(r.fell[-fw:])),
                "final_room_coverage": float(np.mean(r.room_coverage[-fw:])),
                "final_task_return": float(np.mean(r.task_return[-fw:])),
                "final_intrinsic_return": float(np.mean(r.intrinsic_return[-fw:])),
                "final_steps": float(np.mean(r.steps[-fw:])),
                "total_wall_time_s": float(r.total_wall_time_s),
                "update_stats": r.update_stats,
            }
            for r in ordered
        ],
    }

    if condition == "loci_fitness":
        lat_arrays = [r.loci_latencies_ms for r in ordered if r.loci_latencies_ms.size > 0]
        pooled_lat = np.concatenate(lat_arrays) if lat_arrays else np.empty(0, dtype=np.float32)
        if pooled_lat.size > LATENCY_SAMPLE_CAP:
            sample_idx = np.linspace(0, pooled_lat.size - 1, LATENCY_SAMPLE_CAP, dtype=np.int64)
            lat_samples = pooled_lat[sample_idx].astype(np.float64).tolist()
        else:
            lat_samples = pooled_lat.astype(np.float64).tolist()

        all_ep_states = [r.loci_mean_episode_states for r in ordered]
        payload["loci_telemetry"] = {
            "total_queries": int(sum(r.loci_total_queries for r in ordered)),
            "total_stored_states": int(sum(r.loci_total_stored_states for r in ordered)),
            "total_candidates": int(sum(r.loci_total_candidates for r in ordered)),
            "mean_episode_states": float(np.mean(all_ep_states)) if all_ep_states else 0.0,
            "peak_client_states": int(max((r.loci_peak_client_states for r in ordered), default=0)),
            "mean_latency_ms": float(np.mean(pooled_lat)) if pooled_lat.size else 0.0,
            "p50_latency_ms": float(np.percentile(pooled_lat, 50)) if pooled_lat.size else 0.0,
            "p95_latency_ms": float(np.percentile(pooled_lat, 95)) if pooled_lat.size else 0.0,
            "max_latency_ms": float(np.max(pooled_lat)) if pooled_lat.size else 0.0,
            "mean_novelty": float(np.mean(nov_mat)),
            "latency_samples_ms": lat_samples,
            "per_episode_mean_novelty": np.mean(nov_mat, axis=0).tolist(),
            "per_episode_std_novelty": np.std(nov_mat, axis=0).tolist(),
        }

    return payload


def run_training(config: PPOConfig, output_dir: str | Path) -> dict[str, Any]:
    """Run all seeds x 2 conditions in parallel, save median checkpoints, return results."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _, loci_config_cls = _import_env_classes()
    loci_cfg = _build_loci_config(config, loci_config_cls)

    jobs: list[tuple[str, int, PPOConfig]] = []
    for seed in config.seeds:
        jobs.append(("baseline", seed, config))
        jobs.append(("loci_fitness", seed, config))

    total_jobs = len(jobs)
    processes = max(1, min(config.num_workers, total_jobs, os.cpu_count() or 4))

    t0 = time.perf_counter()
    prev_env = {k: os.environ.get(k) for k in _THREAD_ENV_KEYS}
    try:
        # Ensure spawned children inherit single-threaded BLAS settings before importing NumPy.
        _worker_init()
        if processes == 1:
            all_results = [_train_worker_entry(job) for job in jobs]
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=processes, initializer=_worker_init) as pool:
                all_results = pool.map(_train_worker_entry, jobs)
    finally:
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    total_wall = time.perf_counter() - t0

    baseline_res = [r for r in all_results if r.condition == "baseline"]
    loci_res = [r for r in all_results if r.condition == "loci_fitness"]

    baseline_agg = _aggregate_condition("baseline", baseline_res, out_dir, config)
    loci_agg = _aggregate_condition("loci_fitness", loci_res, out_dir, config)

    base_cov = baseline_agg["final_room_coverage_mean"]
    loci_cov = loci_agg["final_room_coverage_mean"]
    cov_ratio = float(loci_cov / base_cov) if base_cov > 1e-6 else float("inf")

    benchmark: dict[str, Any] = {
        "meta": {
            "episodes": config.episodes,
            "seeds": list(config.seeds),
            "num_seeds": len(config.seeds),
            "num_workers_used": processes,
            "rolling_window": config.rolling_window,
            "final_window": config.final_window,
            "total_wall_time_s": float(total_wall),
            "obs_dim": int(baseline_res[0].obs_dim),
            "num_actions": int(baseline_res[0].num_actions),
            "config": asdict(config),
            "loci_config": asdict(loci_cfg),
        },
        "episodes": list(range(1, config.episodes + 1)),
        "baseline": baseline_agg,
        "loci_fitness": loci_agg,
        "summary": {
            "baseline_final_solve_rate_mean": baseline_agg["final_solve_rate_mean"],
            "baseline_final_solve_rate_std": baseline_agg["final_solve_rate_std"],
            "baseline_final_fall_rate_mean": baseline_agg["final_fall_rate_mean"],
            "loci_final_solve_rate_mean": loci_agg["final_solve_rate_mean"],
            "loci_final_solve_rate_std": loci_agg["final_solve_rate_std"],
            "loci_final_fall_rate_mean": loci_agg["final_fall_rate_mean"],
            "solve_rate_gain_pp": 100.0
            * (loci_agg["final_solve_rate_mean"] - baseline_agg["final_solve_rate_mean"]),
            "baseline_final_room_coverage_mean": base_cov,
            "baseline_final_room_coverage_std": baseline_agg["final_room_coverage_std"],
            "loci_final_room_coverage_mean": loci_cov,
            "loci_final_room_coverage_std": loci_agg["final_room_coverage_std"],
            "coverage_ratio": cov_ratio,
            "baseline_final_task_return_mean": baseline_agg["final_task_return_mean"],
            "loci_final_task_return_mean": loci_agg["final_task_return_mean"],
        },
    }

    results_path = out_dir / "benchmark_results.json"
    results_path.write_text(json.dumps(benchmark, indent=2), encoding="utf-8")
    return benchmark


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    use_loci: bool,
    eval_seeds: tuple[int, ...] = (100, 101, 102, 103, 104),
    deterministic: bool = True,
    max_steps: int | None = None,
    control_substeps: int | None = None,
    loci_beta: float | None = None,
    loci_search_radius: float | None = None,
) -> list[dict[str, Any]]:
    """Run clean rollouts from a saved .npz checkpoint for verification."""
    quad_env_cls, loci_config_cls = _import_env_classes()
    model, obs_mean, obs_std, meta = ActorCriticMLP.load_npz(checkpoint_path)
    obs_norm = RunningObsNorm.from_mean_std(obs_mean, obs_std)

    eff_max_steps = int(max_steps if max_steps is not None else meta.get("max_steps", 120))
    eff_substeps = int(
        control_substeps if control_substeps is not None else meta.get("control_substeps", 90)
    )
    loci_cfg = None
    if use_loci:
        kw: dict[str, Any] = {
            "beta": float(loci_beta if loci_beta is not None else meta.get("loci_beta", 0.25))
        }
        if loci_search_radius is not None:
            kw["spatial_search_radius"] = loci_search_radius
        loci_cfg = loci_config_cls(**kw)

    env = quad_env_cls(
        use_loci=use_loci,
        variant="loci" if use_loci else "baseline",
        loci_config=loci_cfg,
        control_substeps=eff_substeps,
        max_steps=eff_max_steps,
    )
    rows: list[dict[str, Any]] = []
    try:
        for s in eval_seeds:
            obs, _ = env.reset(seed=s)
            rng = np.random.default_rng(s)
            task_ret = 0.0
            intr_ret = 0.0
            steps = 0
            solved = False
            rooms = 1
            for _ in range(eff_max_steps):
                norm_obs = obs_norm.normalize(obs)
                action, _lp, _val = model.act(norm_obs, rng=rng, deterministic=deterministic)
                obs, reward, terminated, truncated, info = env.step(action)
                steps += 1
                task_ret += float(info.get("sparse_reward", reward if not use_loci else 0.0))
                intr_ret += float(info.get("intrinsic_reward", 0.0))
                solved = bool(info.get("solved", False))
                rooms = int(info.get("rooms_visited_count", rooms))
                if terminated or truncated:
                    break
            visited = sorted(int(r) for r in getattr(env, "rooms_visited", range(1, rooms + 1)))
            rows.append(
                {
                    "seed": s,
                    "solved": solved,
                    "rooms_visited": visited,
                    "rooms_visited_count": rooms,
                    "steps": steps,
                    "task_return": task_ret,
                    "intrinsic_return": intr_ret,
                }
            )
    finally:
        env.close()
    return rows


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parallel pure-NumPy PPO trainer for LOCI-Fitness")
    parser.add_argument("--seeds", type=int, default=8, help="Number of seeds (0..N-1)")
    parser.add_argument("--episodes", type=int, default=320, help="Episodes per seed")
    parser.add_argument("--workers", type=int, default=16, help="Spawn worker processes")
    parser.add_argument("--loci-beta", type=float, default=0.25, help="LOCI novelty weight beta")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "output",
        help="Directory for checkpoints and benchmark_results.json",
    )
    parser.add_argument(
        "--grad-check-only",
        action="store_true",
        help="Run finite-difference gradient check and exit",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.grad_check_only:
        stats = finite_diff_grad_check()
        print(f"Gradient check PASS: {json.dumps(stats)}")
        return

    config = PPOConfig(
        seeds=tuple(range(args.seeds)),
        episodes=args.episodes,
        num_workers=args.workers,
        loci_beta=args.loci_beta,
    )
    bench = run_training(config, args.output_dir)
    b = bench["baseline"]
    lf = bench["loci_fitness"]
    lt = lf["loci_telemetry"]
    print(f"Wall time: {bench['meta']['total_wall_time_s']:.2f}s")
    print(
        f"Baseline final solve: {100 * b['final_solve_rate_mean']:.1f}% "
        f"+/- {100 * b['final_solve_rate_std']:.1f}% | "
        f"coverage: {100 * b['final_room_coverage_mean']:.1f}% | "
        f"task return: {b['final_task_return_mean']:.2f}"
    )
    print(
        f"LOCI     final solve: {100 * lf['final_solve_rate_mean']:.1f}% "
        f"+/- {100 * lf['final_solve_rate_std']:.1f}% | "
        f"coverage: {100 * lf['final_room_coverage_mean']:.1f}% | "
        f"task return: {lf['final_task_return_mean']:.2f}"
    )
    print(
        f"LOCI stats: queries={lt['total_queries']}, stored={lt['total_stored_states']}, "
        f"mean={lt['mean_latency_ms']:.3f}ms, p50={lt['p50_latency_ms']:.3f}ms, "
        f"p95={lt['p95_latency_ms']:.3f}ms, max={lt['max_latency_ms']:.3f}ms"
    )


if __name__ == "__main__":
    main()
