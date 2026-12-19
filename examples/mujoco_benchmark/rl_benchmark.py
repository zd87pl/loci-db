"""Benchmark A: Intrinsic Novelty Fitness for RL Policy Training.

Compares two identical pure-NumPy Actor-Critic policies on the 4-room sparse-reward
exploration and target-search task (spawn in SW room, target in NE room across two
doorways):

1. Sparse Task Reward Baseline: r_total = r_task
2. LOCI Intrinsic Fitness:      r_total = r_task + beta * loci_novelty

Both arms share identical network architecture, initial weights per seed,
hyperparameters, observations ([lidar, x, y, cos(yaw), sin(yaw)] — no target
coordinates), and task rewards. Only the intrinsic curiosity term differs,
computed by a fresh per-episode ``LociSpatialMemory`` backed by LOCI's real
``LocalLociClient`` over rendered RGB camera frames and lidar scans.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from examples.mujoco_benchmark.embeddings import LociSpatialMemory
from examples.mujoco_benchmark.env import EnvConfig, MultiRoomRobotEnv
from examples.mujoco_benchmark.scene import (
    PATROL_LAYOUTS,
    RL_SPAWN_POS,
    RL_TARGET_OBJECT,
    RL_TARGET_POS,
    room_for_xy,
)


@dataclass
class RLConfig:
    """Configuration for the multi-seed RL intrinsic novelty benchmark."""

    seeds: tuple[int, ...] = (11, 22, 33, 44, 55)
    episodes: int = 36
    max_steps: int = 100
    hidden_dim: int = 32
    lr_actor: float = 0.02
    lr_critic: float = 0.03
    gamma: float = 0.96
    gae_lambda: float = 0.95
    entropy_coef: float = 0.01
    beta_novelty: float = 0.50
    grad_clip_norm: float = 2.0
    pov_width: int = 64
    pov_height: int = 48
    spatial_radius: float = 0.025
    final_window: int = 10
    target_radius: float = 0.90
    sparse_step_penalty: float = -0.01
    goal_reward: float = 10.0
    spawn_jitter: float = 0.12
    spawn_yaw: float = 0.65
    num_lidar_rays: int = 16
    episode_timestamp_stride_ms: int = 100_000
    step_timestamp_ms: int = 240
    use_calibrator: bool = False
    spatial_resolution: int = 5
    epoch_size_ms: int = 10_000


def _softmax(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp_vals = np.exp(np.clip(shifted, -500.0, 0.0))
    denom = np.sum(exp_vals, axis=-1, keepdims=True)
    n_actions = arr.shape[-1]
    safe = np.isfinite(denom) & (denom > 0.0)
    safe_denom = np.where(safe, denom, 1.0)
    probs = np.where(safe, exp_vals / safe_denom, 1.0 / n_actions)
    return np.asarray(probs, dtype=np.float64)


def _clip_grad_norm(grads: list[np.ndarray], max_norm: float) -> float:
    sq_sum = 0.0
    for g in grads:
        sq_sum += float(np.sum(g * g))
    norm = math.sqrt(sq_sum)
    if max_norm > 0.0 and norm > max_norm:
        scale = max_norm / (norm + 1e-12)
        for g in grads:
            g *= scale
    return norm


def _build_rl_layout() -> dict[str, tuple[float, float] | None]:
    """Return a visually distinct 4-room layout containing the RL target object."""
    layout = dict(PATROL_LAYOUTS[1])
    layout[RL_TARGET_OBJECT] = RL_TARGET_POS
    return layout


class NumpyActorCritic:
    """Pure-NumPy 2-layer tanh MLP Actor-Critic with GAE, clipping, and Adam.

    Architecture (both actor and critic have independent weights):
        obs -> Linear(obs_dim, hidden_dim) -> tanh -> Linear(hidden_dim, out_dim)
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden_dim: int = 32,
        *,
        seed: int = 0,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        self.hidden_dim = int(hidden_dim)

        rng = np.random.default_rng(seed)
        w1_scale = 0.5 * math.sqrt(2.0 / max(1, self.obs_dim))

        # Actor parameters (2 linear layers with tanh hidden activation)
        self.a_w1 = rng.normal(0.0, w1_scale, size=(self.obs_dim, self.hidden_dim))
        self.a_b1 = np.zeros(self.hidden_dim, dtype=np.float64)
        self.a_w2 = rng.normal(0.0, 0.05, size=(self.hidden_dim, self.n_actions))
        self.a_b2 = np.zeros(self.n_actions, dtype=np.float64)

        # Critic parameters (2 linear layers with tanh hidden activation)
        self.c_w1 = rng.normal(0.0, w1_scale, size=(self.obs_dim, self.hidden_dim))
        self.c_b1 = np.zeros(self.hidden_dim, dtype=np.float64)
        self.c_w2 = rng.normal(0.0, 0.1, size=(self.hidden_dim, 1))
        self.c_b2 = np.zeros(1, dtype=np.float64)

        # Adam optimizer moments (pure NumPy)
        self._adam_t = 0
        self._adam_m: dict[str, np.ndarray] = {}
        self._adam_v: dict[str, np.ndarray] = {}
        self._reset_optimizer()

    def _param_names(self) -> tuple[str, ...]:
        return ("a_w1", "a_b1", "a_w2", "a_b2", "c_w1", "c_b1", "c_w2", "c_b2")

    def _reset_optimizer(self) -> None:
        self._adam_t = 0
        self._adam_m = {name: np.zeros_like(getattr(self, name)) for name in self._param_names()}
        self._adam_v = {name: np.zeros_like(getattr(self, name)) for name in self._param_names()}

    def copy(self) -> NumpyActorCritic:
        """Return a deep copy of this policy with identical weights and clean optimizer state."""
        clone = NumpyActorCritic(self.obs_dim, self.n_actions, self.hidden_dim, seed=0)
        clone.a_w1 = self.a_w1.copy()
        clone.a_b1 = self.a_b1.copy()
        clone.a_w2 = self.a_w2.copy()
        clone.a_b2 = self.a_b2.copy()
        clone.c_w1 = self.c_w1.copy()
        clone.c_b1 = self.c_b1.copy()
        clone.c_w2 = self.c_w2.copy()
        clone.c_b2 = self.c_b2.copy()
        clone._reset_optimizer()
        return clone

    def _actor_forward(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(obs, dtype=np.float64)
        h = np.tanh(x @ self.a_w1 + self.a_b1)
        logits = h @ self.a_w2 + self.a_b2
        probs = _softmax(logits)
        return h, probs

    def _critic_forward(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(obs, dtype=np.float64)
        h = np.tanh(x @ self.c_w1 + self.c_b1)
        val = h @ self.c_w2 + self.c_b2
        return h, val

    def action_probs(self, obs: np.ndarray) -> np.ndarray:
        """Return action probability distribution for a single observation."""
        _, probs = self._actor_forward(obs)
        return probs

    def predict_value(self, obs: np.ndarray) -> float:
        """Return critic state-value estimate for a single observation."""
        _, val = self._critic_forward(obs)
        return float(val[0])

    def select_action(
        self,
        obs: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[int, float, float]:
        """Sample an action and return ``(action, log_prob, value)``."""
        _, probs = self._actor_forward(obs)
        action = int(rng.choice(self.n_actions, p=probs))
        prob_a = max(float(probs[action]), 1e-12)
        log_prob = math.log(prob_a)
        value = self.predict_value(obs)
        return action, log_prob, value

    def update(
        self,
        trajectory: list[dict[str, Any]],
        gamma: float = 0.96,
        lr_actor: float = 0.03,
        lr_critic: float = 0.05,
        entropy_coef: float = 0.02,
        *,
        gae_lambda: float = 0.95,
        grad_clip_norm: float = 2.0,
    ) -> dict[str, float]:
        """Update actor and critic parameters from an episode trajectory using GAE.

        Each item in ``trajectory`` must provide:
            - ``obs``: observation array of shape ``(obs_dim,)``
            - ``action``: integer action index
            - ``reward``: scalar step reward
            - ``value``: critic value estimate at ``obs``
            - ``done``: bool indicating terminal transition (no bootstrap)
        Optional:
            - ``next_value``: critic value estimate at ``next_obs`` (for truncation)
        """
        n = len(trajectory)
        if n == 0:
            return {
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
                "grad_norm": 0.0,
            }

        obs_mat = np.stack(
            [np.asarray(step["obs"], dtype=np.float64) for step in trajectory],
            axis=0,
        )
        actions = np.array([int(step["action"]) for step in trajectory], dtype=np.int64)
        rewards = np.array([float(step["reward"]) for step in trajectory], dtype=np.float64)
        values = np.array([float(step["value"]) for step in trajectory], dtype=np.float64)
        dones = np.array([bool(step.get("done", False)) for step in trajectory], dtype=bool)
        last_next_value = float(trajectory[-1].get("next_value", 0.0))

        # Generalized Advantage Estimation (GAE)
        advantages = np.zeros(n, dtype=np.float64)
        gae = 0.0
        for t in reversed(range(n)):
            if dones[t]:
                next_val = 0.0
                mask = 0.0
            elif t == n - 1:
                next_val = last_next_value
                mask = 1.0
            else:
                next_val = values[t + 1]
                mask = 1.0
            delta = rewards[t] + gamma * next_val - values[t]
            gae = delta + gamma * gae_lambda * mask * gae
            advantages[t] = gae

        returns = advantages + values

        # Normalize advantages conservatively so flat constant-reward episodes do not
        # amplify numerical noise while active learning signals stay well scaled.
        adv_std = float(np.std(advantages))
        if adv_std > 1e-6:
            adv_norm = (advantages - float(np.mean(advantages))) / max(adv_std, 0.05)
        else:
            adv_norm = advantages - float(np.mean(advantages))

        # Forward pass over full episode batch
        h_a, probs = self._actor_forward(obs_mat)
        log_probs = np.log(np.clip(probs, 1e-12, 1.0))
        chosen_log_probs = log_probs[np.arange(n), actions]

        entropy_per_step = -np.sum(probs * log_probs, axis=1)
        mean_entropy = float(np.mean(entropy_per_step))
        policy_loss = float(-np.mean(chosen_log_probs * adv_norm) - entropy_coef * mean_entropy)

        # Actor gradients: dL_pi/dlogits = (probs - one_hot) * adv_norm / n
        #                  dL_ent/dlogits = entropy_coef * probs * (logp + H) / n
        one_hot = np.zeros_like(probs)
        one_hot[np.arange(n), actions] = 1.0
        d_logits = (probs - one_hot) * (adv_norm[:, None] / n)
        d_logits += (entropy_coef / n) * probs * (log_probs + entropy_per_step[:, None])

        ga_w2 = h_a.T @ d_logits
        ga_b2 = np.sum(d_logits, axis=0)
        d_ha = (d_logits @ self.a_w2.T) * (1.0 - h_a * h_a)
        ga_w1 = obs_mat.T @ d_ha
        ga_b1 = np.sum(d_ha, axis=0)

        # Critic forward and MSE loss gradients: 0.5 * mean((pred - returns)^2)
        h_c, pred_v = self._critic_forward(obs_mat)
        v_err = pred_v[:, 0] - returns
        value_loss = float(0.5 * np.mean(v_err * v_err))

        d_v = (v_err / n)[:, None]
        gc_w2 = h_c.T @ d_v
        gc_b2 = np.sum(d_v, axis=0)
        d_hc = (d_v @ self.c_w2.T) * (1.0 - h_c * h_c)
        gc_w1 = obs_mat.T @ d_hc
        gc_b1 = np.sum(d_hc, axis=0)

        all_grads = [ga_w1, ga_b1, ga_w2, ga_b2, gc_w1, gc_b1, gc_w2, gc_b2]
        grad_norm = _clip_grad_norm(all_grads, grad_clip_norm)

        # Apply clipped Adam update only if all gradients are finite
        if all(np.all(np.isfinite(g)) for g in all_grads):
            self._adam_t += 1
            beta1 = 0.9
            beta2 = 0.999
            eps = 1e-8
            bias1 = 1.0 - (beta1**self._adam_t)
            bias2 = 1.0 - (beta2**self._adam_t)
            for name, grad in zip(self._param_names(), all_grads, strict=True):
                m_t = beta1 * self._adam_m[name] + (1.0 - beta1) * grad
                v_t = beta2 * self._adam_v[name] + (1.0 - beta2) * (grad * grad)
                self._adam_m[name] = m_t
                self._adam_v[name] = v_t
                m_hat = m_t / bias1
                v_hat = v_t / bias2
                lr = lr_actor if name.startswith("a_") else lr_critic
                param = getattr(self, name)
                setattr(self, name, param - lr * m_hat / (np.sqrt(v_hat) + eps))

        return {
            "policy_loss": policy_loss if math.isfinite(policy_loss) else 0.0,
            "value_loss": value_loss if math.isfinite(value_loss) else 0.0,
            "entropy": mean_entropy if math.isfinite(mean_entropy) else 0.0,
            "grad_norm": grad_norm if math.isfinite(grad_norm) else 0.0,
        }


def run_rl_episode(
    env: MultiRoomRobotEnv,
    policy: NumpyActorCritic,
    memory: LociSpatialMemory | None,
    rng: np.random.Generator,
    *,
    use_loci: bool,
    config: RLConfig,
    timestamp_offset_ms: int = 0,
    reset_seed: int | None = None,
) -> dict[str, Any]:
    """Run one sparse-reward exploration + target-search episode.

    In the LOCI arm (``use_loci=True``), a fresh per-episode ``LociSpatialMemory``
    encodes real rendered RGB POV frames and lidar scans at each step via
    ``LocalLociClient.predict_and_retrieve`` and adds ``beta_novelty * novelty`` to
    the sparse task reward.
    """
    obs, info = env.reset(
        seed=reset_seed,
        options={
            "spawn_pos": RL_SPAWN_POS,
            "spawn_yaw": config.spawn_yaw,
            "jitter": config.spawn_jitter,
            "layout": _build_rl_layout(),
        },
    )

    if use_loci:
        if memory is None:
            raise ValueError("memory must be provided when use_loci=True")
        memory.reset()
        # Anchor initial spawn viewpoint so staying at spawn registers as familiar.
        init_rgb = env.render_pov(config.pov_width, config.pov_height)
        memory.observe_and_store(
            pose=info["pose"],
            rgb=init_rgb,
            ray_ranges=info["ray_ranges"],
            timestamp_ms=timestamp_offset_ms,
            scene_id="rl_episode",
            metadata={"room": info["room"], "step": 0},
            query_novelty=False,
            spatial_radius=config.spatial_radius,
            limit=8,
            store=True,
        )

    trajectory: list[dict[str, Any]] = []
    novelties: list[float] = []
    total_task_return = 0.0
    total_shaped_return = 0.0
    goal_reached = False
    coverage_pct = float(info.get("coverage_pct", 0.0))
    visited_rooms: set[str] = set(
        info.get("visited_rooms", [room_for_xy(info["pose"][0], info["pose"][1])])
    )
    steps_taken = 0

    for step_idx in range(1, config.max_steps + 1):
        action, log_prob, value = policy.select_action(obs, rng)
        next_obs, task_reward, terminated, truncated, next_info = env.step(action)

        novelty = 0.0
        if use_loci and memory is not None:
            rgb = env.render_pov(config.pov_width, config.pov_height)
            record = memory.observe_and_store(
                pose=next_info["pose"],
                rgb=rgb,
                ray_ranges=next_info["ray_ranges"],
                timestamp_ms=timestamp_offset_ms + step_idx * config.step_timestamp_ms,
                scene_id="rl_episode",
                metadata={"room": next_info["room"], "step": step_idx},
                query_novelty=True,
                spatial_radius=config.spatial_radius,
                limit=8,
                store=True,
            )
            novelty = float(max(0.0, min(1.0, record.novelty)))
            novelties.append(novelty)

        shaped_reward = float(task_reward) + (config.beta_novelty * novelty if use_loci else 0.0)
        total_task_return += float(task_reward)
        total_shaped_return += shaped_reward

        done = bool(terminated)
        next_value = 0.0 if done else policy.predict_value(next_obs)
        trajectory.append(
            {
                "obs": obs.copy(),
                "action": action,
                "log_prob": log_prob,
                "reward": shaped_reward,
                "task_reward": float(task_reward),
                "novelty": novelty,
                "value": value,
                "next_value": next_value,
                "done": done,
            }
        )

        obs = next_obs
        steps_taken = step_idx
        coverage_pct = float(next_info.get("coverage_pct", coverage_pct))
        visited_rooms.update(
            next_info.get(
                "visited_rooms",
                [room_for_xy(next_info["pose"][0], next_info["pose"][1])],
            )
        )
        if bool(next_info.get("goal_reached", False)):
            goal_reached = True

        if terminated or truncated:
            break

    mean_novelty = float(np.mean(novelties)) if novelties else 0.0
    max_novelty = float(np.max(novelties)) if novelties else 0.0

    return {
        "total_task_return": float(total_task_return),
        "total_shaped_return": float(total_shaped_return),
        "coverage_pct": float(coverage_pct),
        "rooms_visited": int(len(visited_rooms)),
        "steps": int(steps_taken),
        "success": 1.0 if goal_reached else 0.0,
        "mean_novelty": mean_novelty,
        "max_novelty": max_novelty,
        "trajectory": trajectory,
    }


def _aggregate_arm(per_seed: list[dict[str, Any]], final_window: int) -> dict[str, Any]:
    """Compute multi-seed mean/std curves and summary scalars for one benchmark arm."""
    cov_mat = np.array([s["coverage_curve"] for s in per_seed], dtype=np.float64)
    suc_mat = np.array([s["success_curve"] for s in per_seed], dtype=np.float64)
    stp_mat = np.array([s["steps_curve"] for s in per_seed], dtype=np.float64)
    ret_mat = np.array([s["return_curve"] for s in per_seed], dtype=np.float64)
    nov_mat = np.array([s["novelty_curve"] for s in per_seed], dtype=np.float64)
    rms_mat = np.array([s["rooms_visited_curve"] for s in per_seed], dtype=np.float64)

    win = max(1, min(final_window, cov_mat.shape[1]))
    final_cov_per_seed = np.mean(cov_mat[:, -win:], axis=1)
    final_suc_per_seed = np.mean(suc_mat[:, -win:], axis=1)
    final_stp_per_seed = np.mean(stp_mat[:, -win:], axis=1)
    final_ret_per_seed = np.mean(ret_mat[:, -win:], axis=1)
    final_rms_per_seed = np.mean(rms_mat[:, -win:], axis=1)

    overall_cov_per_seed = np.mean(cov_mat, axis=1)
    overall_suc_per_seed = np.mean(suc_mat, axis=1)
    overall_stp_per_seed = np.mean(stp_mat, axis=1)

    return {
        "coverage_curve_mean": [float(v) for v in np.mean(cov_mat, axis=0)],
        "coverage_curve_std": [float(v) for v in np.std(cov_mat, axis=0)],
        "success_curve_mean": [float(v) for v in np.mean(suc_mat, axis=0)],
        "success_curve_std": [float(v) for v in np.std(suc_mat, axis=0)],
        "steps_curve_mean": [float(v) for v in np.mean(stp_mat, axis=0)],
        "steps_curve_std": [float(v) for v in np.std(stp_mat, axis=0)],
        "return_curve_mean": [float(v) for v in np.mean(ret_mat, axis=0)],
        "return_curve_std": [float(v) for v in np.std(ret_mat, axis=0)],
        "novelty_curve_mean": [float(v) for v in np.mean(nov_mat, axis=0)],
        "novelty_curve_std": [float(v) for v in np.std(nov_mat, axis=0)],
        "final_coverage_mean": float(np.mean(final_cov_per_seed)),
        "final_coverage_std": float(np.std(final_cov_per_seed)),
        "final_success_mean": float(np.mean(final_suc_per_seed)),
        "final_success_std": float(np.std(final_suc_per_seed)),
        "final_steps_mean": float(np.mean(final_stp_per_seed)),
        "final_steps_std": float(np.std(final_stp_per_seed)),
        "final_return_mean": float(np.mean(final_ret_per_seed)),
        "final_return_std": float(np.std(final_ret_per_seed)),
        "overall_coverage_mean": float(np.mean(overall_cov_per_seed)),
        "overall_coverage_std": float(np.std(overall_cov_per_seed)),
        "overall_success_mean": float(np.mean(overall_suc_per_seed)),
        "overall_success_std": float(np.std(overall_suc_per_seed)),
        "overall_steps_mean": float(np.mean(overall_stp_per_seed)),
        "overall_steps_std": float(np.std(overall_stp_per_seed)),
        "mean_rooms_visited_final": float(np.mean(final_rms_per_seed)),
        "final_rooms_visited_std": float(np.std(final_rms_per_seed)),
        "overall_rooms_visited_mean": float(np.mean(rms_mat)),
    }


def _train_seed_arm(
    env: MultiRoomRobotEnv,
    init_policy: NumpyActorCritic,
    memory: LociSpatialMemory | None,
    seed: int,
    *,
    use_loci: bool,
    config: RLConfig,
) -> tuple[dict[str, Any], list[dict[str, float | int]]]:
    """Train one arm for a single random seed and collect compact metrics."""
    policy = init_policy.copy()
    action_rng = np.random.default_rng(seed + 100_000)

    episodes_out: list[dict[str, Any]] = []
    mem_stats_list: list[dict[str, float | int]] = []

    for ep_idx in range(config.episodes):
        ep_res = run_rl_episode(
            env=env,
            policy=policy,
            memory=memory,
            rng=action_rng,
            use_loci=use_loci,
            config=config,
            timestamp_offset_ms=(seed * 100 + ep_idx) * config.episode_timestamp_stride_ms,
            reset_seed=seed * 1000 + ep_idx,
        )
        update_stats = policy.update(
            ep_res["trajectory"],
            gamma=config.gamma,
            lr_actor=config.lr_actor,
            lr_critic=config.lr_critic,
            entropy_coef=config.entropy_coef,
            gae_lambda=config.gae_lambda,
            grad_clip_norm=config.grad_clip_norm,
        )

        if use_loci and memory is not None:
            mem_stats_list.append(memory.summary_stats())

        episodes_out.append(
            {
                "episode": ep_idx + 1,
                "total_task_return": ep_res["total_task_return"],
                "total_shaped_return": ep_res["total_shaped_return"],
                "coverage_pct": ep_res["coverage_pct"],
                "rooms_visited": ep_res["rooms_visited"],
                "steps": ep_res["steps"],
                "success": ep_res["success"],
                "mean_novelty": ep_res["mean_novelty"],
                "max_novelty": ep_res["max_novelty"],
                "policy_loss": update_stats["policy_loss"],
                "value_loss": update_stats["value_loss"],
                "entropy": update_stats["entropy"],
                "grad_norm": update_stats["grad_norm"],
            }
        )

    cov_curve = [float(e["coverage_pct"]) for e in episodes_out]
    suc_curve = [float(e["success"]) for e in episodes_out]
    stp_curve = [float(e["steps"]) for e in episodes_out]
    ret_curve = [float(e["total_task_return"]) for e in episodes_out]
    shaped_curve = [float(e["total_shaped_return"]) for e in episodes_out]
    nov_curve = [float(e["mean_novelty"]) for e in episodes_out]
    rms_curve = [float(e["rooms_visited"]) for e in episodes_out]

    win = max(1, min(config.final_window, len(episodes_out)))
    seed_summary = {
        "seed": int(seed),
        "episodes": episodes_out,
        "coverage_curve": cov_curve,
        "success_curve": suc_curve,
        "steps_curve": stp_curve,
        "return_curve": ret_curve,
        "shaped_return_curve": shaped_curve,
        "novelty_curve": nov_curve,
        "rooms_visited_curve": rms_curve,
        "final_coverage_mean": float(np.mean(cov_curve[-win:])),
        "final_success_mean": float(np.mean(suc_curve[-win:])),
        "final_steps_mean": float(np.mean(stp_curve[-win:])),
        "final_return_mean": float(np.mean(ret_curve[-win:])),
        "final_rooms_visited_mean": float(np.mean(rms_curve[-win:])),
        "overall_coverage_mean": float(np.mean(cov_curve)),
        "overall_success_mean": float(np.mean(suc_curve)),
        "overall_steps_mean": float(np.mean(stp_curve)),
        "total_goal_successes": int(sum(int(e["success"] > 0.5) for e in episodes_out)),
    }
    return seed_summary, mem_stats_list


def _summarize_loci_memory_stats(
    episode_stats: list[dict[str, float | int]],
) -> dict[str, float | int]:
    """Aggregate per-episode LOCI memory telemetry into benchmark-level stats."""
    if not episode_stats:
        return {
            "episodes_tracked": 0,
            "total_queries": 0,
            "total_stored_states": 0,
            "mean_stored_states_per_episode": 0.0,
            "mean_retrieval_ms": 0.0,
            "mean_hilbert_ids": 0.0,
            "mean_candidates": 0.0,
        }

    total_queries = sum(int(s.get("total_queries", 0)) for s in episode_stats)
    total_stored = sum(int(s.get("stored_states", 0)) for s in episode_stats)
    weighted_ms = sum(
        float(s.get("mean_retrieval_ms", 0.0)) * int(s.get("total_queries", 0))
        for s in episode_stats
    )
    weighted_hilbert = sum(
        float(s.get("mean_hilbert_ids", 0.0)) * int(s.get("total_queries", 0))
        for s in episode_stats
    )
    weighted_candidates = sum(
        float(s.get("mean_candidates", 0.0)) * int(s.get("total_queries", 0)) for s in episode_stats
    )
    denom = max(1, total_queries)

    return {
        "episodes_tracked": len(episode_stats),
        "total_queries": int(total_queries),
        "total_stored_states": int(total_stored),
        "mean_stored_states_per_episode": float(total_stored / len(episode_stats)),
        "mean_retrieval_ms": float(weighted_ms / denom),
        "mean_hilbert_ids": float(weighted_hilbert / denom),
        "mean_candidates": float(weighted_candidates / denom),
    }


def _config_to_dict(config: RLConfig) -> dict[str, Any]:
    data = asdict(config)
    data["seeds"] = [int(s) for s in config.seeds]
    return data


def run_rl_benchmark(
    config: RLConfig | None = None,
    *,
    quick: bool = False,
) -> dict[str, Any]:
    """Run Benchmark A across all seeds for Baseline vs. LOCI Intrinsic Fitness."""
    if config is None:
        config = RLConfig()
        if quick:
            config = RLConfig(
                seeds=config.seeds[:2],
                episodes=14,
                max_steps=60,
                final_window=5,
            )
    elif quick:
        config = replace(
            config,
            seeds=tuple(config.seeds[:2]),
            episodes=min(config.episodes, 14),
            max_steps=min(config.max_steps, 60),
            final_window=min(config.final_window, 5),
        )

    t0 = time.perf_counter()
    env_cfg = EnvConfig(
        pov_width=config.pov_width,
        pov_height=config.pov_height,
        num_lidar_rays=config.num_lidar_rays,
        max_steps=config.max_steps,
        target_pos=RL_TARGET_POS,
        target_radius=config.target_radius,
        sparse_step_penalty=config.sparse_step_penalty,
        goal_reward=config.goal_reward,
        initial_layout=_build_rl_layout(),
    )

    env = MultiRoomRobotEnv(env_cfg)
    memory = LociSpatialMemory(
        epoch_size_ms=config.epoch_size_ms,
        spatial_resolution=config.spatial_resolution,
        use_calibrator=config.use_calibrator,
    )

    baseline_per_seed: list[dict[str, Any]] = []
    loci_per_seed: list[dict[str, Any]] = []
    all_loci_mem_stats: list[dict[str, float | int]] = []

    try:
        obs_dim = int(env.observation_space.shape[0])
        n_actions = int(env.action_space.n)

        for seed in config.seeds:
            init_policy = NumpyActorCritic(
                obs_dim=obs_dim,
                n_actions=n_actions,
                hidden_dim=config.hidden_dim,
                seed=seed,
            )

            base_seed_res, _ = _train_seed_arm(
                env=env,
                init_policy=init_policy,
                memory=None,
                seed=seed,
                use_loci=False,
                config=config,
            )
            baseline_per_seed.append(base_seed_res)

            loci_seed_res, mem_stats = _train_seed_arm(
                env=env,
                init_policy=init_policy,
                memory=memory,
                seed=seed,
                use_loci=True,
                config=config,
            )
            loci_per_seed.append(loci_seed_res)
            all_loci_mem_stats.extend(mem_stats)
    finally:
        env.close()

    base_agg = _aggregate_arm(baseline_per_seed, config.final_window)
    loci_agg = _aggregate_arm(loci_per_seed, config.final_window)

    final_cov_delta = loci_agg["final_coverage_mean"] - base_agg["final_coverage_mean"]
    final_suc_delta = loci_agg["final_success_mean"] - base_agg["final_success_mean"]
    final_steps_saved = base_agg["final_steps_mean"] - loci_agg["final_steps_mean"]
    overall_cov_delta = loci_agg["overall_coverage_mean"] - base_agg["overall_coverage_mean"]
    overall_suc_delta = loci_agg["overall_success_mean"] - base_agg["overall_success_mean"]
    overall_steps_saved = base_agg["overall_steps_mean"] - loci_agg["overall_steps_mean"]

    runtime_s = time.perf_counter() - t0
    return {
        "config": _config_to_dict(config),
        "runtime_s": float(runtime_s),
        "task": {
            "spawn_pos": [float(RL_SPAWN_POS[0]), float(RL_SPAWN_POS[1])],
            "target_pos": [float(RL_TARGET_POS[0]), float(RL_TARGET_POS[1])],
            "target_object": RL_TARGET_OBJECT,
            "target_radius": float(config.target_radius),
        },
        "arms": {
            "baseline": {
                "per_seed": baseline_per_seed,
                "aggregate": base_agg,
            },
            "loci": {
                "per_seed": loci_per_seed,
                "aggregate": loci_agg,
            },
        },
        "improvement": {
            "final_coverage_delta_pct": float(final_cov_delta),
            "final_success_delta": float(final_suc_delta),
            "final_success_delta_pct": float(final_suc_delta * 100.0),
            "final_steps_saved": float(final_steps_saved),
            "overall_coverage_delta_pct": float(overall_cov_delta),
            "overall_success_delta": float(overall_suc_delta),
            "overall_steps_saved": float(overall_steps_saved),
            "final_rooms_visited_delta": float(
                loci_agg["mean_rooms_visited_final"] - base_agg["mean_rooms_visited_final"]
            ),
        },
        "loci_memory_stats": _summarize_loci_memory_stats(all_loci_mem_stats),
    }
