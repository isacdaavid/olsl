"""Online latent-state (approximate Bayesian) reinforcement learning.

Python class-based port of the MATLAB implementation accompanying

Cochran, A. L., & Cisler, J. M. (2019).
A flexible and generalizable model of online latent-state learning.
PLOS Computational Biology, 15(9), e1007331.
https://doi.org/10.1371/journal.pcbi.1007331

The agent keeps the **full history** of every persistent variable. Slot ``0``
is the initial state; slot ``t`` is the state after ``t`` completed trials.
``self.step`` is the index of the last completed state, so:

    agent.V[0:agent.step + 1]   # list of per-trial arrays
    agent.V[agent.step]         # current associative strengths

The number of latent states is dynamic. A change-point event adds one state,
so the latent-state dimension can differ between history slots.

State
    V       : list[(REWARDS, CUES, L_t)]       associative strengths
    B       : list[(CUES, CUES, REWARDS, L_t)] associability covariance
    lsb     : list[(L_t,)]                     latent-state beliefs
    sigmasq : list[float]                      running reward variance
    q       : list[float]                      change-point statistic

Per-trial record
    arm               : list[int]             chosen arm index
    reward            : list[(REWARDS,)]      realized reward
    expected_reward_0 : list[(REWARDS, ARMS)]  pre-selection value per arm
    expected_reward   : list[(REWARDS, L_before)] predictions for chosen arm,
                                               before any state is added

Here ``L_t`` is the number of latent states represented at history slot ``t``.
The cue representation supplied by the task is shared across latent states:
``world['c_vec']`` has shape ``(REWARDS, CUES, ARMS)``.

Lazy initialization
    ``Parameters.REWARDS``, ``Parameters.CUES`` and ``Parameters.ARMS``
    default to ``None``. In that case the agent does *not* build its
    histories at construction time; it waits for the first ``update()``
    call and infers the dimensions from ``world['c_vec'].shape``. This lets
    the same agent be dropped into tasks with different cue/reward/arm
    counts without reconfiguring it. If any of those values are preset,
    they act as assertions against what the task reports.
"""

import dataclasses
from dataclasses import dataclass
from typing import Optional

import numpy as np

from olsl.common.math import SoftMaxChoice


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass
class Parameters:
    """Model hyperparameters and initialization settings.
    """

    # --- dimensions (None = infer from the first observation) ---
    REWARDS: Optional[int] = None
    """Number of reward dimensions. If ``None``, inferred from the task."""

    CUES: Optional[int] = None
    """Number of cues. If ``None``, inferred from the task."""

    ARMS: Optional[int] = None
    """Number of arms / actions. If ``None``, inferred from the task."""

    # --- learning dynamics ---
    alpha0: float = 0.05
    """Associability scale."""

    alpha1: float = 0.05
    """Variance-tracking rate."""

    alpha2: float = 0.05
    """Covariance (B) tracking rate."""

    gamma: float = 0.05
    """Belief stickiness / transition rate."""

    delta: float = 0.6
    """Change-point offset."""

    eta: float = 0.2
    """Change-point threshold."""

    sigma0: float = 0.5
    """Initial reward standard deviation."""

    chi: int = 5
    """Maximum rumination iterations."""

    tau: float = 1.0
    """Softmax inverse temperature (consumed by ``SoftMaxChoice``)."""

    # --- optional initialization overrides ---
    V0: Optional[np.ndarray] = None
    """Initial associative strengths, shape ``(REWARDS, CUES, L_0)``.

    If provided with ``REWARDS``/``CUES`` unset, those dimensions are
    inferred from ``V0.shape``."""

    lsb0: Optional[np.ndarray] = None
    """Initial beliefs over ``L_0`` states, shape ``(L_0,)``.

    If omitted, one initial state with belief 1 is used. When ``V0`` is
    supplied without ``lsb0``, its final dimension determines ``L_0`` and the
    initial beliefs are uniform over those states.
    """

    init: Optional[dict] = None
    """Full saved agent state to restore into the initial history slot.

    If provided, ``REWARDS`` and ``CUES`` are inferred from ``init['V'].shape``."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _as_2d(reward: np.ndarray, n_rewards: int, n_arms: int) -> np.ndarray:
    """Coerce a scalar / 1-D / 2-D reward into shape ``(REWARDS, ARMS)``.

    Args:
        reward: Reward array of arbitrary rank <= 2.
        n_rewards: Target first dimension.
        n_arms: Target second dimension.

    Returns:
        Array of shape ``(REWARDS, ARMS)``.
    """
    if np.isscalar(reward) or np.ndim(reward) == 0:
        return np.array([[float(reward)]])
    reward = np.asarray(reward)
    if reward.ndim == 1:
        if len(reward) == n_arms:
            return reward.reshape(1, -1)
        return reward.reshape(-1, 1)
    return reward


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class LatentState:
    """Approximate Bayesian latent-state reinforcement learning agent.

    Every trial-indexed variable is stored as a Python list with one entry
    per history slot. Array-valued entries are independent NumPy arrays;
    scalar-valued entries are Python scalars. This gives every history the
    same append-based convention, including variables whose shapes are fixed.

    ``self.step`` indexes the last completed trial; the next call to
    :meth:`update` appends slot ``self.step + 1``.

    The agent is *lazily initialized*: if ``Parameters.REWARDS``,
    ``Parameters.CUES`` and ``Parameters.ARMS`` are all left at ``None``,
    construction records no histories and ``step == -1``. The first
    :meth:`update` call fills in the dimensions from ``world['c_vec'].shape``
    and builds the histories.

    Args:
        parameters: Hyperparameters. If ``None``, defaults are used. The
            input dataclass is shallow-copied; inferred dimensions are
            written to the copy, not to the caller's object.

    Attributes:
        par: The :class:`Parameters` instance in use.
        step: Index of the last completed trial (``0`` = initial state,
            ``-1`` = not yet initialized).
        V, B, lsb, expected_reward: Per-trial array histories.
        sigmasq, q, arm: Per-trial scalar histories.
        reward, expected_reward_0: Per-trial array histories.
        latent: Derived history of active latent-state counts, obtained from
            ``len(lsb[t])`` rather than stored independently.
    """

    def __init__(self, parameters: Optional[Parameters] = None) -> None:
        self.par: Parameters = (
            dataclasses.replace(parameters) if parameters is not None
            else Parameters()
        )

        # Every model variable uses an append-only full-history list.
        self.V: list[np.ndarray] = []
        self.B: list[np.ndarray] = []
        self.lsb: list[np.ndarray] = []
        self.sigmasq: list[float] = []
        self.q: list[float] = []
        self.arm: list[int] = []
        self.reward: list[np.ndarray] = []
        self.expected_reward_0: list[np.ndarray] = []
        self.expected_reward: list[np.ndarray] = []

        self.step: int = -1
        self._initialized: bool = False
        self._try_initialize()

    @property
    def initialized(self) -> bool:
        """Whether the histories have been built (dimensions are known)."""
        return self._initialized

    @property
    def latent(self) -> list[int]:
        """Derived number of active latent states at each history slot."""
        return [len(beliefs) for beliefs in self.lsb]

    # -- initialization -------------------------------------------------

    def _set_dimension(self, name: str, value: int) -> None:
        """Record an inferred dimension, validating against any preset value."""
        current = getattr(self.par, name)
        if current is None:
            setattr(self.par, name, int(value))
        elif int(current) != int(value):
            raise ValueError(
                f"Parameters.{name}={current!r} conflicts with inferred "
                f"value {value!r}."
            )

    def _try_initialize(self) -> None:
        """Initialize histories if all dimensions are already resolvable.

        Dimensions can come from the caller-set ``REWARDS``/``CUES``/``ARMS``
        directly, or be inferred from ``init['V']`` / ``V0``. If any
        dimension is still unknown, initialization is deferred until the
        first :meth:`update` call.
        """
        p = self.par

        if p.init is not None:
            init_V = np.asarray(p.init["V"])
            if init_V.ndim != 3:
                raise ValueError(
                    f"init['V'] must have shape (REWARDS, CUES, L); "
                    f"got shape {init_V.shape}."
                )
            self._set_dimension("REWARDS", init_V.shape[0])
            self._set_dimension("CUES", init_V.shape[1])

        if p.V0 is not None:
            V0_arr = np.asarray(p.V0)
            if V0_arr.ndim != 3:
                raise ValueError(
                    f"V0 must have shape (REWARDS, CUES, L_0); "
                    f"got shape {V0_arr.shape}."
                )
            self._set_dimension("REWARDS", V0_arr.shape[0])
            self._set_dimension("CUES", V0_arr.shape[1])

        if p.REWARDS is None or p.CUES is None or p.ARMS is None:
            return  # defer; will be resolved on the first update()

        self._initialize_history()
        self.step = 0

    def _infer_dimensions_from_world(self, world: dict) -> None:
        """Fill in any still-unknown dimensions from the first observation."""
        c_vec = np.asarray(world["c_vec"])
        if c_vec.ndim != 3:
            raise ValueError(
                f"world['c_vec'] must have shape (REWARDS, CUES, ARMS); "
                f"got shape {c_vec.shape}."
            )
        rewards, cues, arms = c_vec.shape
        self._set_dimension("REWARDS", rewards)
        self._set_dimension("CUES", cues)
        self._set_dimension("ARMS", arms)

    def _initialize_history(self) -> None:
        """Create the initial state and initialize its history records."""
        p = self.par

        if p.init is not None:
            init = p.init
            lsb0 = np.asarray(init["lsb"], dtype=np.float64).copy()
            V0 = np.asarray(init["V"], dtype=np.float64).copy()
            B0 = np.asarray(init["B"], dtype=np.float64).copy()

            if lsb0.ndim != 1 or lsb0.size == 0:
                raise ValueError("init['lsb'] must be a non-empty 1-D array.")
            l_states = lsb0.size
            if V0.shape != (p.REWARDS, p.CUES, l_states):
                raise ValueError(
                    "init['V'] must have shape "
                    f"({p.REWARDS}, {p.CUES}, {l_states}); got {V0.shape}."
                )
            if B0.shape != (p.CUES, p.CUES, p.REWARDS, l_states):
                raise ValueError(
                    "init['B'] must have shape "
                    f"({p.CUES}, {p.CUES}, {p.REWARDS}, {l_states}); "
                    f"got {B0.shape}."
                )
            if "latent" in init and int(init["latent"]) != l_states:
                raise ValueError(
                    "init uses the previous fixed/block latent-state "
                    "allocation. Its stored latent does not match len(lsb); "
                    "create a state snapshot using this dynamic-state version."
                )

            q0 = float(init["q"])
            sigmasq0 = float(init["sigmasq"])
        else:
            if p.lsb0 is not None:
                lsb0 = np.asarray(p.lsb0, dtype=np.float64).copy()
                if lsb0.ndim != 1 or lsb0.size == 0:
                    raise ValueError("lsb0 must be a non-empty 1-D array.")
                l_states = lsb0.size
            elif p.V0 is not None:
                V0 = np.asarray(p.V0, dtype=np.float64)
                if V0.ndim != 3:
                    raise ValueError(
                        "V0 must have shape (REWARDS, CUES, L_0)."
                    )
                l_states = V0.shape[-1]
                if l_states == 0:
                    raise ValueError("V0 must contain at least one state.")
                lsb0 = np.full(l_states, 1.0 / l_states, dtype=np.float64)
            else:
                l_states = 1
                lsb0 = np.ones(1, dtype=np.float64)

            # Associative strengths; V0 can also determine L_0.
            if p.V0 is None:
                V0 = np.zeros((p.REWARDS, p.CUES, l_states), dtype=np.float64)
            else:
                V0 = np.asarray(p.V0, dtype=np.float64).copy()
                if V0.shape != (p.REWARDS, p.CUES, l_states):
                    raise ValueError(
                        "V0 must have shape "
                        f"({p.REWARDS}, {p.CUES}, {l_states}); got {V0.shape}."
                    )

            # Covariance: identity per reward dimension and latent state.
            B0 = np.zeros(
                (p.CUES, p.CUES, p.REWARDS, l_states), dtype=np.float64
            )
            for d in range(p.REWARDS):
                for state in range(l_states):
                    B0[:, :, d, state] = np.eye(p.CUES)

            q0 = 0.0
            sigmasq0 = p.sigma0 ** 2

        if p.lsb0 is not None and p.V0 is not None and p.init is None:
            if np.asarray(p.V0).shape[-1] != lsb0.size:
                raise ValueError(
                    "The final dimension of V0 must match len(lsb0)."
                )

        # Reset all histories. Every variable has exactly one entry per slot.
        self.V = [V0.copy()]
        self.B = [B0.copy()]
        self.lsb = [lsb0.copy()]
        self.sigmasq = [float(sigmasq0)]
        self.q = [float(q0)]
        self.arm = [-1]
        self.reward = [np.full(p.REWARDS, np.nan, dtype=np.float64)]
        self.expected_reward_0 = [
            np.full((p.REWARDS, p.ARMS), np.nan, dtype=np.float64)
        ]
        self.expected_reward = [
            np.full((p.REWARDS, l_states), np.nan, dtype=np.float64)
        ]
        self._initialized = True

    # -- public API ------------------------------------------------------

    def update(
            self,
            world: dict,
            *,
            task_name: str | None = None
    ) -> "LatentState":
        """Run one trial and append the new state to history.

        On the first call, if the agent is not yet configured, its
        ``REWARDS``/``CUES``/``ARMS`` are inferred from
        ``world['c_vec'].shape`` and the histories are built before the
        trial is processed.

        Args:
            world: Observation dict with keys:

                * ``'c_vec'`` -- cues, shape ``(REWARDS, CUES, ARMS)``.
                  The same cue representation is used for every latent state.
                * ``'reward'`` -- reward, shape ``(REWARDS, ARMS)`` or coercible.

        Returns:
            ``self`` (for chaining).
        """
        if not self._initialized:
            self._infer_dimensions_from_world(world)
            self._initialize_history()
            self.step = 0

        p = self.par
        # Keep direct agent use possible: schedule metadata is optional, but
        # Task supplies it to enable timing and context-reset behavior.
        world = dict(world)
        world.setdefault("trial", self.step + 1)
        world.setdefault("ntrials", None)
        world.setdefault("elapsed", None)
        world.setdefault("context_reset", False)
        center = float(world.get("center", 0.0))
        if not np.isfinite(center):
            raise ValueError("world['center'] must be a finite scalar.")

        # Inputs
        reward = _as_2d(
            np.asarray(world["reward"]) - center, p.REWARDS, p.ARMS
        )
        c_vec = np.asarray(world["c_vec"], dtype=np.float64)
        expected_cue_shape = (p.REWARDS, p.CUES, p.ARMS)
        if c_vec.shape != expected_cue_shape:
            raise ValueError(
                f"world['c_vec'] must have shape {expected_cue_shape}; "
                f"got {c_vec.shape}."
            )
        expected_reward_shape = (p.REWARDS, p.ARMS)
        if reward.shape != expected_reward_shape:
            raise ValueError(
                f"world['reward'] must resolve to shape {expected_reward_shape}; "
                f"got {reward.shape}."
            )

        s = self.step
        s1 = s + 1

        # Append independent copies / values for every history variable.
        self.V.append(self.V[s].copy())
        self.B.append(self.B[s].copy())
        self.lsb.append(self.lsb[s].copy())
        self.sigmasq.append(float(self.sigmasq[s]))
        self.q.append(float(self.q[s]))
        self.arm.append(-1)
        self.reward.append(np.full(p.REWARDS, np.nan, dtype=np.float64))
        self.expected_reward_0.append(
            np.full((p.REWARDS, p.ARMS), np.nan, dtype=np.float64)
        )
        self.expected_reward.append(
            np.full(
                (p.REWARDS, self.lsb[s1].size),
                np.nan,
                dtype=np.float64,
            )
        )

        # (1) Context / temporal shift on beliefs.
        self._context_shift(s1, world)

        # (2) Predictions under each latent state and each available arm.
        V_s1 = self.V[s1]
        # Value function per arm, latent state: (REWARDS, K, ARMS)
        expected_reward_all = np.sum(
            V_s1[..., None] * c_vec[:, :, None, :], axis=1
        )
        # Value function per arm: (REWARDS, ARMS)
        # We use lsb[None, :, None] to broadcast (R, K, A) * (1, K, 1)
        expected_reward_0 = np.sum(
            expected_reward_all * self.lsb[s1][None, :, None], axis=1
        )
        self.expected_reward_0[s1] = expected_reward_0

        # (3) Arm selection.
        arm, _ = SoftMaxChoice(expected_reward_0, tau=p.tau)
        self.arm[s1] = arm

        # (4) Slice by chosen arm. Cue representation is shared by states.
        reward_arm = reward[:, arm]                           # (REWARDS,)
        expected_reward_arm = expected_reward_all[:, :, arm]  # (REWARDS, K)
        c_vec_arm = c_vec[:, :, arm]                          # (REWARDS, CUES)
        self.reward[s1] = reward_arm
        self.expected_reward[s1] = expected_reward_arm.copy()

        # (5) Prior variance (before this trial's update).
        sigmasq0 = self.sigmasq[s]

        # (6) Belief update, state creation, associative update.
        ll = self._log_likelihood(s1, reward_arm, expected_reward_arm, sigmasq0)
        self.lsb[s1] = self._update_beliefs(s1, ll)
        self._maybe_add_state(s1, c_vec_arm, reward_arm, ll)
        self._update_v_b(s1, c_vec_arm, reward_arm, sigmasq0, world)

        self.step = s1
        return self

    def reset(self) -> "LatentState":
        """Reset all histories to the initial state.

        If the agent was lazily initialized, this returns it to the
        uninitialized state; the next :meth:`update` will re-infer its
        dimensions (and re-apply any ``init``/``V0``/``lsb0`` overrides).

        Returns:
            ``self``.
        """
        self.V = []
        self.B = []
        self.lsb = []
        self.sigmasq = []
        self.q = []
        self.arm = []
        self.reward = []
        self.expected_reward_0 = []
        self.expected_reward = []
        self.step = -1
        self._initialized = False
        self._try_initialize()
        return self

    def save_state(self) -> dict:
        """Snapshot the current state for ``Parameters.init``.

        Raises:
            RuntimeError: If called before the first :meth:`update` (there
                is no state to save yet).

        Returns:
            Dict with copies of ``V``, ``B``, ``lsb``, derived ``latent``, ``q``,
            and ``sigmasq`` at ``self.step``.
        """
        if not self._initialized:
            raise RuntimeError(
                "Cannot save state before the agent has observed a trial. "
                "Call update() at least once first."
            )
        s = self.step
        return {
            "V": self.V[s].copy(),
            "B": self.B[s].copy(),
            "lsb": self.lsb[s].copy(),
            "latent": int(self.lsb[s].size),
            "q": float(self.q[s]),
            "sigmasq": float(self.sigmasq[s]),
        }

    # -- internal: model pieces -----------------------------------------

    def _context_shift(self, s: int, world: dict) -> None:
        """Apply temporal decay and/or explicit context reset to beliefs.

        Args:
            s: History slot whose beliefs are updated in place.
        """
        p = self.par
        lsb = self.lsb[s]
        l_states = lsb.size

        # Temporal decay toward uniform, using elapsed time supplied by Task.
        elapsed = world.get("elapsed")
        if elapsed is not None and elapsed > 1:
            prob_stay = (1 - p.gamma) ** (elapsed - 1)
            lsb[:] = lsb * prob_stay + (1 - prob_stay) / l_states

        # Task marks context changes explicitly; context labels themselves
        # remain descriptive metadata and are not interpreted as cue inputs.
        if world.get("context_reset", False):
            lsb[:] = 1.0 / l_states

    def _log_likelihood(
        self,
        s: int,
        reward: np.ndarray,
        expected_reward: np.ndarray,
        sigmasq: float,
    ) -> np.ndarray:
        """Per-state Gaussian log-likelihood of the observed reward.

        Args:
            s: History slot whose active-state count is used for validation.
            reward: Realized reward, shape ``(REWARDS,)``.
            expected_reward: Per-state predictions for the chosen arm, shape
                ``(REWARDS, K)``.
            sigmasq: Variance used to scale squared error.

        Returns:
            Log-likelihood vector of shape ``(K,)`` for currently active states.
        """
        l_states = self.lsb[s].size
        if expected_reward.shape != (self.par.REWARDS, l_states):
            raise ValueError(
                "expected_reward must have shape "
                f"({self.par.REWARDS}, {l_states}); got {expected_reward.shape}."
            )
        return np.sum(
            -(reward[:, None] - expected_reward) ** 2 / (2 * sigmasq),
            axis=0,
        )

    def _update_beliefs(self, s: int, ll: np.ndarray) -> np.ndarray:
        """Prior times likelihood, renormalized over active states.

        Args:
            s: History slot whose prior beliefs are read.
            ll: Log-likelihood vector from :meth:`_log_likelihood`.

        Returns:
            New belief vector with the same length as the current state support.
        """
        p = self.par
        prior_beliefs = self.lsb[s]
        l_states = prior_beliefs.size

        prior = (
            (1 - p.gamma) * prior_beliefs + p.gamma / l_states
        )
        scaled_ll = np.exp(ll - np.max(ll))
        out = prior * scaled_ll
        return out / np.sum(out)

    def _maybe_add_state(
        self,
        s: int,
        c_vec: np.ndarray,
        reward: np.ndarray,
        ll: np.ndarray,
    ) -> None:
        """Test for a change point and append one new latent state if needed.

        The candidate state's log-likelihood is neutral (zero), as in the
        original implementation's inactive candidate block. When a change
        point is detected, one new belief, associative-strength slice, and
        covariance slice are appended.

        Args:
            s: History slot being updated in place.
            c_vec: Shared cues for the chosen arm, shape ``(REWARDS, CUES)``.
            reward: Realized reward, shape ``(REWARDS,)``.
            ll: Log-likelihood vector over the currently active states.
        """
        p = self.par
        beliefs = self.lsb[s]
        l_states = beliefs.size

        # Include the neutral candidate state's likelihood (log-likelihood 0)
        # when obtaining the common scale, matching the previous comparison.
        candidate_ll = 0.0
        mx = np.max(np.exp(np.append(ll, candidate_ll)))

        # Scaled likelihood if we keep the current active set.
        stay_prior = (1 - p.gamma) * beliefs + p.gamma / l_states
        stay = stay_prior * np.exp(ll - mx)
        l0 = np.sum(stay)

        # Scaled likelihood if we spawn one new state.
        l1 = np.exp(candidate_ll - mx)

        with np.errstate(divide="ignore", invalid="ignore"):
            log_ratio = np.log(l1) - np.log(l0)
        if np.isnan(log_ratio):
            log_ratio = 0.0

        new_q = max(self.q[s] + log_ratio - p.delta, 0.0)
        if new_q < p.eta:
            self.q[s] = new_q
            return

        # --- spawn one state ---
        n_new_states = l_states + 1
        self.q[s] = 0.0

        # Update beliefs over the old states plus the newly created state.
        new_state_prior = np.concatenate(
            (
                (1 - p.gamma) * beliefs + p.gamma / n_new_states,
                np.array([p.gamma / n_new_states]),
            )
        )
        all_ll = np.append(ll, candidate_ll)
        updated_beliefs = new_state_prior * np.exp(all_ll)
        self.lsb[s] = updated_beliefs / np.sum(updated_beliefs)

        # Initialize associative strengths for the new state's shared cues.
        Vnew = c_vec * reward[:, None] / np.sum(
            c_vec ** 2, axis=1, keepdims=True
        )
        self.V[s] = np.concatenate((self.V[s], Vnew[:, :, None]), axis=-1)

        # Initialize the new state's covariance to the identity per reward dim.
        Bnew = np.zeros(
            (p.CUES, p.CUES, p.REWARDS, 1), dtype=np.float64
        )
        for d in range(p.REWARDS):
            Bnew[:, :, d, 0] = np.eye(p.CUES)
        self.B[s] = np.concatenate((self.B[s], Bnew), axis=-1)

    def _update_v_b(
        self,
        s: int,
        c_vec: np.ndarray,
        reward: np.ndarray,
        sigmasq0: float,
        world: dict,
    ) -> None:
        """Rescorla-Wagner update of ``V`` and ``B``, plus variance tracking.

        Args:
            s: History slot being updated in place.
            c_vec: Shared cues for the chosen arm, shape ``(REWARDS, CUES)``.
            reward: Realized reward, shape ``(REWARDS,)``.
            sigmasq0: Prior variance (before this trial's update); used both
                inside and at the end of the exp. moving avg. step.
        """
        p = self.par
        V = self.V[s]
        B = self.B[s]
        lsb = self.lsb[s]
        l_states = lsb.size
        sigmasq = float(self.sigmasq[s])

        # Rumination iterations are determined by the elapsed interval
        # between events. The final trial has no subsequent interval.
        elapsed = world.get("elapsed")
        if world["trial"] == world["ntrials"] or elapsed is None:
            nIter = 1
        else:
            nIter = max(1, min(p.chi, round(elapsed)))

        expected_reward = np.sum(V * c_vec[:, :, None], axis=1)

        for d in range(p.REWARDS):
            for state in range(l_states):
                # Exponentially weighted covariance.
                c_d = c_vec[d, :]
                c_outer = np.outer(c_d, c_d)
                B[:, :, d, state] = B[:, :, d, state] + p.alpha2 * (
                    lsb[state] * c_outer - B[:, :, d, state]
                )

                # Associability: alpha0 * belief * B^{-1} c.
                tmp = p.alpha0 * lsb[state] * np.linalg.solve(
                    B[:, :, d, state], c_d
                )

                # Rescorla-Wagner update.
                TD = reward[d] - expected_reward[d, state]
                V[d, :, state] = V[d, :, state] + tmp * TD
                sigmasq = sigmasq + p.alpha1 * lsb[state] * TD ** 2

                # Rumination.
                for _ in range(nIter - 1):
                    expected_reward = np.sum(V * c_vec[:, :, None], axis=1)
                    TD = reward[d] - expected_reward[d, state]
                    V[d, :, state] = V[d, :, state] + tmp * TD

        # Finish variance exp. moving avg. step.
        sigmasq = sigmasq - p.alpha1 * sigmasq0
        self.sigmasq[s] = sigmasq

    def __repr__(self) -> str:
        p = self.par
        if not self._initialized:
            return (
                f"LatentState(REWARDS={p.REWARDS}, CUES={p.CUES}, "
                f"ARMS={p.ARMS}, l_states=None, step=None)"
            )
        return (
            f"LatentState(REWARDS={p.REWARDS}, CUES={p.CUES}, ARMS={p.ARMS}, "
            f"l_states={self.lsb[self.step].size}, "
            f"step={self.step}/{len(self.lsb) - 1})"
        )

    # -- frontend: plot helpers -----------------------------------------

    def _v_component_labels(self, task) -> list[str] | None:
        """Component labels for V's flattened ``(R * C)`` axis.

        Returns ``None`` if ``task`` is ``None`` (plot function will
        generate generic labels).  When ``R == 1`` returns the cue
        labels; otherwise combines ``f"{reward}/{cue}"``.
        """
        cue_labels = task.cue_labels()
        reward_labels = task.reward_labels()
        if len(reward_labels) == 1:
            return cue_labels
        return [
            f"{rl}/{cl}"
            for rl in reward_labels
            for cl in cue_labels
        ]

    def _v_as_stacked(self) -> np.ndarray:
        """Return ``V`` as a dense ``(L, T, R*C)`` array.

        Ragged ``L_t`` is padded with NaN (nonexistent states have no
        associative strength); the state axis is moved to position 0
        for stacked plotting.
        """
        from olsl.plotting import plot
        padded = plot.pad_ragged(self.V, fill=np.nan)  # (T, R, C, max_L)
        panels = np.moveaxis(padded, -1, 0)            # (max_L, T, R, C)
        return panels.reshape(panels.shape[0], panels.shape[1], -1)

    def _expected_reward_as_stacked(self) -> np.ndarray:
        """Return ``expected_reward`` as a dense ``(L, T, R)`` array."""
        from olsl.plotting import plot
        padded = plot.pad_ragged(self.expected_reward, fill=np.nan)
        return np.moveaxis(padded, -1, 0)  # (max_L, T, R)

    def _state_panel_labels(self) -> list[str]:
        """Per-state subplot labels, ``State 1`` … ``State L``."""
        n = self.lsb[self.step].size if self._initialized else 0
        return [f"State {i + 1}" for i in range(n)]

    # -- plotting frontend: plot methods-------------------------------------

    def plot_V_lines(
        self, *, task=None, component_labels=None, shade_ranges=None,
        path=None, **kwargs,
    ):
        """Plot associative strengths V as stacked lines, one panel per state.

        Args:
            task: Optional :class:`Task`; if given, cue/reward labels and
                context shading are drawn from it.
            component_labels: Override cue-derived labels.
            shade_ranges: Override task-derived shading ranges.
            path: If given, save the figure here.
            **kwargs: Forwarded to
                :func:`olsl.plotting.plot.stack_lines`.

        Returns:
            The matplotlib ``Figure``.
        """
        from olsl.plotting import plot
        if component_labels is None and task is not None:
            component_labels = self._v_component_labels(task)
        if shade_ranges is None and task is not None:
            shade_ranges = task.context_shade_ranges() or None
        return plot.stack_lines(
            self._v_as_stacked(),
            panel_labels=self._state_panel_labels(),
            component_labels=component_labels,
            shade_ranges=shade_ranges,
            path=path,
            ylabel="Associative strength (V)",
            **kwargs,
        )

    def plot_V_heatmap(
        self, *, task=None, row_labels=None, shade_ranges=None,
        path=None, **kwargs,
    ):
        """Plot V as stacked heatmaps, one panel per state.

        Args:
            task: Optional :class:`Task`; if given, cue/reward row labels
                and context shading come from it.
            row_labels: Override cue-derived row labels.
            shade_ranges: Override task-derived shading ranges.
            path: If given, save the figure here.
            **kwargs: Forwarded to
                :func:`olsl.plotting.plot.stack_heatmap`.

        Returns:
            The matplotlib ``Figure``.
        """
        from olsl.plotting import plot
        if row_labels is None and task is not None:
            row_labels = self._v_component_labels(task)
        if shade_ranges is None and task is not None:
            shade_ranges = task.context_shade_ranges() or None
        return plot.stack_heatmap(
            self._v_as_stacked(),
            panel_labels=self._state_panel_labels(),
            row_labels=row_labels,
            shade_ranges=shade_ranges,
            path=path,
            ylabel="Associative strength (V)",
            **kwargs,
        )

    def plot_expected_reward_lines(
        self, *, task=None, component_labels=None, shade_ranges=None,
        path=None, **kwargs,
    ):
        """Plot ``expected_reward`` as stacked lines, one panel per state.

        Args:
            task: Optional :class:`Task` for reward labels and shading.
            component_labels: Override reward labels.
            shade_ranges: Override task-derived shading ranges.
            path: If given, save the figure here.
            **kwargs: Forwarded to
                :func:`olsl.plotting.plot.stack_lines`.

        Returns:
            The matplotlib ``Figure``.
        """
        from olsl.plotting import plot
        if component_labels is None and task is not None:
            component_labels = task.reward_labels()
        if shade_ranges is None and task is not None:
            shade_ranges = task.context_shade_ranges() or None
        return plot.stack_lines(
            self._expected_reward_as_stacked(),
            panel_labels=self._state_panel_labels(),
            component_labels=component_labels,
            shade_ranges=shade_ranges,
            path=path,
            ylabel="Expected reward",
            **kwargs,
        )

    def plot_expected_reward_heatmap(
        self, *, task=None, row_labels=None, shade_ranges=None,
        path=None, **kwargs,
    ):
        """Plot ``expected_reward`` as stacked heatmaps per state.

        Args:
            task: Optional :class:`Task` for reward labels and shading.
            row_labels: Override reward labels.
            shade_ranges: Override task-derived shading ranges.
            path: If given, save the figure here.
            **kwargs: Forwarded to
                :func:`olsl.plotting.plot.stack_heatmap`.

        Returns:
            The matplotlib ``Figure``.
        """
        from olsl.plotting import plot
        if row_labels is None and task is not None:
            row_labels = task.reward_labels()
        if shade_ranges is None and task is not None:
            shade_ranges = task.context_shade_ranges() or None
        return plot.stack_heatmap(
            self._expected_reward_as_stacked(),
            panel_labels=self._state_panel_labels(),
            row_labels=row_labels,
            shade_ranges=shade_ranges,
            path=path,
            ylabel="Expected reward",
            **kwargs,
        )

    def plot_lsb_heatmap(
        self, *, task=None, shade_ranges=None, path=None, **kwargs,
    ):
        """Plot belief history as a heatmap (rows = states, x = trial).

        Beliefs over states that don't exist yet are padded with 0,
        preserving the sum-to-1 invariant per trial.

        Args:
            task: Optional :class:`Task` for context shading.
            shade_ranges: Override task-derived shading ranges.
            path: If given, save the figure here.
            **kwargs: Forwarded to :func:`olsl.plotting.plot.heatmap`.

        Returns:
            The matplotlib ``Figure``.
        """
        from olsl.plotting import plot
        if shade_ranges is None and task is not None:
            shade_ranges = task.context_shade_ranges() or None
        padded = plot.pad_ragged(self.lsb, fill=0.0)
        return plot.heatmap(
            padded,
            cmap=plot.belief_cmap(),
            vmin=0.0, vmax=1.0,
            colorbar_label="Belief",
            shade_ranges=shade_ranges,
            path=path,
            ylabel="State Beliefs (p)",
            **kwargs,
        )

    def plot_lsb_lines(
        self, *, task=None, shade_ranges=None, path=None, **kwargs,
    ):
        """Plot belief history as lines (one per state).

        Args:
            task: Optional :class:`Task` for context shading.
            shade_ranges: Override task-derived shading ranges.
            path: If given, save the figure here.
            **kwargs: Forwarded to :func:`olsl.plotting.plot.lines`.

        Returns:
            The matplotlib ``Figure``.
        """
        from olsl.plotting import plot
        if shade_ranges is None and task is not None:
            shade_ranges = task.context_shade_ranges() or None
        padded = plot.pad_ragged(self.lsb, fill=0.0)
        labels = [f"State {i + 1}" for i in range(padded.shape[1])]
        return plot.lines(
            padded,
            component_labels=labels,
            shade_ranges=shade_ranges,
            path=path,
            ylabel="State Beliefs (p)",
            **kwargs,
        )

    def plot_lsb_stacked(
        self, *, task=None, shade_ranges=None, path=None, **kwargs,
    ):
        """Plot belief history as stacked areas (band thickness = belief).

        Every trial's posterior is a probability vector summing to 1, so
        the bands tile the unit interval: each state's band height is its
        posterior probability at that trial.  States that don't exist yet
        (ragged ``lsb``) are padded with 0, preserving the sum-to-1
        invariant.

        Args:
            task: Optional :class:`Task` for context shading.
            shade_ranges: Override task-derived shading ranges.
            path: If given, save the figure here.
            **kwargs: Forwarded to :func:`olsl.plotting.plot.stacked`.
                ``ylabel`` and ``ylim`` default to ``"Probability"`` and
                ``(0.0, 1.0)`` respectively; pass them explicitly to
                override.

        Returns:
            The matplotlib ``Figure``.
        """
        from olsl.plotting import plot
        if shade_ranges is None and task is not None:
            shade_ranges = task.context_shade_ranges() or None
        padded = plot.pad_ragged(self.lsb, fill=0.0)
        labels = [f"State {i + 1}" for i in range(padded.shape[1])]
        kwargs.setdefault("ylabel", "State Beliefs (p)")
        kwargs.setdefault("ylim", (0.0, 1.0))
        return plot.stacked(
            padded,
            component_labels=labels,
            shade_ranges=shade_ranges,
            path=path,
            **kwargs,
        )

    def plot_q_lines(
        self, *, task=None, shade_ranges=None, path=None, **kwargs,
    ):
        """Plot the change-point statistic ``q`` as a single line.

        Args:
            task: Optional :class:`Task` for context shading.
            shade_ranges: Override task-derived shading ranges.
            path: If given, save the figure here.
            **kwargs: Forwarded to :func:`olsl.plotting.plot.lines`.

        Returns:
            The matplotlib ``Figure``.
        """
        from olsl.plotting import plot
        if shade_ranges is None and task is not None:
            shade_ranges = task.context_shade_ranges() or None
        return plot.lines(
            np.asarray(self.q),
            component_labels=["q"],
            shade_ranges=shade_ranges,
            path=path,
            ylabel="Change-point statistic (q)",
            **kwargs,
        )

    def plot_sigmasq_lines(
        self, *, task=None, shade_ranges=None, path=None, **kwargs,
    ):
        """Plot the running reward variance ``sigmasq`` as a single line.

        Args:
            task: Optional :class:`Task` for context shading.
            shade_ranges: Override task-derived shading ranges.
            path: If given, save the figure here.
            **kwargs: Forwarded to :func:`olsl.plotting.plot.lines`.

        Returns:
            The matplotlib ``Figure``.
        """
        from olsl.plotting import plot
        if shade_ranges is None and task is not None:
            shade_ranges = task.context_shade_ranges() or None
        return plot.lines(
            np.asarray(self.sigmasq),
            component_labels=["sigmasq"],
            shade_ranges=shade_ranges,
            path=path,
            ylabel="$𝜎(rewards)^2$",
            **kwargs,
        )

    def plot_latent_lines(
        self, *, task=None, shade_ranges=None, path=None, **kwargs,
    ):
        """Plot the number of active latent states ``L_t`` over time.

        Args:
            task: Optional :class:`Task` for context shading.
            shade_ranges: Override task-derived shading ranges.
            path: If given, save the figure here.
            **kwargs: Forwarded to :func:`olsl.plotting.plot.lines`.

        Returns:
            The matplotlib ``Figure``.
        """
        from olsl.plotting import plot
        if shade_ranges is None and task is not None:
            shade_ranges = task.context_shade_ranges() or None
        return plot.lines(
            np.asarray(self.latent, dtype=float),
            component_labels=["latent states"],
            drawstyle="steps-post",
            shade_ranges=shade_ranges,
            path=path,
            ylabel="$𝜎(rewards)^2$",
            **kwargs,
        )

    def plot_reward_lines(
        self, *, task=None, shade_ranges=None, path=None, **kwargs,
    ):
        """Plot realized reward history as lines (one per reward dim).

        Args:
            task: Optional :class:`Task` for reward labels and shading.
            shade_ranges: Override task-derived shading ranges.
            path: If given, save the figure here.
            **kwargs: Forwarded to :func:`olsl.plotting.plot.lines`.

        Returns:
            The matplotlib ``Figure``.
        """
        from olsl.plotting import plot
        if shade_ranges is None and task is not None:
            shade_ranges = task.context_shade_ranges() or None
        labels = task.reward_labels() if task is not None else None
        padded = plot.pad_ragged(self.reward, fill=np.nan)
        return plot.lines(
            padded,
            component_labels=labels,
            shade_ranges=shade_ranges,
            path=path,
            ylabel="Reward",
            **kwargs,
        )

    def plot_arm_lines(
        self, *, task=None, shade_ranges=None, path=None, **kwargs,
    ):
        """Plot chosen-arm history as a step function.

        Args:
            task: Optional :class:`Task` for context shading.
            shade_ranges: Override task-derived shading ranges.
            path: If given, save the figure here.
            **kwargs: Forwarded to :func:`olsl.plotting.plot.lines`.

        Returns:
            The matplotlib ``Figure``.
        """
        from olsl.plotting import plot
        if shade_ranges is None and task is not None:
            shade_ranges = task.context_shade_ranges() or None
        return plot.lines(
            np.asarray(self.arm, dtype=float),
            component_labels=["arm"],
            drawstyle="steps-post",
            shade_ranges=shade_ranges,
            path=path,
            ylabel="Arm",
            **kwargs,
        )
