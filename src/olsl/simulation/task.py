"""Data-driven trial schedules for latent-state learning simulations.

Each TSV row describes one trial by default, or a *block* of trials when
the reserved ``n_trials`` / ``n_blocks`` columns are present.  Inside a
block, any non-reserved cell may be written ``random(v1, ..., vk)`` with
``k = n_trials``: one permutation of the ``k`` values is drawn per block
and assigned to the block's ``k`` trials.  Non-``random`` cells are held
constant across the block.  Permutations are driven by
``Simulation.seed`` in the JSON sidecar (default 1).

The JSON sidecar documents the event columns and contains a
project-specific Simulation mapping from columns to model arrays.  The
mapping convention is reward_columns[reward][arm] and
cue_columns[reward][cue][arm].

Task produces the LatentState input contract:
    reward: (REWARDS, ARMS)
    c_vec:  (REWARDS, CUES, ARMS)

Task owns schedule metadata, including reward centering; agents own
their output histories.
"""
import csv
import json
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np


_RANDOM_RE = re.compile(r"^\s*random\s*\((.*)\)\s*$", re.IGNORECASE)
_RESERVED_COLUMNS = frozenset({"n_trials", "n_blocks"})


def _parse_random(value: Any) -> list[str] | None:
    """Return the list of cell values if ``value`` is ``random(...)``.

    Args:
        value: Cell contents read from the TSV (typically ``str``).

    Returns:
        The comma-separated values as strings if the cell matches
        ``random(v1, ..., vk)``; otherwise ``None``.
    """
    if not isinstance(value, str):
        return None
    m = _RANDOM_RE.match(value)
    if not m:
        return None
    return [v.strip() for v in m.group(1).split(",")]


class Task:
    """A deterministic event schedule, with optional block expansion.

    A TSV row with neither ``n_trials``/``n_blocks`` nor any ``random``
    cell is one trial, exactly as before.  A row with those columns
    expands to ``n_blocks * n_trials`` trials whose order is either
    constant (no ``random`` cells) or driven by the sidecar seed.

    Attributes:
        events: Raw TSV rows as read before expansion.
        event_columns: Set of column names present in the TSV header.
        sidecar: Parsed JSON sidecar contents.
        mapping: The ``Simulation`` sub-dict of :attr:`sidecar`.
        center: Reward-centering baseline applied to every reward value.
    """

    def __init__(
        self,
        events_file: Path | str,
        sidecar_file: Path | str | None = None,
        seed: int | None = None,
    ) -> None:
        """Load, validate and expand a task schedule.

        Args:
            events_file: Path to the ``.tsv`` file with per-trial events.
            sidecar_file: Path to the ``.json`` sidecar.  Defaults to the
                events file with a ``.json`` suffix.
            seed: Optional RNG seed override for block expansion; if given,
                supersedes ``Simulation.seed`` from the sidecar.

        Raises:
            FileNotFoundError: If either file does not exist.
            ValueError: If validation or expansion fails.
        """
        self.events_file = Path(events_file)
        self.sidecar_file = (
            Path(sidecar_file) if sidecar_file is not None
            else self.events_file.with_suffix(".json")
        )
        if not self.events_file.is_file():
            raise FileNotFoundError(self.events_file)
        if not self.sidecar_file.is_file():
            raise FileNotFoundError(self.sidecar_file)

        with self.events_file.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            self.events: list[dict[str, str]] = list(reader)
            self.event_columns: set[str] = set(reader.fieldnames or [])
        with self.sidecar_file.open(encoding="utf-8") as stream:
            self.sidecar: dict[str, Any] = json.load(stream)
        self.mapping: dict[str, Any] = self.sidecar.get("Simulation")
        if not isinstance(self.mapping, dict):
            raise ValueError("Sidecar must contain a 'Simulation' mapping.")
        if seed is not None:
            # Kwarg overrides Simulation.seed, without mutating the sidecar.
            self.mapping = dict(self.mapping)
            self.mapping["seed"] = seed

        self._validate()
        self.center: float = float(self.mapping["center"])
        self._trials: list[dict[str, str]] = self._expand_trials()
        self._trial: int = 0
        context_col = self.mapping.get("context_column")
        if context_col:
            self._n_contexts: int = len(
                {row[context_col] for row in self._trials}
            )
        else:
            self._n_contexts = 1


    def __len__(self) -> int:
        """Return the number of simulated trials after block expansion."""
        return len(self._trials)

    @property
    def dimensions(self) -> tuple[int, int, int]:
        """Mapping-derived dimensions as ``(REWARDS, CUES, ARMS)``."""
        rewards = self.mapping["reward_columns"]
        cues = self.mapping["cue_columns"]
        arms = len(rewards[0])
        return len(rewards), len(cues[0]), arms

    def _validate(self) -> None:
        """Validate TSV columns, sidecar structure, and mapping completeness.

        Raises:
            ValueError: On any structural or numeric problem with the
                schedule or sidecar mapping.
        """
        if not self.events:
            raise ValueError("The event schedule contains no trials.")
        for col in ("onset", "duration"):
            if col not in self.event_columns:
                raise ValueError(f"Missing required event column {col!r}.")
            if any(row.get(col, "") == "" for row in self.events):
                raise ValueError(f"{col!r} cannot contain missing values.")
            for row_index, row in enumerate(self.events, start=1):
                if _parse_random(row.get(col)) is not None:
                    raise ValueError(
                        f"Row {row_index}: column {col!r} cannot use random(...)."
                    )
        if any(float(row["duration"]) < 0 for row in self.events):
            raise ValueError("'duration' must be non-negative.")
        onsets = [float(row["onset"]) for row in self.events]
        if any(b < a for a, b in zip(onsets, onsets[1:])):
            raise ValueError("'onset' must be non-decreasing.")

        # Optional block-expansion columns must be positive integers.
        for col in _RESERVED_COLUMNS:
            if col not in self.event_columns:
                continue
            for row_index, row in enumerate(self.events, start=1):
                if _parse_random(row.get(col)) is not None:
                    raise ValueError(
                        f"Row {row_index}: column {col!r} cannot use random(...)."
                    )
                try:
                    value = int(row[col])
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Row {row_index}: column {col!r} must be a positive "
                        f"integer; got {row[col]!r}."
                    ) from exc
                if value < 1:
                    raise ValueError(
                        f"Row {row_index}: column {col!r} must be >= 1; "
                        f"got {value}."
                    )

        # A single reward-centering baseline applies to the whole task.
        if "center" not in self.mapping:
            raise ValueError(
                "Simulation must define 'center' (the task's reward baseline)."
            )
        try:
            center = float(self.mapping["center"])
        except (TypeError, ValueError) as exc:
            raise ValueError("Simulation.center must be a numeric scalar.") from exc
        if not np.isfinite(center):
            raise ValueError("Simulation.center must be finite.")

        rewards = self.mapping.get("reward_columns")
        cues = self.mapping.get("cue_columns")
        if not isinstance(rewards, list) or not rewards:
            raise ValueError("Simulation.reward_columns must be a non-empty list.")
        if not isinstance(cues, list) or len(cues) != len(rewards):
            raise ValueError(
                "Simulation.cue_columns must have one entry per reward dimension."
            )
        n_arms = len(rewards[0])
        if n_arms == 0 or any(len(row) != n_arms for row in rewards):
            raise ValueError("Every reward dimension must map the same arms.")
        for d, cue_dims in enumerate(cues):
            if not cue_dims:
                raise ValueError(f"Reward dimension {d} has no cue dimensions.")
            if any(len(arm_cols) != n_arms or not arm_cols
                   for arm_cols in cue_dims):
                raise ValueError("Every cue dimension must map every arm.")

        mapped = {c for row in rewards for c in row}
        mapped.update(
            c for reward_cues in cues for arm_cols in reward_cues for c in arm_cols
        )
        missing = mapped.difference(self.event_columns)
        if missing:
            raise ValueError(f"Mapped columns missing from TSV: {sorted(missing)}")

        for key in ("trial_type_column", "context_column",
                    "context_reset_column"):
            col = self.mapping.get(key)
            if col is not None and col not in self.event_columns:
                raise ValueError(f"{key} refers to missing column {col!r}.")

    def _expand_trials(self) -> list[dict[str, str]]:
        """Expand block/random specs into one dict per simulated trial.

        - ``n_trials = k`` with a ``random(v1, ..., vk)`` cell: one
          permutation of those ``k`` values is drawn per block.
        - Cells that are not ``random(...)`` are held constant.
        - Onsets: trial ``t`` of block ``b`` sits at
          ``row_onset + b * n_trials + t``; duration is copied.
        - Rows without ``n_trials``/``n_blocks`` (i.e. ``k = b = 1``)
          take a zero-RNG fast path so legacy TSVs are byte-identical.

        Returns:
            A list of per-trial row dicts, one per simulated trial.

        Raises:
            ValueError: If ``Simulation.seed`` is not an integer, if a
                ``random(...)`` cell's arity disagrees with ``n_trials``,
                or if expanded onsets decrease.
        """
        seed = self.mapping.get("seed", 1)
        try:
            seed = int(seed)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Simulation.seed must be an integer; got {seed!r}."
            ) from exc
        rng = np.random.default_rng(seed)

        skip = {"onset", "duration"} | _RESERVED_COLUMNS
        expanded: list[dict[str, str]] = []
        for row_index, row in enumerate(self.events, start=1):
            n_trials = int(row.get("n_trials") or 1)
            n_blocks = int(row.get("n_blocks") or 1)

            random_cols: dict[str, list[str]] = {}
            for col, value in row.items():
                if col in skip:
                    continue
                values = _parse_random(value)
                if values is None:
                    continue
                if len(values) != n_trials:
                    raise ValueError(
                        f"Row {row_index}: column {col!r} has {len(values)} "
                        f"random values but n_trials = {n_trials}."
                    )
                random_cols[col] = values

            block_onset = float(row["onset"])
            block_duration = row["duration"]

            if n_trials == 1 and n_blocks == 1:
                # Zero-RNG fast path; a single random(x) just collapses to x.
                new_row = dict(row)
                for col, values in random_cols.items():
                    new_row[col] = values[0]
                expanded.append(new_row)
                continue

            for b in range(n_blocks):
                # Only consume RNG when a permutation is actually meaningful.
                perm = (
                    rng.permutation(n_trials)
                    if random_cols and n_trials > 1
                    else None
                )
                for t in range(n_trials):
                    new_row = dict(row)
                    for col, values in random_cols.items():
                        new_row[col] = (
                            values[perm[t]] if perm is not None else values[0]
                        )
                    new_row["onset"] = str(block_onset + b * n_trials + t)
                    new_row["duration"] = block_duration
                    expanded.append(new_row)

        # Expanded onsets must remain monotone (catches overlapping blocks).
        prev = -float("inf")
        for row_index, row in enumerate(expanded, start=1):
            onset = float(row["onset"])
            if onset < prev:
                raise ValueError(
                    f"Expanded onsets decrease at trial {row_index}: "
                    f"{prev} -> {onset}."
                )
            prev = onset

        return expanded

    @staticmethod
    def _numeric(row: dict[str, str], column: str) -> float:
        """Parse a TSV cell as a finite float.

        Args:
            row: A single trial row as a column-name → value mapping.
            column: The column name to read.

        Returns:
            The cell parsed as a finite float.

        Raises:
            ValueError: If the cell is not numeric or not finite.
        """
        try:
            value = float(row[column])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Column {column!r} must be numeric; got {row[column]!r}."
            ) from exc
        if not np.isfinite(value):
            raise ValueError(f"Column {column!r} contains a non-finite value.")
        return value

    def _make_world(
        self,
        row: dict[str, str],
        trial: int,
        previous_onset: float | None,
    ) -> dict[str, Any]:
        """Build the per-trial ``world`` observation dict for one agent update.

        Args:
            row: Expanded row for this trial.
            trial: 1-based trial index within the expanded schedule.
            previous_onset: Onset of the previous trial, or ``None`` for the
                first trial (so ``elapsed`` is ``None``).

        Returns:
            Observation dict with ``reward``, ``c_vec``, timing, and optional
            schedule metadata (``trial_type``, ``context``, ``context_reset``).
        """
        reward_cols = self.mapping["reward_columns"]
        cue_cols = self.mapping["cue_columns"]
        n_rewards, n_cues, n_arms = self.dimensions
        reward = np.empty((n_rewards, n_arms), dtype=float)
        c_vec = np.empty((n_rewards, n_cues, n_arms), dtype=float)

        for d in range(n_rewards):
            for a, col in enumerate(reward_cols[d]):
                reward[d, a] = self._numeric(row, col)
            for c in range(n_cues):
                for a, col in enumerate(cue_cols[d][c]):
                    c_vec[d, c, a] = self._numeric(row, col)

        onset = float(row["onset"])
        world: dict[str, Any] = {
            "reward": reward,
            "c_vec": c_vec,
            "trial": trial,                  # 1-based
            "ntrials": len(self._trials),
            "onset": onset,
            "duration": float(row["duration"]),
            "elapsed": None if previous_onset is None else onset - previous_onset,
            "center": self.center,
            "context_reset": False,
        }
        for key, world_key in (
            ("trial_type_column", "trial_type"),
            ("context_column", "context"),
        ):
            col = self.mapping.get(key)
            if col:
                world[world_key] = row[col]
        reset_col = self.mapping.get("context_reset_column")
        if reset_col:
            value = row[reset_col]
            if isinstance(value, str):
                value = value.strip().lower() in {"1", "true", "yes", "y"}
            world["context_reset"] = bool(value)
        return world

    def run(
        self,
        agents: Iterable[Any],
        task_name: str | None = None,
    ) -> list[Any]:
        """Update each agent on each trial; return the same agents.

        Task deliberately does not log model outputs. Each agent maintains
        its own complete parameter/history records.

        Args:
            agents: Iterable of agent objects. A bare ``LatentState`` is accepted
                (its ``par``, if fully preset, is checked eagerly against
                :attr:`dimensions`). A wrapper like ``Agent`` is accepted without
                an eager check; its per-task model validates on first update.
            task_name: Label forwarded to each agent's
                ``update(world, task_name=...)``. Defaults to
                ``self.events_file.name``.

        Returns:
            The same agents, materialised as a list.

        Raises:
            ValueError: If ``agents`` is empty, or an agent's preset
                dimensions disagree with :attr:`dimensions`.
        """
        agents = list(agents)
        if not agents:
            raise ValueError("Pass at least one agent to Task.run().")
        if task_name is None:
            task_name = self.events_file.name

        expected = self.dimensions
        for i, agent in enumerate(agents):
            p = getattr(agent, "par", None)
            if p is None:
                # Wrapper (e.g. Agent) or other object without a single par.
                # Dimension mismatch, if any, surfaces at the first update.
                continue
            actual = (
                getattr(p, "REWARDS", None),
                getattr(p, "CUES", None),
                getattr(p, "ARMS", None),
            )
            if all(v is not None for v in actual) and actual != expected:
                raise ValueError(
                    f"Agent {i} dimensions {actual} do not match task "
                    f"dimensions {expected} (REWARDS, CUES, ARMS)."
                )

        previous_onset = None
        for trial, row in enumerate(self._trials, start=1):
            world = self._make_world(row, trial, previous_onset)
            for agent in agents:
                # Avoid cross-agent mutation of a shared observation.
                obs = {
                    k: v.copy() if isinstance(v, np.ndarray) else v
                    for k, v in world.items()
                }
                agent.update(obs, task_name=task_name)
            previous_onset = float(row["onset"])
        return agents

    def __repr__(self) -> str:
        n_rewards, n_cues, n_arms = self.dimensions
        return (
            f"Task({self.events_file.name}, "
            f"REWARDS={n_rewards}, CUES={n_cues}, ARMS={n_arms}, "
            f"contexts={self._n_contexts}, "
            f"trial={self._trial}/{len(self._trials)})"
        )

    # -- plotting frontend: extraction helpers ----------------------

    def _cue_matrix(self) -> tuple[np.ndarray, list[str]]:
        """Return the cue schedule as an ``(n_trials, n_cues)`` matrix.

        Columns are extracted from ``mapping['cue_columns'][0]`` in cue
        order; the arm-0 column is used for each cue dimension (this is
        the only column for the single-arm tasks in the catalogue).
        Returns ``(matrix, column_names)``.
        """
        cue_cols = self.mapping["cue_columns"][0]
        col_names = [cols[0] for cols in cue_cols]
        n_trials = len(self._trials)
        matrix = np.zeros((n_trials, len(col_names)), dtype=float)
        for i, row in enumerate(self._trials):
            for j, col in enumerate(col_names):
                matrix[i, j] = self._numeric(row, col)
        return matrix, col_names

    def _reward_matrix(self) -> tuple[np.ndarray, list[str]]:
        """Return the reward schedule as an ``(n_trials, R*A)`` matrix.

        Columns are flattened from ``mapping['reward_columns']`` in
        ``(reward, arm)`` order.  Returns ``(matrix, column_names)``.
        """
        reward_cols = self.mapping["reward_columns"]
        col_names = [col for arm_cols in reward_cols for col in arm_cols]
        n_trials = len(self._trials)
        matrix = np.zeros((n_trials, len(col_names)), dtype=float)
        for i, row in enumerate(self._trials):
            for j, col in enumerate(col_names):
                matrix[i, j] = self._numeric(row, col)
        return matrix, col_names

    def cue_labels(self) -> list[str]:
        """Cue column names in cue order (arm-0 column per cue dimension)."""
        return [cols[0] for cols in self.mapping["cue_columns"][0]]

    def reward_labels(self) -> list[str]:
        """Reward column names in ``(reward, arm)`` order."""
        return [
            col
            for arm_cols in self.mapping["reward_columns"]
            for col in arm_cols
        ]

    def context_shade_ranges(self) -> list[tuple[float, float]]:
        """Return ``(start, end)`` x-axis ranges where context differs
        from the first trial.

        Used by plot frontends to draw background shading over
        context-change epochs.  Returns an empty list if the mapping has
        no ``context_column`` or if all trials share the first context.
        """
        context_col = self.mapping.get("context_column")
        if not context_col or not self._trials:
            return []
        contexts = [row[context_col] for row in self._trials]
        first = contexts[0]
        ranges: list[tuple[float, float]] = []
        n = len(contexts)
        i = 0
        while i < n:
            if contexts[i] != first:
                start = i
                while i < n and contexts[i] != first:
                    i += 1
                end = i - 1
                # Trials are 1-based; cell i spans [i - 0.5, i + 0.5].
                ranges.append((start + 0.5, end + 1.5))
            else:
                i += 1
        return ranges

    # -- frontend: plot methods ------------------------------------------

    def plot_cues_lines(self, *, path=None, **kwargs):
        """Plot the cue schedule as step-function lines.

        Args:
            path: If given, save the figure here.
            **kwargs: Forwarded to :func:`olsl.plotting.plot.lines`.

        Returns:
            The matplotlib ``Figure``.
        """
        from olsl.plotting import plot
        matrix, labels = self._cue_matrix()
        return plot.lines(
            matrix,
            component_labels=labels,
            drawstyle="steps-post",
            shade_ranges=self.context_shade_ranges() or None,
            path=path,
            ylabel="Cue schedule",
            **kwargs,
        )

    def plot_cues_heatmap(self, *, path=None, **kwargs):
        """Plot the cue schedule as a heatmap (rows = cues, x = trial).

        Args:
            path: If given, save the figure here.
            **kwargs: Forwarded to :func:`olsl.plotting.plot.heatmap`.

        Returns:
            The matplotlib ``Figure``.
        """
        from olsl.plotting import plot
        matrix, labels = self._cue_matrix()
        return plot.heatmap(
            matrix,
            row_labels=labels,
            shade_ranges=self.context_shade_ranges() or None,
            path=path,
            ylabel="Cue schedule",
            **kwargs,
        )

    def plot_reward_lines(self, *, path=None, **kwargs):
        """Plot the reward schedule as lines (one per reward×arm column).

        Args:
            path: If given, save the figure here.
            **kwargs: Forwarded to :func:`olsl.plotting.plot.lines`.

        Returns:
            The matplotlib ``Figure``.
        """
        from olsl.plotting import plot
        matrix, labels = self._reward_matrix()
        return plot.lines(
            matrix,
            component_labels=labels,
            shade_ranges=self.context_shade_ranges() or None,
            path=path,
            ylabel="Reward schedule",
            **kwargs,
        )

    def plot_reward_heatmap(self, *, path=None, **kwargs):
        """Plot the reward schedule as a heatmap.

        Args:
            path: If given, save the figure here.
            **kwargs: Forwarded to :func:`olsl.plotting.plot.heatmap`.

        Returns:
            The matplotlib ``Figure``.
        """
        from olsl.plotting import plot
        matrix, labels = self._reward_matrix()
        return plot.heatmap(
            matrix,
            row_labels=labels,
            shade_ranges=self.context_shade_ranges() or None,
            path=path,
            ylabel="Reward schedule",
            **kwargs,
        )
