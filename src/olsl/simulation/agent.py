from typing import Any, Callable


class Agent:
    """A subject that can run multiple tasks with independent model state.

    Each task gets its own model instance, created lazily on the first
    ``update(world, task_name=...)`` call for that task. The template is
    the ``par`` of ``model`` (if given) or the result of ``factory()`` (if
    given); every task's model is a fresh instance of the same class,
    with its own complete history.

    Per-task models are accessible via :attr:`models` and ``agent[name]``:
        >>> agent = Agent("subject-1", model=LatentState())
        >>> task_a.run([agent])
        >>> task_b.run([agent])
        >>> agent["overexpectation.tsv"].V[-1]
        >>> agent["blocking.tsv"].V[-1]

    Args:
        name: Human-readable label (for logs, repr, debugging).
        model: Template model instance. Its ``par`` is captured at
            construction and used to construct each task's model. Use a
            fresh ``LatentState()`` (dims ``None``) for a
            dimension-flexible agent, or ``LatentState(Parameters(CUES=5))``
            to pin dims across tasks.
        factory: Alternative to ``model``. Zero-arg callable returning a
            fresh model. Use for cross-task transfer via
            ``Parameters.init`` or for non-``LatentState`` models.
    """

    def __init__(
        self,
        name: str,
        model: Any | None = None,
        *,
        factory: Callable[[], Any] | None = None,
    ) -> None:
        if (model is None) == (factory is None):
            raise ValueError("Pass exactly one of model= or factory=.")
        self.name = name
        if factory is not None:
            self._factory = factory
        else:
            template_par = model.par
            model_cls = type(model)
            self._factory = lambda: model_cls(template_par)
        self._models: dict[str, Any] = {}

    @property
    def models(self) -> dict[str, Any]:
        """Per-task model instances, keyed by task name."""
        return self._models

    def __getitem__(self, task_name: str) -> Any:
        return self._models[task_name]

    def __contains__(self, task_name: str) -> bool:
        return task_name in self._models

    def update(self, world: dict, *, task_name: str) -> "Agent":
        """Route one observation to the model for ``task_name``.

        Creates the per-task model on first use via the configured
        template or factory. Returns ``self`` for chaining.
        """
        if task_name not in self._models:
            self._models[task_name] = self._factory()
        self._models[task_name].update(world, task_name=task_name)
        return self

    def reset(self, task_name: str | None = None) -> "Agent":
        """Drop one task's model, or all of them if ``task_name`` is None."""
        if task_name is None:
            self._models.clear()
        else:
            self._models.pop(task_name, None)
        return self

    def __repr__(self) -> str:
        return f"Agent({self.name!r}, tasks={list(self._models)})"
