"""
ModelBase
=========
Abstract base class for the X/y regressors (MLP, KRR) trained by the
branch trainer.  Subclasses register themselves by ``model_type`` and
implement the lifecycle:

    build → compile → train → predict / score (→ save / load)
"""

from __future__ import annotations

import abc
import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class ModelBase(abc.ABC):
    """
    Abstract base for all SurroMod predictors.

    Subclasses must implement the abstract methods marked with @abc.abstractmethod.
    All other methods provide shared default behaviour or extension hooks.
    """

    # ── Identity ──────────────────────────────────────────────────────────────

    #: Human-readable name shown in the UI (override in subclass).
    model_name: str = "ModelBase"

    #: Model family (currently always "regressor").
    model_category: str = "undefined"

    #: Frontend model discriminator — must match the TypeScript union value
    #: exactly (e.g. ``'MLP'``, ``'KRR'``).
    #: Override in every concrete subclass.
    model_type: str = "undefined"

    # ── Subclass registry ─────────────────────────────────────────────────────
    #: Maps ``model_type`` strings to concrete subclasses so the pipeline
    #: executor can instantiate models from frontend node data.
    _registry: dict[str, type["ModelBase"]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Auto-register every concrete subclass by its *model_type*."""
        super().__init_subclass__(**kwargs)
        if cls.model_type != "undefined":
            ModelBase._registry[cls.model_type] = cls

    @classmethod
    def create(cls, model_type: str, hyperparams: dict[str, Any] | None = None) -> "ModelBase":
        """
        Factory: instantiate a model by its frontend *model_type* string.

        Parameters
        ----------
        model_type:
            A value of the TypeScript ``RegressorModel`` union (e.g. ``'MLP'``).
        hyperparams:
            Optional hyperparameter overrides.

        Raises
        ------
        KeyError
            If *model_type* has no registered subclass.
        """
        if model_type not in cls._registry:
            registered = ", ".join(sorted(cls._registry)) or "(none)"
            raise KeyError(
                f"Unknown model_type '{model_type}'. "
                f"Registered types: {registered}"
            )
        return cls._registry[model_type](hyperparams=hyperparams)

    # ─────────────────────────────────────────────────────────────────────────
    # Construction
    # ─────────────────────────────────────────────────────────────────────────

    def __init__(self, hyperparams: dict[str, Any] | None = None) -> None:
        """
        Initialise the model with an optional hyperparameter dict.

        Parameters
        ----------
        hyperparams:
            Key/value pairs that control architecture and training.  Missing keys
            fall back to :meth:`default_hyperparams`.
        """
        self._hyperparams: dict[str, Any] = {
            **self.default_hyperparams(),
            **(hyperparams or {}),
        }
        self._model: Any = None          # the underlying PyTorch / sklearn object
        self._is_trained: bool = False
        self._metadata: dict[str, Any] = {}
        self._seed: int | None = None    # global reproducibility seed
        self._input_dim: int = 0
        self._output_dim: int = 0

    # ─────────────────────────────────────────────────────────────────────────
    # Hyperparameter interface
    # ─────────────────────────────────────────────────────────────────────────

    @classmethod
    def default_hyperparams(cls) -> dict[str, Any]:
        """
        Return the default hyperparameter dict for this model type.

        Override in every subclass to expose the model's knobs to the UI.
        """
        return {}

    def get_hyperparam(self, key: str, fallback: Any = None) -> Any:
        """Return a single hyperparameter value, or *fallback* if not set."""
        return self._hyperparams.get(key, fallback)

    # ─────────────────────────────────────────────────────────────────────────
    # Model lifecycle  (build → compile → train → predict)
    # ─────────────────────────────────────────────────────────────────────────

    @abc.abstractmethod
    def build(self) -> None:
        """
        Instantiate the underlying model architecture.

        Called once before training.  Should populate ``self._model``.
        """
        pass

    def compile(self) -> None:
        """
        Configure loss function, optimiser and metrics.

        Default implementation is a no-op (relevant mainly for PyTorch models).
        Override for models that require explicit compilation.
        """
        pass

    @abc.abstractmethod
    def train(self, X: Any, y: Any, **kwargs: Any) -> None:
        """
        Fit the model to training data.

        Parameters
        ----------
        X:
            Input features / fields.  Shape and type depend on the concrete model.
        y:
            Target values or class labels.
        **kwargs:
            Optional overrides forwarded to the underlying framework fit call.
        """
        pass

    @abc.abstractmethod
    def predict(self, X: Any) -> Any:
        """Return predictions for *X* (shape ``(n_samples, n_outputs)``)."""

    # ─────────────────────────────────────────────────────────────────────────
    # Evaluation & validation
    # ─────────────────────────────────────────────────────────────────────────

    @abc.abstractmethod
    def score(self, X: Any, y: Any) -> dict[str, float]:
        """
        Evaluate the trained model and return a metrics dict.

        Returns
        -------
        dict[str, float]
            E.g. ``{"r2": 0.97, "rmse": 0.04, "mae": 0.03}``.
        """
        pass

    def get_torch_module(self) -> Any:
        """
        Return the underlying ``torch.nn.Module`` for differentiable models.

        Override in differentiable subclasses (used for end-to-end branch training).

        Raises
        ------
        NotImplementedError
            If the model is not differentiable.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} is not differentiable and has no torch module."
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Serialisation  (save / load)
    # ─────────────────────────────────────────────────────────────────────────

    @abc.abstractmethod
    def save(self, path: str | Path) -> None:
        """
        Persist the trained model (weights + hyperparams + metadata) to *path*.

        The concrete format is up to the subclass (``torch.save``, ``joblib.dump``, …).
        """
        pass

    @classmethod
    @abc.abstractmethod
    def load(cls, path: str | Path) -> "ModelBase":
        """
        Restore a model that was previously saved with :meth:`save`.

        Returns
        -------
        ModelBase
            A fully initialised, ready-to-predict model instance.
        """
        pass

    # ─────────────────────────────────────────────────────────────────────────
    # Metadata & introspection
    # ─────────────────────────────────────────────────────────────────────────

    def parameter_count(self) -> int:
        """Return the total number of trainable parameters."""
        if self._model is None:
            return 0

        # PyTorch models
        try:
            import torch
            if isinstance(self._model, torch.nn.Module):
                return sum(p.numel() for p in self._model.parameters() if p.requires_grad)
        except ImportError:
            pass

        # scikit-learn estimators – count from coef_ / feature_importances_
        count = 0
        for attr in ("coef_", "intercept_", "feature_importances_", "dual_coef_", "support_vectors_"):
            val = getattr(self._model, attr, None)
            if val is not None:
                count += int(np.asarray(val).size)
        return count

    # ─────────────────────────────────────────────────────────────────────────
    # Frontend ↔ Backend serialisation
    # ─────────────────────────────────────────────────────────────────────────

    @classmethod
    def from_node_data(cls, node_data: dict[str, Any]) -> "ModelBase":
        """
        Factory: create a model instance from a frontend node-data payload.

        Looks up the concrete subclass via the ``model`` key (which matches
        ``model_type`` on the Python side) and passes ``hyperparams`` through.

        Parameters
        ----------
        node_data:
            A dict matching ``RegressorNodeData`` from the TypeScript types, e.g.
            ``{"label": "MLP", "category": "regressor", "model": "MLP", "hyperparams": {...}}``.
        """
        model_type = node_data["model"]
        hyperparams = node_data.get("hyperparams")
        return cls.create(model_type, hyperparams=hyperparams)

    # ─────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _require_trained(self, action: str) -> None:
        """Raise if the model has not been trained yet."""
        if not self._is_trained:
            raise RuntimeError(
                f"Cannot {action}: {self.model_name} has not been trained yet. "
                f"Call build() → train() first."
            )

    # ─────────────────────────────────────────────────────────────────────────
    # Dunder helpers
    # ─────────────────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        status = "trained" if self._is_trained else "untrained"
        return (
            f"{self.__class__.__name__}("
            f"category={self.model_category!r}, "
            f"status={status!r}, "
            f"hyperparams={self._hyperparams!r})"
        )
