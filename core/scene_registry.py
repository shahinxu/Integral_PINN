"""Scene registry and factory utilities for integral method workflows.

This module provides a thin indirection layer from a human-readable
scene key (e.g. "rossler") to the corresponding HypergraphModel
implementation in the lib_* packages.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Dict, Tuple, Type


@dataclass(frozen=True)
class SceneSpec:
    """Metadata describing a registered scene.

    Attributes:
        key: Canonical lowercase key used on the CLI (e.g. "rossler").
        module: Python module path where HypergraphModel is defined.
        label: Human-readable label used in result directories.
    """

    key: str
    module: str
    label: str


SCENE_REGISTRY: Dict[str, SceneSpec] = {
    "ecological": SceneSpec("ecological", "integral_pinn.scenes.ecological.hypergraph", "ecological_dynamics"),
    "neuronal": SceneSpec("neuronal", "integral_pinn.scenes.neuronal.hypergraph", "neuronal_synchronization"),
    "rossler": SceneSpec("rossler", "integral_pinn.scenes.rossler.hypergraph", "rossler_oscillator"),
    "social": SceneSpec("social", "integral_pinn.scenes.social.hypergraph", "social_contagion"),
}


def get_scene_model(scene: str) -> Tuple[Type[object], SceneSpec]:
    """Return the HypergraphModel class and scene spec for a given key.

    Args:
        scene: Scene identifier provided on the command line.

    Raises:
        ValueError: If the scene key is unknown.
    """

    scene_key = scene.lower().strip()
    if scene_key not in SCENE_REGISTRY:
        valid = ", ".join(sorted(SCENE_REGISTRY.keys()))
        raise ValueError(f"Unknown scene '{scene}'. Valid scenes: {valid}")
    spec = SCENE_REGISTRY[scene_key]
    mod = importlib.import_module(spec.module)
    return mod.HypergraphModel, spec
