"""Developmental Multicenter SNC (v1).

An embodied, multicenter learning layer on top of the SNC substrate: specialized
centers connected by adaptive, structurally-plastic pathways, evaluated in a small
digital nursery. See docs/developmental-multicenter-snc.md (plan) and
docs/nursery-v1.md (this prototype).
"""
from .agent import AgentConfig, DevelopmentalAgent
from .centers import Center, MulticenterGraph, Pathway
from .memory import EpisodicMemory, SemanticMemory
from .navigation import MotorCenter, NavAgent, SpatialCenter, TopDownFixation
from .nursery import Nursery, Obj, render, render_scene
from .plasticity import (FactoredPixelEncoder, FactoredVisualEncoder, PixelEncoder,
                         VisualEncoder)
from .tasks import (run_attention_search, run_consolidation, run_forgetting,
                    run_language_search, run_naming, run_navigation, run_permanence,
                    run_scene_naming, run_structural_consolidation, run_topdown_search)

__all__ = [
    "AgentConfig", "DevelopmentalAgent",
    "Center", "MulticenterGraph", "Pathway",
    "NavAgent", "SpatialCenter", "MotorCenter", "TopDownFixation",
    "EpisodicMemory", "SemanticMemory",
    "VisualEncoder", "FactoredVisualEncoder", "PixelEncoder", "FactoredPixelEncoder",
    "Nursery", "Obj", "render", "render_scene",
    "run_naming", "run_forgetting", "run_navigation", "run_permanence",
    "run_consolidation", "run_structural_consolidation", "run_scene_naming",
    "run_attention_search", "run_topdown_search", "run_language_search",
]
