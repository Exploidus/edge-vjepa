"""Action-conditioned Edge V-JEPA for single-GPU robotics."""

from edge_vjepa.model import EdgeVJEPAConfig, EdgeVJEPA, encode_prompts, vjepa_loss

__all__ = ["EdgeVJEPAConfig", "EdgeVJEPA", "encode_prompts", "vjepa_loss"]
