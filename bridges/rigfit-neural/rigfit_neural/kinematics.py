"""Phase 4: Typed Kinematic Specifications & Augmented Lagrangian Constraint Duals.

Maps Phase 2's pure-geometry `(kinematic_class, attachment_mode)` classifications and mesh solidity
to explicit per-part DoF parameterizations (strict `Sim(3)` for rigid/mirror parts, bounded anisotropy
for `draped_shell`s, and zero inward seating magnet on `detached_floating` / `socket_cantilever` parts)
plus a clean Hestenes-Powell Augmented Lagrangian dual state for geometric non-penetration,
layer ordering, and mirror half-space constraints.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class PartKinematicSpec:
    """Explicit kinematic degrees of freedom and constraint permissions for one wearable part."""

    kinematic_class: str       # "rigid" | "draped_shell"
    attachment_mode: str       # "detached_floating" | "socket_cantilever" | "surface_contact" | "enclosing_wrap"
    is_isotropic_sim3: bool    # True => strict isotropic Sim(3) scale (anisotropy == 1.000)
    aniso_lim: float           # max |log s_i - mean(log s)| (0.0 for Sim(3), <= 0.105 for draped_shell)
    max_rot_rad: float         # bounded SO(3) trust region around Stage 3 initialization
    w_rot_prior: float         # rotation deviation prior weight
    aniso_prior_w: float       # gentle per-axis anisotropy regularization weight
    allow_lining_seating: bool # False for detached_floating & socket_cantilever!
    allow_cage_deform: bool    # Phase 5: False for rigid parts (6-DoF rigid micro-seating + ipctk only)


def build_part_kinematic_spec(
    kinematic_class: str,
    attachment_mode: str,
    rig_geom: float,
    mirror_pair: bool = False,
    hollow_straddle: bool = False,
) -> PartKinematicSpec:
    """Derive typed Stage 4/5 kinematic bounds purely from geometry & Phase 2 classification."""
    r = float(np.clip(rig_geom, 0.0, 1.0))
    att = attachment_mode if attachment_mode in (
        "detached_floating", "socket_cantilever", "surface_contact", "enclosing_wrap"
    ) else "surface_contact"

    # Mirror pairs (boots, shoes, shoulder pods, cannons, armrest pads) are ALWAYS rigid Sim(3)
    if mirror_pair:
        return PartKinematicSpec(
            kinematic_class="rigid",
            attachment_mode=att,
            is_isotropic_sim3=True,
            aniso_lim=0.0,
            max_rot_rad=max(0.55 - 0.15 * r, 0.42),
            w_rot_prior=0.15 + 0.20 * r,
            aniso_prior_w=0.0,
            allow_lining_seating=(att in ("surface_contact", "enclosing_wrap")),
            allow_cage_deform=False,
        )

    is_rigid = (kinematic_class == "rigid") or (r >= 0.70 and att != "enclosing_wrap")
    if is_rigid:
        if hollow_straddle:
            # Rigid frame straddling a base hull (e.g., paired chassis side-steps, cuirass arch):
            # tight rigid rotation lock, small bounded anisotropy <= 1.17x (exp(2*0.078))
            return PartKinematicSpec(
                kinematic_class="rigid",
                attachment_mode=att,
                is_isotropic_sim3=False,
                aniso_lim=0.078,
                max_rot_rad=0.30,
                w_rot_prior=2.2 + 2.0 * r,
                aniso_prior_w=2.5,
                allow_lining_seating=(att in ("surface_contact", "enclosing_wrap")),
                allow_cage_deform=False,
            )
        return PartKinematicSpec(
            kinematic_class="rigid",
            attachment_mode=att,
            is_isotropic_sim3=True,
            aniso_lim=0.0,
            max_rot_rad=max(0.45 - 0.18 * r, 0.26),
            w_rot_prior=0.80 + 2.60 * r,
            aniso_prior_w=0.0,
            allow_lining_seating=(att in ("surface_contact", "enclosing_wrap")),
            allow_cage_deform=False,
        )

    # Draped cloth / robe / cloak / capelet / dress / harness shell:
    # Bounded anisotropy <= 1.233x (exp(2*0.105) < 1.25!), flexible rotation, elastic cage enabled in Stage 5.
    return PartKinematicSpec(
        kinematic_class="draped_shell",
        attachment_mode=att,
        is_isotropic_sim3=False,
        aniso_lim=0.105,
        max_rot_rad=0.58,
        w_rot_prior=0.30,
        aniso_prior_w=1.25,
        allow_lining_seating=(att in ("surface_contact", "enclosing_wrap")),
        allow_cage_deform=True,
    )


def apply_typed_scale(logs_raw: torch.Tensor, spec: PartKinematicSpec) -> torch.Tensor:
    """Map raw 3-axis log-scale parameter -> positive 3D scale respecting `spec`."""
    ls_mean = logs_raw.mean()
    if spec.is_isotropic_sim3 or spec.aniso_lim <= 1e-6:
        s_iso = torch.exp(ls_mean)
        return s_iso.expand(3)
    ls_clamped = ls_mean + (logs_raw - ls_mean).clamp(-spec.aniso_lim, spec.aniso_lim)
    return torch.exp(ls_clamped)


class AugmentedLagrangianDuals:
    """Hestenes-Powell Augmented Lagrangian dual manager for Stage 4 geometric constraints.

    Tracks per-part / per-constraint non-negative dual multipliers `lambda >= 0` for:
      - `pen`: base penetration & hollow-cavity threading violation (K,)
      - `layer`: inter-part radial layer ordering & sibling non-penetration (1 + n_layer_edges,)
      - `mid`: sagittal mirror half-space & mirror-twin self-collision (K,)
    """

    def __init__(
        self,
        n_parts: int,
        n_layer_edges: int,
        device: str = "cuda",
        rho_start: float = 180.0,
        rho_end: float = 780.0,
        lam_init: float = 4.0,
        lam_max: float = 45.0,
        update_every: int = 24,
    ):
        self.n_parts = int(n_parts)
        self.n_layer_edges = int(n_layer_edges)
        self.rho_start = float(rho_start)
        self.rho_end = float(rho_end)
        self.lam_max = float(lam_max)
        self.update_every = int(max(update_every, 1))
        self.lam_pen = torch.full((max(n_parts, 1),), lam_init, device=device, dtype=torch.float32)
        self.lam_layer = torch.full((max(n_layer_edges + 1, 1),), lam_init, device=device, dtype=torch.float32)
        self.lam_mid = torch.full((max(n_parts, 1),), lam_init * 1.5, device=device, dtype=torch.float32)

    def rho_at(self, step: int, n_steps: int) -> float:
        """Smooth ramp of quadratic AL penalty coefficient from `rho_start` to `rho_end`."""
        frac = min(max((float(step) - 25.0) / max(float(n_steps) * 0.65, 1.0), 0.0), 1.0)
        return self.rho_start + (self.rho_end - self.rho_start) * frac

    @staticmethod
    def penalty(
        c_rms: torch.Tensor,
        c_mean: torch.Tensor,
        lam: torch.Tensor,
        rho: float,
        active_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Augmented Lagrangian term `lam * c_mean + 0.5 * rho * c_rms^2` averaged over active slots."""
        term = lam.detach() * c_mean + 0.5 * float(rho) * (c_rms * c_rms)
        if active_mask is None:
            return term.mean()
        w = active_mask.to(dtype=term.dtype, device=term.device)
        denom = w.sum()
        if float(denom.item()) <= 0.0:
            return term.sum() * 0.0
        return (term * w).sum() / denom

    @torch.no_grad()
    def maybe_update(
        self,
        step: int,
        n_steps: int,
        c_pen_mean: torch.Tensor,
        c_layer_mean: torch.Tensor,
        c_mid_mean: torch.Tensor,
    ) -> bool:
        """Perform Hestenes-Powell dual ascent `lam <- clamp(lam + alpha * rho * c, 0, lam_max)`."""
        if step <= 0 or (step % self.update_every) != 0:
            return False
        rho = self.rho_at(step, n_steps)
        # Gentle dual step (0.35 * rho * c) converges monotonically without oscillation
        alpha = 0.35 * rho
        self.lam_pen.copy_((self.lam_pen + alpha * c_pen_mean.detach()).clamp(0.0, self.lam_max))
        self.lam_layer.copy_((self.lam_layer + alpha * c_layer_mean.detach()).clamp(0.0, self.lam_max))
        self.lam_mid.copy_((self.lam_mid + 1.4 * alpha * c_mid_mean.detach()).clamp(0.0, self.lam_max * 1.5))
        return True
