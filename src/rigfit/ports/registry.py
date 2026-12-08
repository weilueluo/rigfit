"""Per-pipeline overrides take precedence over installed entry points."""

from importlib.metadata import entry_points

from .protocols import (
    ContactSolver,
    CullingSolver,
    MeshCodec,
    PlacementSolver,
    RigAdapter,
    VisionProvider,
    WeightTransferSolver,
)

__all__ = ["PluginUnavailable", "Registry"]

_GROUPS = {
    "presets": RigAdapter,
    "codecs": MeshCodec,
    "vision_providers": VisionProvider,
    "contact_solvers": ContactSolver,
    "placement_solvers": PlacementSolver,
    "weight_solvers": WeightTransferSolver,
    "culling_solvers": CullingSolver,
}


class PluginUnavailable(ValueError):
    """A selected stage is not installed or configured."""


class Registry:
    """Plugins export a no-argument class or an object implementing the group's protocol."""

    def __init__(self):
        self._entries = {group: {} for group in _GROUPS}
        self._local = {group: {} for group in _GROUPS}
        eps = entry_points()
        for group in _GROUPS:
            for ep in eps.select(group=f"rigfit.{group}"):
                self._entries[group].setdefault(ep.name, []).append(ep)

    @property
    def groups(self):
        return tuple(_GROUPS)

    def names(self, group):
        return tuple(sorted(self._entries[group].keys() | self._local[group].keys()))

    def register(self, group, name, plugin, *, replace=False):
        if name in self._local[group] and not replace:
            raise ValueError(f"{group}.{name} already registered")
        self._local[group][name] = plugin

    def resolve(self, group, selection, **options):
        """Resolve an instance or construct a named plugin with keyword options."""
        plugin = selection
        if isinstance(selection, str):
            if selection in self._local[group]:
                plugin = self._local[group][selection]
            else:
                entries = self._entries[group].get(selection, ())
                if not entries:
                    raise PluginUnavailable(
                        f"unknown {group}: {selection}; installed: {self.names(group)}"
                    )
                if len(entries) != 1:
                    raise PluginUnavailable(
                        f"ambiguous {group}.{selection}; register an explicit override"
                    )
                plugin = entries[0].load()
        if isinstance(plugin, type):
            plugin = plugin(**options)
        elif options:
            raise TypeError("plugin constructor options require a registered class")
        if not isinstance(plugin, _GROUPS[group]):
            raise TypeError(f"{selection!r} does not implement {_GROUPS[group].__name__}")
        return plugin
