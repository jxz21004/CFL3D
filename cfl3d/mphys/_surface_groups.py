"""Lazy group queries on the fixed MPhys reference partition."""

from collections import Counter

import numpy as np

from ..mesh.volume_layout import VolumeMeshLayout
from ..surface_mesh import coupling_owner


class SurfaceGroups:
    """Keep patch membership and zone offsets after the setup solver closes."""

    def __init__(self, solver, surface):
        self.comm = solver.comm
        self.surface = surface
        self.members = solver._cgns_surface_groups(include_user=True)
        self.offsets = VolumeMeshLayout(solver.mesh).offsets
        self._patches = None
        self._faces = {}
        self._nodes = {}

    def _names(self, tags, query):
        # Agree on the request before ranks can take different cache/communication paths.
        if isinstance(tags, (str, int, np.integer)):
            tags = (tags,)
        if isinstance(tags, (list, tuple)) and all(isinstance(t, (str, int, np.integer)) for t in tags):
            names = tuple(dict.fromkeys(tags))
        else:
            names = None
        if self.comm is not None:
            requests = self.comm.allgather((names, query))
            if len(set(requests)) != 1:
                raise ValueError("Surface group queries must match on all ranks")
        if query in ("nodes", "faces") and names == (-1,):
            return None
        if names is None or not all(isinstance(name, str) for name in names):
            raise TypeError("Expected surface group names")
        for name in names:
            if name not in self.members:
                raise ValueError(f"Unknown surface group {name!r}")
        return names

    def _face_rows(self, name):
        if name in self._faces:
            return self._faces[name]
        if self._patches is None:
            # build_surface_mesh emits all faces of each patch consecutively.
            self._patches = {}
            start = 0
            for key, count in Counter(self.surface["face_keys"]).items():
                self._patches[key] = (start, start + count)
                start += count
        spans = sorted(self._patches[key] for key in self.members[name] if key in self._patches)
        rows = [np.arange(start, stop, dtype=np.intp) for start, stop in spans]
        self._faces[name] = np.concatenate(rows) if rows else np.empty(0, dtype=np.intp)
        return self._faces[name]

    def _node_rows(self, name):
        if name in self._nodes:
            return self._nodes[name]
        ids = np.unique(self.surface["connectivity"][self._face_rows(name)])
        if self.comm is not None:
            # A shared vertex may be owned by a rank with no faces in this group.
            # Route only those IDs, keeping local vertices out of the exchange.
            zones = np.searchsorted(self.offsets, ids, side="right") - 1
            owners = coupling_owner(zones, self.comm.size)
            remote = owners != self.comm.rank
            outgoing = [None] * self.comm.size
            remote_ids, destinations = ids[remote], owners[remote]
            for rank in np.unique(destinations):
                outgoing[rank] = remote_ids[destinations == rank]
            incoming = self.comm.alltoall(outgoing)
            received = [v for v in incoming if v is not None]
            ids = np.union1d(ids[~remote], np.concatenate(received)) if received else ids[~remote]
        # Both ID arrays are sorted and every selected ID belongs to this surface.
        self._nodes[name] = np.searchsorted(self.surface["node_ids"], ids)
        return self._nodes[name]

    def node_count(self, name):
        self._names([name], "count")
        return len(self._node_rows(name))

    def indices(self, tags, *, faces=False):
        names = self._names(tags, "faces" if faces else "nodes")
        if names is None:
            return list(range(len(self.surface["face_ids" if faces else "node_ids"])))
        if not names:
            return []
        select = self._face_rows if faces else self._node_rows
        rows = [select(name) for name in names]
        return (rows[0] if len(rows) == 1 else np.unique(np.concatenate(rows))).tolist()

    def groups(self, tags):
        names = self._names(tags, "groups")
        return {name: (self._node_rows(name).copy(), self._face_rows(name).copy()) for name in names}
