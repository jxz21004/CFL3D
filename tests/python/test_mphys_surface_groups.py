"""Reference-surface queries with NumPy, the CGNS bridge, OpenMDAO and MPhys.

Run from the repository root with python -m pytest -q tests/python/test_mphys_surface_groups.py.
See validate_mphys_geometry.py for the distributed reference partition test.
"""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

if any(importlib.util.find_spec(name) is None for name in ("openmdao", "mphys")):
    raise unittest.SkipTest("Optional OpenMDAO/MPhys dependencies are unavailable")

from cfl3d.mphys import CFL3DBuilder
from cgns_fixtures import write_adf
from test_surface_mesh import wall_boxes


class SurfaceGroupTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        path = Path(root.name) / "walls.cgns"
        write_adf(wall_boxes(), path)
        self.options = {"input_grid": str(path), "progress": False}

    def test_reference_rows_and_repeated_queries(self):
        builder = CFL3DBuilder(self.options, groups={"Both": ["Front", "Aft", "Front"]})
        self.addCleanup(builder.close)
        with self.assertRaisesRegex(RuntimeError, "initialize"):
            builder.get_tagged_indices(["Front"])
        builder.initialize(None)
        with patch("cfl3d.mphys.mphys_cfl3d.CFL3D", side_effect=AssertionError("reopened solver")):
            self.assertEqual(builder.get_number_of_nodes(), 34)
            self.assertEqual(builder.get_number_of_nodes(groupName="Front"), 18)
            self.assertEqual(builder.get_number_of_nodes("Both"), 34)
            surface = builder.get_surface_mesh(groups=["Front", "Aft", "Front"])
            self.assertEqual(list(surface["groups"]), ["Front", "Aft"])
            front, aft = (surface["groups"][name] for name in ("Front", "Aft"))
            self.assertEqual(len(np.intersect1d(front[0], aft[0])), 2)
            for (nodes, faces), zone in zip((front, aft), ("zone0", "zone1")):
                self.assertEqual(len(nodes), 18)
                self.assertEqual(len(faces), 8)
                np.testing.assert_array_equal(surface["node_ids"][nodes],
                                              np.unique(surface["connectivity"][faces]))
                self.assertEqual(nodes.tolist(), builder.get_tagged_indices([zone + "/face20"]))
                self.assertEqual(faces.tolist(), builder.get_tagged_face_indices([zone]))
            for tags in (["Aft", "Front", "Front"], ["Both"], "Wing", [-1], -1):
                self.assertEqual(builder.get_tagged_indices(tags), list(range(34)))
                self.assertEqual(builder.get_tagged_face_indices(tags), list(range(16)))
            front[0][:] = -1
            front[1][:] = -1
            surface["coordinates"][:] = -1
            surface["units"].clear()
            fresh = builder.get_surface_mesh(groups=["Front"])
            self.assertEqual(fresh["units"]["coordinates"], "m")
            self.assertFalse(np.all(fresh["coordinates"] == -1))
            self.assertEqual(fresh["groups"]["Front"][0].tolist(), list(range(18)))
            self.assertEqual(fresh["groups"]["Front"][1].tolist(), list(range(8)))
            self.assertNotIn("groups", builder.get_surface_mesh())

    def test_mesh_coordinate_order_and_copy(self):
        builder = CFL3DBuilder(self.options)
        self.addCleanup(builder.close)
        builder.initialize(None)
        mesh = builder.get_mesh_coordinate_subsystem()
        xyz = mesh.mphys_get_surface_mesh()
        self.assertEqual(xyz.shape, (3 * builder.get_number_of_nodes(),))
        expected = builder.get_surface_mesh()["coordinates"].ravel()
        np.testing.assert_array_equal(xyz, expected)
        xyz[:] = -1
        np.testing.assert_array_equal(mesh.mphys_get_surface_mesh(), expected)

    def test_restricted_surface_and_invalid_queries(self):
        builder = CFL3DBuilder(self.options, group_name="Aft")
        self.addCleanup(builder.close)
        builder.initialize(None)
        self.assertEqual(builder.get_number_of_nodes(), 18)
        self.assertEqual(builder.get_number_of_nodes("Front"), 0)
        with self.assertRaisesRegex(ValueError, "Unknown surface group"):
            builder.get_number_of_nodes("missing")
        self.assertEqual(builder.get_tagged_indices(["Front"]), [])
        self.assertEqual(builder.get_tagged_face_indices("Wing"), list(range(8)))
        self.assertEqual(builder.get_tagged_indices(["Wing"]), list(range(18)))
        self.assertEqual(builder.get_tagged_indices([]), [])
        with self.assertRaisesRegex(ValueError, "Unknown surface group"):
            builder.get_tagged_indices(["missing"])
        with self.assertRaises(TypeError):
            builder.get_tagged_face_indices([-1, "Aft"])


if __name__ == "__main__":
    unittest.main()
