"""Check reference groups and one adapter per fixed partition.

Requires mpi4py, OpenMDAO, MPhys, the CFL3D native extension and CGNS bridge.
From the repository root, run with PYTHONPATH=. mpirun -np 3 python
tests/python/validate_mphys_geometry.py --warper cfl3d. The idwarp option
also requires IDWarp.
"""
import argparse
from pathlib import Path
import tempfile
from unittest.mock import patch

from mpi4py import MPI
import numpy as np

from cfl3d.mphys import CFL3DBuilder
from cgns_fixtures import write_adf
from test_cfl3d_mesh_adapter import mesh3d, target_surface


def unequal_boxes():
    mesh = mesh3d()
    second = mesh.zones[1]
    # Keep at least two coarse cells along j on the third grid level.
    second.coordinates = np.linspace(second.coordinates[:, 0], second.coordinates[:, -1], 17, axis=1)
    for bc in second.boundaries:
        bc.point_range[1, bc.point_range[1] == 9] = 17
    return mesh


def check_groups(builder, comm):
    mesh = builder.get_mesh_coordinate_subsystem()
    xyz = mesh.mphys_get_surface_mesh()
    assert xyz.shape == (3 * builder.get_number_of_nodes(),)
    np.testing.assert_array_equal(xyz, builder.surface["coordinates"].ravel())
    if comm.size > 1:
        with np.testing.assert_raises_regex(ValueError, "match on all ranks"):
            builder.get_tagged_indices(["zone0" if comm.rank == 0 else "zone1"])
    zone1_count = builder.get_number_of_nodes(groupName="zone1")
    ref = builder.get_surface_mesh(groups=["zone0", "zone1"])
    assert zone1_count == len(ref["groups"]["zone1"][0])
    for zone in ("zone0", "zone1"):
        nodes, faces = ref["groups"][zone]
        # Independent oracle for this tiny fixture, including off-rank edges.
        expected_faces = [i for i, key in enumerate(ref["face_keys"]) if key[0] == zone]
        selected_ids = np.unique(np.concatenate(comm.allgather(ref["connectivity"][expected_faces].ravel())))
        expected_nodes = np.flatnonzero(np.isin(ref["node_ids"], selected_ids))
        np.testing.assert_array_equal(faces, expected_faces)
        np.testing.assert_array_equal(nodes, expected_nodes)
        np.testing.assert_array_equal(builder.get_tagged_indices([zone]), nodes)
        np.testing.assert_array_equal(builder.get_tagged_face_indices([zone]), faces)
    if comm.size == 3:
        # Rank 1 owns the nine nodes along the joint, but no zone1 faces.
        nodes, faces = ref["groups"]["zone1"]
        assert len(nodes) == (0, 9, 144)[comm.rank]
        assert len(faces) == (0, 0, 128)[comm.rank]


def run(comm, root, warper):
    path = root / 'boxes.cgns'
    if comm.rank == 0:
        write_adf(unequal_boxes(), path)
    comm.Barrier()
    options = dict(input_grid=str(path), output_directory=str(root), iterations=1,
                   multigrid_levels=3, mesh_sequence=True, coarse_grid_iterations=2,
                   multigrid_cycle=2, turbulence='sa', cfl=.5, mach=.2,
                   freestream_pressure=101325., progress=False, writevolumesolution=False,
                   writeTecplotSurfaceSolution=False)
    # Unnamed BC families confound IDWarp's automatic symmetry detection.
    planes = [[[0., 0., 0.], [0., 1., 0.]]]
    mesh_options = dict(symmetryPlanes=planes) if warper == 'idwarp' else {}
    def custom_adapter(mesh, surface, comm, *, stride):
        from cfl3d.mesh import CFL3DMeshAdapter
        return CFL3DMeshAdapter(mesh, surface, comm, control_stride=stride)

    if warper == 'custom':
        mesh_options = dict(stride=4)
    builder = CFL3DBuilder(options, warper=custom_adapter if warper == 'custom' else warper,
                           mesh_options=mesh_options)
    builder.initialize(comm)
    session = builder._session('test')
    original = builder.surface['coordinates'].copy()
    target = original.copy()
    try:
        check_groups(builder, comm)
        with patch.object(builder, '_create_adapter', wraps=builder._create_adapter) as create, \
             patch.object(session, '_warp', wraps=session._warp) as warp:
            for cycle, (scale, calls, updates) in enumerate(
                    ((.001, 1, 0), (.001, 1, 0), (-.001, 2, 1), (0., 3, 2)), 1):
                # Mutate the same upstream buffer as OpenMDAO would.
                target[:] = target_surface(builder.surface, scale)['coordinates']
                loads = session.advance(target, 0.)
                solver = session.solver
                info = solver.getRuntimeInfo()
                history = builder.get_iteration_history('test')[-1]
                surface = solver.getSurfaceMesh()
                def check():
                    assert np.isfinite(loads).all()
                    assert create.call_count == 1
                    assert warp.call_count == calls
                    assert info['geometry_updates'] == updates
                    assert history['initializations'] == 1
                    assert history['cfd_cycles'] == cycle
                    assert history['startup_cycles'] == 4
                    assert history['total_cycles'] == 4 + cycle
                    if comm.size == 3:
                        assert solver._mesh_owners == (2, 1)
                        # Volume owners are balanced, reference faces retain file order.
                        assert len(builder.surface['face_ids']) == (0, 64, 128)[comm.rank]
                        assert len(surface['face_ids']) == (0, 128, 64)[comm.rank]
                    np.testing.assert_array_equal(builder.surface['coordinates'], original)
                    np.testing.assert_allclose(surface['coordinates'], target, rtol=0, atol=1e-12)
                solver._checked(check)
        session.finish()
    finally:
        builder.close()
    if comm.rank == 0:
        print(f'MPhys {warper} initial deformation, unchanged target and continuation passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--warper', choices=('idwarp', 'cfl3d', 'custom'), default='idwarp')
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    root = tempfile.TemporaryDirectory() if comm.rank == 0 else None
    run(comm, Path(comm.bcast(root.name if root else None, root=0)), args.warper)
    comm.Barrier()
    if root:
        root.cleanup()
