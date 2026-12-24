# CFL3D Python / MPI

A Python interface to the NASA CFL3D V6 structured-grid CFD solver, using NumPy
f2py to call the Fortran core in the same process. The package supports serial
execution and the native MPI host/worker path.

Python package version **0.3.5** requires native API **24**.
MPI solves now establish zone ownership before the first mesh deformation.
Mesh adapters can use the final partition from their first call. The
[MPhys builder](docs/python-wrapper.md#mphys-static-aeroelastic-analysis-experimental-forward-only)
also accepts a custom adapter factory.

Both solver modes accept [deformed volume coordinates](docs/python-wrapper.md#resident-coordinate-updates-experimental-native-api-18)
before the first solve. MPhys applies the first surface target before coarse-grid
startup and skips mesh deformation for repeated targets. See the
[MPhys interface and example](docs/python-wrapper.md#mphys-static-aeroelastic-analysis-experimental-forward-only),
[adapter reference](docs/python-wrapper.md#native-cfl3d-deformation-adapter-api-22-experimental),
[control-point selection guide](docs/python-wrapper.md#control-point-selection),
and [release notes](docs/release-notes.md) for validation and limitations.
Rebuild both native extensions when upgrading and restart Python/MPI processes.
FMEM defaults to original native Gauss-Seidel. PETSc GMRES is available only via
explicit `linear_solver="petsc-gmres"`; see [backend selection and memory costs](docs/python-wrapper.md#fmem-linear-solver-backends).

## Why modernize the CFL3D interface?

The aim is to make CFL3D fit the way modern scientific computing software is used:
configure a case in Python, run it, inspect the results, change parameters, and
continue the calculation from an application or research script.

This project retains the Fortran solver and provides a programmable interface for:

- **Case configuration:** Python dictionaries and typed settings describe the
  physical model, numerical controls, references, and output choices.
- **Repeated calculations:** local cached flow state supports continuation. An
  opt-in resident mode retains the native workspace across calculation chunks.
  Parameter changes can continue a calculation or trigger initialization.
- **Parallel workflows:** an explicit MPI communicator defines which processes
  belong to a case. Disjoint communicators can solve independent cases
  simultaneously within one MPI job, with one active resident case per MPI rank.
- **Data access:** flow arrays, convergence histories, component loads, Cp sections,
  and lift distributions are available to Python for subsequent analysis.
- **Controlled output:** computation and file writing can be separated, with
  numbered snapshots or appended histories for continued calculations.

These capabilities provide a basis for parameter studies and external algorithms.
The Python solve path reads structured CGNS grids directly and does not require an
`.inp` template or an intermediate PLOT3D grid conversion. The exposed capabilities
and limitations are documented in the interface reference.

## Requirements

Use an existing Python and compiler environment with these dependencies. The
installation below does not require reproducing the development container.

| Component | Requirement |
| --- | --- |
| Platform | Linux; Windows users can use a Linux container or WSL |
| Python | >=3.10, with matching development headers |
| NumPy | >=2.0, including f2py and its C headers |
| Packaging tools | pip, setuptools >=64 for editable installation, and wheel |
| C / Fortran tools | C11 compiler, GNU Fortran, and `ar` |
| CGNS | Shared `libcgns.so` and `cgnslib.h`; the bridge supports 32/64-bit `cgsize_t` |
| MPI, when needed | MPI runtime and a Fortran wrapper compatible with the selected compiler |
| mpi4py, when needed | >=4.0, linked to the MPI implementation used at runtime |
| CGNS/HDF5, when needed | HDF5 support in libcgns, or optional h5py >=3.8; ADF does not need h5py |

The current development checks use Python 3.12.12, NumPy 2.3.5, GNU Fortran 13,
CGNS 4.5.0, Intel MPI 2021.13, and mpi4py 4.1.1. These are tested versions, not a
requirement to copy that exact environment. The build script also supports Intel
Fortran Classic (`ifort` / `mpiifort`); the latest regression runs use GNU Fortran
with Intel MPI.

The default build uses f2py directly and does not need Meson or Ninja. Selecting
`--backend meson` additionally requires Meson >=1.3 and Ninja.

Load your compiler, CGNS, and MPI environments before building or running. Their
shared libraries must be available to the dynamic linker. The MPI launcher,
mpi4py, and the Fortran MPI extension must use compatible MPI libraries. Containers
using MPI shared-memory transport also need sufficient `/dev/shm` space.

## Minimal installation

The standard solver builds use `-O2` without an explicit AVX2 target. To enable
AVX2, use the [AVX2 build commands](#enable-avx2) for the solver extensions.
Package registration and the CGNS bridge build stay the same.

From the repository root, with the dependencies above already installed:

```bash
cd /path/to/CFL3D

# Register the package using existing dependencies.
python -m pip install --no-deps --no-build-isolation -e .

# Build the serial Fortran extension.
python tools/build_python.py --fc gfortran --jobs 8

# Build the CGNS bridge against your existing installation.
python tools/build_cgns.py --prefix /path/to/cgns
```

The CGNS prefix must contain `include/cgnslib.h` and either `lib/libcgns.so` or
`lib64/libcgns.so`. If `CGNS_HOME` already points to that prefix, the last command
can be shortened to `python tools/build_cgns.py`.

For parallel calculations, also build the MPI extension:

```bash
# mpif90 must invoke GNU Fortran and link the intended MPI implementation.
python tools/build_python.py --mpi --fc mpif90 --jobs 8
```

For Intel Fortran Classic, replace the solver build commands with:

```bash
python tools/build_python.py --compiler-family intel --fc ifort --jobs 8
python tools/build_python.py --mpi --compiler-family intel --fc mpiifort --jobs 8
```

The extensions are installed in `cfl3d/`: `_native`, `_native_mpi`, and
`_cgns_bridge.so`. Registering the Python package does not compile these libraries.
Add `--debug` to a solver build for debugging, or adjust `--jobs` for your machine.
Rebuild the affected extensions after changing the native interface, Python ABI,
NumPy major version, compiler, or MPI implementation, then restart Python.

Verify the serial extension and CGNS bridge:

```bash
python -c "from cfl3d import _native; print('native API:', _native.py_api_version())"
python -c "from cfl3d._cgns_native import library; print('CGNS has HDF5:', library().has_hdf5)"
```

Rebuild both extensions for API `24` and restart existing Python processes.
Release 0.3.4 uses API `23`, 0.3.3 uses `22`, 0.3.2 uses `21`, 0.3.1 uses `20`, 0.3.0 uses `18` and 0.2.0 uses `15`. A `False` HDF5 result still permits CGNS/ADF input;
CGNS/HDF5 input requires a capable libcgns or h5py.

### Enable AVX2

Use these commands only when every CPU that will run the solver supports
AVX2. On Linux, check `lscpu | grep -w avx2` on the compute nodes.
Choose one compiler family and build the MPI extension if you run in parallel.
Each command replaces the selected extension. Finish active solves first and
restart Python and MPI processes after building.

**Intel Fortran Classic** uses `-march=core-avx2` for the explicit target
used in the [MPI timing comparison](docs/python-wrapper.md#measured-iteration-time).
The `-xHost` option selects instructions based on the build machine, so its
target can vary.

```bash
python tools/build_python.py --compiler-family intel --fc ifort --jobs 8 \
    --extra-fflags="-march=core-avx2"
python tools/build_python.py --mpi --compiler-family intel --fc mpiifort --jobs 8 \
    --extra-fflags="-march=core-avx2"
```

**GNU Fortran** uses `-mavx2`. These commands also request 256-bit vectors
and disable floating-point contraction. For MPI, check that `mpif90` invokes
GNU Fortran.

```bash
python tools/build_python.py --fc gfortran --jobs 8 \
    --extra-fflags="-mavx2 -mprefer-vector-width=256 -ffp-contract=off"
python tools/build_python.py --mpi --fc mpif90 --jobs 8 \
    --extra-fflags="-mavx2 -mprefer-vector-width=256 -ffp-contract=off"
```

Check the installed extensions' build records for the requested target.

```bash
grep -H -E -- '-march=core-avx2|-mavx2' cfl3d/_native*.so.build.json
```

Each matching filename identifies a build that requested AVX2. Compare
iteration times and loads on your target hardware before adopting the flags.

### Additional Fortran compiler flags

Use `--extra-fflags="..."` to append compiler options after the default flags
(`-O2` for a normal build). For example, to test the legacy Intel optimization
options with the MPI extension:

```bash
python tools/build_python.py \
    --mpi --compiler-family intel --fc mpiifort --jobs 8 \
    --extra-fflags="-ip -fno-alias -xHost"
```

Use `=` between the argument and its value, and quote multiple flags. A single
option can be passed as `--extra-fflags="-xHost"`. The same argument is available
for serial builds; choose flags supported by the selected compiler.

Each invocation fully recompiles. By default it replaces the selected extension;
finish active calculations first and start fresh Python/MPI processes afterward.
For isolated experiments, use `--build-dir build/performance-audit/candidate --no-install`. `--extra-ldflags="..."` supplies final linker
options separately. Builds write `build-manifest.json` with the compiler version,
Fortran flags and completion status; installed extensions also receive a
`*.so.build.json` sidecar.
To restore the default flags, rerun the build command without `--extra-fflags`.

`-xHost` targets the compilation machine's instruction set, which must also be
supported by the compute nodes. These options are an experiment, not a universal
speedup: benchmark them on the intended machine and case. Local comparisons are
recorded in [MPI_PROGRESS.md](MPI_PROGRESS.md).

## Documentation

- [Release notes](docs/release-notes.md): version scope, validation evidence, and upgrade notes.
- [Python interface reference](docs/python-wrapper.md): complete case example,
  options, dynamic updates, MPI, restart behavior, loads, and output formats.
- [Thin-layer and full Navier-Stokes](docs/python-wrapper.md#thin-layer-and-full-navier-stokes)
  explains how to match standalone `IFULLNS` settings and compares measured
  iteration times and wing loads.
- [Known limitations and validation gaps](docs/limitations.md): implementation
  constraints, unavailable capabilities, and the scope of current test evidence.
- [Runnable case template](examples/python/standard_case.py).
- [Development checkpoints and validation records](MPI_PROGRESS.md).
- [Original NASA CFL3D documentation](https://nasa.github.io/CFL3D/).

## License

Copyright 2001 United States Government as represented by the Administrator of
the National Aeronautics and Space Administration. All Rights Reserved.

CFL3D is distributed under the [Apache License, Version 2.0](LICENSE).
