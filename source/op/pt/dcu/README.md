# DUSHMEM border exchange on DCUs

Enable the backend when building the PyTorch operator library for ROCm.
Use the same MPI installation for DeePMD, LAMMPS and the DUSHMEM bootstrap
plugin. Add these options to the normal CMake configuration.

```sh
-DENABLE_PYTORCH=ON -DUSE_ROCM_TOOLKIT=ON -DUSE_DUSHMEM=ON -DDUSHMEM_ROOT=/opt/dtk/dushmem
```

The SDK prefix must contain `include/dushmem.h`, `include/dushmemx.h` and
the host and device libraries in `lib` or `lib64`. For build wrappers,
`USE_DUSHMEM=ON` and `DUSHMEM_ROOT` in the environment initialize the
corresponding CMake cache entries on a fresh configuration. The default is
OFF. Set `DUSHMEM_CODE_OBJECT_VERSION=4` only for a v4 SDK archive with a
compiler supporting that flag.

Run one MPI rank per DCU. The first multi-rank device call initializes
DUSHMEM with a duplicate of the supplied communicator. Subsequent calls
must use the same devices and an identically ordered group of ranks.
DeePMD owns the DUSHMEM session until MPI finalization. Set
`DP_COMM_DEBUG=1` to see the initial `backend=dushmem` line and swap routes
on stderr. CPU tensors retain the MPI data path.

Each swap transfers its payload once. The forward kernel pushes features
to the destination PE. The backward kernel pulls gradients from the reverse
source PE before the existing indexed accumulation. MPI validates the
schedule and sizes the symmetric workspace. DUSHMEM stream barriers protect
publication and reuse, including on ranks with zero rows. The two symmetric
slots together require twice the largest per-swap payload across ranks.
Account for that space when setting `DUSHMEM_SYMMETRIC_SIZE`.

## Device check

From the repository root, with HIP PyTorch, pytest and mpi4py installed,
point the test at the exact operator library deployed for inference.
Use an even number of ranks on one node.

```sh
export DP_DUSHMEM_TEST_LIB="$DP_PREFIX/lib/libdeepmd_op_pt.so"
mpirun -np 2 python -m pytest -q source/tests/pt_expt/utils/test_dushmem_border.py
```

The test compares FP32 and FP64 outputs to CPU MPI on the same routes,
including a forwarded ghost, one-way traffic, local copies, repeated
owners and a transfer spanning multiple thread blocks. It checks the
backend diagnostic to detect an accidental MPI-only build.
