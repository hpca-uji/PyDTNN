"""Test MPI CUDA-aware support"""

import numpy as np
import pycuda.autoinit  # pyright: ignore[reportUnusedImport, reportMissingImports] # noqa: F401, T009
from mpi4py import MPI
from pycuda import gpuarray

comm = MPI.COMM_WORLD
rank = comm.rank
size = comm.size

x = gpuarray.to_gpu(np.arange(10) * (10**rank))
print(rank, x)
comm.Iallreduce(MPI.IN_PLACE, x).wait()
print(rank, x)
