try:
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    world_size = comm.Get_size()

    MPI_AVAILABLE = True

except Exception as e:
    # MPI is optional.
    # Fall back to normal single-process execution.
    MPI = None
    comm = None

    rank = 0
    world_size = 1

    MPI_AVAILABLE = False
    MPI_IMPORT_ERROR = e


def get_rank():
    return rank


def get_world_size():
    return world_size


def is_main_process():
    return rank == 0


def barrier():
    if comm is not None:
        comm.Barrier()


def gather(data, root=0):
    if comm is not None:
        return comm.gather(data, root=root)

    # Single-process fallback
    return [data] if root == 0 else None


def broadcast(data, root=0):
    if comm is not None:
        return comm.bcast(data, root=root)

    # Single-process fallback
    return data


def is_mpi_available():
    return MPI_AVAILABLE
