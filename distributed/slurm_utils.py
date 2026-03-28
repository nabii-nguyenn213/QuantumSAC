import os

def is_slurm_job():
    return "SLURM_JOB_ID" in os.environ

def get_slurm_job_id():
    return os.getenv("SLURM_JOB_ID")

def get_slurm_proc_id():
    value = os.getenv("SLURM_PROCID")
    return int(value) if value is not None else None

def get_slurm_ntasks():
    value = os.getenv("SLURM_NTASKS")
    return int(value) if value is not None else None

def get_slurm_nodelist():
    return os.getenv("SLURM_NODELIST")

def get_slurm_info():
    return {
        "job_id": get_slurm_job_id(),
        "proc_id": get_slurm_proc_id(),
        "ntasks": get_slurm_ntasks(),
        "nodelist": get_slurm_nodelist(),
    }
