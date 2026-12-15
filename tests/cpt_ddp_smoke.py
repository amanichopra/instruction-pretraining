"""Two-process CPU check of the actual copied cpt.py Trainer path."""
import os
import socket
import sys
import torch
import torch.multiprocessing as mp
from test_cpt_workflow import train_arguments
import cpt


def worker(rank, port, config, corpus, output):
    os.environ.update(ACCELERATE_USE_CPU='true',ACCELERATE_TORCH_DEVICE='cpu',RANK=str(rank),WORLD_SIZE='2',LOCAL_RANK=str(rank),MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port))
    # Accelerate 1.13 passes device_ids even for Gloo CPU barriers; Torch 2.11
    # then selects MPS on Macs. Strip this GPU-only hint in this CPU harness.
    if sys.platform == "darwin":
        barrier = torch.distributed.barrier
        def cpu_barrier(*args, **kwargs):
            kwargs.pop("device_ids", None)
            return barrier(*args, **kwargs)
        torch.distributed.barrier = cpu_barrier
    torch.set_num_threads(1)
    cpt.train_function(*train_arguments(config,corpus,output,world=2))
    torch.distributed.destroy_process_group()


if __name__=='__main__':
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    mp.spawn(worker,args=(port,*sys.argv[1:]),nprocs=2,join=True)
