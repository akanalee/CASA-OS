"""Parallel collection of training episodes."""

from __future__ import annotations
import contextlib
import io
import os
import time
import torch

_QUIET = io.StringIO
_W = {"trainer": None, "weights_stamp": None}
_PUBLISH_SEQ = [0]


def publish_weights(ppo, path):
    with quiet():
        ppo.save(path)
    _PUBLISH_SEQ[0] += 1
    return (os.path.getmtime(path), _PUBLISH_SEQ[0])


@contextlib.contextmanager
def quiet():
    (buf_out, buf_err) = (_QUIET(), _QUIET())
    with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
        yield


def _build_trainer(root, cfg_path, n_j, lr, k_epochs, n_jobs):
    from specific.training.config import get_default_config
    from specific.training.trainer import Trainer
    from specific.training.ppo import PPO

    pc = get_default_config()
    pc.device = "cpu"
    pc.lr = lr
    pc.k_epochs = k_epochs
    with quiet():
        tr = Trainer(cfg_path, pc)
        if n_j and n_j != pc.n_j:
            pc.n_j = int(n_j)
            tr.ppo = PPO(pc)
    tr.env.n_jobs = n_jobs
    assert pc.input_dim == 5, "the scheduler uses five operation features"
    return tr


def _init_worker(root, cfg_path, n_j, lr, k_epochs, n_jobs, threads):
    torch.set_num_threads(max(1, threads))
    _W["trainer"] = _build_trainer(root, cfg_path, n_j, lr, k_epochs, n_jobs)
    _W["weights_stamp"] = None


def _load_weights(path, stamp):
    if _W["weights_stamp"] == stamp:
        return
    with quiet():
        _W["trainer"].ppo.load(path)
    _W["weights_stamp"] = stamp


def discounted_returns(mem, gamma):
    rewards = mem.r_mb[0][0].tolist()
    dones = mem.done_mb[0][0].tolist()
    (out, g) = ([], 0.0)
    for reward, is_terminal in zip(reversed(rewards), reversed(dones)):
        if is_terminal:
            g = 0.0
        g = reward + gamma * g
        out.insert(0, g)
    return torch.tensor(out, dtype=torch.float32)


def _rollout(task):
    (weights_path, stamp, ep_idx, seed, n_jobs, traj_dir, gamma) = task
    import numpy as np
    from specific.training.memory import Memory

    tr = _W["trainer"]
    _load_weights(weights_path, stamp)
    tr.env.n_jobs = n_jobs
    np.random.seed(seed)
    torch.manual_seed(seed)
    t0 = time.time()
    mem = Memory()
    with quiet():
        (reward, makespan, _, _) = tr.collect_episode(mem, ep_idx)
    if not mem.r_mb or mem.r_mb[0].numel() == 0:
        return None
    tmax = tr._check_tmax_violations()
    os.makedirs(traj_dir, exist_ok=True)
    path = os.path.join(traj_dir, "ep%06d.pt" % ep_idx)
    torch.save(mem, path)
    rets = discounted_returns(mem, gamma)
    return (
        path,
        rets,
        float(reward),
        float(makespan),
        int(tmax),
        int(rets.numel()),
        time.time() - t0,
    )


class Collector:

    def __init__(
        self,
        root,
        cfg_path,
        n_j,
        lr,
        k_epochs,
        n_jobs,
        workers,
        threads_per_worker,
        weights_path,
        gamma,
    ):
        self.args = (root, cfg_path, n_j, lr, k_epochs, n_jobs)
        self.workers = workers
        self.weights_path = weights_path
        self.gamma = gamma
        self.pool = None
        if workers > 0:
            from concurrent.futures import ProcessPoolExecutor

            self.pool = ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=self.args + (threads_per_worker,),
            )
        else:
            _init_worker(*self.args + (threads_per_worker,))

    def collect(self, ppo, k, ep_start, seed_base, n_jobs, traj_dir, timeout=None):
        os.makedirs(traj_dir, exist_ok=True)
        stamp = publish_weights(ppo, self.weights_path)
        tasks = [
            (self.weights_path, stamp, ep_start + i, seed_base + i, n_jobs, traj_dir, self.gamma)
            for i in range(k)
        ]
        out = []
        if self.pool is None:
            for t in tasks:
                r = _rollout(t)
                if r is not None:
                    out.append(r)
            return out
        from concurrent.futures import as_completed

        futures = [self.pool.submit(_rollout, t) for t in tasks]
        for fut in as_completed(futures, timeout=timeout):
            r = fut.result()
            if r is not None:
                out.append(r)
        return out

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True)
