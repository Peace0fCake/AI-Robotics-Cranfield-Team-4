"""Run several ArenaNavEnv in worker processes (each with its own renderer and encoder session).

Auto-reset happens inside the worker in the same step: when an episode ends, the returned
observation is already the first one of the next episode, and the last observation of the
finished episode is passed back as `final_critic` (needed to bootstrap the value on timeouts).
"""

import multiprocessing as mp
import traceback

import numpy as np


def _worker(remote, cfg, seed):
    from rl.env import ArenaNavEnv
    try:
        env = ArenaNavEnv(cfg, seed=seed)
        while True:
            cmd, arg = remote.recv()
            if cmd == "reset":
                obs, _ = env.reset(seed=arg)
                remote.send(obs)
            elif cmd == "step":
                obs, r, term, trunc, info = env.step(arg)
                if term or trunc:
                    info["final_critic"] = obs["critic"]
                    obs, _ = env.reset()
                remote.send((obs, r, term, trunc, info))
            elif cmd == "level":                     # curriculum level, from the next episode on
                env.set_level(arg)
                remote.send(None)
            elif cmd == "spaces":
                remote.send((env.observation_space, env.action_space))
            elif cmd == "close":
                env.close()
                remote.close()
                break
    except Exception:  # noqa: BLE001
        remote.send(("error", traceback.format_exc()))


class SubprocVecEnv:
    def __init__(self, cfg, n, seed=0):
        ctx = mp.get_context("spawn")
        self.remotes, self.procs = [], []
        for i in range(n):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, cfg, seed * 1000 + i), daemon=True)
            p.start()
            b.close()
            self.remotes.append(a)
            self.procs.append(p)
        self.n = n
        self.remotes[0].send(("spaces", None))
        self.observation_space, self.action_space = self._recv(self.remotes[0])

    @staticmethod
    def _recv(remote):
        msg = remote.recv()
        if isinstance(msg, tuple) and len(msg) == 2 and msg[0] == "error":
            raise RuntimeError("environment worker failed:\n" + msg[1])
        return msg

    def reset(self, seed=0):
        for i, r in enumerate(self.remotes):
            r.send(("reset", seed * 1000 + i))
        obs = [self._recv(r) for r in self.remotes]
        return {k: np.stack([o[k] for o in obs]) for k in obs[0]}

    def step(self, actions):
        for r, a in zip(self.remotes, actions):
            r.send(("step", a))
        res = [self._recv(r) for r in self.remotes]
        obs = {k: np.stack([x[0][k] for x in res]) for k in res[0][0]}
        rew = np.array([x[1] for x in res], np.float32)
        term = np.array([x[2] for x in res])
        trunc = np.array([x[3] for x in res])
        infos = [x[4] for x in res]
        return obs, rew, term, trunc, infos

    def set_level(self, level):
        """Curriculum level for every worker; each uses it from its next episode on."""
        for r in self.remotes:
            r.send(("level", level))
        for r in self.remotes:
            self._recv(r)

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except (BrokenPipeError, EOFError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
