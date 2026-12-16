"""Actor architectures, critic, and the ONNX export of the actor for the robot.

Actors (all output the mean of a Gaussian over [steer, speed]; the std is a learned
state-independent parameter, as usual for continuous PPO):

  mlp      MLP over the stacked actor frames.                 ~35k params with stack 4
  binconv  per-bin 1D convolution over the bearing bins (frames stacked as channels),
           so the same weights read an obstacle at any bearing and left/right stay in order;
           flattened, joined with the non-image inputs of all frames, then an MLP.  ~25k params

Critic: MLP over the critic observation (actor frames + privileged state, asymmetric
actor-critic), or over the actor frames only if `critic.privileged` is false.
"""

import math

import numpy as np
import torch
import torch.nn as nn

from rl.obs import N_BINS_DEFAULT, PER_BIN, frame_size, head_size

ACT = {"tanh": nn.Tanh, "relu": nn.ReLU, "elu": nn.ELU, "silu": nn.SiLU}


def _init(layer, gain=np.sqrt(2)):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


def mlp(n_in, hidden, act, n_out=None, out_gain=1.0):
    layers, d = [], n_in
    for h in hidden:
        layers += [_init(nn.Linear(d, h)), ACT[act]()]
        d = h
    if n_out is not None:
        layers.append(_init(nn.Linear(d, n_out), out_gain))
    return nn.Sequential(*layers)


class MLPActor(nn.Module):
    def __init__(self, n_in, pc):
        super().__init__()
        self.net = mlp(n_in, pc.get("hidden", [128, 128]), pc.get("activation", "tanh"), 2, 0.01)

    def forward(self, x):
        return self.net(x)


class BinConvActor(nn.Module):
    def __init__(self, ocfg, pc):
        super().__init__()
        self.k = int(ocfg.get("stack", 1))
        self.fs = frame_size(ocfg)
        self.nb, self.hs = int(ocfg.get("n_bins", N_BINS_DEFAULT)), head_size(ocfg)
        self.extra = self.fs - self.hs
        ch = pc.get("conv_channels", 32)
        act = pc.get("activation", "tanh")
        self.conv = nn.Sequential(
            _init(nn.Conv1d(PER_BIN * self.k, ch, 3, padding=1)), ACT[act](),
            _init(nn.Conv1d(ch, ch, 3, padding=1)), ACT[act]())
        self.head = mlp(ch * self.nb + self.extra * self.k, pc.get("hidden", [128]), act, 2, 0.01)

    def forward(self, x):
        f = x.view(-1, self.k, self.fs)
        img = f[..., :self.hs].reshape(-1, self.k, self.nb, PER_BIN).permute(0, 1, 3, 2).reshape(
            -1, self.k * PER_BIN, self.nb)
        z = self.conv(img).flatten(1)
        return self.head(torch.cat([z, f[..., self.hs:].flatten(1)], 1))


class Agent(nn.Module):
    def __init__(self, cfg, n_actor, n_critic):
        super().__init__()
        pc, oc = cfg["policy"], cfg["obs"]
        arch = pc.get("arch", "mlp")
        if arch == "mlp":
            self.actor = MLPActor(n_actor, pc)
        elif arch == "binconv":
            self.actor = BinConvActor(oc, pc)
        else:
            raise ValueError(f"unknown policy.arch {arch!r} (mlp | binconv)")
        cc = cfg.get("critic", {})
        self.privileged = cc.get("privileged", True)
        self.critic = mlp(n_critic if self.privileged else n_actor, cc.get("hidden", [256, 256]),
                          cc.get("activation", "tanh"), 1, 1.0)
        self.log_std = nn.Parameter(torch.full((2,), float(pc.get("init_log_std", -0.5))))
        floor = pc.get("min_action_std")        # exploration noise never shrinks below this (D-033)
        self.min_log_std = math.log(floor) if floor else -5.0

    def keep_min_std(self):
        """Hold the exploration noise at or above min_action_std: called after every optimiser step and
        after loading a checkpoint. The robot uses the mean action, so this only affects training."""
        with torch.no_grad():
            self.log_std.clamp_(min=self.min_log_std)

    def value(self, obs):
        return self.critic(obs["critic"] if self.privileged else obs["actor"]).squeeze(-1)

    def dist(self, actor_obs):
        mean = self.actor(actor_obs)
        return torch.distributions.Normal(mean, self.log_std.clamp(self.min_log_std, 1).exp().expand_as(mean))

    def act(self, obs, action=None):
        d = self.dist(obs["actor"])
        if action is None:
            action = d.sample()
        return action, d.log_prob(action).sum(-1), d.entropy().sum(-1), self.value(obs)


class DeterministicActor(nn.Module):
    """What runs on the robot: observation -> clipped mean action."""

    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def forward(self, obs):
        return self.actor(obs).clamp(-1, 1)


def export_actor(agent, n_actor, path):
    import warnings
    m = DeterministicActor(agent.actor).cpu().eval()
    x = torch.zeros(1, n_actor)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(m, x, str(path), input_names=["obs"], output_names=["action"],
                          dynamic_axes={"obs": {0: "n"}, "action": {0: "n"}}, opset_version=17, dynamo=False)
    return path


def n_params(module):
    return sum(p.numel() for p in module.parameters())
