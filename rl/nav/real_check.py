"""Sim-to-real check on REAL recorded transitions (held-out sessions): does a policy behave sensibly on what the
real car saw? Reports, per policy:
  - same turn side (L/S/R) as the human / car on frames where it drove forward and no contact followed within 1 s
  - forward actions in the 1 s before a real contact (lower is safer)
  - AUC of -value for predicting "contact within 1 s" (does the critic recognise real danger?)

    python3 -m rl.nav.real_check --real ~/car_dataset_raw1/rl_real2.npz --sessions rl/nav/runs/iql_abs2/heldout_sessions.json \
        --policy dqn=rl/nav/runs/dqn2/best.pt --policy iql=rl/nav/runs/iql_abs2/policy.pt
"""
import argparse
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--policy", action="append", required=True)
    ap.add_argument("--q", action="append", default=[], help="name=q.pt: critic for the AUC (default: the policy)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    import torch
    from sklearn.metrics import roc_auc_score
    from rl.nav.car_env import N_ACT
    from rl.nav.train_dqn import make_net
    z = np.load(os.path.expanduser(a.real))
    held = set(json.load(open(a.sessions)))
    m = np.array([s in held for s in z["session"]])
    O, A, R, S = z["obs"][m], z["act"][m], z["rew"][m], z["session"][m]
    acts = json.loads(str(np.load(os.path.expanduser(a.real).replace(".npz", ".npz"), allow_pickle=True).get("meta", "null"))) if False else None
    delta = O.shape[1] == 76
    from rl.nav.car_env import ACTIONS, DACTIONS
    AC = DACTIONS if delta else ACTIONS
    pre = np.zeros(len(O), bool)
    for c in np.where(R <= -19)[0]:
        for k in range(1, 6):
            if c - k >= 0 and S[c - k] == S[c]:
                pre[c - k] = True
    d = lambda idx: np.array([AC[i][0] for i in idx])
    sg = lambda idx: np.array([np.sign(AC[i][1]) for i in idx])
    fw = (d(A) > 0) & ~pre
    qmap = dict(x.split("=", 1) for x in a.q)
    out = {"frames": int(len(O)), "sessions": len(held), "contacts": int((R <= -19).sum()),
           "pre_contact_frames": int(pre.sum())}
    print("held-out real data: %d frames, %d sessions, %d contacts" % (len(O), len(held), out["contacts"]))
    for p in a.policy:
        name, path = p.split("=", 1)
        net = make_net(O.shape[1], N_ACT)
        net.load_state_dict(torch.load(path))
        net.eval()
        with torch.no_grad():
            Q = net(torch.as_tensor(O)).numpy()
        pa = Q.argmax(1)
        crit = net
        if name in qmap:
            crit = make_net(O.shape[1], N_ACT)
            crit.load_state_dict(torch.load(qmap[name]))
            crit.eval()
        with torch.no_grad():
            V = crit(torch.as_tensor(O)).numpy().max(1)
        if delta:   # in delta mode compare the turn direction of the steering change
            same = (d(pa)[fw] > 0) & (sg(pa)[fw] == sg(A)[fw])
        else:
            same = (d(pa)[fw] > 0) & (sg(pa)[fw] == sg(A)[fw])
        r = {"same_side_as_human": float(same.mean()), "forward_when_human_forward": float((d(pa)[fw] > 0).mean()), "forward_before_contact": float((d(pa)[pre] > 0).mean()),
             "forward_elsewhere": float((d(pa)[~pre] > 0).mean()), "value_auc_contact": float(roc_auc_score(pre, -V))}
        out[name] = r
        print("%-12s forward when the human drove forward %.0f%% |" % (name, 100 * r["forward_when_human_forward"]))
        print("%-10s same side as human %.0f%% | forward in the 1 s before a contact %.0f%% (elsewhere %.0f%%) | "
              "value AUC for contacts %.2f" % (name, 100 * r["same_side_as_human"], 100 * r["forward_before_contact"],
                                               100 * r["forward_elsewhere"], r["value_auc_contact"]))
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
