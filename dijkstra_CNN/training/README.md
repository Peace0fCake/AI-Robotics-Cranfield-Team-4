# Training scripts (laptop)

Copies of the laptop-side scripts that produced the models in `../models/` (the originals live in `Hriday/` on
`main`; `train.py` and `reward_scoring.py` here are the newer versions with reward weighting).

| Script | What it does |
|---|---|
| `label_tool.py` | browser tool to correct floor/obstacle masks by hand |
| `train_seg.py` + `seg_model.py` | trains the floor/obstacle network (`seg_r2`) |
| `prepare_dataset.py` | builds the steering dataset index from recorded sessions |
| `reward_scoring.py` | turns V/X marks, stuck penalties and line crossings into per-frame weights (`--advantage`) |
| `train.py` | trains the behaviour-cloning network (`bc_rl2`: `--reward --init-from-seg`) |

Recorded data (`~/car_dataset_raw1`) is not in git.
