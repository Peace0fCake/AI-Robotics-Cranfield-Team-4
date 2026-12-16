"""MuJoCo arena builder: config -> random layout -> MjSpec -> compiled MjModel.

See docs/PROJECT_GUIDE.md sections 3 and 5, and configs/arena.yaml.

Each call to build_scene() draws a new layout (wall types and positions, boxes, obstacle
sheets, floor marks, lighting) from the ranges in the config and compiles it. The robot
camera and the ultrasonic sensor are mocap bodies, so many camera poses can be rendered
per layout without recompiling (set_robot_pose).

Conventions
  - metres, z up, origin at arena centre, x along the 3 m length (start at -x, finish at +x).
  - the inner arena is the floor area: x in [-L/2, L/2], y in [-W/2, W/2]; walls stand outside it.
  - every geom gets a systematic name so segmentation IDs map back to meaning:
      floor_<i>, decal_<k>, carpet        floor plaques, marks on them, carpet around
      room_<side>_band / _upper           room walls (painted, skirting at the bottom)
      ceiling, panel_<k>                  ceiling and its light panels
      box_<side>_<i>                      cardboard box i on that side
      pane_<j>_paper, _brace, _backing,   obstacle sheet j, cardboard behind it, tape on it
        _tape_<k>
      pane_<j>_image_<c>_<front|back>     printed picture of class c on sheet j
      ultrasonic                          the sensor in front of the camera
  - MuJoCo sizes are HALF-extents.
  - Textured vertical faces use boxes whose local z is the face normal and local y is up:
    MuJoCo maps 2D textures through local x/y, so the picture lands on the +-z faces.
    Box faces use non-uniform texture mapping (texuniform samples the wrong axis on boxes).
"""

import math
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
G = mujoco.mjtGeom
SIDES = ("north", "south", "west", "east")
PANE_GROUP = 1        # geom group of the obstacle sheets (visible by default; hidden for the static-scene labels)
CLASSES = ("human", "car", "building")


def load_config(path="configs/arena.yaml"):
    """Read the YAML config (path relative to the repo root) and return a dict; follows `base:`
    (sim/config.py), so a variant can override a few keys of configs/arena.yaml."""
    from sim.config import load_config as _load
    return _load(path)


# ---------------------------------------------------------------- small geometry helpers

def quat_from_axes(xa, ya):
    """Quaternion of the frame whose x and y axes are xa, ya (world coordinates)."""
    xa = np.asarray(xa, float) / np.linalg.norm(xa)
    ya = np.asarray(ya, float) / np.linalg.norm(ya)
    za = np.cross(xa, ya)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([xa, ya, za]).flatten())
    return q


def face_quat(angle):
    """Frame for a vertical textured face looking towards `angle` (rad, in the xy plane):
    local z = facing direction, local y = up, local x = up x z."""
    n = np.array([math.cos(angle), math.sin(angle), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    return quat_from_axes(np.cross(up, n), up)


def axis_quat(axis, angle):
    s = math.sin(angle / 2)
    return np.array([math.cos(angle / 2), axis[0] * s, axis[1] * s, axis[2] * s])


def qmul(a, b):
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, np.asarray(a, float), np.asarray(b, float))
    return q


def _u(rng, r):
    """Uniform draw from a [lo, hi] list, or the value itself if it is a number."""
    return float(rng.uniform(r[0], r[1])) if isinstance(r, (list, tuple)) else float(r)


def arena_bounds(cfg):
    L, W = cfg["arena"]["length_x"], cfg["arena"]["width_y"]
    return -L / 2, L / 2, -W / 2, W / 2


SIDE_GEOM = {  # edge position, along-axis, inward normal angle
    "north": ("y", +1, math.pi * 1.5),   # faces -y
    "south": ("y", -1, math.pi * 0.5),   # faces +y
    "west": ("x", -1, 0.0),              # faces +x
    "east": ("x", +1, math.pi),          # faces -x
}


# ---------------------------------------------------------------- layout sampling

def sample_layout(cfg, rng):
    """Draw everything random about one layout. Returns a plain dict (saved with the data)."""
    wc = cfg["walls"]
    lr = wc.get("layout_random", {})
    if rng.random() < lr.get("photo_layout_prob", 1.0):
        sides = dict(wc["sides"])
        offsets = {s: 0.0 for s in SIDES}
    else:
        sides = {}
        for s in SIDES:
            ch = lr["side_choices"][s]
            names, w = list(ch), np.array(list(ch.values()), float)
            sides[s] = str(rng.choice(names, p=w / w.sum()))
        offsets = {s: _u(rng, lr.get("wall_offset", [0.0, 0.0])) for s in SIDES}

    # distance from each arena edge to the room wall behind/at it
    east_depth = cfg["floor"].get("surround", {}).get("east_depth", 1.5)
    room = {}
    for s in SIDES:
        if sides[s] == "room":
            room[s] = offsets[s]
        elif s == "east" and sides[s] == "open":
            room[s] = east_depth + float(rng.uniform(-0.3, 0.3))
        else:
            room[s] = offsets[s] + 0.4 + float(rng.uniform(0.3, 1.8))

    boxes = []
    for s in SIDES:
        if sides[s] == "boxes":
            boxes += _sample_box_row(cfg, rng, s, offsets[s])

    rc = cfg.get("render", {})
    layout = dict(
        sides=sides, offsets=offsets, room=room, boxes=boxes,
        panes=_sample_panes(cfg, rng),
        decals=_sample_decals(cfg, rng),
        furniture=_sample_furniture(cfg, rng, room),
        trunking=dict(z=_u(rng, cfg["walls"]["room"].get("trunking_z", [0.95, 0.95]))),
        ambient=_u(rng, rc.get("ambient", [0.95, 0.95])),
        floor_tint=_floor_tint(rc, rng),
        sticker_seed=int(rng.integers(1 << 30)),
    )
    return layout


def _sample_furniture(cfg, rng, room):
    """Chairs, pedestal tables and cabinets standing on the carpet OUTSIDE the arena (seen over the
    open finish end and between walls at robot height in the room photos). Positions are drawn in
    the room rectangle, away from the arena floor (+0.6 m) and from the room walls."""
    fc = cfg["walls"]["room"].get("furniture")
    if not fc:
        return []
    xn, xp, yn, yp = arena_bounds(cfg)
    x0, x1, y0, y1 = xn - room["west"], xp + room["east"], yn - room["south"], yp + room["north"]
    keep_out = 0.6                         # furniture stays at least this far from the arena floor
    out = []
    for kind in ("chair", "table", "cabinet"):
        lo, hi = fc.get(kind + "s", [0, 1])
        for _ in range(int(rng.integers(lo, hi))):
            for _try in range(50):
                x, y = rng.uniform(x0 + 0.3, x1 - 0.3), rng.uniform(y0 + 0.3, y1 - 0.3)
                inside = (xn - keep_out < x < xp + keep_out) and (yn - keep_out < y < yp + keep_out)
                if not inside:
                    out.append(dict(kind=kind, x=float(x), y=float(y), yaw=float(rng.uniform(-math.pi, math.pi))))
                    break
    return out


def _floor_tint(rc, rng):
    """Floor brightness factor, with only a small per-channel colour shift: independent channel
    factors gave the white boards a visible green or pink cast that the real boards never have."""
    b = _u(rng, rc.get("floor_tint", [1.0, 1.0]))
    c = rc.get("floor_tint_channel", 0.0)
    return [min(1.0, b * (1 + float(rng.uniform(-c, c)))) for _ in range(3)]


def _sample_box_row(cfg, rng, side, offset):
    bc, lc = cfg["walls"]["box"], cfg["walls"].get("long_box")
    xn, xp, yn, yp = arena_bounds(cfg)
    axis, sign, face = SIDE_GEOM[side]
    if axis == "y":        # north/south: run along x
        start, length = xn, xp - xn
        edge = yp if sign > 0 else yn
    else:                  # west/east: run along y
        start, length = yn, yp - yn
        edge = xp if sign > 0 else xn
    p_long = _u(rng, lc["prob"]) if lc else 0.0
    orient = bc.get("orientation_probs", {"long_face": 1.0, "end_face": 0.0})
    out = []
    jit = bc["jitter"]
    s = -bc["thickness"] - _u(rng, jit.get("row_start", [0.0, 0.0]))   # start before the corner to close it
    end = length + bc["thickness"]
    k = 0
    while s < end:
        r = rng.random()
        if rng.random() < bc.get("gap_prob", 0.0):
            s += bc["length"]
            continue
        if lc and r < p_long:
            along, h, depth = _u(rng, lc["length"]), _u(rng, lc["height"]), _u(rng, lc["thickness"])
            tex = "long"
        elif rng.random() < orient["end_face"]:
            along, h, depth, tex = bc["thickness"], bc["height"], bc["length"], "end"
        else:
            along, h, depth = bc["length"], bc["height"], bc["thickness"]
            tex = "big_sticker" if rng.random() < bc["sticker_prob"] else "big_plain"
        a = start + s + along / 2 + _u(rng, bc["jitter"]["along"])
        o = edge + sign * (offset + depth / 2 + _u(rng, bc["jitter"]["out"]))
        cx, cy = (a, o) if axis == "y" else (o, a)
        yaw = face + math.radians(_u(rng, bc["jitter"]["yaw_deg"]))
        out.append(dict(name=f"box_{side}_{k}", pos=[cx, cy, h / 2], half=[along / 2, h / 2, depth / 2],
                        face=yaw, tex=tex, along=along, h=h))
        k += 1
        s += along + _u(rng, jit.get("joint", [0.0, 0.0]))
    return out


def pane_face(pose, rng):
    """Direction the printed side faces (rad): towards the start end (-x), turned by the yaw error."""
    if "yaw_sigma_deg" in pose:                                       # v5: normal around square, clipped
        yaw = float(np.clip(rng.normal(0.0, pose["yaw_sigma_deg"]), -pose["yaw_max_deg"], pose["yaw_max_deg"]))
    else:                                                             # v4 configs: uniform + wide tail
        yaw = _u(rng, pose["yaw_wide_deg"] if rng.random() < pose["yaw_wide_prob"] else pose["yaw_deg"])
    return math.pi + math.radians(yaw)


def pane_pitch(pose, rng):
    """Lean about the bottom edge (rad): + forward (towards the printed side), - back."""
    lean_r = pose["far_lean_deg"] if rng.random() < pose.get("far_lean_prob", 0.0) else pose["pitch_deg"]
    return math.radians(_u(rng, lean_r))


def _sample_panes(cfg, rng):
    """Obstacle sheets. The printed picture has a fixed size per class (D-027); the hand-cut sheet
    around it gets random margins (often off-centre), lean, optional cardboard backing and tape."""
    pc = cfg["panes"]
    pa, pose = pc["paper"], pc["pose"]
    xn, xp, yn, yp = arena_bounds(cfg)
    x_lo = xn + cfg["layout"]["clear_zone"]
    x_hi = min(cfg["layout"]["finish_line_x"], xp) - pc["placement"]["wall_margin"]
    y_lo, y_hi = yn + pc["placement"]["wall_margin"], yp - pc["placement"]["wall_margin"]
    scale = _u(rng, pc.get("picture", {}).get("size_scale", [1.0, 1.0]))   # one per layout
    tape = pa.get("tape", {})
    panes, pts = [], []
    for cls in CLASSES:
        c = pc["classes"][cls]
        n = int(rng.integers(pc["count_per_class"][0], pc["count_per_class"][1] + 1))
        for _ in range(n):
            if "picture_height" in c:                                       # v5: printed picture, fixed size
                ih = c["picture_height"] * scale
                m = [_u(rng, pa["margin"]) for _ in range(4)]               # left, right, top, bottom
                if rng.random() < pa.get("wide_margin_prob", 0.0):
                    m[int(rng.integers(4))] = _u(rng, pa["wide_margin"])
                ml, mr, mt, mb = m
            else:                                   # v4 configs (arena_v4.yaml): sheet height randomised
                ph0 = c["paper_height"] * _u(rng, pa["height_scale"])
                mt, mb, ms = (_u(rng, pa[k]) for k in ("margin_top", "margin_bottom", "margin_side"))
                ih = max(ph0 - mt - mb, 0.3 * ph0)
                ml = mr = ms
            iw = ih * c["aspect"]
            ph, pw = ih + mt + mb, iw + ml + mr

            for _try in range(200):
                pt = np.array([rng.uniform(x_lo, x_hi), rng.uniform(y_lo, y_hi)])
                if all(np.linalg.norm(pt - q) >= pc["placement"]["min_spacing"] for q in pts):
                    break
            else:
                continue
            pts.append(pt)
            face = pane_face(pose, rng)
            pitch = pane_pitch(pose, rng)

            real = c.get("real_textures") or []
            tex = (real[int(rng.integers(len(real)))]
                   if real and rng.random() < pc.get("real_texture_prob", 0.0) else c["texture"])
            backing = None
            if rng.random() < pa.get("backing_prob", 0.0):
                if rng.random() < pa.get("backing_one_side_prob", 0.0):        # offset: shows on one side only
                    ov = [_u(rng, pa["backing_hidden"]) for _ in range(3)]
                    w = pa.get("backing_one_side_weights", {"left": 1, "right": 1, "top": 1})
                    names, pw_ = list(w), np.array(list(w.values()), float)
                    ov[["left", "right", "top"].index(str(rng.choice(names, p=pw_ / pw_.sum())))] = \
                        _u(rng, pa["backing_one_side"])
                else:
                    ov = [_u(rng, pa["backing_overhang"]) for _ in range(3)]   # left, right, top
                # cardboard colour: the lab boxes' (median of box_big_plain_lab.png) to the darker long boxes',
                # times a brightness; the hue stays brown (independent channels gave olive greens)
                k, b = float(rng.uniform(0, 1)), float(rng.uniform(0.85, 1.1))
                rgb = [b * (u + k * (v - u)) for u, v in zip((0.576, 0.482, 0.310), (0.412, 0.318, 0.216))]
                backing = dict(l=ov[0], r=ov[1], t=ov[2], b=-float(rng.uniform(0.0, 0.004)),
                               rgb=[min(1.0, c) for c in rgb])
            tapes = []
            if rng.random() < tape.get("foot_prob", 0.0):
                fw = pw * _u(rng, tape["foot_width"])
                tapes.append(dict(kind="foot", x=float(rng.uniform(-(pw - fw) / 2, (pw - fw) / 2)), w=fw,
                                  h=_u(rng, tape["foot_height"]), floor=_u(rng, tape["foot_floor"]),
                                  brown=bool(rng.random() < tape.get("brown_prob", 0.5))))
            if rng.random() < tape.get("piece_prob", 0.0):
                edge = str(rng.choice(["top", "left", "right"]))
                tapes.append(dict(kind=edge, pos=float(rng.uniform(0.15, 0.85)), len=float(rng.uniform(0.015, 0.04)),
                                  w=float(rng.uniform(0.012, 0.025)),
                                  brown=bool(rng.random() < tape.get("brown_prob", 0.5))))
            panes.append(dict(
                cls=cls, x=float(pt[0]), y=float(pt[1]), face=float(face), pitch=float(pitch),
                roll=math.radians(_u(rng, pose["roll_deg"])),
                paper_h=ph, paper_w=pw, img_h=ih, img_w=iw, margin_bottom=mb, img_x=(ml - mr) / 2,
                base=_u(rng, pc.get("base_height", 0.0)), texture=tex,
                brace=bool(backing is None and rng.random() < pa.get("brace_prob", 0.0)),
                backing=backing, tapes=tapes))
    return panes


def _sample_decals(cfg, rng):
    """Marks on the boards, all labelled as floor so the network learns they are not obstacles:
    straight pen lines, curved pencil arcs (wheel tracks), fine scratches, tape residue and
    soft shadow patches. The real floor in the robot frames has all of these."""
    dc = cfg["floor"].get("decals", {})
    xn, xp, yn, yp = arena_bounds(cfg)

    def n(key):
        r = dc.get(key, [0, 1])
        return int(rng.integers(r[0], r[1]))

    def xy():
        return float(rng.uniform(xn, xp)), float(rng.uniform(yn, yp))

    out = []
    for _ in range(n("lines")):
        x, y = xy()
        out.append(dict(kind="line", x=x, y=y, yaw=float(rng.uniform(0, math.pi)), len=float(rng.uniform(0.05, 0.5)),
                        w=float(rng.uniform(0.0015, 0.004)), a=float(rng.uniform(0.15, 0.6))))
    for _ in range(n("arcs")):
        x, y = xy()
        out.append(dict(kind="arc", x=x, y=y, r=float(rng.uniform(0.15, 1.2)), a0=float(rng.uniform(0, 2 * math.pi)),
                        sweep=float(rng.uniform(0.3, 2.0)) * (1 if rng.random() < 0.5 else -1),
                        w=float(rng.uniform(0.001, 0.0025)), a=float(rng.uniform(0.08, 0.35))))
    for _ in range(n("scratches")):
        x, y = xy()
        light = rng.random() < 0.5
        out.append(dict(kind="scratch", x=x, y=y, yaw=float(rng.uniform(0, math.pi)),
                        len=float(rng.uniform(0.01, 0.07)), w=float(rng.uniform(0.0006, 0.0015)),
                        a=float(rng.uniform(0.15, 0.4)), light=bool(light)))
    for _ in range(n("tape")):
        x, y = xy()
        out.append(dict(kind="tape", x=x, y=y, yaw=float(rng.uniform(0, math.pi)), len=float(rng.uniform(0.03, 0.12)),
                        w=float(rng.uniform(0.02, 0.05)), a=float(rng.uniform(0.15, 0.35))))
    for _ in range(n("shadows")):
        x, y = xy()
        out.append(dict(kind="blob", x=x, y=y, yaw=float(rng.uniform(0, math.pi)),
                        rx=float(rng.uniform(0.05, 0.45)), ry=float(rng.uniform(0.04, 0.3)),
                        a=_u(rng, dc.get("shadow_alpha", [0.04, 0.12]))))
    return out


# ---------------------------------------------------------------- building the spec

class _Mats:
    """Create textures/materials once per spec, by key."""

    def __init__(self, spec):
        self.spec, self.done = spec, set()

    def tex(self, name, rel):
        if name not in self.done:
            self.spec.add_texture(name=name, type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(REPO_ROOT / rel))
            self.done.add(name)
        return name

    def mat(self, name, tex=None, rgba=(1, 1, 1, 1), repeat=(1, 1), uniform=False, specular=0.05,
            reflectance=0.0, emission=0.0):
        if name in self.done:
            return name
        m = self.spec.add_material(name=name, rgba=list(rgba), texrepeat=list(repeat), texuniform=uniform,
                                   specular=specular, shininess=0.2, reflectance=reflectance, emission=emission)
        if tex:
            m.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex
        self.done.add(name)
        return name


def _box(body, name, pos, half, mat=None, quat=(1, 0, 0, 0), rgba=None):
    g = body.add_geom(name=name, type=G.mjGEOM_BOX, pos=list(pos), size=list(half), quat=list(quat))
    if mat:
        g.material = mat
    if rgba is not None:
        g.rgba = list(rgba)
    g.contype = 0
    g.conaffinity = 0
    return g


def add_floor(spec, cfg, layout=None, mats=None):
    """One textured thin box per plaque (top surface at z = 0), carpet around, marks on top."""
    mats = mats or _Mats(spec)
    wb = spec.worldbody
    fc = cfg["floor"]
    xn, xp, yn, yp = arena_bounds(cfg)
    n, L = fc["plaques"], xp - xn
    tint = (layout or {}).get("floor_tint", [1, 1, 1])
    for i, rel in enumerate(fc["textures"]):
        t = mats.tex(f"floor_tex_{i}", rel)
        m = mats.mat(f"floor_mat_{i}", t, rgba=(*tint, 1), specular=0.15, reflectance=0.02)
        _box(wb, f"floor_{i}", (xn + (i + 0.5) * L / n, 0, -0.002), (L / n / 2, (yp - yn) / 2, 0.002), m)
    sur = fc.get("surround")
    if sur:
        t = mats.tex("carpet_tex", sur["texture"])
        m = mats.mat("carpet_mat", t, repeat=(1 / sur["tile"], 1 / sur["tile"]), uniform=True, specular=0.0)
        g = wb.add_geom(name="carpet", type=G.mjGEOM_PLANE, size=[8, 8, 0.1], pos=[0, 0, -0.004])
        g.material = m
    bounds = (xn, xp, yn, yp)
    for k, d in enumerate((layout or {}).get("decals", [])):
        kind = d["kind"]
        if kind in ("line", "scratch", "tape"):
            if kind == "line":
                rgba = (0.25, 0.25, 0.27, d["a"])
            elif kind == "scratch":
                rgba = (0.98, 0.98, 0.98, d["a"]) if d["light"] else (0.45, 0.45, 0.47, d["a"])
            else:
                rgba = (0.92, 0.92, 0.88, d["a"])
            _box(wb, f"decal_{k}", (d["x"], d["y"], _decal_z(d["x"], d["y"], bounds)),
                 (d["len"] / 2, d["w"] / 2, 0.0001), quat=axis_quat((0, 0, 1), d["yaw"]), rgba=rgba)
        elif kind == "arc":                       # chain of short segments along a circle
            nseg = max(3, int(abs(d["sweep"]) * d["r"] / 0.03))
            for s in range(nseg):
                t0 = d["a0"] + d["sweep"] * s / nseg
                t1 = d["a0"] + d["sweep"] * (s + 1) / nseg
                p0 = (d["x"] + d["r"] * math.cos(t0), d["y"] + d["r"] * math.sin(t0))
                p1 = (d["x"] + d["r"] * math.cos(t1), d["y"] + d["r"] * math.sin(t1))
                mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
                seg = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                _box(wb, f"decal_{k}_{s}", (mx, my, _decal_z(mx, my, bounds)), (seg / 2 + 0.001, d["w"] / 2, 0.0001),
                     quat=axis_quat((0, 0, 1), math.atan2(p1[1] - p0[1], p1[0] - p0[0])),
                     rgba=(0.3, 0.3, 0.32, d["a"]))
        elif kind == "blob":                      # soft shadow patch: many stacked faint ellipses
            scales = np.linspace(1.0, 0.25, 8)
            for layer, sc in enumerate(scales):
                g = wb.add_geom(name=f"decal_{k}_{layer}", type=G.mjGEOM_ELLIPSOID,
                                pos=[d["x"], d["y"], _decal_z(d["x"], d["y"], bounds, layer)],
                                size=[d["rx"] * sc, d["ry"] * sc, 0.0001],
                                quat=list(axis_quat((0, 0, 1), d["yaw"])), rgba=[0, 0, 0, d["a"] / len(scales)])
                g.contype = g.conaffinity = 0


def _decal_z(x, y, bounds, layer=0):
    """Height for a mark lying on the boards (or on the carpet outside them); layers stack upwards."""
    xn, xp, yn, yp = bounds
    base = 0.0002 if (xn <= x <= xp and yn <= y <= yp) else -0.0038
    return base + layer * 0.00012


def _contact_strip(wb, name, cx, cy, face, length, width, alpha, bounds):
    """Soft darkening on the floor along the base of a vertical face that looks towards `face`:
    three stacked translucent strips, widest faintest, darkest right at the base.
    (cx, cy) is the point on the base line at the middle of the face."""
    n = (math.cos(face), math.sin(face))
    q = axis_quat((0, 0, 1), face + math.pi / 2)
    for layer, sc in enumerate((1.0, 0.55, 0.25)):
        w = width * sc
        x, y = cx + n[0] * w / 2, cy + n[1] * w / 2
        g = wb.add_geom(name=f"{name}_{layer}", type=G.mjGEOM_BOX, pos=[x, y, _decal_z(x, y, bounds, layer + 3)],
                        size=[length / 2, w / 2, 0.0001], quat=list(q), rgba=[0, 0, 0, alpha / 3])
        g.contype = g.conaffinity = 0


def add_room_extras(spec, cfg, layout, mats=None):
    """White cable trunking around the room walls at ~1 m, and simple furniture on the carpet.
    Furniture geoms are named furn_* (labelled 'other', i.e. an obstacle for the floor labels)."""
    mats = mats or _Mats(spec)
    wb = spec.worldbody
    xn, xp, yn, yp = arena_bounds(cfg)
    d = layout["room"]
    x0, x1, y0, y1 = xn - d["west"], xp + d["east"], yn - d["south"], yp + d["north"]
    white = mats.mat("trunking", rgba=(0.93, 0.93, 0.92, 1), specular=0.2)
    zt = layout.get("trunking", {}).get("z", 0.95)
    for s, (cx, cy, half, face) in {"north": ((x0 + x1) / 2, y1 - 0.02, (x1 - x0) / 2, -math.pi / 2),
                                    "south": ((x0 + x1) / 2, y0 + 0.02, (x1 - x0) / 2, math.pi / 2),
                                    "west": (x0 + 0.02, (y0 + y1) / 2, (y1 - y0) / 2, 0.0),
                                    "east": (x1 - 0.02, (y0 + y1) / 2, (y1 - y0) / 2, math.pi)}.items():
        _box(wb, f"trunk_{s}", (cx, cy, zt), (half, 0.035, 0.02), white, quat=face_quat(face))
    black = mats.mat("furn_black", rgba=(0.06, 0.06, 0.07, 1), specular=0.1)
    grey = mats.mat("furn_grey", rgba=(0.65, 0.66, 0.68, 1), specular=0.3)
    cab = mats.mat("furn_cabinet", rgba=(0.9, 0.9, 0.88, 1), specular=0.1)
    for k, f in enumerate(layout.get("furniture", [])):
        q = axis_quat((0, 0, 1), f["yaw"])
        body = wb.add_body(name=f"furn_{k}", pos=[f["x"], f["y"], 0], quat=list(q))
        n = f"furn_{k}"
        if f["kind"] == "chair":                                  # 4 thin black legs, seat, back
            for i, (lx, ly) in enumerate(((0.2, 0.2), (0.2, -0.2), (-0.2, 0.2), (-0.2, -0.2))):
                g = body.add_geom(name=f"{n}_leg{i}", type=G.mjGEOM_CAPSULE, fromto=[lx, ly, 0.01, lx * 0.9, ly * 0.9, 0.45],
                                  size=[0.011, 0, 0])
                g.material = black; g.contype = g.conaffinity = 0
            _box(body, f"{n}_seat", (0, 0, 0.47), (0.23, 0.23, 0.03), black)
            _box(body, f"{n}_back", (-0.22, 0, 0.75), (0.02, 0.2, 0.17), black)
        elif f["kind"] == "table":                                # round top on a pedestal with a cross base
            g = body.add_geom(name=f"{n}_top", type=G.mjGEOM_CYLINDER, pos=[0, 0, 0.72], size=[0.5, 0.015])
            g.material = cab; g.contype = g.conaffinity = 0
            g = body.add_geom(name=f"{n}_post", type=G.mjGEOM_CYLINDER, pos=[0, 0, 0.36], size=[0.04, 0.36])
            g.material = grey; g.contype = g.conaffinity = 0
            _box(body, f"{n}_base0", (0, 0, 0.02), (0.3, 0.03, 0.02), grey)
            _box(body, f"{n}_base1", (0, 0, 0.02), (0.03, 0.3, 0.02), grey)
        else:                                                     # white cabinet on a dark plinth
            _box(body, f"{n}_body", (0, 0, 0.4), (0.4, 0.23, 0.36), cab)
            _box(body, f"{n}_plinth", (0, 0, 0.02), (0.39, 0.22, 0.02), black)


def add_contact_shadows(spec, cfg, layout):
    """Darker floor at the base of boxes, room walls and obstacle sheets (soft ambient shadows,
    as in the robot frames). Labelled as floor (names start with decal_)."""
    cs = cfg["floor"].get("contact_shadow")
    if not cs:
        return
    wb = spec.worldbody
    bounds = arena_bounds(cfg)
    rng = np.random.default_rng(layout.get("sticker_seed", 0) + 7)
    for i, b in enumerate(layout["boxes"]):
        n = (math.cos(b["face"]), math.sin(b["face"]))
        cx, cy = b["pos"][0] + n[0] * b["half"][2], b["pos"][1] + n[1] * b["half"][2]
        _contact_strip(wb, f"decal_cs_box_{i}", cx, cy, b["face"], 2 * b["half"][0],
                       _u(rng, cs["width"]), _u(rng, cs["alpha"]), bounds)
    xn, xp, yn, yp = bounds
    d = layout["room"]
    x0, x1, y0, y1 = xn - d["west"], xp + d["east"], yn - d["south"], yp + d["north"]
    for s, (cx, cy, length, face) in {"north": ((x0 + x1) / 2, y1, x1 - x0, -math.pi / 2),
                                       "south": ((x0 + x1) / 2, y0, x1 - x0, math.pi / 2),
                                       "west": (x0, (y0 + y1) / 2, y1 - y0, 0.0),
                                       "east": (x1, (y0 + y1) / 2, y1 - y0, math.pi)}.items():
        _contact_strip(wb, f"decal_cs_room_{s}", cx, cy, face, length,
                       _u(rng, cs["width"]), _u(rng, cs["alpha"]), bounds)
    for j, p in enumerate(layout["panes"]):          # thin shadow on both sides of each sheet's base
        for side, f in (("f", p["face"]), ("b", p["face"] + math.pi)):
            _contact_strip(wb, f"decal_cs_pane_{j}{side}", p["x"], p["y"], f, p["paper_w"],
                           0.4 * _u(rng, cs["width"]), _u(rng, cs["alpha"]), bounds)


def add_walls(spec, cfg, layout, mats=None):
    """Room walls (painted, skirting) on all four sides at the layout's distances, ceiling,
    and the box rows on the sides of type 'boxes'. Walls sit OUTSIDE the floor area."""
    mats = mats or _Mats(spec)
    wb = spec.worldbody
    xn, xp, yn, yp = arena_bounds(cfg)
    rw = cfg["walls"]["room"]
    d = layout["room"]
    x0, x1, y0, y1 = xn - d["west"], xp + d["east"], yn - d["south"], yp + d["north"]
    H, band = rw["height"], rw["band_height"]
    band_tex = mats.tex("room_band_tex", rw["texture"])
    upper = mats.mat("room_upper", rgba=(*(np.array(rw["upper_rgb"]) / 255), 1))
    walls = {"north": ((x0 + x1) / 2, y1 + 0.01, (x1 - x0) / 2, -math.pi / 2),
             "south": ((x0 + x1) / 2, y0 - 0.01, (x1 - x0) / 2, math.pi / 2),
             "west": (x0 - 0.01, (y0 + y1) / 2, (y1 - y0) / 2, 0.0),
             "east": (x1 + 0.01, (y0 + y1) / 2, (y1 - y0) / 2, math.pi)}
    for s, (cx, cy, half, face) in walls.items():
        q = face_quat(face)
        m = mats.mat(f"room_band_{s}", band_tex, repeat=(2 * half / rw["tile_width"], 1))
        _box(wb, f"room_{s}_band", (cx, cy, band / 2), (half, band / 2, 0.01), m, quat=q)
        _box(wb, f"room_{s}_upper", (cx, cy, band + (H - band) / 2), (half, (H - band) / 2, 0.01), upper, quat=q)
    ceil = mats.mat("ceiling", rgba=(0.78, 0.78, 0.76, 1))
    _box(wb, "ceiling", ((x0 + x1) / 2, (y0 + y1) / 2, H + 0.01), ((x1 - x0) / 2, (y1 - y0) / 2, 0.01), ceil)
    panel = mats.mat("panel", rgba=(1, 1, 1, 1), emission=1.0)
    k = 0
    for x in np.arange(x0 + 0.8, x1 - 0.3, 1.5):
        for y in np.arange(y0 + 0.8, y1 - 0.3, 1.8):
            _box(wb, f"panel_{k}", (x, y, H - 0.002), (0.3, 0.3, 0.002), panel)
            k += 1

    bc = cfg["walls"]["box"]
    for b in layout["boxes"]:
        if b["tex"] == "long":
            lc = cfg["walls"]["long_box"]
            t = mats.tex("box_long_tex", lc["texture"])
            rep = round(b["along"] / (b["h"] * 2.06) * 4) / 4 or 0.25   # texture aspect is about 2.06
            m = mats.mat(f"box_long_{rep}", t, repeat=(rep, 1))
        else:
            t = mats.tex(f"box_{b['tex']}_tex", bc["textures"][b["tex"]])
            m = mats.mat(f"box_{b['tex']}", t)
        _box(wb, b["name"], b["pos"], b["half"], m, quat=face_quat(b["face"]))


_PAPER_LEVEL = {}


def _paper_level(rel):
    """Paper white of a picture texture (95th percentile, 0..1). A real cutout's paper is a little grey;
    its sheet gets the same tone so the picture box does not show as a lighter or darker rectangle."""
    if rel not in _PAPER_LEVEL:
        from PIL import Image
        a = np.asarray(Image.open(REPO_ROOT / rel).convert("L"), np.float32) / 255
        _PAPER_LEVEL[rel] = float(np.percentile(a, 95))
    return _PAPER_LEVEL[rel]


TAPE_BROWN = (0.62, 0.47, 0.30, 1.0)
TAPE_CLEAR = (0.90, 0.90, 0.86, 0.35)        # see-through, slightly grey


def add_panes(spec, cfg, layout, mats=None):
    """One body per obstacle sheet. Body frame: origin at the middle of the paper's BOTTOM edge
    (so pitch leans the sheet about the edge on the floor), local x along the width, local y up
    the sheet, local z out of the printed face.

    Geoms per sheet j (all named pane_<j>_*, so all are labelled as part of sheet j):
      pane_<j>_paper                    white box, the sheet
      pane_<j>_image_<class>_front      textured box on the +z face, placed off-centre by the margins
      pane_<j>_image_<class>_back       same picture on the -z face, turned 180 deg about local y
                                        so it reads un-mirrored from behind
      pane_<j>_brace                    optional cardboard strip taped behind the sheet
      pane_<j>_backing                  optional cardboard sheet behind the paper, its edges showing (often
                                        on one side only); then a second paper layer, pane_<j>_paperback,
                                        sits behind it and carries the back picture
      pane_<j>_tape_<k>                 tape: across the bottom edge (foot) or a piece over an edge
    The part of a foot tape lying on the floor is a floor mark (decal_pane_<j>_foot).
    """
    mats = mats or _Mats(spec)
    pc = cfg["panes"]
    brace = mats.mat("brace", rgba=(0.55, 0.43, 0.30, 1))
    bounds = arena_bounds(cfg)
    th = pc["thickness"] / 2
    it, off = pc["image_thickness"] / 2, th + pc["image_thickness"] / 2 - 0.0002
    for j, p in enumerate(layout["panes"]):
        rel = p.get("texture") or pc["classes"][p["cls"]]["texture"]
        key = Path(rel).stem
        t = mats.tex(f"pic_tex_{key}", rel)
        pic = mats.mat(f"pic_{key}", t)
        lvl = 0.97 if rel == pc["classes"][p["cls"]]["texture"] else min(0.97, _paper_level(rel))
        paper = mats.mat(f"paper_{round(lvl * 100)}", rgba=(lvl, lvl, lvl, 1))
        q = qmul(qmul(face_quat(p["face"]), axis_quat((1, 0, 0), -p["pitch"])), axis_quat((0, 0, 1), p["roll"]))
        body = spec.worldbody.add_body(name=f"pane_{j}", pos=[p["x"], p["y"], p["base"]], quat=list(q))
        ph, pw, ih, iw, mb = p["paper_h"], p["paper_w"], p["img_h"], p["img_w"], p["margin_bottom"]
        ix = p.get("img_x", 0.0)
        geoms = [_box(body, f"pane_{j}_paper", (0, ph / 2, 0), (pw / 2, ph / 2, th), paper)]
        geoms.append(_box(body, f"pane_{j}_image_{p['cls']}_front", (ix, mb + ih / 2, off), (iw / 2, ih / 2, it), pic))
        bk = p.get("backing")
        zb = -th                                                 # back face of the layers so far
        if bk:
            bt = 0.0015                                          # cardboard half-thickness
            x0, x1 = -pw / 2 - bk["l"], pw / 2 + bk["r"]
            y0, y1 = max(0.0, -bk["b"]), ph + bk["t"]
            geoms.append(_box(body, f"pane_{j}_backing", ((x0 + x1) / 2, (y0 + y1) / 2, zb - 0.0002 - bt),
                              ((x1 - x0) / 2, (y1 - y0) / 2, bt), rgba=(*bk["rgb"], 1)))
            zb -= 0.0002 + 2 * bt
            # the picture still shows from behind (team): a second printed sheet behind the cardboard
            geoms.append(_box(body, f"pane_{j}_paperback", (0, ph / 2, zb - th), (pw / 2, ph / 2, th), paper))
            zb -= 2 * th
        geoms.append(_box(body, f"pane_{j}_image_{p['cls']}_back", (ix, mb + ih / 2, zb - it + 0.0002),
                          (iw / 2, ih / 2, it), pic, quat=(0, 0, 1, 0)))
        if p["brace"]:
            geoms.append(_box(body, f"pane_{j}_brace", (pw * 0.3, ph * 0.4, -th - 0.004), (0.02, ph * 0.4, 0.003),
                              brace))
        tz = off + it + 0.0003                                   # tape lies on the front face
        for k, tp in enumerate(p.get("tapes", [])):
            rgba = TAPE_BROWN if tp["brown"] else TAPE_CLEAR
            if tp["kind"] == "foot":
                geoms.append(_box(body, f"pane_{j}_tape_{k}", (tp["x"], tp["h"] / 2, tz), (tp["w"] / 2, tp["h"] / 2, 0.0002),
                                  rgba=rgba))
                n = (math.cos(p["face"]), math.sin(p["face"]))
                tx = (-n[1], n[0])
                cx = p["x"] + tx[0] * tp["x"] + n[0] * tp["floor"] / 2
                cy = p["y"] + tx[1] * tp["x"] + n[1] * tp["floor"] / 2
                _box(spec.worldbody, f"decal_pane_{j}_foot", (cx, cy, _decal_z(cx, cy, bounds, 6)),
                     (tp["w"] / 2, tp["floor"] / 2, 0.0001), quat=axis_quat((0, 0, 1), p["face"] + math.pi / 2),
                     rgba=rgba)
            elif tp["kind"] == "top":                            # over the top edge
                x = (tp["pos"] - 0.5) * pw
                geoms.append(_box(body, f"pane_{j}_tape_{k}", (x, ph - tp["len"] / 2 + 0.004, tz),
                                  (tp["w"] / 2, tp["len"] / 2, 0.0002), rgba=rgba))
            else:                                                # over a side edge
                sx = -1 if tp["kind"] == "left" else 1
                geoms.append(_box(body, f"pane_{j}_tape_{k}", (sx * (pw / 2 - tp["len"] / 2 + 0.004), tp["pos"] * ph, tz),
                                  (tp["len"] / 2, tp["w"] / 2, 0.0002), rgba=rgba))
        for g in geoms:
            g.group = PANE_GROUP          # lets the labeller render the scene without the sheets


def add_robot_camera(spec, cfg, mats=None):
    """Mocap body 'robot' carrying the camera at the lens height; mocap body 'sensor' at the
    ultrasonic servo pivot carrying the sensor plate (seen at the bottom of the image)."""
    mats = mats or _Mats(spec)
    cam = cfg["camera"]
    rb = spec.worldbody.add_body(name="robot", mocap=True, pos=[-1.0, 0, 0])
    rb.add_camera(name=cam["name"], pos=[0, 0, cam["height"]], xyaxes=[0, -1, 0, 0, 0, 1], fovy=cam["fovy_deg"])
    us = cfg["robot"]["ultrasonic"]
    sb = spec.worldbody.add_body(name="sensor", mocap=True, pos=[-1.0, 0, 0])
    m = mats.mat("sensor", rgba=(0.10, 0.10, 0.11, 1))
    _box(sb, "ultrasonic", (us["radius"], 0, us.get("visual_centre_z", us["height"])), (0.0025, 0.0125, 0.01), m)


def _lights(spec, cfg, layout):
    s = spec
    amb = layout["ambient"]
    s.visual.headlight.ambient = [amb, amb, amb]
    s.visual.headlight.diffuse = [0, 0, 0]
    s.visual.headlight.specular = [0, 0, 0]
    s.visual.quality.shadowsize = 0
    s.visual.map.znear = 0.002                      # the sensor is only ~7 cm from the lens
    dif = cfg.get("render", {}).get("light_diffuse", 0.012)
    for x in (-1.5, 0.0, 1.5):
        for y in (-0.8, 0.8):
            s.worldbody.add_light(pos=[x, y, cfg["walls"]["room"]["height"] - 0.05], dir=[0, 0, -1],
                                  diffuse=[dif] * 3, specular=[0.02] * 3, castshadow=False)


# ---------------------------------------------------------------- public API

@dataclass
class Scene:
    model: mujoco.MjModel
    data: mujoco.MjData
    spec: mujoco.MjSpec
    layout: dict
    labels: dict = field(default_factory=dict)      # geom id -> label (geom_classes)


def build_scene(cfg, rng=None, layout=None, offscreen=(640, 480)):
    """Draw a layout (unless given) and compile it. Returns a Scene."""
    rng = rng if rng is not None else np.random.default_rng()
    layout = layout or sample_layout(cfg, rng)
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth, spec.visual.global_.offheight = offscreen
    mats = _Mats(spec)
    _lights(spec, cfg, layout)
    add_floor(spec, cfg, layout, mats)
    add_walls(spec, cfg, layout, mats)
    add_room_extras(spec, cfg, layout, mats)
    add_panes(spec, cfg, layout, mats)
    add_contact_shadows(spec, cfg, layout)
    add_robot_camera(spec, cfg, mats)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return Scene(model, data, spec, layout, geom_classes(model))


def build_arena(cfg, rng=None):
    """Build one random scene. Returns (model, data, spec)."""
    sc = build_scene(cfg, rng)
    return sc.model, sc.data, sc.spec


def set_robot_pose(model, data, cfg, x, y, yaw, tilt_deg=0.0, roll_deg=0.0, sensor_yaw=0.0):
    """Place the robot (camera at its origin) at (x, y) facing `yaw` (rad, 0 = +x).
    tilt_deg > 0 pitches the camera down, roll_deg > 0 rolls it right; sensor_yaw (rad) turns
    the ultrasonic about its servo pivot, relative to the robot."""
    rid = model.body("robot").mocapid[0]
    data.mocap_pos[rid] = [x, y, 0.0]
    q = qmul(qmul(axis_quat((0, 0, 1), yaw), axis_quat((0, 1, 0), math.radians(tilt_deg))),
             axis_quat((1, 0, 0), math.radians(roll_deg)))
    data.mocap_quat[rid] = q
    r = cfg["robot"]
    ahead = r["ultrasonic"]["pivot_x"] - r["camera_x"]                # pivot ahead of the lens
    sid = model.body("sensor").mocapid[0]
    data.mocap_pos[sid] = [x + ahead * math.cos(yaw), y + ahead * math.sin(yaw), 0.0]
    data.mocap_quat[sid] = axis_quat((0, 0, 1), yaw + sensor_yaw)
    mujoco.mj_forward(model, data)


def geom_classes(model):
    """Return {geom_id: label} from geom names.

    Labels: 'floor', 'carpet', 'wall', 'box', 'paper', 'human', 'car', 'building', 'sensor'.
    """
    out = {}
    for g in range(model.ngeom):
        n = model.geom(g).name
        if n.startswith(("floor_", "decal_")):
            lab = "floor"
        elif n == "carpet":
            lab = "carpet"
        elif n.startswith(("room_", "ceiling", "panel_")):
            lab = "wall"
        elif n.startswith("box_"):
            lab = "box"
        elif n.startswith("pane_") and "_image_" in n:
            lab = n.split("_image_")[1].split("_")[0]
        elif n.startswith("pane_"):
            lab = "paper"
        elif n == "ultrasonic":
            lab = "sensor"
        else:
            lab = "other"
        out[g] = lab
    return out


def pane_of_geom(model):
    """Array geom id -> obstacle sheet index j (or -1)."""
    a = np.full(model.ngeom, -1, np.int32)
    for g in range(model.ngeom):
        n = model.geom(g).name
        if n.startswith("pane_"):
            a[g] = int(n.split("_")[1])
    return a


class RobotCamera:
    """Offscreen renders from the robot camera: RGB (with the out-of-focus sensor blurred),
    segmentation (geom id per pixel, -1 = nothing) and depth (metres along the optical axis).
    render_static() gives segmentation and depth with the obstacle sheets hidden (static scene)."""

    def __init__(self, model, cfg, width=None, height=None):
        cam = cfg["camera"]
        self.w = width or cam["render_width"]
        self.h = height or cam["render_height"]
        self.name = cam["name"]
        self.model = model
        self.r = mujoco.Renderer(model, self.h, self.w)
        self.sensor_id = model.geom("ultrasonic").id

    def render(self, data, blur_sensor=True):
        from PIL import Image, ImageFilter
        r = self.r
        r.update_scene(data, camera=self.name)
        rgb = r.render().copy()
        r.enable_segmentation_rendering()
        r.update_scene(data, camera=self.name)
        seg = r.render()[..., 0].copy()
        r.disable_segmentation_rendering()
        r.enable_depth_rendering()
        r.update_scene(data, camera=self.name)
        depth = r.render().copy()
        r.disable_depth_rendering()
        if blur_sensor:
            mask = seg == self.sensor_id
            if mask.any():
                rad = self.w / 40
                img = Image.fromarray(rgb)
                soft = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(3)) \
                    .filter(ImageFilter.GaussianBlur(rad))
                soft = np.clip(np.asarray(soft, np.float32) * 2 / 255, 0, 1)[..., None]
                blurred = np.asarray(img.filter(ImageFilter.GaussianBlur(rad)), np.float32)
                rgb = (rgb * (1 - soft) + blurred * soft).astype(np.uint8)
        return rgb, seg, depth

    def render_static(self, data):
        """Segmentation and depth of the scene without the obstacle sheets (walls, boxes, floor only)."""
        opt = mujoco.MjvOption()
        opt.geomgroup[PANE_GROUP] = 0
        r = self.r
        r.enable_segmentation_rendering()
        r.update_scene(data, camera=self.name, scene_option=opt)
        seg = r.render()[..., 0].copy()
        r.disable_segmentation_rendering()
        r.enable_depth_rendering()
        r.update_scene(data, camera=self.name, scene_option=opt)
        depth = r.render().copy()
        r.disable_depth_rendering()
        return seg, depth

    def close(self):
        self.r.close()
