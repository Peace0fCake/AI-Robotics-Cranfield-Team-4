#!/usr/bin/env python3
"""Watch the floor / obstacle network + its saliency LIVE during manual dry runs. Runs on the LAPTOP.

On the car, drive by hand as usual (the bridge serves the raw camera frame at :8080/raw.png):
    python3 car_drive_collect.py --out=~/car_dataset_raw1 --raw-view       # terminal 1 (drive / record)
    python3 seg_live.py models/seg_<time>                                  # terminal 2 (this window)
    python3 seg_live.py models/seg_<time> --pi http://10.42.0.1:8080       # other Pi address
Offline, on saved frames (writes a sheet next to the model):
    python3 seg_live.py models/seg_<time> --images ~/car_dataset_raw1/session_*/color/frame_0001*.jpg

Window, left to right:
  1. FLOOR / OBSTACLE: green = floor, red = obstacle (P(obstacle) > --p). The outline is the robot's
     29 x 20 cm safety box (26 x 17 robot + 1.5 cm each side, footprint.py) swept straight ahead,
     with 60/80/100 cm lines; "gap" = free floor between the front of the box and the first obstacle
     in it (white = clear, yellow = obstacle ahead, red = closer than --stop-cm)
  2. SALIENCY (Grad-CAM): which image areas make the network say "obstacle in my corridor".
     Only areas above --threshold (fraction of the strongest response) are coloured.
  3. P(obstacle) heat map as the network outputs it (before the 0.5 cut)
  4. DIJKSTRA PLANNER (dijkstra_planner.py, --no-planner to hide): the network map corrected and
     projected top-down (green floor, red obstacle, dark = unseen/hidden), the cheapest safe path for
     the 29 x 20 cm box (yellow, also drawn on panel 1) and the steering it gives (+ = left)
Keys: q / Esc quit, s save the current raw frame to --save-dir, space pause.
"""
import argparse, glob, os, time, urllib.request

import cv2
import numpy as np
import torch
import torch.nn.functional as F

import saliency as sal
from footprint import Footprint
from seg_model import load
from dijkstra_planner import DijkstraPlanner
from path_planner import render_grid_overlay

PANEL_W = 400            # width of each panel in the window (px)

FP = Footprint()         # the robot's 29 x 20 cm safety box, projected into the camera view
FAR_CM = 100.0           # how far ahead the box corridor is drawn / checked


def corridor_mask(h, w):
    """Cells the robot's 29 x 20 cm box sweeps driving straight on, up to FAR_CM (visible part)."""
    m = FP.corridor_mask(w, h, FAR_CM).astype(np.float32)
    if m.sum() == 0:                       # tiny map: at least the lower-middle cells
        m[int(h * 0.7):int(h * 0.88), w // 3:w - w // 3] = 1
    return m


def analyse(model, frame, layer):
    """-> P(obstacle) at input size, Grad-CAM map for 'obstacle in corridor', corridor score."""
    w, h = model.w, model.h
    x = torch.from_numpy(cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
                         .astype(np.float32).transpose(2, 0, 1)[None] / 255.0)
    # Grad-CAM: keep the chosen trunk block's activations, backpropagate the mean obstacle score
    # inside the corridor, weight each channel by its average gradient -> where the evidence is
    acts = {}
    hook = model.features[layer].register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    model.zero_grad()
    logit = model(x)                                             # 1x1xh4xw4
    hook.remove()
    a = acts["a"]
    a.retain_grad()
    cm = torch.from_numpy(corridor_mask(*logit.shape[2:]))
    target = (logit[0, 0] * cm).sum() / cm.sum()
    target.backward()
    wts = a.grad.mean(dim=(2, 3), keepdim=True)
    cam = np.maximum((wts * a).sum(1)[0].detach().numpy(), 0)
    prob = torch.sigmoid(F.interpolate(logit.detach(), size=(h, w), mode="bilinear", align_corners=False))[0, 0].numpy()
    p_corr = float((torch.sigmoid(logit.detach()[0, 0]) * cm).sum() / cm.sum())
    return prob, cam, p_corr


def panels(frame, prob, cam, p_corr, p_cut, fps=None, stop_cm=10.0, planner=None):
    """The window image: floor/obstacle + safety box (+ path) | saliency | P map (| Dijkstra grid)."""
    ph = int(round(PANEL_W * frame.shape[0] / frame.shape[1]))
    img = cv2.resize(frame, (PANEL_W, ph), interpolation=cv2.INTER_AREA)
    pr = cv2.resize(prob, (PANEL_W, ph), interpolation=cv2.INTER_LINEAR)
    obst = pr > p_cut
    seg = img.copy()
    seg[~obst] = (0.6 * seg[~obst] + 0.4 * np.array([0, 170, 0])).astype(np.uint8)
    seg[obst] = (0.5 * seg[obst] + 0.5 * np.array([0, 0, 230])).astype(np.uint8)
    gap = FP.clear_distance(obst, FAR_CM)
    FP.draw(seg, FAR_CM, gap, stop_cm)
    plan = planner.plan(prob) if planner is not None else None
    if plan is not None:
        planner.draw_path(seg, plan)
    heat, alpha = sal.colour_heat(cam, img.shape, sal.robust_max(cam))
    s_img = sal.blend(img, heat, alpha)
    pmap = cv2.applyColorMap((pr * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    g = gap[0]
    lab = ("gap %.0f cm%s" % (g, "  STOP" if g < stop_cm else "") if g is not None else
           "box path clear to %.0f cm" % FAR_CM) + ("   %.1f fps" % fps if fps else "")
    sal.label(seg, ["FLOOR (green) / OBSTACLE (red)", lab])
    sal.label(s_img, ["SALIENCY: why 'obstacle in my path'", "threshold %.2f  P %.0f%%" % (sal.THRESHOLD, 100 * p_corr)])
    sal.label(pmap, ["P(obstacle) per pixel"])
    gap = np.full((ph, 4, 3), 255, np.uint8)
    out = [seg, gap, s_img, gap, pmap]
    if plan is not None:
        gp = render_grid_overlay(plan, target_height=ph, cell_px=max(3, ph // 45), active_steer=plan.steer_deg)
        gp = cv2.resize(gp, (int(gp.shape[1] * ph / gp.shape[0]), ph))
        out += [gap, gp]
    return np.hstack(out)


def fetch(url, timeout=2.0):
    """One image from the Pi's live view (e.g. http://adeept6.local:8080/raw.png)."""
    with urllib.request.urlopen(url, timeout=timeout) as r:
        buf = np.frombuffer(r.read(), np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("model_dir")
    ap.add_argument("--pi", default="http://adeept6.local:8080", help="bridge live-view address")
    ap.add_argument("--images", nargs="*", help="offline: image files / globs instead of the live Pi")
    ap.add_argument("--threshold", type=float, default=0.45, help="saliency: hide areas below this fraction of the max")
    ap.add_argument("--p", type=float, default=0.5, help="P(obstacle) above this = obstacle")
    ap.add_argument("--layer", type=int, default=6, help="trunk block for Grad-CAM (6 = stride 8, 13 = stride 16)")
    ap.add_argument("--stop-cm", type=float, default=10.0, help="gap in front of the box shown as STOP")
    ap.add_argument("--no-planner", action="store_true", help="hide the Dijkstra planner panel")
    ap.add_argument("--save-dir", default="~/seg_live_saved")
    a = ap.parse_args()
    sal.THRESHOLD = float(np.clip(a.threshold, 0.0, 0.95))
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    model, meta = load(a.model_dir)
    planner = None if a.no_planner else DijkstraPlanner()
    if meta.get("view") != "raw":
        print("WARNING: this model was not trained on --raw-view frames")

    if a.images:
        files = [f for pat in a.images for f in sorted(glob.glob(os.path.expanduser(pat)))]
        rows = []
        for f in files[:40]:
            img = cv2.imread(f)
            if img is None:
                continue
            prob, cam, pc = analyse(model, img, a.layer)
            if planner is not None:
                planner.prev = None                      # separate images: no memory between them
            rows.append(panels(img, prob, cam, pc, a.p, stop_cm=a.stop_cm, planner=planner))
        if not rows:
            raise SystemExit("no images")
        out = os.path.join(a.model_dir, "seg_saliency_images.jpg")
        cv2.imwrite(out, np.vstack([np.vstack([r, np.full((4, r.shape[1], 3), 255, np.uint8)]) for r in rows]))
        print("wrote %s (%d images)" % (out, len(rows)))
        return

    url = a.pi.rstrip("/") + "/raw.png"
    save_dir = os.path.expanduser(a.save_dir)
    print("reading %s - drive the car by hand; q quits, s saves the frame, space pauses" % url)
    fps, t_last, paused, frame, errs = 0.0, time.time(), False, None, 0
    while True:
        if not paused:
            try:
                frame = fetch(url)
                errs = 0
            except Exception as e:
                errs += 1
                if errs in (1, 10) or errs % 50 == 0:
                    print("no frame from %s (%s) - is the bridge running with its live view?" % (url, e))
                time.sleep(0.3)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                continue
            if frame is None:
                continue
            prob, cam, pc = analyse(model, frame, a.layer)
            now = time.time()
            fps = 0.8 * fps + 0.2 / max(1e-3, now - t_last)
            t_last = now
            cv2.imshow("floor / obstacle network (q quits)", panels(frame, prob, cam, pc, a.p, fps, a.stop_cm, planner))
        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord(" "):
            paused = not paused
        if k == ord("s") and frame is not None:
            os.makedirs(save_dir, exist_ok=True)
            f = os.path.join(save_dir, "raw_%s.png" % time.strftime("%H%M%S"))
            cv2.imwrite(f, frame)
            print("saved %s" % f)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
