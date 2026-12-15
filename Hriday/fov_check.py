#!/usr/bin/env python3
"""Choose the camera's field of view with the mouse. Runs on the PI; needs no Pico, never moves the car.

    python3 -u fov_check.py            # WHOLE sensor + region picker   -> http://adeept6.local:8080
    python3 -u fov_check.py --lines    # old view: current mode with 10% reference lines
    python3 -u fov_check.py --lines --full-fov

Region picker page:
  * shows everything the Camera Module 3 can see (whole sensor, 16:9)
  * yellow  = what the camera gives now (and what all trained models were trained on)
    magenta = the part of that the network actually looks at (bottom half)
    green   = the whole sensor cut to 4:3 (the --full-fov option)
  * drag a box (white) over the part you want; with "keep 4:3" on it stays the shape the pipeline
    uses (320x240). The page shows its angles and, if you type the lens height, where the floor
    starts. "Use this region" saves it to ~/fov_select.json on the Pi.
"""
import argparse, json, math, os, time

import cv2
import numpy as np

from avoid_bridge import Stream, default_args
from collect_bridge import Camera

SENSOR = (4608, 2592)              # IMX708 active pixels
HFOV, VFOV = 66.0, 41.0            # Camera Module 3 (standard lens), whole sensor
SAVE = os.path.expanduser("~/fov_select.json")

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Camera FOV picker</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
 body{background:#111;color:#ddd;font:15px sans-serif;margin:12px}
 #wrap{position:relative;display:inline-block;max-width:100%%}
 #img{display:block;width:960px;max-width:100%%;user-select:none}
 #cv{position:absolute;left:0;top:0;width:100%%;height:100%%;cursor:crosshair}
 .k{display:inline-block;width:12px;height:12px;margin:0 4px 0 12px;vertical-align:middle}
 button{font:15px sans-serif;padding:6px 14px;margin:6px 6px 0 0;cursor:pointer}
 #info{margin-top:8px;line-height:1.5;white-space:pre-wrap;font-family:monospace}
 input[type=number]{width:60px}
</style></head><body>
<div>Drag a box over the part of the view you want.
<span class="k" style="background:#ff0"></span>current view (models trained on this)
<span class="k" style="background:#f0f"></span>what the network sees
<span class="k" style="background:#0f0"></span>whole sensor 4:3 (--full-fov)</div>
<div id="wrap"><img id="img" src="/stream"><canvas id="cv"></canvas></div>
<div>
 <label><input type="checkbox" id="lock" checked> keep 4:3 (320x240 shape)</label>
 &nbsp; lens height above floor <input type="number" id="hcm" value="8" step="0.5"> cm
 &nbsp; camera tilt down <input type="number" id="tilt" value="0" step="1"> °<br>
 <button onclick="save()">Use this region</button>
 <button onclick="preset(CUR)">select current view</button>
 <button onclick="preset(FULL43)">select whole sensor 4:3</button>
 <a href="/raw.png" style="color:#6cf;margin-left:10px">save raw frame</a>
</div>
<div id="info"></div>
<script>
const HF=%(hf)s, VF=%(vf)s;
const CUR=[0.25,1/6,0.75,5/6], NET=[0.25,0.5,0.75,5/6], FULL43=[0.125,0,0.875,1];
let sel=%(sel)s, drag=null;
const cv=document.getElementById('cv'), img=document.getElementById('img'), ctx=cv.getContext('2d');
function size(){cv.width=img.clientWidth; cv.height=img.clientHeight; draw();}
img.onload=size; window.onresize=size; setInterval(size,1000);
function rect(r,col,dash){ctx.setLineDash(dash||[]);ctx.strokeStyle=col;ctx.lineWidth=2;
 ctx.strokeRect(r[0]*cv.width,r[1]*cv.height,(r[2]-r[0])*cv.width,(r[3]-r[1])*cv.height);}
function draw(){ctx.clearRect(0,0,cv.width,cv.height);
 rect(FULL43,'#0f0',[6,4]); rect(CUR,'#ff0',[6,4]); rect(NET,'#f0f',[3,3]);
 if(sel){ctx.fillStyle='rgba(255,255,255,0.12)';
  ctx.fillRect(sel[0]*cv.width,sel[1]*cv.height,(sel[2]-sel[0])*cv.width,(sel[3]-sel[1])*cv.height);
  rect(sel,'#fff');}
 info();}
function ang(u,f){return Math.atan((u-0.5)*2*Math.tan(f/2*Math.PI/180))*180/Math.PI;}
function info(){const el=document.getElementById('info'); if(!sel){el.textContent='';return;}
 const h=parseFloat(document.getElementById('hcm').value)||0, t=parseFloat(document.getElementById('tilt').value)||0;
 const l=ang(sel[0],HF), r=ang(sel[2],HF), top=-ang(sel[1],VF), bot=-ang(sel[3],VF);
 const down=-(bot)+t;                        // degrees the bottom edge looks below horizontal
 let floor = down>0.5 ? (h/Math.tan(down*Math.PI/180)) : Infinity;
 const W=%(sw)s, H=%(sh)s;
 el.textContent='selected: x '+sel[0].toFixed(3)+'-'+sel[2].toFixed(3)+'  y '+sel[1].toFixed(3)+'-'+sel[3].toFixed(3)+
  '   ('+Math.round((sel[2]-sel[0])*W)+'x'+Math.round((sel[3]-sel[1])*H)+' sensor px)\\n'+
  'horizontal view '+(r-l).toFixed(1)+'°   vertical view '+(top-bot).toFixed(1)+'°\\n'+
  'bottom edge looks '+down.toFixed(1)+'° down  ->  floor visible from '+
  (isFinite(floor)? (floor/h).toFixed(1)+' x lens height = '+floor.toFixed(0)+' cm ahead of the lens':'never (looks up)')+
  (t?'':'   (camera assumed level)');}
function pos(e){const b=cv.getBoundingClientRect(); const p=e.touches?e.touches[0]:e;
 return [Math.min(1,Math.max(0,(p.clientX-b.left)/b.width)),Math.min(1,Math.max(0,(p.clientY-b.top)/b.height))];}
function fix(a,b){let x0=Math.min(a[0],b[0]),x1=Math.max(a[0],b[0]),y0=Math.min(a[1],b[1]),y1=Math.max(a[1],b[1]);
 if(document.getElementById('lock').checked){             // 4:3 in real pixels: w/h = 4/3 * (H/W)
  const k=(4/3)*(%(sh)s/%(sw)s); let w=x1-x0,h=y1-y0;
  if(w>h*k){h=w/k;} else {w=h*k;}
  if(b[0]<a[0])x0=a[0]-w; else x0=a[0]; x1=x0+w; if(b[1]<a[1])y0=a[1]-h; else y0=a[1]; y1=y0+h;
  const dx=Math.max(0,-x0)-Math.max(0,x1-1), dy=Math.max(0,-y0)-Math.max(0,y1-1);
  x0+=dx;x1+=dx;y0+=dy;y1+=dy; x0=Math.max(0,x0);y0=Math.max(0,y0);x1=Math.min(1,x1);y1=Math.min(1,y1);}
 return [x0,y0,x1,y1];}
cv.onmousedown=e=>{drag=pos(e);}; cv.onmousemove=e=>{if(drag){sel=fix(drag,pos(e));draw();}};
window.onmouseup=()=>{drag=null;};
cv.ontouchstart=e=>{drag=pos(e);e.preventDefault();}; cv.ontouchmove=e=>{if(drag){sel=fix(drag,pos(e));draw();}e.preventDefault();};
cv.ontouchend=()=>{drag=null;};
document.getElementById('hcm').oninput=info; document.getElementById('tilt').oninput=info;
function preset(r){sel=r.slice();draw();}
function save(){if(!sel){alert('drag a box first');return;}
 const h=document.getElementById('hcm').value, t=document.getElementById('tilt').value;
 fetch('/select?x0='+sel[0]+'&y0='+sel[1]+'&x1='+sel[2]+'&y1='+sel[3]+'&h='+h+'&tilt='+t)
  .then(r=>r.json()).then(j=>{alert(j.error?('error: '+j.error):('saved to '+j.file+'\\nsensor crop '+j.scaler_crop));});}
</script></body></html>"""


def lines_overlay(frame, mode, roi_top):
    img = frame.copy()
    h, w = img.shape[:2]
    for i in range(1, 10):
        y = int(h * i / 10)
        for x in range(0, w, 12):
            cv2.line(img, (x, y), (x + 6, y), (200, 200, 200), 1)
        cv2.putText(img, "%d%%" % (100 - 10 * i), (w - 34, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                    (255, 255, 255), 1)
    cv2.line(img, (w // 2, 0), (w // 2, h), (0, 255, 255), 1)
    y_roi = int(h * roi_top)
    cv2.line(img, (0, y_roi), (w, y_roi), (0, 255, 0), 1)
    cv2.line(img, (0, h // 2), (w, h // 2), (255, 0, 255), 1)
    rh = h - y_roi
    cv2.rectangle(img, (w // 2 - w // 8, y_roi + int(rh * 0.85)), (w // 2 + w // 8, h - 2), (255, 255, 0), 1)
    cv2.rectangle(img, (0, h - 2), (w - 1, h - 1), (0, 0, 255), -1)
    cv2.putText(img, mode, (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", action="store_true", help="reference-line view instead of the region picker")
    ap.add_argument("--full-fov", action="store_true", help="(--lines) use the whole sensor")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--lens", type=float, default=2.0, help="fixed focus, dioptres")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()

    if a.lines:
        cam = Camera("mock" if a.mock else "auto", 320, 240, full_fov=a.full_fov)
    else:                          # whole sensor, kept 16:9 so nothing is cut off
        cam = Camera("mock" if a.mock else "auto", 640, 360, full_fov=True)
    if cam.kind == "picam":
        try:
            cam.cam.set_controls({"AfMode": 0, "LensPosition": a.lens})
        except Exception:
            pass
    stream = Stream(a.port)

    if not a.lines:
        prev = None
        if os.path.exists(SAVE):
            try:
                d = json.load(open(SAVE))
                prev = [d["x0"], d["y0"], d["x1"], d["y1"]]
            except (ValueError, KeyError):
                pass
        stream.index = (PAGE % {"hf": HFOV, "vf": VFOV, "sw": SENSOR[0], "sh": SENSOR[1],
                                "sel": json.dumps(prev)}).encode()

        def select(q):
            x0, y0, x1, y1 = (float(q[k]) for k in ("x0", "y0", "x1", "y1"))
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise ValueError("box outside the image")
            sc = [int(round(x0 * SENSOR[0])) & ~1, int(round(y0 * SENSOR[1])) & ~1,
                  int(round((x1 - x0) * SENSOR[0])) & ~1, int(round((y1 - y0) * SENSOR[1])) & ~1]
            d = {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "scaler_crop": sc,
                 "lens_height_cm": float(q.get("h") or 0), "tilt_deg": float(q.get("tilt") or 0),
                 "hfov_deg": round(math.degrees(math.atan((x1 - .5) * 2 * math.tan(math.radians(HFOV / 2))))
                                   - math.degrees(math.atan((x0 - .5) * 2 * math.tan(math.radians(HFOV / 2)))), 1),
                 "vfov_deg": round(math.degrees(math.atan((.5 - y0) * 2 * math.tan(math.radians(VFOV / 2))))
                                   - math.degrees(math.atan((.5 - y1) * 2 * math.tan(math.radians(VFOV / 2)))), 1),
                 "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
            json.dump(d, open(SAVE, "w"), indent=2)
            print("saved region %s -> %s" % (sc, SAVE))
            return {"file": SAVE, "scaler_crop": sc}
        stream.api["/select"] = select
        print("open http://adeept6.local:%d  (whole sensor view + region picker)  -  Ctrl-C to stop" % a.port)
    else:
        mode = "FULL sensor" if a.full_fov else "default mode (as trained)"
        roi_top = default_args().roi_top
        print("open http://adeept6.local:%d  -  %s  -  Ctrl-C to stop" % (a.port, mode))

    last = -1
    try:
        while True:
            frame, _, n = cam.read()
            if frame is None or n == last:
                time.sleep(0.02)
                continue
            last = n
            if a.lines:
                stream.push(lines_overlay(frame, mode, roi_top), frame)
            else:
                stream.push(frame, frame)
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
