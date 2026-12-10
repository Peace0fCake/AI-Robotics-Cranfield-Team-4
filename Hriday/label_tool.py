#!/usr/bin/env python3
"""Fix floor / obstacle labels by hand in the browser. Runs on the LAPTOP.

    python3 label_tool.py --root ~/car_dataset_raw1            # then open http://localhost:8095
    python3 label_tool.py --root ~/car_dataset_raw1 --every 5  # offer every 5th frame (default 10)

Starts from the automatic label (seg_auto/, from seg_labels.py) and saves your version to
session/seg_fixed/frame_N.png - train_seg.py then uses yours instead and weights it more.

Paint:   green = FLOOR (key 1)   red = OBSTACLE (key 2)   no colour = IGNORE / unsure (key 3)
Tools:   B brush (drag)   F fill (click: recolours the connected area under the cursor)
Keys:    [ ] brush size   Z undo   O overlay on/off   N or -> save + next   P or <- previous
         S save   R revert this frame to the automatic label
Order: if <root>/annotate_queue.txt exists (annotate_queue.py), those frames come FIRST in its order,
with the reason shown; then SUSPECT frames (seg_labels.py thinks the label is wrong, usually a box face in front of
the car flooded as floor: press F, 2, click it), then every Nth distinct frame. Unfixed suspects are
left out of training, so each one you fix adds a hard example.
Which frames are worth fixing: white card borders, cream/white walls, shadows, a card right in
front of the bumper, the floor far away - wherever the auto label is wrong. 100-200 frames
spread over all sessions is a good start.
"""
import argparse, glob, json, os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

# The whole browser app: an image + label mask drawn on a canvas, painted with brush/fill tools.
# The mask is sent back as raw bytes (one byte per pixel: 0 floor, 1 obstacle, 255 ignore).
PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>floor / obstacle labels</title>
<style>body{background:#1e1e1e;color:#ddd;font:14px sans-serif;margin:10px}
button{margin:2px;padding:4px 9px}.on{background:#4a8;color:#fff}#c{cursor:crosshair;border:1px solid #555}
#info{margin:6px 0}</style></head><body>
<div id="info">loading...</div>
<div>
 <button id="m0" onclick="setMode(0)">1 floor</button><button id="m1" onclick="setMode(1)">2 obstacle</button>
 <button id="m255" onclick="setMode(255)">3 ignore</button> |
 <button id="tb" onclick="setTool('b')">B brush</button><button id="tf" onclick="setTool('f')">F fill</button> |
 size <span id="sz"></span> | <button onclick="undo()">Z undo</button><button onclick="toggleOv()">O overlay</button>
 <button onclick="go(-1)">&larr; prev</button><button onclick="save(()=>go(1))">save + next &rarr;</button>
 <button onclick="save()">S save</button><button onclick="revert()">R revert to auto</button>
 jump <input id="jump" size="5" onchange="jumpTo(this.value)">
</div>
<canvas id="c"></canvas>
<script>
let list=[],cur=0,W=0,H=0,S=3,mask=null,img=new Image(),mode=1,tool='b',rad=6,ov=true,hist=[],down=false,dirty=false;
const c=document.getElementById('c'),g=c.getContext('2d');
function btns(){for(const m of [0,1,255])document.getElementById('m'+m).className=(m==mode?'on':'');
 document.getElementById('tb').className=tool=='b'?'on':'';document.getElementById('tf').className=tool=='f'?'on':'';
 document.getElementById('sz').textContent=rad;}
function setMode(m){mode=m;btns()} function setTool(t){tool=t;btns()} function toggleOv(){ov=!ov;draw()}
function info(){const it=list[cur];const nf=list.filter(x=>x.fixed).length;
 document.getElementById('info').textContent=`${cur+1}/${list.length}  ${it.session}/${it.name}  `+
 (it.queue?it.queue+'  ':'')+(it.suspect?'SUSPECT  ':'')+(it.fixed?'[FIXED by you]':'[automatic label]')+(dirty?'  * unsaved':'')+`   |  frames fixed so far: ${nf}`;}
function draw(){g.imageSmoothingEnabled=false;g.drawImage(img,0,0,W*S,H*S);if(!ov||!mask)return;
 const o=g.getImageData(0,0,W*S,H*S),d=o.data;
 for(let y=0;y<H*S;y++)for(let x=0;x<W*S;x++){const v=mask[((y/S)|0)*W+((x/S)|0)];if(v==255)continue;
  const i=(y*W*S+x)*4;if(v==0){d[i]=d[i]*.6;d[i+1]=d[i+1]*.6+170*.4;d[i+2]=d[i+2]*.6}
  else{d[i]=d[i]*.5+230*.5;d[i+1]=d[i+1]*.5;d[i+2]=d[i+2]*.5}}
 g.putImageData(o,0,0);}
function load(i){cur=Math.max(0,Math.min(list.length-1,i));dirty=false;hist=[];const it=list[cur];
 img=new Image();img.onload=()=>{W=img.width;H=img.height;c.width=W*S;c.height=H*S;
  fetch('/mask?id='+it.id).then(r=>r.arrayBuffer()).then(b=>{mask=new Uint8Array(b);draw();info()})};
 img.src='/img?id='+it.id;}
function go(d){if(dirty&&!confirmLeave())return;load(cur+d)}
function confirmLeave(){save();return true}
function jumpTo(v){load(parseInt(v)-1)}
function pos(e){const r=c.getBoundingClientRect();return [((e.clientX-r.left)/S)|0,((e.clientY-r.top)/S)|0]}
function paint(x,y){for(let j=-rad;j<=rad;j++)for(let i=-rad;i<=rad;i++){if(i*i+j*j>rad*rad)continue;
 const xx=x+i,yy=y+j;if(xx>=0&&yy>=0&&xx<W&&yy<H)mask[yy*W+xx]=mode}}
function fill(x,y){const old=mask[y*W+x];if(old==mode)return;const st=[[x,y]];
 while(st.length){const [a,b]=st.pop();if(a<0||b<0||a>=W||b>=H||mask[b*W+a]!=old)continue;mask[b*W+a]=mode;
  st.push([a+1,b],[a-1,b],[a,b+1],[a,b-1])}}
c.onmousedown=e=>{hist.push(mask.slice());if(hist.length>30)hist.shift();const [x,y]=pos(e);dirty=true;
 if(tool=='f'){fill(x,y);draw();info();return}down=true;paint(x,y);draw();info()};
c.onmousemove=e=>{if(!down)return;const [x,y]=pos(e);paint(x,y);draw()};
window.onmouseup=()=>{down=false};
function undo(){if(hist.length){mask=hist.pop();dirty=true;draw();info()}}
function save(then){const it=list[cur];fetch('/save?id='+it.id,{method:'POST',body:mask}).then(r=>r.json()).then(j=>{
 it.fixed=true;dirty=false;info();if(then)then()})}
function revert(){const it=list[cur];fetch('/revert?id='+it.id,{method:'POST'}).then(()=>{it.fixed=false;load(cur)})}
document.onkeydown=e=>{if(e.target.tagName=='INPUT')return;const k=e.key.toLowerCase();
 if(k=='1')setMode(0);else if(k=='2')setMode(1);else if(k=='3')setMode(255);else if(k=='b')setTool('b');
 else if(k=='f')setTool('f');else if(k=='[')rad=Math.max(1,rad-1),btns();else if(k==']')rad=Math.min(40,rad+1),btns();
 else if(k=='z')undo();else if(k=='o')toggleOv();else if(k=='n'||k=='arrowright')save(()=>load(cur+1));
 else if(k=='p'||k=='arrowleft')go(-1);else if(k=='s')save();else if(k=='r')revert();};
fetch('/list').then(r=>r.json()).then(l=>{list=l;btns();if(!l.length){document.getElementById('info').textContent=
 'no frames - run seg_labels.py first';return}load(0)});
</script></body></html>"""


def _names(path):
    """Set of frame names in a list file (seg_auto/distinct.txt, suspect.txt), None if missing."""
    try:
        return set(open(path).read().split())
    except OSError:
        return None


def frames(root, every):
    """Frames to show, in order: annotate_queue.txt, then suspects, then every Nth distinct frame
    (plus every frame you already fixed, so you can review it)."""
    sus_items, out = [], []
    for d in sorted(glob.glob(os.path.join(root, "session_*"))):
        try:
            if json.load(open(os.path.join(d, "meta.json"))).get("view") != "raw":
                continue
        except (OSError, ValueError):
            continue
        keep = _names(os.path.join(d, "seg_auto", "distinct.txt"))
        sus = _names(os.path.join(d, "seg_auto", "suspect.txt")) or set()
        names = [os.path.basename(f)[:-4] for f in sorted(glob.glob(os.path.join(d, "color", "*.jpg")))]
        dist = [n for n in names if keep is None or n in keep]
        for k, name in enumerate(dist):
            fixed = os.path.exists(os.path.join(d, "seg_fixed", name + ".png"))
            it = {"session": os.path.basename(d), "name": name, "fixed": fixed, "suspect": name in sus, "_dir": d}
            if name in sus:
                sus_items.append(it)
            elif fixed or k % every == 0:
                out.append(it)
    items = sus_items + out
    try:                                       # annotate_queue.py's ranked list goes first
        q = [l.split(None, 4) for l in open(os.path.join(root, "annotate_queue.txt")).read().splitlines() if l.strip()]
    except OSError:
        q = []
    if q:
        by_key = {(it["session"], it["name"]): it for it in items}
        first = []
        for rank, parts in enumerate(q, 1):
            sess, name = parts[0].split("/")
            d = os.path.join(root, sess)
            it = by_key.pop((sess, name), None) or {
                "session": sess, "name": name, "suspect": False, "_dir": d,
                "fixed": os.path.exists(os.path.join(d, "seg_fixed", name + ".png"))}
            it["queue"] = "QUEUE #%d/%d (%s): %s" % (rank, len(q), parts[2] if len(parts) > 2 else "",
                                                    parts[3] + (" " + parts[4] if len(parts) > 4 else "") if len(parts) > 3 else "")
            first.append(it)
        items = first + [it for it in items if (it["session"], it["name"]) in by_key]
    for i, it in enumerate(items):
        it["id"] = i
    return items


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--every", type=int, default=5, help="after the suspects, offer every Nth distinct frame")
    ap.add_argument("--port", type=int, default=8095)
    ap.add_argument("--frames", default=None,
                    help="only these frames: comma-separated <session>/<frame>, e.g. "
                         "session_20261113_160427/frame_000322 (short: 160427/322)")
    a = ap.parse_args()
    root = os.path.expanduser(a.root)
    items = frames(root, max(1, a.every))
    if a.frames:
        want = []
        for tok in a.frames.split(","):
            sess, name = tok.strip().split("/")
            if not sess.startswith("session_"):
                sess = next(os.path.basename(d) for d in glob.glob(os.path.join(root, "session_*")) if d.endswith(sess))
            if not name.startswith("frame_"):
                name = "frame_%06d" % int(name)
            d = os.path.join(root, sess)
            want.append({"session": sess, "name": name, "suspect": False, "_dir": d,
                         "fixed": os.path.exists(os.path.join(d, "seg_fixed", name + ".png"))})
        items = want
        for i, it in enumerate(items):
            it["id"] = i

    def paths(i):
        """(image, your fixed label, automatic label) file paths of frame i."""
        it = items[i]
        d, n = it["_dir"], it["name"]
        return (os.path.join(d, "color", n + ".jpg"), os.path.join(d, "seg_fixed", n + ".png"),
                os.path.join(d, "seg_auto", n + ".png"))

    # Tiny local web server: / page, /list frames, /img and /mask for one frame,
    # POST /save (your mask -> seg_fixed/) and /revert (delete it -> automatic label again)
    class H(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send(self, body, ctype, code=200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _id(self):
            q = parse_qs(urlparse(self.path).query)
            i = int(q.get("id", ["-1"])[0])
            if not 0 <= i < len(items):
                raise ValueError("bad id")
            return i

        def do_GET(self):
            p = urlparse(self.path).path
            try:
                if p == "/":
                    return self._send(PAGE.encode(), "text/html; charset=utf-8")
                if p == "/list":
                    return self._send(json.dumps([{k: v for k, v in it.items() if k != "_dir"} for it in items]).encode(),
                                      "application/json")
                if p == "/img":
                    return self._send(open(paths(self._id())[0], "rb").read(), "image/jpeg")
                if p == "/mask":
                    img_f, fx, au = paths(self._id())
                    m = cv2.imread(fx if os.path.exists(fx) else au, cv2.IMREAD_GRAYSCALE)
                    if m is None:
                        h, w = cv2.imread(img_f).shape[:2]
                        m = np.full((h, w), 255, np.uint8)
                    return self._send(np.ascontiguousarray(m).tobytes(), "application/octet-stream")
            except (ValueError, OSError) as e:
                return self._send(str(e).encode(), "text/plain", 400)
            self._send(b"not found", "text/plain", 404)

        def do_POST(self):
            p = urlparse(self.path).path
            try:
                i = self._id()
                img_f, fx, _ = paths(i)
                if p == "/save":
                    h, w = cv2.imread(img_f).shape[:2]
                    body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                    m = np.frombuffer(body, np.uint8)
                    # never write a broken label file: right size, only the three label values
                    if m.size != h * w or not np.isin(m, (0, 1, 255)).all():
                        raise ValueError("mask has wrong size or values")
                    os.makedirs(os.path.dirname(fx), exist_ok=True)
                    cv2.imwrite(fx, m.reshape(h, w))
                    items[i]["fixed"] = True
                    return self._send(b'{"ok": true}', "application/json")
                if p == "/revert":
                    if os.path.exists(fx):
                        os.remove(fx)
                    items[i]["fixed"] = False
                    return self._send(b'{"ok": true}', "application/json")
            except (ValueError, OSError) as e:
                return self._send(str(e).encode(), "text/plain", 400)
            self._send(b"not found", "text/plain", 404)

    print("%d frames to look at (%d suspect first, %d already fixed) - open http://localhost:%d   (Ctrl-C to stop)"
          % (len(items), sum(it["suspect"] for it in items), sum(it["fixed"] for it in items), a.port))
    # 127.0.0.1 only: the tool can write files, so it is not reachable from other machines
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
