"""A page on this PC to pick where the robot stands in the running deploy sim (user, 2026-11-26: "make this run sim part of the
web page so i can pick specific spot where to spawn the robot").

    python3 deploy/hiking/sim/spawn_page.py [--scene park] [--port 8767]        ->  http://localhost:8767

It shows the scene from above (the park's tiles from terrain-park, shaded by height; our apparatus and Hiking's types as labelled
boxes), the robot's place (from the sim's pose log) and, on a click, a marker with a heading. "Place the robot here" tells the
bridge (bridge_run.py, UDP 127.0.0.1:5691 "spawn x,y,yaw_deg") where the next reset goes and asks the pad (a flag file it
watches) to send that reset, exactly as View / Back held 1 s does: the deploy node stops commanding, the bridge hangs the robot
on the gantry at the spot, and the stand-up sequence starts it again. Nothing here starts or stops the sim (run_sim.sh does).
A published claude.ai page cannot do this: it is sandboxed and cannot reach this PC.
"""
import argparse
import io
import json
import os
import pathlib
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image, ImageDraw

HERE = pathlib.Path(__file__).resolve().parent
PXM = 16                                            # pixels per metre
TP = pathlib.Path(os.environ.get("TERRAIN_PARK", pathlib.Path.home() / "Projects/terrain-park")) / "terrains"


def shade(ht):
    h = ht.T[::-1]
    gy, gx = np.gradient(h, 0.02)
    hs = np.clip(0.72 + 0.55 * (-gx * 0.6 + gy * 0.6) / np.sqrt(1 + gx * gx + gy * gy), 0.25, 1.15)
    t = np.clip(np.sqrt(np.clip(h, 0, 2.5) / 1.6), 0, 1)[..., None]
    lo, mid, hi = np.array([150, 158, 150.]), np.array([214, 196, 150.]), np.array([150, 96, 60.])
    col = np.where(t < 0.5, lo + (mid - lo) * (t * 2), mid + (hi - mid) * ((t - 0.5) * 2))
    return np.clip(col * hs[..., None], 0, 255).astype(np.uint8)


def build_map(scene):
    """The scene from above, from the scene file itself: its height-field pieces and its boxes (walls, rails, props, the
    apparatus), shaded by height; tile names from scene.json. So every tile shows, whatever it was built from."""
    import mujoco
    sd = HERE / "scenes" / scene
    info = json.load(open(sd / "scene.json"))
    m = mujoco.MjModel.from_xml_path(str(sd / "scene.xml"))
    tiles = info.get("tiles", [])
    x_lo, x_hi = -4.0, max([t["x_to"] for t in tiles] + [4.0])
    ys = [t["lane_y"] for t in tiles] or [0.0]
    y_lo, y_hi = min(ys) - 4.0, max(ys) + 4.0
    R = 0.04                                            # metres per cell of the picture's height map
    nx, ny = int(round((x_hi - x_lo) / R)), int(round((y_hi - y_lo) / R))
    top = np.full((nx, ny), -1e9, np.float32)           # so that ground below z = 0 (pits, falling slopes) shows too
    for g in range(m.ngeom):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_HFIELD:
            h = m.geom_dataid[g]; nr, nc = int(m.hfield_nrow[h]), int(m.hfield_ncol[h]); a = int(m.hfield_adr[h])
            d = m.hfield_data[a:a + nr * nc].reshape(nr, nc).T                     # [x, y]
            rx, ry, zs, _ = m.hfield_size[h]; px, py, pz = m.geom_pos[g]
            xi = np.clip(np.round((px - rx + np.arange(nc) * (2 * rx / max(nc - 1, 1)) - x_lo) / R).astype(int), 0, nx - 1)
            yi = np.clip(np.round((py - ry + np.arange(nr) * (2 * ry / max(nr - 1, 1)) - y_lo) / R).astype(int), 0, ny - 1)
            np.maximum.at(top, (xi[:, None], yi[None, :]), (pz + d * zs).astype(np.float32))
    top[top < -1e8] = 0.0
    for g in range(m.ngeom):                                                        # boxes that stand on it: walls, rails, benches, props
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX or m.geom_bodyid[g] != 0 or m.geom_group[g] not in (0, 5):
            continue
        Rm = np.zeros(9); mujoco.mju_quat2Mat(Rm, m.geom_quat[g]); Rm = Rm.reshape(3, 3); hs = m.geom_size[g]; c = m.geom_pos[g]
        ext = np.abs(Rm) @ hs
        if ext[0] > 12 or ext[1] > 12:
            continue                                                                # the floor slab
        i0, i1 = int((c[0] - ext[0] - x_lo) / R), int((c[0] + ext[0] - x_lo) / R) + 1
        j0, j1 = int((c[1] - ext[1] - y_lo) / R), int((c[1] + ext[1] - y_lo) / R) + 1
        i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1, nx), min(j1, ny)
        if i1 <= i0 or j1 <= j0:
            continue
        X, Y = np.meshgrid(x_lo + (np.arange(i0, i1) + 0.5) * R - c[0], y_lo + (np.arange(j0, j1) + 0.5) * R - c[1], indexing="ij")
        u, v = Rm[0, 0] * X + Rm[1, 0] * Y, Rm[0, 1] * X + Rm[1, 1] * Y
        ins = (np.abs(u) <= hs[0] + R / 2) & (np.abs(v) <= hs[1] + R / 2)
        sub = top[i0:i1, j0:j1]; sub[ins] = np.maximum(sub[ins], c[2] + ext[2])
    top -= float(np.median(top))
    gy, gx = np.gradient(top.T[::-1], R)
    hsd = np.clip(0.72 + 0.55 * (-gx * 0.6 + gy * 0.6) / np.sqrt(1 + gx * gx + gy * gy), 0.25, 1.15)
    t = np.clip(np.sqrt(np.clip(top.T[::-1], 0, 2.5) / 1.6), 0, 1)[..., None]
    lo, mid, hi = np.array([150, 158, 150.]), np.array([214, 196, 150.]), np.array([150, 96, 60.])
    col = np.where(t < 0.5, lo + (mid - lo) * (t * 2), mid + (hi - mid) * ((t - 0.5) * 2))
    col = np.where((top.T[::-1] < -0.05)[..., None], np.array([70, 80, 95.]), col)   # below the floor (pits): blue-grey
    W, H = int((x_hi - x_lo) * PXM), int((y_hi - y_lo) * PXM)
    im = Image.fromarray(np.clip(col * hsd[..., None], 0, 255).astype(np.uint8)).resize((W, H), Image.LANCZOS); dr = ImageDraw.Draw(im)
    for t_ in tiles:
        px, py = int((t_["x_from"] - x_lo) * PXM), int((y_hi - (t_["lane_y"] + 4.0)) * PXM)
        dr.rectangle([px, py, px + 8 * PXM - 1, py + 8 * PXM - 1], outline=(70, 70, 70))
        name = t_["course"].strip().replace("tp:", "").replace("apparatus:eval", "OUR APPARATUS").replace("apparatus:ours_v2", "APPARATUS (ours_v2)").replace("apparatus:ours_v3", "OFFICIAL APPARATUS (ours_v3)").replace("apparatus:ours_v4", "OFFICIAL APPARATUS (NIST r3)")
        dr.rectangle([px + 2, py + 2, px + 6 * len(name) + 6, py + 13], fill=(240, 240, 235)); dr.text((px + 4, py + 2), name, fill=(20, 20, 20))
    dr.text((int((-4 - x_lo) * PXM) + 4, int((y_hi - 4) * PXM) + 3), "start (flat)", fill=(20, 20, 20))
    spawns = info.get("spawns", [])                     # named spawn points (make_scene.py: the captured stairs' feet, 2026-12-05)
    for sp in spawns:
        px, py = int((sp["x"] - x_lo) * PXM), int((y_hi - sp["y"]) * PXM)
        dr.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(15, 107, 92), outline=(255, 255, 255))
        dr.text((px + 6, py - 6), sp["name"], fill=(15, 60, 52))
    buf = io.BytesIO(); im.save(buf, "PNG")
    return buf.getvalue(), dict(x_lo=x_lo, y_hi=y_hi, pxm=PXM, w=W, h=H, scene=scene, spawns=spawns)


PAGE = """<!doctype html><meta charset=utf8><title>X2 sim: place the robot</title>
<style>body{font:14px system-ui,sans-serif;margin:12px;background:#f3f5f2;color:#1c2422}
.stage{position:relative}.inset{position:absolute;top:10px;right:10px;width:24%;min-width:240px;background:rgba(243,245,242,.94);border:1px solid #8a948f;border-radius:6px;padding:8px;box-shadow:0 2px 10px rgba(0,0,0,.35)}
.inset.big{width:60%}.inset .small{font-size:12.5px}
canvas{display:block;cursor:crosshair;width:100%;border:1px solid #c9cfca}#view{display:block;width:100%;background:#222;border:1px solid #c9cfca}
button{font:inherit;padding:6px 12px;margin:2px 6px 2px 0}#go{font-weight:700;padding:9px 18px;background:#0f6b5c;color:#fff;border:0;border-radius:4px}#go:disabled{background:#9aa8a3}
#msg{font-weight:600}code{background:#e7ece8;padding:1px 5px;border-radius:3px}h2{margin:0 0 4px}</style>
<h2>X2 sim: place the robot <span style="font-weight:400;font-size:13px">scene <code id=sc></code></span></h2>
<div class=stage>
 <img id=view src="http://localhost:8768/stream" alt="The simulator's picture appears here while the sim runs">
 <div class=inset id=inset>
  <div class=small><b>1.</b> Click the map (drag = facing). <b>2.</b> <button id=go disabled>Place the robot here</button> <button id=big type=button>Bigger map</button>
  <select id=preset><option value="">Named spot...</option></select></div>
  <canvas id=cv></canvas>
  <div class=small id=sel>No spot chosen yet: click the map first.</div><div class=small id=msg></div>
 </div>
</div>
<div id=state style="font-weight:600;margin:6px 0"></div>
<div><button onclick="camq('daz=-20')">Turn view left</button><button onclick="camq('daz=20')">Turn view right</button><button onclick="camq('del=8')">Lower</button><button onclick="camq('del=-8')">Higher</button><button onclick="camq('zoom=0.8')">Closer</button><button onclick="camq('zoom=1.25')">Farther</button><button onclick="camq('follow=1')">Behind the robot</button>
 <span style="color:#5d6965">Map: blue = the robot now, red = the spot you chose; a double click places the robot at once.</span></div>
<script>
let M=null,img=new Image(),pt=null,yaw=0,pose=null,drag=false;const cv=document.getElementById('cv'),c=cv.getContext('2d');
const wx=px=>M.x_lo+px/M.pxm, wy=py=>M.y_hi-py/M.pxm, X=x=>(x-M.x_lo)*M.pxm, Y=y=>(M.y_hi-y)*M.pxm;
function draw(){if(!M)return;c.drawImage(img,0,0);
 if(pose){c.fillStyle='#1565d8';c.strokeStyle='#fff';c.lineWidth=3;c.beginPath();c.arc(X(pose.x),Y(pose.y),9,0,7);c.fill();c.stroke();
  c.strokeStyle='#1565d8';c.lineWidth=4;c.beginPath();c.moveTo(X(pose.x),Y(pose.y));c.lineTo(X(pose.x)+Math.cos(pose.yaw)*24,Y(pose.y)-Math.sin(pose.yaw)*24);c.stroke();}
 if(pt){c.fillStyle='#d92323';c.strokeStyle='#fff';c.lineWidth=3;c.beginPath();c.arc(X(pt[0]),Y(pt[1]),10,0,7);c.fill();c.stroke();
  c.strokeStyle='#d92323';c.lineWidth=5;c.beginPath();c.moveTo(X(pt[0]),Y(pt[1]));c.lineTo(X(pt[0])+Math.cos(yaw)*36,Y(pt[1])-Math.sin(yaw)*36);c.stroke();}}
function ev(e){const r=cv.getBoundingClientRect(),k=cv.width/r.width;return [(e.clientX-r.left)*k,(e.clientY-r.top)*k];}
cv.onmousedown=e=>{const p=ev(e);pt=[wx(p[0]),wy(p[1])];drag=true;document.getElementById('msg').textContent='';upd();};
cv.onmousemove=e=>{if(!drag)return;const p=ev(e),dx=wx(p[0])-pt[0],dy=wy(p[1])-pt[1];if(Math.hypot(dx,dy)>0.4)yaw=Math.atan2(dy,dx);upd();};
window.onmouseup=()=>{drag=false;};
cv.ondblclick=()=>place();
function upd(){document.getElementById('go').disabled=!pt;document.getElementById('sel').textContent=pt?('Chosen spot: x '+pt[0].toFixed(1)+' m, y '+pt[1].toFixed(1)+' m, facing '+Math.round(yaw*180/Math.PI)+' deg. Now press the green button.'):'No spot chosen yet: click the map first.';draw();}
function place(){if(!pt)return;const m=document.getElementById('msg');m.textContent='Sending...';
 fetch('/spawn',{method:'POST',body:JSON.stringify({x:pt[0],y:pt[1],yaw_deg:yaw*180/Math.PI})}).then(r=>r.json()).then(j=>{
  m.textContent=j.ok?'Done: the robot is being moved there (to the nearest flat patch within 2.5 m) and hangs on the gantry. To stand it up: hold L1+L2+R1+R2 for 3 s, then press Y.':'Could not send: '+j.error;}).catch(e=>{m.textContent='Could not reach the page server: '+e;});}
document.getElementById('go').onclick=place;
document.getElementById('big').onclick=e=>{const b=document.getElementById('inset').classList.toggle('big');e.target.textContent=b?'Smaller map':'Bigger map';};
function camq(q){fetch('http://localhost:8768/cam?'+q).catch(()=>{});}
// the picture is one long motion-JPEG request: if it ends (sim restarted, a reset, the page opened before the sim) the <img>
// stays blank for good, so it is asked for again whenever it has no picture (2026-11-28: the user's view went blank)
const vw=document.getElementById('view');function review(){vw.src='http://localhost:8768/stream?t='+Date.now();}
vw.onerror=()=>setTimeout(review,1000);setInterval(()=>{if(vw.naturalWidth===0)review();},3000);  // not !vw.complete: a live motion-JPEG <img> never completes, so that reloaded the stream every 3 s (black flicker, 2026-11-29)
const ps=document.getElementById('preset');
ps.onchange=()=>{const s=(M.spawns||[])[+ps.value];if(!s)return;pt=[s.x,s.y];yaw=s.yaw_deg*Math.PI/180;document.getElementById('msg').textContent=s.name+' ('+s.tile+')';upd();};
fetch('/meta').then(r=>r.json()).then(m=>{M=m;(m.spawns||[]).forEach((s,i)=>{const o=document.createElement('option');o.value=i;o.textContent=s.name;ps.appendChild(o);});document.getElementById('sc').textContent=m.scene;cv.width=m.w;cv.height=m.h;img.onload=draw;img.src='/map.png?v='+m.w+'x'+m.h+'_'+Date.now();});
setInterval(()=>fetch('http://localhost:8768/state').then(r=>r.text()).then(t=>{const p=t.split('|');document.getElementById('state').textContent='Robot state: '+p[0]+(p[1]?'  ('+p[1]+')':'');}).catch(()=>{document.getElementById('state').textContent='Simulator picture not available (is the sim running?)';}),1000);
setInterval(()=>fetch('/pose').then(r=>r.json()).then(p=>{pose=p.x===undefined?null:p;draw();}).catch(()=>{}),1000);
</script>"""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scene", default="park"); ap.add_argument("--port", type=int, default=8767)
    a = ap.parse_args()
    png, meta = build_map(a.scene)
    logs = HERE.parent / "logs"
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args): pass

        def send(self, body, ctype="application/json", code=200):
            self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)   # no-store: a browser kept the old map after the scene grew (2026-11-27)

        def do_GET(self):
            if self.path == "/": return self.send(PAGE.encode(), "text/html; charset=utf-8")
            if self.path.split("?")[0] == "/map.png": return self.send(png, "image/png")
            if self.path == "/meta": return self.send(json.dumps(meta).encode())
            if self.path == "/pose":
                try:
                    runs = sorted(p for p in logs.iterdir() if p.is_dir() and p.name[:4].isdigit() and (p / "pose.csv").exists())
                    with open(runs[-1] / "pose.csv", "rb") as f:
                        f.seek(max(0, os.path.getsize(runs[-1] / "pose.csv") - 200)); last = f.read().decode().strip().splitlines()[-1].split(",")
                    return self.send(json.dumps(dict(x=float(last[2]), y=float(last[3]), z=float(last[4]), yaw=float(last[5]))).encode())
                except Exception:
                    return self.send(b"{}")
            self.send(b"{}", code=404)

        def do_POST(self):
            if self.path != "/spawn": return self.send(b"{}", code=404)
            try:
                j = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
                x, y, yaw = float(j["x"]), float(j["y"]), float(j["yaw_deg"])
                sock.sendto(("spawn %.3f,%.3f,%.1f" % (x, y, yaw)).encode(), ("127.0.0.1", 5691))
                open("/tmp/x2_sim_pad_reset.flag", "w").close()      # the pad (hiking_deploy/pad.py) sends the reset, as View / Back held 1 s does
                self.send(json.dumps(dict(ok=True)).encode())
            except Exception as e:
                self.send(json.dumps(dict(ok=False, error=str(e))).encode())

    print("spawn page for scene '%s': http://localhost:%d" % (a.scene, a.port), flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
