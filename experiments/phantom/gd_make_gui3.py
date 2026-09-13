"""Marking tool v3: mark the tube WALL on a true perpendicular cross-section.

Why a new tool. The measured chi is limited by the reference ring, which for
tubes C and F sits INSIDE the tube and for A, B and E straddles the wall
(gd_ringcheck.py). The internal-field relation needs the reference to be in
agar, outside the cylinder, so the wall position is the missing geometry. It
cannot be recovered automatically: agar sits at 3.01 Hz and tubes B, C and D at
1.25, 3.37 and 4.04 Hz, so R2* does not separate them.

Why not just mark on an axial slice. The tubes lie at 37 deg (D/E/F) and 64 deg
(A/B/C) to B0, so on any cardinal plane their cross-section is an ELLIPSE and a
circle drawn on it gives the wrong radius. Instead each tube is reformatted onto
the plane PERPENDICULAR TO ITS OWN AXIS, using the axes measured in gd_axes.py.
On that view the tube really is circular and a circle is the right primitive.

What to mark: one circle per tube, on the INNER WALL -- the edge of the bright
fluid, not a small patch in the middle. Everything else is derived:
    core ROI  = perpendicular radius < 0.45 * R   (clear of partial volume)
    reference = perpendicular radius R+2 .. R+5   (guaranteed in agar)
Both are drawn live as you size the circle, so you can see the reference land
in agar before committing.

Output: results/gd/mark_walls.html
"""
import base64
import io
import json
import os

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

PROJECT_ROOT = os.environ.get(
    "QSM_PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)))

OUT = os.path.join(PROJECT_ROOT, "results", "gd")
GAMMA, B0 = 42.577e6, 2.8941
HALF, PIX = 20.0, 0.5        # +/-20 mm sampled at 0.5 mm
ALONG = np.arange(-16, 17, 4.0)
ZOOM = 5

REG = {  # current centre (a point on the axis), [Gd]
    "A": ((55.83, 105.33, 56.0), 0.0),
    "B": ((91.50,  95.67, 56.0), 0.05),
    "C": ((108.17, 117.00, 56.0), 0.125),
    "D": ((67.17,  80.00, 20.0), 0.25),
    "E": ((86.83,  99.67, 20.0), 0.5),
    "F": ((105.83, 115.00, 20.0), 1.0),
}


def png_uri(a8, cmap=False):
    if cmap:
        x = a8.astype(np.float32) / 255.0
        r = np.clip(1.5 - np.abs(2 * x - 1.5), 0, 1)
        g = np.clip(1.5 - np.abs(2 * x - 1.0), 0, 1)
        b = np.clip(1.5 - np.abs(2 * x - 0.5), 0, 1)
        im = Image.fromarray((np.stack([r, g, b], -1) * 255).astype(np.uint8))
    else:
        im = Image.fromarray(a8)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def basis(u):
    """Orthonormal v, w perpendicular to unit vector u."""
    a = np.array([0.0, 0.0, 1.0])
    if abs(u @ a) > 0.9:
        a = np.array([0.0, 1.0, 0.0])
    v = np.cross(u, a); v /= np.linalg.norm(v)
    w = np.cross(u, v)
    return v, w / np.linalg.norm(w)


def main():
    d = np.load(os.path.join(OUT, "mid86.npz"))
    mag, phs_raw, tes = d["mag"], d["phs"], d["tes_ms"]
    e1 = mag[:, :, :, 0]
    N = e1.shape
    ax = {r["tube"]: r for r in
          json.load(open(os.path.join(OUT, "tube_axes.json")))}

    # field residual after a global cubic -- same as v2, for the second view
    phs = phs_raw.astype(np.float32) / 4096.0 * np.pi
    uph = np.unwrap(phs, axis=-1)
    te_s = tes * 1e-3
    kk = 1.0 / (2 * np.pi * GAMMA * B0 * 1e-6)

    def fit(idx):
        y = uph[..., idx]; w = mag[..., idx].astype(np.float64) ** 2
        t = te_s[idx] - te_s[idx].mean()
        Sw = w.sum(-1); Swx = (w * t).sum(-1); Swy = (w * y).sum(-1)
        Swxx = (w * t * t).sum(-1); Swxy = (w * t * y).sum(-1)
        den = Sw * Swxx - Swx ** 2
        return np.where(np.abs(den) > 1e-12,
                        (Sw * Swxy - Swx * Swy) / np.where(den == 0, 1, den), 0) * kk

    f = 0.5 * (fit(np.arange(0, 8, 2)) + fit(np.arange(1, 8, 2)))
    body = e1 > np.percentile(e1, 60)
    idx = np.nonzero(body)
    x = (idx[0] - N[0] / 2) / N[0]; y = (idx[1] - N[1] / 2) / N[1]
    z = (idx[2] - N[2] / 2) / N[2]
    A = np.stack([np.ones_like(x), x, y, z, x * x, y * y, z * z,
                  x * y, x * z, y * z, x ** 3, y ** 3, z ** 3], 1)
    beta, *_ = np.linalg.lstsq(A, f[idx], rcond=None)
    fr = np.zeros_like(f); fr[idx] = f[idx] - A @ beta; fr *= body
    lim = float(np.percentile(np.abs(fr[body]), 97))
    print(f"field residual std {1e3*fr[body].std():.1f} ppb, "
          f"window +/-{1e3*lim:.0f} ppb")

    g = np.arange(-HALF, HALF + PIX / 2, PIX)
    P, Q = np.meshgrid(g, g, indexing="ij")
    lo, hi = 0.0, float(np.percentile(e1, 99.5))

    tubes = []
    for L, (c0, gd) in REG.items():
        u = np.array(ax[L]["axis"], dtype=float); u /= np.linalg.norm(u)
        v, w = basis(u)
        c0 = np.array(c0, dtype=float)
        frames = []
        for t in ALONG:
            X = (c0[:, None, None] + t * u[:, None, None]
                 + P[None] * v[:, None, None] + Q[None] * w[:, None, None])
            m = map_coordinates(e1, X, order=1, mode="constant", cval=0.0)
            fd = map_coordinates(fr, X, order=1, mode="constant", cval=0.0)
            frames.append(dict(
                t=float(t),
                mg=png_uri((np.clip((m - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)),
                fd=png_uri((np.clip((fd + lim) / (2 * lim), 0, 1) * 255).astype(np.uint8),
                           cmap=True)))
        tubes.append(dict(tube=L, gd=gd, frames=frames,
                          axis=u.tolist(), v=v.tolist(), w=w.tolist(),
                          c0=c0.tolist(), theta=ax[L]["theta_new"]))
        print(f"  {L}: theta {ax[L]['theta_new']:.1f} deg, "
              f"{len(frames)} perpendicular planes")

    payload = dict(tubes=tubes, half=HALF, pix=PIX, zoom=ZOOM,
                   n=int(len(g)), lim_ppb=round(1e3 * lim))
    html = _HTML.replace("__PAYLOAD__", json.dumps(payload))
    p = os.path.join(OUT, "mark_walls.html")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"wrote {p}  ({os.path.getsize(p)/1e6:.1f} MB)")


_HTML = r"""<!doctype html>
<meta charset="utf-8"><title>Gd phantom - mark the tube wall</title>
<style>
 body{margin:0;background:#111;color:#eee;font:14px/1.55 system-ui,sans-serif}
 header{padding:10px 16px;border-bottom:1px solid #333}
 h1{font-size:15px;margin:0 0 4px}
 .wrap{display:flex;gap:18px;padding:16px;flex-wrap:wrap}
 canvas{border:1px solid #444;cursor:crosshair;image-rendering:pixelated}
 .panel{min-width:380px;flex:1}
 button{background:#222;color:#eee;border:1px solid #555;padding:6px 10px;
        border-radius:4px;cursor:pointer;margin:2px}
 button.on{background:#4ea1ff;color:#000;border-color:#4ea1ff}
 button.ty.on{background:#f0a04b;border-color:#f0a04b}
 table{border-collapse:collapse;width:100%;margin-top:8px;font-size:13px}
 td,th{border:1px solid #333;padding:3px 6px;text-align:left}
 textarea{width:100%;height:170px;background:#000;color:#8f8;border:1px solid #444;
          font:12px/1.4 monospace}
 .hint{color:#999;font-size:12px} .row{margin:8px 0}
 .key span{display:inline-block;margin-right:14px}
 i.sw{display:inline-block;width:11px;height:11px;border-radius:50%;
      vertical-align:-1px;margin-right:4px}
</style>
<header>
 <h1>Gd phantom &mdash; drag a circle onto the INNER WALL of each tube</h1>
 <div class="hint">
  Each view is the cross-section <b>perpendicular to that tube's own axis</b>, so
  the tube is genuinely round here. Drag from the centre outwards until the circle
  sits on the <b>edge of the bright fluid</b>. Not a small patch &mdash; the wall.
  Use the slider to find a plane free of bubbles. Everything else is derived and
  drawn for you.
 </div>
 <div class="hint key" style="margin-top:6px">
  <span><i class="sw" style="background:#00d0ff"></i>wall (you draw)</span>
  <span><i class="sw" style="background:#7ac74f"></i>core ROI = 0.45 &times; R</span>
  <span><i class="sw" style="background:#f0a04b"></i>reference annulus R+2 &hellip; R+5 &mdash; must be in agar</span>
 </div>
</header>
<div class="wrap">
 <div>
  <div class="row" id="btns"></div>
  <div class="row">
   <span class="hint">view:</span>
   <button class="ty on" data-t="mg">MAGNITUDE</button>
   <button class="ty" data-t="fd">FIELD</button>
  </div>
  <canvas id="cv"></canvas>
  <div class="row">
   <label>along axis <input id="sl" type="range" min="0" value="0" style="width:260px"></label>
   <span id="slv"></span>
  </div>
  <div class="hint" id="leg"></div>
 </div>
 <div class="panel">
  <table id="tbl"></table>
  <div class="row"><button id="clr">clear all</button><button id="cp">copy JSON</button></div>
  <textarea id="out" readonly></textarea>
  <div class="hint">Paste the JSON back into the chat.</div>
 </div>
</div>
<script>
const D=__PAYLOAD__;
const T={}; D.tubes.forEach(t=>T[t.tube]=t);
const LET=D.tubes.map(t=>t.tube); const marks={};
let cur=LET[0], ty='mg', fi=Math.floor(D.tubes[0].frames.length/2), drag=null;
const cv=document.getElementById('cv'), cx=cv.getContext('2d');
cv.width=D.n*D.zoom; cv.height=D.n*D.zoom;
const imgs={};
D.tubes.forEach(t=>{imgs[t.tube]={};t.frames.forEach((f,i)=>{imgs[t.tube][i]={};
 ['mg','fd'].forEach(k=>{const im=new Image();im.src=f[k];imgs[t.tube][i][k]=im;});});});
const btns=document.getElementById('btns');
LET.forEach(L=>{const b=document.createElement('button');
 b.textContent=L+' ('+T[L].gd+' mM, '+T[L].theta.toFixed(0)+'\u00B0)'; b.dataset.l=L;
 b.onclick=()=>{cur=L;fi=Math.floor(T[L].frames.length/2);
  document.getElementById('sl').value=fi;render();}; btns.appendChild(b);});
document.querySelectorAll('button.ty').forEach(b=>b.onclick=()=>{ty=b.dataset.t;
 document.querySelectorAll('button.ty').forEach(x=>x.classList.toggle('on',x.dataset.t===ty));
 render();});
document.getElementById('sl').oninput=e=>{fi=+e.target.value;draw();};
function c2p(mm){return (mm+D.half)/D.pix*D.zoom;}   // plane mm -> canvas px
function p2c(px){return px/D.zoom*D.pix - D.half;}
function ring(cxp,cyp,rmm,col,dash){cx.strokeStyle=col;cx.lineWidth=2;
 cx.setLineDash(dash||[]);cx.beginPath();
 cx.arc(cxp,cyp,rmm/D.pix*D.zoom,0,6.284);cx.stroke();cx.setLineDash([]);}
function draw(){const t=T[cur]; const im=imgs[cur][fi][ty];
 cx.imageSmoothingEnabled=false; cx.clearRect(0,0,cv.width,cv.height);
 if(im&&im.complete)cx.drawImage(im,0,0,cv.width,cv.height);
 document.getElementById('slv').textContent=
  'plane '+t.frames[fi].t.toFixed(0)+' mm along axis';
 // crosshair at the current axis point
 cx.strokeStyle='#555';cx.lineWidth=1;cx.beginPath();
 cx.moveTo(c2p(0)-8,c2p(0));cx.lineTo(c2p(0)+8,c2p(0));
 cx.moveTo(c2p(0),c2p(0)-8);cx.lineTo(c2p(0),c2p(0)+8);cx.stroke();
 const m=marks[cur];
 if(m){const X=c2p(m.p),Y=c2p(m.q);
  ring(X,Y,m.R,'#00d0ff'); ring(X,Y,0.45*m.R,'#7ac74f',[5,3]);
  ring(X,Y,m.R+2,'#f0a04b',[3,3]); ring(X,Y,m.R+5,'#f0a04b',[3,3]);}
 if(drag){const R=Math.hypot(drag.x-drag.x0,drag.y-drag.y0)/D.zoom*D.pix;
  ring(drag.x0,drag.y0,R,'#00d0ff',[4,3]);
  ring(drag.x0,drag.y0,0.45*R,'#7ac74f',[5,3]);
  ring(drag.x0,drag.y0,R+2,'#f0a04b',[3,3]);
  ring(drag.x0,drag.y0,R+5,'#f0a04b',[3,3]);}}
cv.onmousedown=e=>{const r=cv.getBoundingClientRect();
 drag={x0:e.clientX-r.left,y0:e.clientY-r.top,x:e.clientX-r.left,y:e.clientY-r.top};};
cv.onmousemove=e=>{if(!drag)return;const r=cv.getBoundingClientRect();
 drag.x=e.clientX-r.left;drag.y=e.clientY-r.top;draw();};
cv.onmouseup=()=>{if(!drag)return;
 const R=Math.hypot(drag.x-drag.x0,drag.y-drag.y0)/D.zoom*D.pix;
 if(R>2){marks[cur]={p:p2c(drag.x0),q:p2c(drag.y0),R:R,t:T[cur].frames[fi].t};}
 drag=null;render();};
document.getElementById('clr').onclick=()=>{for(const k in marks)delete marks[k];render();};
document.getElementById('cp').onclick=()=>{const o=document.getElementById('out');
 o.select();document.execCommand('copy');};
function render(){[...btns.children].forEach(b=>b.classList.toggle('on',b.dataset.l===cur));
 document.getElementById('sl').max=T[cur].frames.length-1;
 document.getElementById('leg').textContent = ty==='fd'
  ? 'FIELD: white = zero, blue/orange = +/-'+D.lim_ppb+' ppb'
  : 'MAGNITUDE: the wall is the edge of the bright disc';
 const tb=document.getElementById('tbl');
 tb.innerHTML='<tr><th>tube</th><th>mM</th><th>wall R (mm)</th>'
             +'<th>core r</th><th>ref annulus</th></tr>';
 LET.forEach(L=>{const m=marks[L],row=tb.insertRow();
  row.innerHTML='<td>'+L+'</td><td>'+T[L].gd+'</td>'+(m
   ?'<td>'+m.R.toFixed(2)+'</td><td>'+(0.45*m.R).toFixed(2)+'</td><td>'
     +(m.R+2).toFixed(1)+'&ndash;'+(m.R+5).toFixed(1)+'</td>'
   :'<td colspan=3 style="color:#777">not marked</td>');});
 const o={kind:'tube_walls',voxel_mm:1,
  note:'p,q are mm in the plane perpendicular to the tube axis; '
      +'t is mm along the axis from c0; R is the wall radius in mm',marks:{}};
 LET.forEach(L=>{if(marks[L])o.marks[L]={gd_mM:T[L].gd,...marks[L],
   c0:T[L].c0,axis:T[L].axis,v:T[L].v,w:T[L].w};});
 document.getElementById('out').value=JSON.stringify(o,null,1); draw();}
render();
</script>
"""

if __name__ == "__main__":
    main()
