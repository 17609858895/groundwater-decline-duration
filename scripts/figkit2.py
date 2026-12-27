# -*- coding: utf-8 -*-
"""Figure kit for the submission figures: canvas 146 mm wide (the text width of the manuscript, no rescaling), Arial 8 pt, panel letters 10 pt,
regular weight throughout, pastel palette.  Panels are placed in millimetres from the top-left corner."""
import warnings; warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib._mathtext as _mt; _mt.FontConstantsBase.sup1 = 0.42  # superscripts of units close to the letters
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyBboxPatch, FancyArrowPatch, Polygon, Ellipse, Circle
from matplotlib.ticker import MaxNLocator
ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"; C = ROOT / "data_cache"; OUT = ROOT / "figures"
RED, BLUE, GREEN, TEAL, PURPLE, PINK, YELLOW, MAUVE = "#E19E9B", "#99B9DF", "#D6E5C9", "#9ACCCB", "#9A98CE", "#E9C6DA", "#F5D288", "#C7A3CB"
INK, MUTED, LAND, GREY = "#30343B", "#6F7782", "#EEF0F2", "#C3C8CF"
W_MM = 146.0; MM = 1 / 25.4; FS, FS_HEAT, FS_LET = 8, 7, 10
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial"], "font.size": FS, "axes.labelsize": FS, "axes.titlesize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.2, "ytick.major.size": 2.2, "xtick.major.pad": 1.8, "ytick.major.pad": 1.8, "axes.labelpad": 2.2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK, "legend.frameon": False,
                     "legend.handlelength": 1.3, "legend.handletextpad": 0.45, "legend.columnspacing": 1.0, "legend.labelspacing": 0.3, "legend.borderaxespad": 0.2, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True,
                     "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial", "font.weight": "normal", "axes.labelweight": "normal", "axes.titleweight": "normal", "hatch.linewidth": 0.5})
cm = lambda *c: LinearSegmentedColormap.from_list("m", list(c))
SEQ_RED, SEQ_BLUE, SEQ_PUR, SEQ_TEAL = (cm("#FFFFFF", c) for c in (RED, BLUE, PURPLE, TEAL)); DIV = cm(BLUE, "#FFFFFF", RED); HEAT = cm(BLUE, "#F7EBC8", RED)
REGION = {"California": YELLOW, "Texas": RED, "Other USA": TEAL, "Other countries": PURPLE}
CN = {"AUS": "Australia", "IND": "India", "ESP": "Spain", "CHL": "Chile", "ZAF": "South Africa", "MEX": "Mexico", "JAM": "Jamaica", "CUB": "Cuba", "PRT": "Portugal", "TWN": "Taiwan", "NLD": "Netherlands", "KOR": "South Korea", "EST": "Estonia", "NAM": "Namibia", "GBR": "United Kingdom", "THA": "Thailand", "FIN": "Finland"}
_B = {}


class Sheet:
    def __init__(self, h_mm): self.h = h_mm; self.fig = plt.figure(figsize=(W_MM * MM, h_mm * MM)); self.groups = {}
    def ax(self, x, y, w, h, let=None, lx=None, ly=None, **k):
        a = self.fig.add_axes([x / W_MM, 1 - (y + h) / self.h, w / W_MM, h / self.h], **k)
        if let: self.letter(let, lx if lx is not None else x - 9, ly if ly is not None else y - 3.6); self.groups.setdefault(let, [])
        return a
    def letter(self, s, x, y): self.fig.text(max(x, 0.6) / W_MM, 1 - y / self.h, s, fontsize=FS_LET, ha="left", va="center", color=INK)
    def text(self, x, y, s, **k): return self.fig.text(x / W_MM, 1 - y / self.h, s, **{**dict(fontsize=FS, ha="center", va="center", color=INK), **k})
    def save(self, name):
        d = OUT / name; d.mkdir(parents=True, exist_ok=True); self.fig.savefig(d / f"{name}.pdf"); self.fig.savefig(d / f"{name}.png", dpi=600); plt.close(self.fig); print("saved", name, f"{W_MM:.0f} x {self.h:.0f} mm")


def sty(ax, xl=None, yl=None, nx=None, ny=None):
    if xl: ax.set_xlabel(xl)
    if yl: ax.set_ylabel(yl)
    if nx: ax.xaxis.set_major_locator(MaxNLocator(nx, steps=[1, 2, 2.5, 5, 10]))
    if ny: ax.yaxis.set_major_locator(MaxNLocator(ny, steps=[1, 2, 2.5, 5, 10]))


def heat(ax, M, cmap, vmin, vmax, fmt="{:.2f}", xt=None, yt=None, size=FS_HEAT, best=None):
    ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]): ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=size)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0); ax.set_xticks(range(M.shape[1])); ax.set_yticks(range(M.shape[0]))
    if xt is not None: ax.set_xticklabels(xt)
    if yt is not None: ax.set_yticklabels(yt)
    ax.set_xticks(np.arange(M.shape[1] + 1) - 0.5, minor=True); ax.set_yticks(np.arange(M.shape[0] + 1) - 0.5, minor=True); ax.grid(which="minor", color="white", lw=0.8); ax.tick_params(which="minor", length=0)


def basemap(ax, ext, states=True, lw=0.25):
    if not _B: _B.update(np.load(ROOT / "data_external" / "basemap_lines_50m.npz"))
    cx, cy = _B["country_x"], _B["country_y"]; brk = np.flatnonzero(np.isnan(cx)); a = 0
    for b in brk:
        if b - a >= 3:
            x, y = cx[a:b], cy[a:b]
            if x.max() >= ext[0] - 2 and x.min() <= ext[1] + 2 and y.max() >= ext[2] - 2 and y.min() <= ext[3] + 2: ax.fill(x, y, facecolor=LAND, edgecolor="#C3C8CF", lw=lw, zorder=1)
        a = b + 1
    if states: ax.plot(_B["state_x"], _B["state_y"], color="#D3D7DC", lw=lw, zorder=2)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect(1 / np.cos(np.deg2rad((ext[2] + ext[3]) / 2))); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)


def frame(ax, c=MUTED, lw=0.6):
    for s in ax.spines.values(): s.set_visible(True); s.set_color(c); s.set_linewidth(lw)


_C = [np.array(to_rgb(c)) for c in (BLUE, YELLOW, PURPLE, RED)]
def bivar(u, v):
    u = np.clip(np.asarray(u, float), 0, 1)[..., None]; v = np.clip(np.asarray(v, float), 0, 1)[..., None]
    return np.clip((1 - u) * (1 - v) * _C[0] + u * (1 - v) * _C[1] + (1 - u) * v * _C[2] + u * v * _C[3], 0, 1)


def cbar(sh, sc, x, y, w, h, label, ticks=None, horizontal=True, labels=None):
    a = sh.ax(x, y, w, h); cb = sh.fig.colorbar(sc, cax=a, orientation="horizontal" if horizontal else "vertical"); cb.outline.set_linewidth(0.5); cb.ax.tick_params(length=1.8, width=0.5, pad=1.2)
    if ticks is not None: cb.set_ticks(ticks)
    if labels is not None: cb.set_ticklabels(labels)
    cb.set_label(label, labelpad=1.2); return cb


def arrow(ax, x0, y0, x1, y1, lw=0.8, c=INK, ms=6, **k): ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, lw=lw, color=c, shrinkA=0, shrinkB=0, zorder=6, **k))
def rbox(ax, x, y, w, h, fc, ec=INK, lw=0.6, r=1.0): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=3))
def band(ax, w, h): ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
