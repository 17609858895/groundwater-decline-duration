# -*- coding: utf-8 -*-
"""Export every panel of the submission figures on its own (PDF and 600-dpi PNG in figures/<figure>/subfigures/).
The figure scripts are run unchanged; an axis or a text belongs to the panel letter that was placed last. The combined figures are not rewritten.
usage: python scripts/export_subfigures.py [script ...]"""
import runpy, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import figkit2 as K
S = K.Sheet; _ax, _letter = S.ax, S.letter

LATE = {("Fig_03", 1): "b", ("Fig_04", 1): "b"}   # (figure, axis number) -> panel, where the script places the letter after the axis
SHARED = {"Fig_05": "abc"}       # panels that share the legend above them

def ax(self, x, y, w, h, let=None, lx=None, ly=None, **k):
    self._in = 1; a = _ax(self, x, y, w, h, let, lx, ly, **k); self._in = 0; return a

def letter(self, s, x, y):
    if not hasattr(self, "marks"): self.marks = []
    self.marks.append((s, len(self.fig.axes) - getattr(self, "_in", 0), len(self.fig.texts))); return _letter(self, s, x, y)

def save(self, name):
    d = K.OUT / name / "subfigures"; d.mkdir(parents=True, exist_ok=True); A, T = list(self.fig.axes), list(self.fig.texts); M = sorted(self.marks, key=lambda m: m[1:])
    own = lambda i, j: LATE.get((name, i)) if j == 1 and (name, i) in LATE else max((m for m in M if m[j] <= i), key=lambda m: m[j], default=M[0])[0]
    if "-v" in sys.argv: print([(i, own(i, 1), [round(v, 2) for v in a.get_position().bounds]) for i, a in enumerate(A)])
    va, vt = [a.get_visible() for a in A], [t.get_visible() for t in T]
    for s, _, _ in M:
        for i, a in enumerate(A): a.set_visible(va[i] and own(i, 1) == s)
        for i, t in enumerate(T): t.set_visible(vt[i] and own(i, 2) == s)
        for l in self.fig.legends: l.set_visible(s in SHARED.get(name, ""))
        self.fig.set_dpi(600); self.fig.canvas.draw(); r = self.fig.canvas.get_renderer()      # text extents at the export resolution
        lab = [l.get_window_extent(r).transformed(self.fig.dpi_scale_trans.inverted()) for a in A if a.get_visible() and a.axison for l in (a.xaxis.label, a.yaxis.label) if l.get_text()]
        bb = Bbox.union([self.fig.get_tightbbox(r)] + lab).padded(0.05)
        for e in ("pdf", "png"): self.fig.savefig(d / f"{name}{s}.{e}", dpi=600, bbox_inches=bb)
    plt.close(self.fig); print(name, "".join(m[0] for m in M), flush=True)

S.ax, S.letter, S.save = ax, letter, save
for f in ([a for a in sys.argv[1:] if a != "-v"] or ["fig01_durations.py", "fig02_ended_not_undone.py", "fig03_wet_year.py", "fig04_information.py", "fig05_tests.py", "fig06_current_declines.py", "figS_descriptive.py", "figS_models.py"]):
    runpy.run_path(str(HERE / f), run_name="__main__")
