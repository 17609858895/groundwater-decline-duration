# -*- coding: utf-8 -*-
"""Small vector illustrations in the pastel palette, drawn in millimetre axes (used in the schematic bands of Figs 3 and 5)."""
from figkit2 import *
SKY, SOIL, SAND, WATER, GRASS = "#EEF4FA", "#EFE6D6", "#F6F0E4", "#BFD5EC", "#CFE0BF"


def cloud(ax, x, y, s=1.0, rain=0, sun=False):
    if sun:
        ax.add_patch(Circle((x + 2.6 * s, y + 1.4 * s), 1.7 * s, fc=YELLOW, ec=INK, lw=0.4, zorder=3))
        for t in np.linspace(0, 2 * np.pi, 9)[:-1]: ax.plot([x + 2.6 * s + 2.1 * s * np.cos(t), x + 2.6 * s + 2.9 * s * np.cos(t)], [y + 1.4 * s + 2.1 * s * np.sin(t), y + 1.4 * s + 2.9 * s * np.sin(t)], color=YELLOW, lw=0.9, zorder=2)
    c = "#FFFFFF" if not rain else "#DCE6F1"
    P = [(0, 0, 1.6), (1.9, 0.9, 2.0), (4.0, 0.2, 1.7), (2.0, -0.5, 1.6)]
    for dx, dy, r in P: ax.add_patch(Circle((x + dx * s, y + dy * s), r * s, fc=c, ec=INK, lw=0.8, zorder=4))
    for dx, dy, r in P: ax.add_patch(Circle((x + dx * s, y + dy * s), r * s - 0.09, fc=c, ec="none", zorder=5))
    for k in range(rain): xx = x + (-0.8 + 5.6 * k / max(rain - 1, 1)) * s; ax.plot([xx, xx - 0.6 * s], [y - 2.7 * s - 0.5 * (k % 2), y - 4.3 * s - 0.5 * (k % 2)], color=BLUE, lw=1.0, solid_capstyle="round", zorder=4)


def aquifer(ax, x, y, w, h, table, table2=None, pump=True, down=None):
    """ground section: surface at the top of the box, water table at fraction `table` of its height"""
    ax.add_patch(Rectangle((x, y), w, h, fc=SAND, ec="none", zorder=1)); ax.add_patch(Rectangle((x, y + h * 0.72), w, h * 0.28, fc=SOIL, ec="none", zorder=1)); t = np.linspace(0, 1, 60)
    cone = lambda f, d: y + h * f - d * np.exp(-((t - 0.5) / 0.13) ** 2) + 0.18 * np.sin(9 * t)
    yt = cone(table, h * 0.12 if pump else 0); ax.fill_between(x + w * t, y, yt, color=WATER, lw=0, zorder=2); ax.plot(x + w * t, yt, color="#7FA6D0", lw=1.1, zorder=3)
    if table2 is not None: ax.plot(x + w * t, cone(table2, h * 0.05), color="#7FA6D0", lw=0.8, ls=(0, (3, 2)), zorder=3)
    ax.add_patch(Rectangle((x, y + h), w, 1.0, fc=GRASS, ec="none", zorder=3)); ax.add_patch(Rectangle((x, y), w, h + 1.0, fc="none", ec=INK, lw=0.6, zorder=7))
    xc = x + w / 2; ax.add_patch(Rectangle((xc - 0.55, y + h * 0.10), 1.1, h * 0.90 + 1.0, fc="white", ec=INK, lw=0.5, zorder=4)); ax.fill_between([xc - 0.45, xc + 0.45], y + h * 0.10 + 0.1, yt.min(), color=WATER, lw=0, zorder=5)
    if pump: ax.add_patch(Rectangle((xc - 1.7, y + h + 1.0), 3.4, 2.2, fc=PURPLE, ec=INK, lw=0.5, zorder=5)); ax.add_patch(Rectangle((xc + 1.7, y + h + 1.7), 2.4, 0.7, fc=PURPLE, ec=INK, lw=0.5, zorder=5)); ax.plot([xc + 4.4, xc + 5.0, xc + 5.2], [y + h + 1.9, y + h + 1.6, y + h + 1.1], color=BLUE, lw=1.0, zorder=5)
    if down: arrow(ax, x + w * 0.86, y + h * down[0], x + w * 0.86, y + h * down[1])


def mini_axes(ax, x, y, w, h):
    ax.plot([x, x, x + w], [y + h, y, y], color=INK, lw=0.7, zorder=4)
    return lambda u, v: (x + w * np.asarray(u, float), y + h * np.asarray(v, float))
