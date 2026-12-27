# -*- coding: utf-8 -*-
"""
16_convert_basemap.py   (run with:  python -I scripts/16_convert_basemap.py <countries.zip> <state_lines.zip> <out.npz>)
Convert the downloaded Natural Earth shapefiles into plain coordinate arrays (NaN-separated line strings), using a minimal
pure-Python .shp reader, so that plotting code never has to open the downloaded archives.
"""
import sys, struct, zipfile
import numpy as np


def read_shp_lines(zip_path):
    z = zipfile.ZipFile(zip_path)
    name = [n for n in z.namelist() if n.lower().endswith(".shp")][0]
    b = z.read(name)
    assert struct.unpack(">i", b[0:4])[0] == 9994, "not a shapefile"
    pos = 100; xs = []; ys = []; n_rec = 0
    while pos + 8 <= len(b):
        _, clen = struct.unpack(">ii", b[pos:pos + 8]); pos += 8
        rec = b[pos:pos + clen * 2]; pos += clen * 2
        if len(rec) < 44: continue
        stype = struct.unpack("<i", rec[0:4])[0]
        if stype not in (3, 5, 13, 15, 23, 25): continue                      # polyline / polygon (with or without Z, M)
        nparts, npts = struct.unpack("<ii", rec[36:44])
        if nparts <= 0 or npts <= 0 or 44 + 4 * nparts + 16 * npts > len(rec): continue
        parts = list(struct.unpack("<%di" % nparts, rec[44:44 + 4 * nparts])) + [npts]
        pts = np.frombuffer(rec, dtype="<f8", count=2 * npts, offset=44 + 4 * nparts).reshape(npts, 2)
        for a, c in zip(parts[:-1], parts[1:]):
            if c - a >= 2:
                xs.append(pts[a:c, 0]); xs.append([np.nan]); ys.append(pts[a:c, 1]); ys.append([np.nan])
        n_rec += 1
    x = np.concatenate(xs).astype(np.float32); y = np.concatenate(ys).astype(np.float32)
    ok = np.isnan(x) | ((np.abs(x) <= 180.01) & (np.abs(y) <= 90.01))
    print(zip_path.split("/")[-1], "| records", n_rec, "| vertices", int((~np.isnan(x)).sum()), "| out-of-range dropped", int((~ok).sum()))
    return x[ok], y[ok]


cx, cy = read_shp_lines(sys.argv[1]); sx, sy = read_shp_lines(sys.argv[2])
np.savez_compressed(sys.argv[3], country_x=cx, country_y=cy, state_x=sx, state_y=sy)
print("written", sys.argv[3])
