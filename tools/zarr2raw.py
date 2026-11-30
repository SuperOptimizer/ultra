#!/usr/bin/env python3
"""Cut a box out of a remote OME-zarr (v2, blosc, uint8) level into a raw file for `ultra read`.

    zarr2raw.py URL LEVEL Z0 NZ Y0 NY X0 NX OUT.raw        (needs: numpy, requests, numcodecs)
"""
import concurrent.futures as cf
import sys

import numpy as np
import requests
from numcodecs import Blosc

base, lvl = sys.argv[1], sys.argv[2]
z0, nz, y0, ny, x0, nx = (int(a) for a in sys.argv[3:9])
out = sys.argv[9]
meta = requests.get(f"{base}/{lvl}/.zarray", timeout=60).json()
c = meta["chunks"][0]
assert meta["dtype"] == "|u1" and meta["chunks"] == [c, c, c], meta
vol = np.lib.format.open_memmap(out + ".npy", mode="w+", dtype=np.uint8, shape=(nz, ny, nx))
dec, ses = Blosc(), requests.Session()


def get(t):
    for attempt in range(5):
        try:
            r = ses.get(f"{base}/{lvl}/{t[0]}/{t[1]}/{t[2]}", timeout=120)
            if r.status_code == 404:
                return t, None  # an absent chunk is fill (0)
            r.raise_for_status()
            return t, np.frombuffer(dec.decode(r.content), np.uint8).reshape(c, c, c)
        except Exception:
            if attempt == 4:
                raise


jobs = [(a, b, d) for a in range(z0 // c, (z0 + nz - 1) // c + 1) for b in range(y0 // c, (y0 + ny - 1) // c + 1)
        for d in range(x0 // c, (x0 + nx - 1) // c + 1)]
with cf.ThreadPoolExecutor(16) as ex:
    for (cz, cy, cx), a in ex.map(get, jobs):
        if a is None:
            continue
        zs, ze = max(cz * c, z0), min(cz * c + c, z0 + nz)
        ys, ye = max(cy * c, y0), min(cy * c + c, y0 + ny)
        xs, xe = max(cx * c, x0), min(cx * c + c, x0 + nx)
        vol[zs - z0:ze - z0, ys - y0:ye - y0, xs - x0:xe - x0] = a[zs - cz * c:ze - cz * c, ys - cy * c:ye - cy * c, xs - cx * c:xe - cx * c]
np.asarray(vol).tofile(out)
print(f"{out}: {nx} x {ny} x {nz} uint8 (the .npy beside it is the same data and can be deleted)")
