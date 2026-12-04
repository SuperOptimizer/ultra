#!/usr/bin/env -S python3 -I
"""ATLAS-15k parquet -> per-scroll patch files for `ultra band` (src/band.c). A dev tool (needs pyarrow and numpy), not part of the build.
usage: atlas_patches.py PARQUET_DIR IDS.txt OUT_DIR   (IDS.txt: the patch ids to keep, already passed through data_guard)
Writes OUT_DIR/<scroll>.apt: "ATLP1\\0\\0\\0", then per patch char id[64], int32 rows, int32 cols, float32 xyz[rows*cols*3], NaN where x < 0."""
import sys, glob, os, struct
import numpy as np
import pyarrow.parquet as pq
d, ids, out = sys.argv[1:4]
keep = set(open(ids).read().split())
os.makedirs(out, exist_ok=True)
files = {}
n = 0
for f in sorted(glob.glob(os.path.join(d, 'train-*.parquet'))):
    pf = pq.ParquetFile(f)
    for g in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(g, columns=['id', 'scroll', 'x', 'y', 'z'])
        for i, s, x, y, z in zip(*(t[c].to_pylist() for c in ['id', 'scroll', 'x', 'y', 'z'])):
            if i not in keep: continue
            x, y, z = (np.array(a, np.float32) for a in (x, y, z))
            bad = x < 0
            p = np.stack([x, y, z], -1)
            p[bad] = np.nan
            if s not in files:
                files[s] = open(os.path.join(out, s + '.apt'), 'wb'); files[s].write(b'ATLP1\0\0\0')
            files[s].write(i.encode().ljust(64, b'\0') + struct.pack('<ii', x.shape[0], x.shape[1]) + p.astype('<f4').tobytes())
            n += 1
for f in files.values(): f.close()
print(n, 'patches,', len(files), 'scrolls')
