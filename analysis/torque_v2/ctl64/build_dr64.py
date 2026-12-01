# SPDX-FileCopyrightText: 2026 QuackRobotics
# SPDX-License-Identifier: MIT
"""Chief 2026-11-24 15:45 (B/C): extend the paired light-DR set from 32 to 64 draws for rows ctrl and woz412.
Same method as head/dr/build_dr.py: draw k uses rng(20261124+k), 15 link masses x U(0.9,1.1), floor mu U(0.5,1.0), inertia not scaled.
k00 is regenerated in memory for both rows and must equal the existing files byte for byte (same method). Writes k32..k63 only; refuses to overwrite."""
import os, re
import numpy as np
X = os.path.expanduser('~/quack-core/hinton/torque_v2/pg/playground/open_duck_mini_v2/xmls')
ROWS = {'ctrl': 'open_duck_mini_v2.xml', 'woz412': 'open_duck_mini_v2_woz412.xml'}
TAG = {'ctrl': 'build_dr.py', 'woz412': 'w412/build.py'}  # provenance tag in the header comment of the original k00-k31 files
scene = open(f'{X}/scene_flat_terrain.xml').read(); FL = 'priority="1" friction="0.6" condim="3"'; assert scene.count(FL) == 1
PAT = re.compile(r'(<inertial pos="[^"]*" mass=")([0-9.eE+-]+)(")')
def gen(r, k):
    rng = np.random.default_rng(20261124 + k); f = rng.uniform(0.9, 1.1, 15); mu = rng.uniform(0.5, 1.0)
    src = open(f'{X}/{ROWS[r]}').read(); assert len(PAT.findall(src)) == 15
    it = iter(f); out = PAT.sub(lambda mo: f'{mo.group(1)}{float(mo.group(2))*next(it):.6g}{mo.group(3)}', src)
    h, rest = out.split('\n', 1)
    x = h + f'\n<!-- DR draw {k}: mass factors {np.round(f,4).tolist()} floor mu {mu:.4f} ({TAG[r]}) -->\n' + rest
    sc = scene.replace('<include file="open_duck_mini_v2.xml"/>', f'<include file="dr_{r}_k{k:02d}.xml"/>').replace(FL, f'priority="1" friction="{mu:.4f}" condim="3"')
    return x, sc, mu
for r in ROWS:
    for k in (0, 10, 31):
        x, sc, _ = gen(r, k)
        assert x == open(f'{X}/dr_{r}_k{k:02d}.xml').read(), f'{r} k{k} model differs'
        assert sc == open(f'{X}/dr_scene_{r}_k{k:02d}.xml').read(), f'{r} k{k} scene differs'
    print(r, 'k00/k10/k31 regenerate byte-identical')
for k in range(32, 64):
    for r in ROWS:
        x, sc, mu = gen(r, k); p = f'{X}/dr_{r}_k{k:02d}.xml'; s = f'{X}/dr_scene_{r}_k{k:02d}.xml'
        assert not os.path.exists(p) and not os.path.exists(s), f'REFUSE {p}'
        open(p, 'w').write(x); open(s, 'w').write(sc)
    print(f'k{k} mu {mu:.3f}', end='; ')
print()
