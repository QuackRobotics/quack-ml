# SPDX-FileCopyrightText: 2026 QuackRobotics
# SPDX-License-Identifier: MIT
"""Chief 2026-11-24 15:52/15:58/16:41: mass regression on Woz head_grams_v1 rows at quack-core PR #8 f8e96d5 ("Row + eye light" table,
proto + final disc; masses unchanged vs 3fb2e91, CoM z -0.03..-0.04 mm). Parent MJCF 968b18de; only head_assembly <inertial> changed,
Woz full inertia (Ixx Iyy Izz Ixy Ixz Iyz, about CoM, head_assembly axes). Light DR k00..63 = same method as head/dr/build_dr.py
(rng(20261124+k), 15 link masses x U(0.9,1.1), floor mu U(0.5,1.0)); paired check vs dr_ctrl_k00 and dr_ctrl_k63. Refuses to overwrite."""
import hashlib, os, re
import numpy as np, mujoco
X = os.path.expanduser('~/quack-core/hinton/torque_v2/pg/playground/open_duck_mini_v2/xmls')
src = open(f'{X}/open_duck_mini_v2.xml').read(); assert hashlib.sha256(src.encode()).hexdigest().startswith('968b18de')
OLD = '<inertial pos="0.00815416 -0.00390754 0.0227726" mass="0.406607"\n                  fullinertia="0.00244627 0.0016864 0.00108002 -2.02404e-06 9.2382e-05 -1.84944e-05"/>'
assert src.count(OLD) == 1
c0 = np.array([8.15416, -3.90754, 22.7726])
SRC = 'Woz head_grams_v1 @ quack-core f8e96d5'
V = {  # name: (g, CoM mm, fullinertia kg m^2, label)
 'f8A_p':    (417.16, [8.368, -1.702, 22.509], [2.46383e-3, 1.68344e-3, 1.10308e-3, -8.47526e-6, 9.21237e-5, 2.01909e-6], 'A 414.2 proto'),
 'f8_410p':  (413.13, [8.215, -4.200, 22.858], [2.46501e-3, 1.68060e-3, 1.10589e-3, -3.90085e-6, 9.09308e-5, -3.26472e-6], '410.0 proto, ballast 4.06 g'),
 'f8_407p':  (410.50, [8.178, -4.200, 22.913], [2.45544e-3, 1.68005e-3, 1.09663e-3, -3.36325e-6, 9.07121e-5, -4.72392e-6], '407.4 proto, ballast 2.93 g'),
 'f8A_f':    (418.67, [8.375, -1.695, 22.201], [2.47731e-3, 1.69450e-3, 1.10550e-3, -8.48033e-6, 9.23791e-5, 2.12230e-6], 'A 414.2 final disc'),
 'f8_410f':  (414.73, [8.223, -4.200, 22.545], [2.47903e-3, 1.69176e-3, 1.10876e-3, -3.90306e-6, 9.12066e-5, -2.82186e-6], '410.0 final disc, ballast 4.16 g'),
 'f8_407f':  (412.10, [8.186, -4.200, 22.598], [2.46947e-3, 1.69122e-3, 1.09950e-3, -3.36546e-6, 9.09929e-5, -4.28106e-6], '407.4 final disc, ballast 3.02 g'),
}
scene = open(f'{X}/scene_flat_terrain.xml').read()
FL = 'priority="1" friction="0.6" condim="3"'; assert scene.count(FL) == 1
PAT = re.compile(r'(<inertial pos="[^"]*" mass=")([0-9.eE+-]+)(")')
for k, (g, c, I, lab) in V.items():
    c = np.array(c); I6 = np.array(I); M = np.array([[I6[0],I6[3],I6[4]],[I6[3],I6[1],I6[5]],[I6[4],I6[5],I6[2]]])
    ev = np.linalg.eigvalsh(M); assert np.all(ev > 0) and ev[0] + ev[1] >= ev[2], 'inertia not physical'
    new = (f'<!-- {SRC}: {lab}: {g:.3f} g, CoM {tuple(np.round(c,3))} mm head_assembly (massf8/build.py) -->\n'
           f'                <inertial pos="{c[0]/1000:.6f} {c[1]/1000:.6f} {c[2]/1000:.6f}" mass="{g/1000:.6f}"\n'
           f'                  fullinertia="' + ' '.join(f'{v:.6g}' for v in I) + '"/>')
    p = f'{X}/open_duck_mini_v2_{k}.xml'; s = f'{X}/scene_flat_terrain_{k}.xml'
    assert not os.path.exists(p) and not os.path.exists(s), f'REFUSE {p}'
    body = src.replace(OLD, new); open(p, 'w').write(body)
    sc = scene.replace('<include file="open_duck_mini_v2.xml"/>', f'<include file="open_duck_mini_v2_{k}.xml"/>'); assert sc != scene; open(s, 'w').write(sc)
    m = mujoco.MjModel.from_xml_path(s); hb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'head_assembly')
    assert abs(m.body_mass[hb]*1000 - g) < 1e-3
    print(f'{k}: {lab} | {g:.2f} g (+{g-406.607:.2f}) | CoM d ({c[0]-c0[0]:+.3f}, {c[1]-c0[1]:+.3f}, {c[2]-c0[2]:+.3f}) mm | sha256 {hashlib.sha256(body.encode()).hexdigest()[:8]} | total {m.body_mass.sum()*1000:.2f} g')
    for d in range(64):
        rng = np.random.default_rng(20261124 + d); f = rng.uniform(0.9, 1.1, 15); mu = rng.uniform(0.5, 1.0)
        assert len(PAT.findall(body)) == 15; it = iter(f)
        out = PAT.sub(lambda mo: f'{mo.group(1)}{float(mo.group(2))*next(it):.6g}{mo.group(3)}', body)
        p2 = f'{X}/dr_{k}_k{d:02d}.xml'; s2 = f'{X}/dr_scene_{k}_k{d:02d}.xml'
        assert not os.path.exists(p2) and not os.path.exists(s2), f'REFUSE {p2}'
        h, rest = out.split('\n', 1); open(p2, 'w').write(h + f'\n<!-- DR draw {d}: mass factors {np.round(f,4).tolist()} floor mu {mu:.4f} (massf8/build.py) -->\n' + rest)
        sc2 = scene.replace('<include file="open_duck_mini_v2.xml"/>', f'<include file="dr_{k}_k{d:02d}.xml"/>').replace(FL, f'priority="1" friction="{mu:.4f}" condim="3"')
        open(s2, 'w').write(sc2); mujoco.MjModel.from_xml_path(s2)
    for d in (0, 63):
        a = open(f'{X}/dr_ctrl_k{d:02d}.xml').read().split('\n')[1].split('(')[0]; b = open(f'{X}/dr_{k}_k{d:02d}.xml').read().split('\n')[1].split('(')[0]
        assert a == b, f'draws not paired k{d}'
        a2 = open(f'{X}/dr_scene_ctrl_k{d:02d}.xml').read(); b2 = open(f'{X}/dr_scene_{k}_k{d:02d}.xml').read()
        assert a2.replace(f'dr_ctrl_k{d:02d}', 'X') == b2.replace(f'dr_{k}_k{d:02d}', 'X'), f'scene not paired k{d}'
print('BUILD OK')
