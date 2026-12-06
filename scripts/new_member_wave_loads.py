"""新增杆/板的波浪载荷（免重跑 Wadam）。

【路线 B：只给新增构件】旧 L3 没有记录的新杆/新板用本脚本。
**默认不执行**：新增结构默认不加载；仅当用户明确要求“给新增结构加载荷”时使用，
并先向用户说明这是波场重建值（与旧构件搬来的 L3 载荷不是同一来源）。
旧构件不在本 skill 范围（见 sesam-wadam-genie-loads），本脚本不修改旧流程的任何文件。
详见 references/wave-loads-new-members.md §0。

数据：G1.SIF（自由面 eta）+ L3.FEM（湿表面压力 BEUSLO、杆件线载 BELOAD1）+ T3.FEM（几何）
方法：局部平面波斑块拟合自由面 eta -> 复波场；近结构 2 m 内用实测压力斑块混合；
      杆按 Morison 惯性力、板按复压力加载。
详见 references/wave-loads-new-members.md。

用法：
  python new_member_wave_loads.py --g1 G1.SIF --l3 L3.FEM --t3 T3.FEM \
      --members members.csv --out loads.csv [--cases all|2,3,26] [--max-cases 3]
"""
import argparse, csv, re, struct, sys, os
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import brentq

G_ACC = 9.80665
RHO = 1025.0
DEPTH = 26.10
ZOFF = 2.14899778          # 结构 z -> 水动力 z 的平移量：z_hydro = z_struct - ZOFF
                           # QY=2.14899778；ZC=15.5，务必按项目改
R_NEAR = 2.0
K_ETA = 24
K_HULL = 60
TH_ETA = np.deg2rad(np.arange(0, 360, 20))    # 18 方向
TH_HULL = np.deg2rad(np.arange(0, 360, 30))   # 12 方向
NUM = re.compile(r'[-+]?\d+\.\d+E[-+]\d+|[-+]?\d+\.\d+|[-+]?\d+')


# ---------------- G1.SIF ----------------
def parse_g1(path):
    lines = open(path, 'r', errors='replace').readlines()
    rec = re.compile(r'^([A-Z][A-Z0-9_]{1,7})\s')
    recs, cur = [], None
    for i, ln in enumerate(lines):
        m = rec.match(ln)
        if m and ln[:8].strip() == m.group(1):
            if cur: cur['end'] = i
            cur = {'name': m.group(1), 'start': i, 'end': None}
            recs.append(cur)
    if cur: cur['end'] = len(lines)

    def nums(ln): return [float(x) for x in NUM.findall(ln[8:])]
    def body(r):
        out = []
        for ln in lines[r['start'] + 1:r['end']]: out += NUM.findall(ln)
        return [float(t) for t in out]

    coord = {}
    for r in recs:
        if r['name'] == 'GCOORD':
            v = nums(lines[r['start']])
            if len(v) >= 4: coord[int(v[0])] = (v[1], v[2], v[3])
    ids = sorted(coord)
    xyz = np.array([coord[i] for i in ids], float)

    # WSURFACE 头 4 个数 = [记录标识, 工况号, 段号, 总点数]：
    #   段号 1 标识 1022；段号 2 标识 QY=218、ZC=314（不固定，故按段号识别）
    chunks = {}
    for r in recs:
        if r['name'] != 'WSURFACE': continue
        h = nums(lines[r['start']])
        if len(h) < 4: continue
        seg = int(round(h[2]))
        if seg not in (1, 2): continue
        case = int(round(h[1])); t = body(r)[4:]
        if len(t) % 3: continue
        tri = np.array(t).reshape(-1, 3)
        if len(tri) == 0: continue
        chunks.setdefault(case, {})[seg] = tri
    nc = max(chunks)
    eta = np.zeros((nc, len(ids)), complex)
    for c in range(1, nc + 1):
        for seg in (1, 2):
            tri = chunks[c].get(seg)
            if tri is None: continue
            idx = np.round(tri[:, 0]).astype(int) - 1
            eta[c - 1, idx] = tri[:, 1] + 1j * tri[:, 2]

    mot = {}
    for r in recs:
        if r['name'] == 'W1MOTION':
            h = nums(lines[r['start']])
            mot[int(round(h[2]))] = body(r)
    motion = np.array([mot[c] for c in range(1, nc + 1)], float).reshape(nc, 6, 2)
    motion = motion[:, :, 0] + 1j * motion[:, :, 1]

    dres = {}
    for r in recs:
        if r['name'] == 'WDRESREF':
            h = nums(lines[r['start']])
            dres[int(round(h[1]))] = body(r)
    omega = np.array([dres[c][5] for c in range(1, nc + 1)])
    return dict(xyz=xyz, eta=eta, motion=motion, omega=omega, period=2 * np.pi / omega)


# ---------------- L3.FEM (binary) ----------------
def parse_l3(path):
    data = open(path, 'rb').read()
    n = len(data)

    def records():
        off, name, chunks = 1, None, []
        while off < n:
            L = data[off]; off += 1
            if off + L + 1 > n: break
            label = data[off:off + 8]
            body = data[off + 8:off + L]
            off += L + 1
            if label.strip() == b'':
                if name is not None: chunks.append(body)
            else:
                if name is not None: yield name, b''.join(chunks)
                name = label.decode('latin1').strip(); chunks = [body]
        if name is not None: yield name, b''.join(chunks)

    bus, bel = [], []
    for name, buf in records():
        nw = len(buf) // 4
        if name == 'BEUSLO':
            v = struct.unpack('<%df' % nw, buf[:4 * nw])
            llc, lotyp, cplx, layer, elno, ndof, intno, side = v[:8]
            nd = int(round(ndof))
            r = list(v[8:8 + nd]); im = list(v[8 + nd:8 + 2 * nd]) if cplx else [0.0] * nd
            r += [0.0] * (4 - len(r)); im += [0.0] * (4 - len(im))
            bus.append((llc, elno, side, *r[:4], *im[:4]))
        elif name == 'BELOAD1':
            v = struct.unpack('<%df' % nw, buf[:4 * nw])
            llc, lotyp, cplx, opt, elno, l1, l2, ndof, intno = v[:9]
            nd = int(round(ndof))
            r = list(v[9:9 + nd]); im = list(v[9 + nd:9 + 2 * nd]) if cplx else [0.0] * nd
            r += [0.0] * (6 - len(r)); im += [0.0] * (6 - len(im))
            bel.append((llc, elno, l1, l2, 0.0, *r[:6], *im[:6]))
    return np.array(bus, np.float32), np.array(bel, np.float32)


# ---------------- T3.FEM (text) ----------------
def parse_t3(path):
    coord, elems = {}, {}
    lines = open(path, 'r', errors='replace').readlines()
    i, n = 0, len(lines)
    while i < n:
        ln = lines[i]; nm = ln[:8].strip()
        if nm == 'GCOORD':
            p = ln[8:].split()
            if len(p) >= 4: coord[int(float(p[0]))] = (float(p[1]), float(p[2]), float(p[3]))
            i += 1
        elif nm == 'GELMNT1':
            p = ln[8:].split()
            elno = int(float(p[0])); et = int(float(p[2]))
            want = {15: 2, 24: 4, 25: 3}.get(et, 4)
            nodes, j = [], i + 1
            while j < n and not lines[j][:8].strip():
                nodes += [int(float(x)) for x in lines[j][8:].split()]; j += 1
            elems[elno] = (et, nodes[:want]); i = j
        else:
            i += 1
    xyz = np.zeros((max(coord) + 1, 3))
    for k, v in coord.items(): xyz[k] = v
    elno = np.array(list(elems.keys()), np.int32)
    etype = np.array([v[0] for v in elems.values()], np.int8)
    conn = np.zeros((len(elems), 4), np.int32)
    for j, v in enumerate(elems.values()): conn[j, :len(v[1])] = v[1]
    return xyz, elno, etype, conn


# ---------------- field ----------------
def k_of(T):
    w = 2 * np.pi / T; k = w * w / G_ACC
    for _ in range(80): k = w * w / G_ACC / np.tanh(k * DEPTH)
    return k


def kn_list(w, m=2):
    K = w * w / G_ACC; out = []
    for j in range(1, m + 1):
        lo, hi = (j - .5) * np.pi / DEPTH + 1e-9, j * np.pi / DEPTH - 1e-9
        out.append(brentq(lambda kk: kk * np.tan(kk * DEPTH) + K, lo, hi, xtol=1e-12))
    return out


class Field:
    def __init__(self, g1, bus, xyz, elno, etype, conn, zoff=ZOFF):
        self.xyz, self.elno, self.etype, self.conn = xyz, elno, etype, conn
        self.zoff = zoff
        self.xf, self.yf = g1['xyz'][:, 0], g1['xyz'][:, 1]
        self.eta = g1['eta']; self.period = g1['period']
        self.tree_fs = cKDTree(np.column_stack([self.xf, self.yf]))
        self.llc = bus[:, 0].astype(int); self.bus = bus
        shell = np.where((etype == 24) | (etype == 25))[0]
        self.eleno = elno[shell]
        ec = np.zeros((len(shell), 3)); nn = np.zeros(len(shell), int)
        for j, idx in enumerate(shell):
            et = etype[idx]; nd = conn[idx]
            p = xyz[nd[:4]] if et == 24 else xyz[nd[:3]]
            nn[j] = len(p); ec[j] = p.mean(0); ec[j, 2] -= zoff
        self.ec, self.ennd = ec, nn
        self.eidx = {int(e): j for j, e in enumerate(self.eleno)}

    def case(self, ic):
        return Case(self, ic)


class Case:
    def __init__(self, F, ic):
        self.F = F; self.ic = ic
        self.T = F.period[ic]; self.w = 2 * np.pi / self.T; self.k = k_of(self.T)
        sl = F.bus[F.llc == ic + 2]
        pts, pv = [], []
        for j, e in enumerate(sl[:, 1].astype(int)):
            kk = F.eidx.get(int(e))
            if kk is None: continue
            n = F.ennd[kk]; P = sl[j, 3:3 + n] + 1j * sl[j, 7:7 + n]
            pts.append(F.ec[kk]); pv.append(P.mean())
        self.hpts = np.array(pts); self.hp = np.array(pv)
        self.htree = cKDTree(self.hpts)

    def Z(self, z):
        z = np.clip(np.atleast_1d(z).astype(float), -DEPTH, 0)
        return np.cosh(self.k * (z + DEPTH)) / np.cosh(self.k * DEPTH)

    def eta_patch(self, x, y, need_grad=False):
        x = np.atleast_1d(x).astype(float); y = np.atleast_1d(y).astype(float)
        e = np.zeros(len(x), complex); gx = np.zeros(len(x), complex); gy = np.zeros(len(x), complex)
        for i in range(len(x)):
            d, j = self.F.tree_fs.query([x[i], y[i]], k=K_ETA)
            qx, qy, b = self.F.xf[j], self.F.yf[j], self.F.eta[self.ic][j]
            wt = np.exp(-(d / 18.0) ** 2)
            E0 = np.exp(-1j * self.k * (qx[:, None] * np.cos(TH_ETA)[None, :] + qy[:, None] * np.sin(TH_ETA)[None, :]))
            A = np.hstack([E0, np.ones((len(j), 1))]) * wt[:, None]
            A = np.vstack([A, np.sqrt(1e-3) * np.eye(A.shape[1])])
            bb = np.concatenate([b * wt, np.zeros(A.shape[1])])
            c, *_ = np.linalg.lstsq(A, bb, rcond=None)
            e0 = np.exp(-1j * self.k * (x[i] * np.cos(TH_ETA) + y[i] * np.sin(TH_ETA)))
            e[i] = np.r_[e0, 1.0] @ c
            if need_grad:
                gx[i] = np.r_[-1j * self.k * np.cos(TH_ETA) * e0, 0.0] @ c
                gy[i] = np.r_[-1j * self.k * np.sin(TH_ETA) * e0, 0.0] @ c
        return (e, gx, gy) if need_grad else e

    def p_hull_patch(self, x, y, z):
        x = np.atleast_1d(x).astype(float); y = np.atleast_1d(y).astype(float); z = np.atleast_1d(z).astype(float)
        out = np.zeros(len(x), complex)
        for i in range(len(x)):
            d, j = self.htree.query([x[i], y[i], z[i]], k=K_HULL)
            q, b, wt = self.hpts[j], self.hp[j], np.exp(-(d / 6.0) ** 2)
            Eh = np.exp(-1j * self.k * (q[:, None, 0] * np.cos(TH_HULL)[None, :] + q[:, None, 1] * np.sin(TH_HULL)[None, :]))
            A = np.hstack([Eh, np.ones((len(j), 1))]) * wt[:, None]
            A = np.vstack([A, np.sqrt(1e-6) * np.eye(A.shape[1])])
            bb = np.concatenate([b * wt, np.zeros(A.shape[1])])
            c, *_ = np.linalg.lstsq(A, bb, rcond=None)
            e0 = np.exp(-1j * self.k * (x[i] * np.cos(TH_HULL) + y[i] * np.sin(TH_HULL)))
            out[i] = (np.r_[e0, 1.0] @ c) * self.Z(z[i])[0] / max(float(self.Z(np.mean(q[:, 2]))[0]), 1e-9)
        return out

    def pressure(self, x, y, z):
        x = np.atleast_1d(x).astype(float); y = np.atleast_1d(y).astype(float); z = np.atleast_1d(z).astype(float)
        e = self.eta_patch(x, y)
        p_far = -RHO * G_ACC * e * self.Z(z)
        d, _ = self.htree.query(np.column_stack([x, y, z]), k=1)
        w = np.exp(-(d / R_NEAR) ** 2)
        p = p_far.copy()
        m = w > 0.01
        if m.any():
            p[m] = (1 - w[m]) * p_far[m] + w[m] * self.p_hull_patch(x[m], y[m], z[m])
        return p

    def velocity(self, x, y, z):
        e, gx, gy = self.eta_patch(x, y, need_grad=True)
        z = np.atleast_1d(z).astype(float)
        Z = self.Z(z); dZ = self.k * np.sinh(self.k * (np.clip(z, -DEPTH, 0) + DEPTH)) / np.cosh(self.k * DEPTH)
        u = -(1j * G_ACC / self.w) * gx * Z
        v = -(1j * G_ACC / self.w) * gy * Z
        w = -(1j * G_ACC / self.w) * e * dZ
        return np.column_stack([u, v, w])


def read_members(path):
    cols = ['type', 'id', 'x1', 'y1', 'z1', 'x2', 'y2', 'z2', 'D', 'Cm', 'area', 'nx', 'ny', 'nz']
    out = []
    with open(path, newline='', encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            out.append({k: (r.get(k) or '').strip() for k in cols})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--g1', required=True)
    ap.add_argument('--l3', required=True)
    ap.add_argument('--t3', required=True)
    ap.add_argument('--members', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cases', default='all')
    ap.add_argument('--max-cases', type=int, default=0)
    ap.add_argument('--zoff', type=float, default=ZOFF)
    a = ap.parse_args()

    print('parsing G1 ...'); g1 = parse_g1(a.g1)
    print('parsing L3 ...'); bus, bel = parse_l3(a.l3)
    print('parsing T3 ...'); xyz, elno, etype, conn = parse_t3(a.t3)
    F = Field(g1, bus, xyz, elno, etype, conn, a.zoff)
    members = read_members(a.members)
    # 成员坐标必须是水动力坐标（z=0 为静水面）；z>0 会被 Z0 截断到水面，载荷偏大
    print('members (hydrodynamic z, z=0 = still water level):')
    for m in members:
        zz = [float(m['z1'])] + ([float(m['z2'])] if m['type'].lower() == 'rod' else [])
        print('  %-6s %-6s z=%s  (submerged %s m)' % (
            m['type'], m['id'], '/'.join('%.2f' % z for z in zz), '/'.join('%.2f' % (-z) for z in zz)))
        if max(zz) > 0:
            print('  [WARN] z>0 is above still water level; members.csv must use hydrodynamic z '
                  '(z=0 at waterline), NOT structural z. --zoff applies only to T3 hull centroids.')
    nc = len(g1['period'])
    # 工况排序为"周期在内、浪向在外"：推断每个浪向的周期数（QY=4、ZC=6）
    per = np.round(np.asarray(g1['period'], float), 6)
    nper = next(n for n in range(1, nc + 1) if np.array_equal(per, per[np.arange(nc) % n]))
    cases = list(range(nc)) if a.cases == 'all' else [int(x) - 1 for x in a.cases.split(',')]
    if a.max_cases: cases = cases[:a.max_cases]

    rows = []
    for ic in cases:
        c = F.case(ic)
        rec = {'case': ic + 1, 'T': round(c.T, 3), 'heading': (ic // nper) * 15}
        for m in members:
            t = m['type'].lower(); mid = m['id']
            p1 = np.array([float(m['x1']), float(m['y1']), float(m['z1'])])
            if t == 'rod':
                p2 = np.array([float(m['x2']), float(m['y2']), float(m['z2'])])
                s = np.linspace(0, 1, 5)
                pts = p1[None, :] + s[:, None] * (p2 - p1)[None, :]
                vel = c.velocity(pts[:, 0], pts[:, 1], pts[:, 2])
                f = RHO * float(m['Cm']) * (np.pi * float(m['D']) ** 2 / 4) * (-1j * c.w * vel)
                fm = f.mean(axis=0)
                Ln = np.linalg.norm(p2 - p1)
                rec[f'{mid}_Fx_RE'], rec[f'{mid}_Fx_IM'] = fm[0].real * Ln, fm[0].imag * Ln
                rec[f'{mid}_Fy_RE'], rec[f'{mid}_Fy_IM'] = fm[1].real * Ln, fm[1].imag * Ln
                rec[f'{mid}_Fz_RE'], rec[f'{mid}_Fz_IM'] = fm[2].real * Ln, fm[2].imag * Ln
            elif t == 'plate':
                n = np.array([float(m['nx']), float(m['ny']), float(m['nz'])])
                n = n / np.linalg.norm(n)
                p = c.pressure([p1[0]], [p1[1]], [p1[2]])[0]
                rec[f'{mid}_p_RE'], rec[f'{mid}_p_IM'] = p.real, p.imag
                Fn = p * float(m['area'])
                rec[f'{mid}_Fn_RE'], rec[f'{mid}_Fn_IM'] = Fn.real, Fn.imag
        rows.append(rec)
    keys = list(rows[0].keys())
    with open(a.out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print('saved', a.out, len(rows), 'cases')


if __name__ == '__main__':
    main()
