# -*- coding: utf-8 -*-
"""从"含新结构的新 T3"自动识别真新增杆/板，并用旧 Wadam 波场加载荷。

【仅在用户明确要求给新增结构加载荷时使用】默认不给新增结构加载荷。
本脚本不修改旧 T3/L3，只读；输出 CSV / 新 L3 / GeniE JS。

识别口径：
  新 T3 中"全部节点坐标都不在旧 T3 节点集合里"的单元 = 候选新增；
  其形心到旧单元形心距离 > --dist 才判为真新增（排除网格重划）。
  L3 的内部号 = GELMNT1 第 2 个字段 ELNO（SIF 10 §5.3.12），不是记录顺序。

用法：
  python new_t3_members.py --old-t3 <WadamRun1>/T3.FEM --new-t3 <新模型>/T3.FEM \
      --g1 <WadamRun1>/G1.SIF --l3 <WadamRun1>/L3.FEM \
      --out-csv new_members_loads.csv [--out-l3 new_L3.FEM] [--out-js dir] \
      [--zoff 2.14899778] [--cm 2.0] [--dist 0.5] [--cases all|1,2]
"""
import argparse, csv, json, os, struct, sys
import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import new_member_wave_loads as core

G_ACC, RHO = core.G_ACC, core.RHO


def parse_t3_full(path):
    """解析 T3：GCOORD、GELMNT1(ELNOX,ELNO,type,nodes)、GELREF1、GBEAMG。

    返回 xyz（按 ELNO 索引，1..N）、elno、etype、conn、area（梁截面积，0=无）。
    """
    coord, elnox, elno, etype, nodes = {}, [], [], [], []
    ref, gb = {}, {}
    cur = None
    with open(path, 'r', errors='replace') as f:
        for ln in f:
            if ln[:1] in (' ', '\t'):
                if cur == 'GELMNT1' and nodes:
                    nodes[-1].extend(int(float(x)) for x in ln.split() if x.strip())
                continue
            tag = ln[:8].strip()
            cur = tag
            v = ln[8:].split()
            if tag == 'GCOORD' and len(v) >= 4:
                coord[int(float(v[0]))] = (float(v[1]), float(v[2]), float(v[3]))
            elif tag == 'GELMNT1' and len(v) >= 3:
                elnox.append(int(float(v[0]))); elno.append(int(float(v[1])))
                etype.append(int(float(v[2]))); nodes.append([])
            elif tag == 'GELREF1' and len(v) >= 2:
                ref[int(float(v[0]))] = int(float(v[1]))
            elif tag == 'GBEAMG' and len(v) >= 4:
                gb[int(float(v[0]))] = (float(v[2]), float(v[3]))   # (A, I)
    n = max(elno)
    xyz = np.zeros((n + 1, 3))
    for k, q in coord.items(): xyz[k] = q
    nn = {15: 2, 24: 4, 25: 3}
    conn = np.zeros((len(elno), 4), np.int32)
    area = np.zeros(len(elno))
    for j, (t, nd) in enumerate(zip(etype, nodes)):
        m = nn.get(t, min(4, len(nd)))
        conn[j, :min(m, len(nd))] = nd[:m]
        if t == 15:
            a = gb.get(ref.get(elno[j], -1), (0.0, 0.0))[0]
            area[j] = a if a > 0 else 0.0
    return dict(xyz=xyz, elnox=np.array(elnox, np.int64), elno=np.array(elno, np.int64),
                etype=np.array(etype, np.int8), conn=conn, area=area)


def t3_index(t, names=('beam', 'shell')):
    """按名称取单元索引：返回 (elem_idx, node_count)。"""
    et = t['etype']
    if names == ('beam',):
        return np.where(et == 15)[0], 2
    if names == ('shell',):
        return np.where((et == 24) | (et == 25))[0], None
    return np.arange(len(et)), None


def elem_centroid(t, idx):
    et, conn, xyz = t['etype'], t['conn'], t['xyz']
    out = np.zeros((len(idx), 3))
    nnd = np.zeros(len(idx), int)
    for j, i in enumerate(idx):
        n = 2 if et[i] == 15 else (4 if et[i] == 24 else 3)
        p = xyz[conn[i, :n]]
        out[j] = p.mean(0); nnd[j] = n
    return out, nnd


def find_new(old, new, dist=0.5):
    """返回新 T3 中真新增的单元索引（bool，按 new 的单元顺序）。"""
    def keys(xyz):
        return {tuple(np.round(r, 6)) for r in xyz if np.abs(r).sum() > 0}
    ko = keys(old['xyz'])
    xyz, et, conn = new['xyz'], new['etype'], new['conn']
    cand = np.zeros(len(et), bool)
    for i in range(len(et)):
        t = et[i]
        n = 2 if t == 15 else (4 if t == 24 else 3)
        nd = conn[i, :n]
        if all(tuple(np.round(xyz[j], 6)) in ko for j in nd):
            continue
        cand[i] = True
    oc, _ = elem_centroid(old, np.arange(len(old['etype'])))
    nc, _ = elem_centroid(new, np.arange(len(new['etype'])))
    d, _ = cKDTree(oc).query(nc, k=1)
    real = cand & (d > dist)
    print('candidate new %d, real new (dist>%.2f m) %d' % (cand.sum(), dist, real.sum()))
    return real, d


def submerged_mask(t, idx, zoff):
    c, _ = elem_centroid(t, idx)
    return c[:, 2] < zoff, c


def plate_area_normal(t, i):
    et, conn, xyz = t['etype'], t['conn'], t['xyz']
    n = 4 if et[i] == 24 else 3
    p = xyz[conn[i, :n]]
    if n == 4:
        v1, v2 = p[2] - p[0], p[3] - p[1]
        a = 0.5 * np.linalg.norm(np.cross(v1, v2))
        nv = np.cross(p[1] - p[0], p[3] - p[0])
    else:
        a = 0.5 * np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0]))
        nv = np.cross(p[1] - p[0], p[2] - p[0])
    ln = np.linalg.norm(nv)
    return a, (nv / ln if ln > 0 else np.zeros(3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--old-t3', required=True)
    ap.add_argument('--new-t3', required=True)
    ap.add_argument('--g1', required=True)
    ap.add_argument('--l3', required=True)
    ap.add_argument('--out-csv', required=True)
    ap.add_argument('--out-l3', default=None)
    ap.add_argument('--out-js', default=None)
    ap.add_argument('--zoff', type=float, default=core.ZOFF)
    ap.add_argument('--cm', type=float, default=2.0)
    ap.add_argument('--dist', type=float, default=0.5)
    ap.add_argument('--cases', default='all')
    a = ap.parse_args()

    print('parsing old T3 ...')
    old = parse_t3_full(a.old_t3)
    print('  %d elems' % len(old['etype']))
    print('parsing new T3 ...')
    new = parse_t3_full(a.new_t3)
    print('  %d elems' % len(new['etype']))
    real, dcen = find_new(old, new, a.dist)

    beams = np.where(real & (new['etype'] == 15))[0]
    shells = np.where(real & ((new['etype'] == 24) | (new['etype'] == 25)))[0]
    mb, cb = submerged_mask(new, beams, a.zoff)
    ms, cs = submerged_mask(new, shells, a.zoff)
    beams, shells = beams[mb], shells[ms]
    print('underwater new beams %d, shells %d' % (len(beams), len(shells)))

    print('parsing G1 ...'); g1 = core.parse_g1(a.g1)
    print('parsing L3 ...'); bus, bel = core.parse_l3(a.l3)
    print('parsing old T3 for hull centroids ...')   # Field 用旧 T3 的湿壳
    xyz_o, elno_o, et_o, conn_o = old['xyz'], old['elno'], old['etype'], old['conn']
    F = core.Field(g1, bus, xyz_o, elno_o, et_o, conn_o, a.zoff)

    nc = len(g1['period'])
    per = np.round(np.asarray(g1['period'], float), 6)
    nper = next(n for n in range(1, nc + 1) if np.array_equal(per, per[np.arange(nc) % n]))
    cases = list(range(nc)) if a.cases == 'all' else [int(x) - 1 for x in a.cases.split(',')]

    # 预取梁几何
    bL, bq = [], []
    for i in beams:
        p = new['xyz'][new['conn'][i, :2]]
        bL.append(np.linalg.norm(p[1] - p[0]))
        bq.append((p[0], p[1], new['area'][i]))
    # 预取板几何
    sA, sN, sC = [], [], []
    for i, cc in zip(shells, cs):
        ar, nv = plate_area_normal(new, i)
        sA.append(ar); sN.append(nv); sC.append(cc)

    rows = []
    for ic in cases:
        c = F.case(ic)
        hdg = (ic // nper) * 15
        for k, i in enumerate(beams):
            p1, p2, A = bq[k]
            s = np.linspace(0.05, 0.95, 5)
            pts = p1[None, :] + s[:, None] * (p2 - p1)[None, :]
            vel = c.velocity(pts[:, 0], pts[:, 1], pts[:, 2] - a.zoff)  # 结构z -> 水动力z
            f = RHO * a.cm * A * (-1j * c.w * vel)
            fm = f.mean(axis=0)
            rows.append(dict(kind='beam', elno=int(new['elno'][i]), T=round(c.T, 3), heading=hdg,
                             x1=p1[0], y1=p1[1], z1=p1[2] - a.zoff, x2=p2[0], y2=p2[1], z2=p2[2] - a.zoff,
                             A=A, L=bL[k],
                             qx_RE=fm[0].real, qx_IM=fm[0].imag, qy_RE=fm[1].real, qy_IM=fm[1].imag,
                             qz_RE=fm[2].real, qz_IM=fm[2].imag,
                             area=0.0, nx=0.0, ny=0.0, nz=0.0, p_RE=0.0, p_IM=0.0))
        for k, i in enumerate(shells):
            cc = sC[k]; zh = cc[2] - a.zoff
            p = c.pressure([cc[0]], [cc[1]], [zh])[0]
            rows.append(dict(kind='shell', elno=int(new['elno'][i]), T=round(c.T, 3), heading=hdg,
                             x1=cc[0], y1=cc[1], z1=zh, x2=0.0, y2=0.0, z2=0.0,
                             A=0.0, L=0.0, qx_RE=0.0, qx_IM=0.0, qy_RE=0.0, qy_IM=0.0,
                             qz_RE=0.0, qz_IM=0.0,
                             area=sA[k], nx=sN[k][0], ny=sN[k][1], nz=sN[k][2],
                             p_RE=p.real, p_IM=p.imag))

    keys = list(rows[0].keys())
    with open(a.out_csv, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print('saved', a.out_csv, len(rows), 'rows')

    meta = dict(zoff=a.zoff, cm=a.cm, dist=a.dist, nper=nper, nc=nc,
                n_beams=int(len(beams)), n_shells=int(len(shells)),
                beams=[int(new['elno'][i]) for i in beams],
                shells=[int(new['elno'][i]) for i in shells])
    meta_path = os.path.splitext(a.out_csv)[0] + '.meta.json'
    json.dump(meta, open(meta_path, 'w'), indent=1)
    print('saved', meta_path)


if __name__ == '__main__':
    main()
