# -*- coding: utf-8 -*-
"""把旧 L3 映射到"含新结构的新 T3"，并为真新增构件补写波浪载荷，生成新 L3.FEM。

【仅在用户明确要求给新增结构加载荷时使用】默认不给新增结构加载荷。

编号口径（SIF 10 §5.3.12）：
  L3 的单元号 = GELMNT1 的 ELNO（第 2 个字段，1..N 连续），不是外部号 ELNOX、也不是记录顺序。

用法：
  python build_new_t3_l3.py --old-t3 <WadamRun1>/T3.FEM --new-t3 <新模型>/T3.FEM \
      --l3 <WadamRun1>/L3.FEM --new-csv new_members_loads.csv \
      --out new_L3.FEM [--report mapping.txt] [--cell 0.5] [--max-dist 0.5]

new_members_loads.csv 由 new_t3_members.py 生成（列含 kind, elno, T, heading, qx_RE..., p_RE...）。
"""
import argparse, csv, os, struct, sys, time
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--old-t3', required=True)
p.add_argument('--new-t3', required=True)
p.add_argument('--l3', required=True)
p.add_argument('--new-csv', required=True)
p.add_argument('--out', required=True)
p.add_argument('--report', default=None)
p.add_argument('--cell', type=float, default=0.5)
p.add_argument('--max-dist', type=float, default=0.5)
p.add_argument('--waterline', type=float, default=None,
               help='结构坐标水线 z；用于 LC1 静水压力（新增壳）')
a = p.parse_args()

t0 = time.time()


def parse_t3(path):
    """返回 (coord, elems)，elems: elno -> (type, nodes, elnox)。"""
    coord, elems = {}, []
    nodes, cur = [], None
    with open(path, 'r', errors='replace') as f:
        for ln in f:
            if ln[:1] in (' ', '\t'):
                if cur == 'GELMNT1' and nodes:
                    nodes[-1].extend(int(float(x)) for x in ln.split() if x.strip())
                continue
            tag = ln[:8].strip(); cur = tag
            v = ln[8:].split()
            if tag == 'GCOORD':
                coord[int(float(v[0]))] = (float(v[1]), float(v[2]), float(v[3]))
            elif tag == 'GELMNT1':
                elems.append((int(float(v[1])), int(float(v[2])), int(float(v[0])), []))
                nodes.append(elems[-1][3])
    return coord, {e[0]: (e[1], e[2], e[3]) for e in elems}


def rkey(q):
    return (round(q[0], 3), round(q[1], 3), round(q[2], 3))


def skey(coord, nd):
    pts = []
    for n in nd:
        q = coord.get(n)
        if q is None:
            return None
        pts.append(rkey(q))
    return tuple(sorted(pts))


print('parsing old T3 ...')
coo, eo = parse_t3(a.old_t3)
print('parsing new T3 ...')
con, en = parse_t3(a.new_t3)
print('  old %d elems, new %d elems  t=%.1fs' % (len(eo), len(en), time.time() - t0))

# 几何索引：旧单元 -> 新 ELNO
new_beam, new_shell = {}, {}
for elno, (t, elnox, nd) in en.items():
    if t == 15 and len(nd) >= 2:
        k = skey(con, nd[:2])
        if k: new_beam[k] = elno
    elif t in (24, 25, 26) and len(nd) >= 3:
        k = skey(con, nd)
        if k: new_shell[k] = elno

CELL = a.cell
grid_b, grid_s = {}, {}
for elno, (t, elnox, nd) in en.items():
    if t == 15 and len(nd) >= 2 and nd[0] in con and nd[1] in con:
        c = ((con[nd[0]][0] + con[nd[1]][0]) / 2, (con[nd[0]][1] + con[nd[1]][1]) / 2,
             (con[nd[0]][2] + con[nd[1]][2]) / 2)
        grid_b.setdefault((int(c[0] // CELL), int(c[1] // CELL), int(c[2] // CELL)), []).append((elno, c))
    elif t in (24, 25, 26) and nd:
        ps = [con[n] for n in nd if n in con]
        if ps:
            c = tuple(sum(q[i] for q in ps) / len(ps) for i in range(3))
            grid_s.setdefault((int(c[0] // CELL), int(c[1] // CELL), int(c[2] // CELL)), []).append((elno, c, len(nd)))


def nearest(grid, pt, want=None):
    if pt is None:
        return None
    ix, iy, iz = (int(pt[i] // CELL) for i in range(3))
    best, bd = None, a.max_dist ** 2
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                for it in grid.get((ix + dx, iy + dy, iz + dz), ()):
                    if want is not None and len(it) > 2 and it[2] != want:
                        continue
                    d = sum((it[1][i] - pt[i]) ** 2 for i in range(3))
                    if d < bd:
                        bd, best = d, it[0]
    return best


def mid(coord, nd):
    if not nd or len(nd) < 2 or nd[0] not in coord or nd[1] not in coord:
        return None
    u, v = coord[nd[0]], coord[nd[1]]
    return tuple((u[i] + v[i]) / 2 for i in range(3))


# 节点号映射：旧节点 -> 新节点（按坐标）
new_node = {rkey(q): n for n, q in con.items()}
node_map = {}
for n, q in coo.items():
    nn = new_node.get(rkey(q))
    if nn is not None:
        node_map[n] = nn
print('node map %d / %d old nodes' % (len(node_map), len(coo)))


def emap_old2new(elno, kind):
    """旧 ELNO -> (新 ELNO, 'exact'|'near')；找不到返回 (None, None)。"""
    q = eo.get(elno)
    if q is None:
        return None, None
    t, elnox, nd = q
    if kind == 'beam':
        k = skey(coo, nd[:2])
        if k and k in new_beam: return new_beam[k], 'exact'
        n = nearest(grid_b, mid(coo, nd))
        return n, ('near' if n else None)
    k = skey(coo, nd)
    if k and k in new_shell: return new_shell[k], 'exact'
    ps = [coo[n] for n in nd if n in coo]
    if not ps: return None, None
    pt = tuple(sum(q2[i] for q2 in ps) / len(ps) for i in range(3))
    n = nearest(grid_s, pt, want=len(nd))
    return n, ('near' if n else None)


# ---------- 新构件载荷 ----------
rows = list(csv.DictReader(open(a.new_csv, encoding='utf-8-sig')))
print('new-member rows', len(rows))
per = sorted({round(float(r['T']), 6) for r in rows})
nper = len(per)
T0 = per[0]
new_recs = {'BEUSLO': [], 'BELOAD1': []}
for r in rows:
    lc = 2 + int(round(float(r['heading']) / 15)) * nper + per.index(round(float(r['T']), 6))
    elno = int(float(r['elno']))
    if r['kind'] == 'beam':
        q = np.array([float(r['qx_RE']) + 1j * float(r['qx_IM']),
                      float(r['qy_RE']) + 1j * float(r['qy_IM']),
                      float(r['qz_RE']) + 1j * float(r['qz_IM'])])
        r6 = [q[0].real, q[1].real, q[2].real, q[0].real, q[1].real, q[2].real]
        i6 = [q[0].imag, q[1].imag, q[2].imag, q[0].imag, q[1].imag, q[2].imag]
        new_recs['BELOAD1'].append((lc, elno, r6, i6))
    else:
        pv = float(r['p_RE']) + 1j * float(r['p_IM'])
        p4 = [pv.real] * 4; i4 = [pv.imag] * 4
        nnd = len(en.get(elno, (0, 0, []))[2])
        new_recs['BEUSLO'].append((lc, elno, p4, i4, nnd))

# LC1 静水：新增壳补静水压力（负=压向法向）
if a.waterline is not None:
    seen = set()
    for r in rows:
        if r['kind'] != 'shell': continue
        elno = int(float(r['elno']))
        if elno in seen: continue
        seen.add(elno)
        z = float(r['z1'])
        depth = max(0.0, a.waterline - z)
        pv = -1025.0 * 9.80665 * depth
        nnd = len(en.get(elno, (0, 0, []))[2])
        new_recs['BEUSLO'].append((1, elno, [pv] * 4, [0.0] * 4, nnd))


def phys(name, payload):
    L = len(payload) + 8
    assert 9 <= L <= 255 and len(payload) % 4 == 0, (name, L)
    return bytes([L]) + name.encode('latin1').ljust(8) + payload + bytes([L])


def beuslo_rec(lc, elno, p4, i4, nn):
    nd = int(nn) if nn in (3, 4) else 4
    hdr = struct.pack('<4f', lc, 1, 1, 0)
    c0 = struct.pack('<4f', elno, nd, 0, 2)
    rr = struct.pack('<4f', *(list(p4[:nd]) + [0.0] * (4 - nd)))
    ii = struct.pack('<4f', *(list(i4[:nd]) + [0.0] * (4 - nd)))
    return phys('BEUSLO', hdr) + phys(' ' * 8, c0) + phys(' ' * 8, rr) + phys(' ' * 8, ii)


def beload1_rec(lc, elno, r6, i6):
    hdr = struct.pack('<4f', lc, 1, 1, 1)
    c0 = struct.pack('<4f', elno, 0.0, 0.0, 6.0)
    vals = r6 + i6 + [0.0] * 4
    return (phys('BELOAD1', hdr) + phys(' ' * 8, c0)
            + b''.join(phys(' ' * 8, struct.pack('<4f', *vals[k:k + 4])) for k in range(0, 16, 4)))


# ---------- 改写旧 L3 ----------
data = open(a.l3, 'rb').read()
N = len(data)
out = bytearray(data[0:1])
pos = 1
stat = {'kept': 0, 'exact': 0, 'near': 0, 'lost': 0, 'other': 0}
lost_ids = []
iend_pos = None
while pos < N - 2:
    L = data[pos]
    if L == 0:
        pos += 2
        continue
    if L < 9 or pos + L + 2 > N:
        break
    name = data[pos + 1:pos + 9].decode('latin1').strip()
    p2 = pos + L + 2
    ncont = 0
    q2 = p2
    while q2 < N - 2 and data[q2 + 1:q2 + 9] == b'        ':
        ncont += 1; q2 += data[q2] + 2
    end = q2
    if name == 'IEND':
        iend_pos = len(out)
    if name in ('BELOAD1', 'BEUSLO', 'BNLOAD') and ncont >= 1:
        old_id = int(round(struct.unpack_from('<f', data, p2 + 9)[0]))
        kind = 'beam' if name == 'BELOAD1' else ('shell' if name == 'BEUSLO' else None)
        if kind is None:
            new_id = node_map.get(old_id)      # BNLOAD：节点号按坐标映射
            how = 'node'
            stat['other'] += 1
        else:
            new_id, how = emap_old2new(old_id, kind)
        if new_id is None:
            stat['lost'] += 1
            if len(lost_ids) < 50: lost_ids.append((name, old_id))
            pos = end
            continue
        rec = bytearray(data[pos:end])
        struct.pack_into('<f', rec, (p2 - pos) + 9, float(new_id))
        out += rec
        stat['exact' if how == 'exact' else 'near'] += 1
        pos = end
        continue
    out += data[pos:end]
    stat['kept'] += 1
    pos = end

print('L3 rewrite:', stat, 't=%.1fs' % (time.time() - t0))

# ---------- 追加新记录（IEND 之前） ----------
extra = bytearray()
for lc, elno, p4, i4, ar in new_recs['BEUSLO']:
    extra += beuslo_rec(lc, elno, p4, i4, ar)
for lc, elno, r6, i6 in new_recs['BELOAD1']:
    extra += beload1_rec(lc, elno, r6, i6)
if iend_pos is not None:
    out = out[:iend_pos] + extra + out[iend_pos:]
else:
    out += extra
open(a.out, 'wb').write(out)
print('saved %s  %.1f MB  (+%d new records)' % (a.out, len(out) / 1e6, len(new_recs['BEUSLO']) + len(new_recs['BELOAD1'])))

if a.report:
    with open(a.report, 'w', encoding='utf-8') as f:
        f.write('marker,count\n')
        for k, v in stat.items(): f.write('%s,%d\n' % (k, v))
        f.write('\nlost (first 50):\n')
        for nm, e in lost_ids: f.write('%s %d\n' % (nm, e))
    print('saved', a.report)
