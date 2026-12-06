# -*- coding: utf-8 -*-
"""把新增构件的波浪载荷生成为 GeniE JS（面载荷 + 线载荷）。

【仅在用户明确要求给新增结构加载荷时使用】默认不给新增结构加载荷。

输入：new_t3_members.py 生成的 CSV（kind/elno/T/heading/坐标/q/p）
输出：genie_new_members.js

GeniE 侧约定（见 sesam-wadam-genie-loads/references/genie-load-api.md）：
- 面载荷：SurfaceLoad(LC, FootprintWetSurface(WS1), Pressure2dJavascript(fn,...), CartesianSystem(...))
  要求新增板也带湿表面属性 WS1；fn 在 2 m 外返回 0，避免影响旧构件。
- 线载荷：LineLoad(LC, FootprintLine(Point,Point), Component1dLinear(Vector3d,Vector3d))，用 Array 持有。
- 每个波浪工况拆 RE / IM 两个静力工况（与 L3 的复数记录等价）。
- GeniE JScript 不支持 [] / {} / typeof / !obj，数组一律 Array(...)。
"""
import argparse, csv, os
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--csv', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--zoff', type=float, default=2.14899778)
ap.add_argument('--wet', default='WS1', help='GeniE 湿表面属性名')
ap.add_argument('--r-near', type=float, default=2.0, help='压力函数生效半径 m')
a = ap.parse_args()

rows = list(csv.DictReader(open(a.csv, encoding='utf-8-sig')))
zoff = a.zoff

# 采样点（壳形心）与梁几何
sp = {}
bm = {}
for r in rows:
    e = int(float(r['elno']))
    if r['kind'] == 'shell':
        sp[e] = (float(r['x1']), float(r['y1']), float(r['z1']) + zoff)
    else:
        bm[e] = (float(r['x1']), float(r['y1']), float(r['z1']) + zoff,
                 float(r['x2']), float(r['y2']), float(r['z2']) + zoff)
spe = sorted(sp); bme = sorted(bm)
spi = {e: i for i, e in enumerate(spe)}
bmi = {e: i for i, e in enumerate(bme)}
print('shell samples %d, beams %d' % (len(spe), len(bme)))

# 工况 -> RE/IM 数组
cases = {}
for r in rows:
    key = (round(float(r['T']), 4), int(float(r['heading'])))
    c = cases.setdefault(key, {'s_re': [0.0] * len(spe), 's_im': [0.0] * len(spe),
                               'b_re': [0.0] * (6 * len(bme)), 'b_im': [0.0] * (6 * len(bme))})
    e = int(float(r['elno']))
    if r['kind'] == 'shell':
        i = spi[e]
        c['s_re'][i] = float(r['p_RE']); c['s_im'][i] = float(r['p_IM'])
    else:
        i = bmi[e] * 6
        c['b_re'][i:i + 6] = [float(r['qx_RE']), float(r['qy_RE']), float(r['qz_RE'])] * 2
        c['b_im'][i:i + 6] = [float(r['qx_IM']), float(r['qy_IM']), float(r['qz_IM'])] * 2

order = sorted(cases)
print('cases', len(order))


def arr(vals, fmt='%.6g'):
    return 'Array(' + ','.join(fmt % v for v in vals) + ')'


L = []
L.append('// 新增构件波浪载荷 —— sesam-wave-field-reconstruct-load-for-new-structure 生成')
L.append('// 结构坐标：z=0 为模型原点；水线 z=%.6f m。面载荷要求新增板带湿表面属性 %s。' % (zoff, a.wet))
L.append('GenieRules.Units.setInputUnit(Length, "m");')
L.append('var ZOFF = %.6f;' % zoff)
L.append('var RNEAR2 = %.6f;' % (a.r_near ** 2))
L.append('var NSP = %d;' % len(spe))
L.append('var SPX = %s;' % arr([sp[e][0] for e in spe]))
L.append('var SPY = %s;' % arr([sp[e][1] for e in spe]))
L.append('var SPZ = %s;' % arr([sp[e][2] for e in spe]))
L.append('var NB = %d;' % len(bme))
L.append('var BX1 = %s;' % arr([bm[e][0] for e in bme]))
L.append('var BY1 = %s;' % arr([bm[e][1] for e in bme]))
L.append('var BZ1 = %s;' % arr([bm[e][2] for e in bme]))
L.append('var BX2 = %s;' % arr([bm[e][3] for e in bme]))
L.append('var BY2 = %s;' % arr([bm[e][4] for e in bme]))
L.append('var BZ2 = %s;' % arr([bm[e][5] for e in bme]))
L.append('')
L.append('// 3D 桶索引，避免每次压力回调全表扫描')
L.append('var GX0 = -50.0; var GY0 = -26.0; var GZ0 = -27.0; var GS = 8.0;')
L.append('var NXB = 13; var NYB = 7; var NZB = 4;')
L.append('var BUCK = Array(NXB * NYB * NZB);')
L.append('for (var bi = 0; bi < NXB * NYB * NZB; bi++) { BUCK[bi] = Array(); }')
L.append('for (var i = 0; i < NSP; i++) {')
L.append('  var ix = Math.floor((SPX[i] - GX0) / GS); var iy = Math.floor((SPY[i] - GY0) / GS);')
L.append('  var iz = Math.floor((SPZ[i] - GZ0 - ZOFF) / GS);')
L.append('  if (ix < 0) { ix = 0; } if (ix >= NXB) { ix = NXB - 1; }')
L.append('  if (iy < 0) { iy = 0; } if (iy >= NYB) { iy = NYB - 1; }')
L.append('  if (iz < 0) { iz = 0; } if (iz >= NZB) { iz = NZB - 1; }')
L.append('  var b = (iz * NYB + iy) * NXB + ix; BUCK[b][BUCK[b].length] = i;')
L.append('}')
L.append('')
L.append('var CUR_S = Array();')
L.append('function presFn(x, y, z) {')
L.append('  var xx = x / (1 m); var yy = y / (1 m); var zz = z / (1 m) - ZOFF;')
L.append('  var ix = Math.floor((xx - GX0) / GS); var iy = Math.floor((yy - GY0) / GS);')
L.append('  var iz = Math.floor((zz - GZ0) / GS); var best = -1; var bd = 1.0e9;')
L.append('  for (var dx = -1; dx <= 1; dx++) { for (var dy = -1; dy <= 1; dy++) { for (var dz = -1; dz <= 1; dz++) {')
L.append('    var jx = ix + dx; var jy = iy + dy; var jz = iz + dz;')
L.append('    if (jx < 0 || jx >= NXB || jy < 0 || jy >= NYB || jz < 0 || jz >= NZB) { continue; }')
L.append('    var list = BUCK[(jz * NYB + jy) * NXB + jx];')
L.append('    for (var k = 0; k < list.length; k++) { var q = list[k];')
L.append('      var d = (SPX[q] - xx) * (SPX[q] - xx) + (SPY[q] - yy) * (SPY[q] - yy) + (SPZ[q] - ZOFF - zz) * (SPZ[q] - ZOFF - zz);')
L.append('      if (d < bd) { bd = d; best = q; } } } } }')
L.append('  if (best < 0 || bd > RNEAR2) { return 0 N/m^2; }')
L.append('  return CUR_S[best] * 1 N/m^2;')
L.append('}')
L.append('')
L.append('function addCase(name, sre, sim, bre, bim, split) {')
L.append('  if (split) {')
L.append('    for (var part = 0; part < 2; part++) {')
L.append('      var lc = LoadCase();')
L.append('      if (part == 0) { CUR_S = sre; } else { CUR_S = sim; }')
L.append('      var sl = SurfaceLoad(lc, FootprintWetSurface(%s),' % a.wet)
L.append('          Pressure2dJavascript(presFn, 1 m, lcGlobalSystem),')
L.append('          CartesianSystem(LocalSystem(LengthVector3d(1 m, 0 m, 0 m), LengthVector3d(0 m, 0 m, 1 m))));')
L.append('      var bl = Array();')
L.append('      for (var i = 0; i < NB; i++) {')
L.append('        var q = i * 6;')
L.append('        if (part == 0) {')
L.append('          bl[i] = LineLoad(lc, FootprintLine(Point(BX1[i] * 1 m, BY1[i] * 1 m, BZ1[i] * 1 m), Point(BX2[i] * 1 m, BY2[i] * 1 m, BZ2[i] * 1 m)),')
L.append('              Component1dLinear(Vector3d(bre[q] * 1 N/m, bre[q+1] * 1 N/m, bre[q+2] * 1 N/m), Vector3d(bre[q+3] * 1 N/m, bre[q+4] * 1 N/m, bre[q+5] * 1 N/m)));')
L.append('        } else {')
L.append('          bl[i] = LineLoad(lc, FootprintLine(Point(BX1[i] * 1 m, BY1[i] * 1 m, BZ1[i] * 1 m), Point(BX2[i] * 1 m, BY2[i] * 1 m, BZ2[i] * 1 m)),')
L.append('              Component1dLinear(Vector3d(bim[q] * 1 N/m, bim[q+1] * 1 N/m, bim[q+2] * 1 N/m), Vector3d(bim[q+3] * 1 N/m, bim[q+4] * 1 N/m, bim[q+5] * 1 N/m)));')
L.append('        }')
L.append('      }')
L.append('      if (part == 0) { lc.name = name + "_RE"; } else { lc.name = name + "_IM"; }')
L.append('    }')
L.append('  } else {')
L.append('    var lc = LoadCase();')
L.append('    CUR_S = sre;')
L.append('    var sl = SurfaceLoad(lc, FootprintWetSurface(%s),' % a.wet)
L.append('        Pressure2dJavascript(presFn, 1 m, lcGlobalSystem),')
L.append('        CartesianSystem(LocalSystem(LengthVector3d(1 m, 0 m, 0 m), LengthVector3d(0 m, 0 m, 1 m))));')
L.append('    var bl = Array();')
L.append('    for (var i = 0; i < NB; i++) {')
L.append('      var q = i * 6;')
L.append('      bl[i] = LineLoad(lc, FootprintLine(Point(BX1[i] * 1 m, BY1[i] * 1 m, BZ1[i] * 1 m), Point(BX2[i] * 1 m, BY2[i] * 1 m, BZ2[i] * 1 m)),')
L.append('          Component1dLinear(Vector3d(bre[q] * 1 N/m, bre[q+1] * 1 N/m, bre[q+2] * 1 N/m), Vector3d(bre[q+3] * 1 N/m, bre[q+4] * 1 N/m, bre[q+5] * 1 N/m)));')
L.append('    }')
L.append('    lc.name = name;')
L.append('  }')
L.append('}')
L.append('')
for T, hdg in order:
    c = cases[(T, hdg)]
    nm = 'HYD_NEW_H%03d_T%04.1f' % (hdg, T)
    L.append('addCase("%s", %s, %s, %s, %s, true);' % (
        nm, arr(c['s_re']), arr(c['s_im']), arr(c['b_re']), arr(c['b_im'])))

open(a.out, 'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('saved %s  %.2f MB  (%d cases × RE/IM)' % (a.out, os.path.getsize(a.out) / 1e6, len(order)))
