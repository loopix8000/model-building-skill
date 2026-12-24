"""눈으로 본 다음에 하는 구조 검사. 모양이 좋은지는 판정하지 못한다. 블렌더 없이 돈다.

  python check.py 모델.blend [--object 이름…]                       구멍, 겹친 점, 뒤집힘, 접힌 면, 극점, 좌우 차이, 열린 끝의 꺾임
  python check.py 새.blend --before 이전.blend [--object 이름…]      무엇이 얼마나 바뀌었나. 말하지 않은 곳이 바뀌지 않았나
  python check.py 모델.blend --mirror [--object 이름…]               좌우가 다른 자리를 큰 것부터. 한쪽에만 생긴 흠을 찾는 가장 빠른 방법
  python check.py 모델.blend --clash 원피스 바디 단추                 첫째 부품과 나머지가 서로 뚫는 자리
"""
import argparse, builtins, fnmatch, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from meshio import load
from look import Scene, U, edges, other, read, triangles
from shape import Form, bends


def loops(E, cnt):
    """열린 변을 이어 고리로."""
    e = E[cnt == 1]
    adj = {}
    for a, b in e.tolist():
        adj.setdefault(a, []).append(b), adj.setdefault(b, []).append(a)
    out, seen = [], set()
    for s in adj:
        if s in seen:
            continue
        L, prev, cur = [s], None, s
        seen.add(s)
        while True:
            nx = [x for x in adj[cur] if x != prev and x not in seen]
            if not nx:
                break
            prev, cur = cur, nx[0]
            seen.add(cur), L.append(cur)
        out.append((L, L[0] in adj[L[-1]] and len(L) > 2))
    return out


def structure(p, info, quiet=False):
    """구조를 살펴 찍고, 문제마다 자리를 돌려준다."""
    E, ce, cnt, fn, cn = info
    found, print = {}, (lambda *a: None) if quiet else builtins.print
    n, bad = np.bincount(p.size, minlength=5), 0
    print(f'\n■ {p.name}   점 {len(p.V)}   면 {len(p.size)} = 사각 {n[4]} + 삼각 {n[3]} + 오각 이상 {n[5:].sum()}   삼각형으로 {int((p.size - 2).sum())}')
    at = lambda i: p.V[i].round(1).tolist()

    def tell(what, idx, pts, why=''):
        nonlocal bad
        if len(idx):
            bad += 1
            found[what] = p.V[np.asarray(pts, int)]
            print(f'  {what} {len(idx)}   예: {[at(x) for x in pts[:3]]}{"   " + why if why else ""}')
    f0 = p.corner[p.start]
    L = np.linalg.norm(p.V[E[:, 0]] - p.V[E[:, 1]], axis=1)
    med = np.median(L)
    tell('면이 셋 이상 붙은 변', q := np.flatnonzero(cnt > 2), E[q, 0], '겹친 면이 숨어 있을 수 있다')
    used = np.zeros(len(p.V), bool)
    used[p.corner] = True
    tell('떠 있는 점', q := np.flatnonzero(~used), q)
    _, inv, c = np.unique(np.round(p.V / max(med * 1e-3, 1e-6)), axis=0, return_inverse=True, return_counts=True)
    tell('같은 자리에 겹친 점', q := np.flatnonzero(c[inv.ravel()] > 1), q, '일부러 나눈 이음이 아니면 합친다')
    ar = np.linalg.norm(fn, axis=1)
    tell('넓이가 0 인 면', q := np.flatnonzero(ar < med ** 2 * 1e-4), f0[q])
    # 같은 변을 두 면이 같은 방향으로 지나면 앞뒤가 엇갈린 것
    nc, fo = len(p.corner), np.repeat(np.arange(len(p.size)), p.size)
    o = np.argsort(ce, kind='stable')
    st = np.r_[0, np.cumsum(cnt)[:-1]]
    two = np.flatnonzero(cnt == 2)
    x, y = o[st[two]], o[st[two] + 1]
    tell('앞뒤가 엇갈린 이웃 면', q := np.flatnonzero(p.corner[x] == p.corner[y]), p.corner[x[q]], 'look.py --mats back 으로 본다')
    d = (U(fn)[fo[x]] * U(fn)[fo[y]]).sum(1)
    ok = p.corner[x] != p.corner[y]
    mid = np.add.reduceat(p.V[p.corner], p.start, 0) / p.size[:, None]
    deep = ((mid[fo[y]] - mid[fo[x]]) * U(fn)[fo[x]]).sum(1) > 0                # 두 면이 서로 마주 보면 안으로 접힌 것
    hard = ok & (d < np.cos(np.radians(150)))
    tell('안으로 접혀 파고든 이웃 면(150° 넘게)', q := np.flatnonzero(hard & deep), p.corner[x[q]], '일부러 만든 깊은 주름이 아니면 편다')
    tell('얇은 끝(150° 넘게 돌아가는 모서리)', q := np.flatnonzero(hard & ~deep), p.corner[x[q]], '천이나 종이의 끝이면 정상이다')
    four = np.flatnonzero(p.size == 4)
    q4 = p.V[p.corner[p.start[four][:, None] + np.arange(4)]]
    cr = np.stack([(np.cross(q4[:, i] - q4[:, i - 1], q4[:, (i + 1) % 4] - q4[:, i]) * U(fn)[four]).sum(1) for i in range(4)], 1)
    tell('오목한 사각형', q := four[(cr < -med ** 2 * 1e-3).any(1)], f0[q], '음영이 뭉친다')
    tell('오각 이상의 면', q := np.flatnonzero(p.size > 4), f0[q])
    val = np.bincount(E.ravel(), minlength=len(p.V))
    tell('여섯 갈래 이상 모인 점', q := np.flatnonzero(val > 5), q, '접히는 자리나 빛이 강한 자리에 있으면 옮긴다') if n[4] > n[3] else None
    rim = []
    for l, closed in loops(E, cnt):
        if closed and len(l) <= 6:
            tell(f'작은 구멍({len(l)}점, 면이 빠진 자리)', [l], [l[0]])
            continue
        a, back = bends(p.V[l], closed) if len(l) > 3 else (np.zeros(1), [])
        rim.append((a.max() / max(np.median(a), 3), l, closed, a, back))
    rim.sort(key=lambda r: -r[0])
    if len(rim) > 8:
        print(f'  열린 끝 {len(rim)}개 가운데 많이 꺾인 8개만 적는다')
    for _, l, closed, a, back in rim[:8]:
        w = int(np.argmax(a))
        typ = np.median(a)
        print(f'  열린 끝 {len(l)}점{"" if closed else "(고리가 아님)"}   가운데 {p.V[l].mean(0).round(0).tolist()}   가장 꺾인 곳 {a[w]:.0f}° (보통 {typ:.0f}°) {at(l[(w + (0 if closed else 1)) % len(l)])}   휘는 방향이 되돌아간 곳 {len(back)}')
    f = Form(p)
    j = f.pairs(max(med * .02, 1e-3))
    s = (j >= 0).mean()
    c0 = abs(p.V[:, 0].min() + p.V[:, 0].max()) < np.ptp(p.V[:, 0]) * .02
    if c0 and s > .5:                                         # 절반도 안 맞으면 처음부터 비대칭인 물건이다
        print(f'  좌우: 거울 짝이 있는 점 {s * 100:.1f}%' + ('' if s > .999 else f'   얼마나 다른지는 --mirror 로 본다'))
    lab = np.arange(len(p.V))
    while True:
        old = lab.copy()
        m = np.minimum(lab[E[:, 0]], lab[E[:, 1]])
        np.minimum.at(lab, E[:, 0], m), np.minimum.at(lab, E[:, 1], m)
        lab = lab[lab]
        if (old == lab).all():
            break
    k = len(np.unique(lab[used]))
    if k > 1:
        print(f'  떨어진 덩어리 {k}개')
    if not bad:
        print('  구조 문제 없음')
    return found


def parts_of(k, E):
    """옮긴 점들을 이어진 덩어리로 나눈다."""
    e = E[k[E].all(1)]
    lab = np.arange(len(k))
    while True:
        old = lab.copy()
        m = np.minimum(lab[e[:, 0]], lab[e[:, 1]])
        np.minimum.at(lab, e[:, 0], m), np.minimum.at(lab, e[:, 1], m)
        lab = lab[lab]
        if (old == lab).all():
            break
    return [np.flatnonzero(k & (lab == u)) for u in np.unique(lab[k])]


def changed(a, b, ia, ib):
    """바뀐 것을 말한다. 하나도 안 바뀌었으면 True."""
    same = lambda x, y: (x is None) == (y is None) and (x is None or (np.shape(x) == np.shape(y) and np.allclose(x, y, atol=1e-6)))
    if len(a.V) != len(b.V):
        print(f'\n■ {b.name}\n  점 {len(a.V)} → {len(b.V)}, 면 {len(a.size)} → {len(b.size)}. 면 구성이 달라 점끼리 견줄 수 없다. look.py sheet --before 로 모양을 견준다.')
        k = None
    else:
        d = np.linalg.norm(b.V - a.V, axis=1)
        k = d > 1e-3
        wt = a.groups.keys() == b.groups.keys() and all(same(a.groups[g][0], b.groups[g][0]) and same(a.groups[g][1], b.groups[g][1]) for g in a.groups)
        keep = (('면 구성', same(a.corner, b.corner) and same(a.start, b.start)), ('UV', same(a.uv, b.uv)), ('웨이트', wt), ('재질 칸', same(a.mat, b.mat) and a.mats == b.mats), ('샤프 변', {tuple(sorted(e)) for e in a.sharp.tolist()} == {tuple(sorted(e)) for e in b.sharp.tolist()}), ('면 음영', same(a.flat, b.flat)))
        if not k.any() and all(ok for _, ok in keep):
            return True
        print(f'\n■ {b.name}')
        if k.any():
            l, r = [(k & (b.V[:, 0] * s > .5)).sum() for s in (1, -1)]
            print(f'  옮긴 점 {k.sum()}/{len(d)} (0.001 mm 넘게)   최대 {d.max():.3f} mm   +X 쪽 {l}점, -X 쪽 {r}점' + ('   한쪽만 바뀌었다' if min(l, r) == 0 and max(l, r) else ''))
            for q in sorted(parts_of(k, ib[0]), key=lambda q: -d[q].max())[:12]:
                m = np.zeros(len(d), bool)
                m[q] = True
                g = sorted(((int(m[v[w > .3]].sum()), n) for n, (v, w) in b.groups.items()), reverse=True)[:4]
                print(f'    {len(q):5d}점  최대 {d[q].max():.2f} mm {b.V[q[d[q].argmax()]].round(1).tolist()}   {b.V[q].min(0).round(0).tolist()} ~ {b.V[q].max(0).round(0).tolist()}   ' + ', '.join(n for c, n in g if c > .2 * len(q)))
        else:
            print('  점 위치 같음')
        print('  그대로:', ', '.join(w for w, ok in keep if ok) or '없음', '' if all(ok for _, ok in keep) else '   바뀜 ← ' + ', '.join(w for w, ok in keep if not ok))
    A, B = structure(a, ia, True), structure(b, ib, True)
    for w in dict.fromkeys([*A, *B]):
        x, y = A.get(w, np.zeros((0, 3))), B.get(w, np.zeros((0, 3)))
        if len(x) != len(y):
            new = [q for q in y if not len(x) or np.linalg.norm(x - q, axis=1).min() > 1e-2 + (d.max() if k is not None else 0)]
            print(f'  {w} {len(x)} → {len(y)}' + (f'   새 자리 {[q.round(1).tolist() for q in new[:4]]}' if new else ''))


def cross(A, B):
    """삼각형 묶음 A, B 가 서로 뚫는 쌍과 자리."""
    lo = np.maximum(A.min((0, 1)), B.min((0, 1)))
    hi = np.minimum(A.max((0, 1)), B.max((0, 1)))
    ka, kb = [np.flatnonzero((T.max(1) >= lo).all(1) & (T.min(1) <= hi).all(1)) for T in (A, B)]
    if not len(ka) or not len(kb):
        return np.zeros((0, 2), int), np.zeros((0, 3))
    cell = max(np.median(np.ptp(A[ka], axis=1).max(1)), np.median(np.ptp(B[kb], axis=1).max(1))) * 1.2

    def bins(T, k):
        a, b = np.floor((T[k].min(1) - lo) / cell).astype(np.int64), np.floor((T[k].max(1) - lo) / cell).astype(np.int64)
        m = b - a + 1
        c = m.prod(1)
        i = np.repeat(np.arange(len(k)), c)
        o = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
        x, y, z = a[i, 0] + o % m[i, 0], a[i, 1] + o // m[i, 0] % m[i, 1], a[i, 2] + o // (m[i, 0] * m[i, 1])
        return (x + 8) * 4194304 * 1024 + (y + 8) * 65536 + z + 8, k[i]
    a, ia = bins(A, ka)
    b, ib = bins(B, kb)
    o = np.argsort(b, kind='stable')
    b, ib = b[o], ib[o]
    s, e = np.searchsorted(b, a, 'left'), np.searchsorted(b, a, 'right')
    n = e - s
    p = np.repeat(ia, n)
    q = ib[np.repeat(s, n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)]
    P = np.unique(p * len(B) + q)
    p, q = P // len(B), P % len(B)
    k = (A[p].min(1) <= B[q].max(1)).all(1) & (B[q].min(1) <= A[p].max(1)).all(1)
    p, q = p[k], q[k]
    hit, where = np.zeros(len(p), bool), np.zeros((len(p), 3))
    for S, T in ((A[p], B[q]), (B[q], A[p])):
        e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
        for j in range(3):
            o, d = S[:, j], S[:, (j + 1) % 3] - S[:, j]
            h = np.cross(d, e2)
            det = (e1 * h).sum(1)
            f = np.where(abs(det) > 1e-12, 1 / np.where(abs(det) > 1e-12, det, 1), 0)
            t0 = o - T[:, 0]
            u = f * (t0 * h).sum(1)
            g = np.cross(t0, e1)
            v = f * (d * g).sum(1)
            t = f * (e2 * g).sum(1)
            ok = (f != 0) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6) & (t < 1 - 1e-6)
            where[ok & ~hit] = (o + d * t[:, None])[ok & ~hit]
            hit |= ok
    return np.c_[p, q][hit], where[hit]


def onto(Q, S):
    """점 Q 에서 삼각형 묶음 S(V, T) 까지. 돌려주는 값: 거리(면 바깥이 +), 가장 가까운 자리"""
    V, T = S
    at = np.argsort(T.ravel(), kind='stable')
    st = np.r_[0, np.cumsum(np.bincount(T.ravel(), minlength=len(V)))]
    best, sign, where = np.full(len(Q), np.inf), np.ones(len(Q)), np.zeros((len(Q), 3))
    for a in range(0, len(Q), 400):
        q = Q[a:a + 400]
        d = ((q[:, None] - V[None]) ** 2).sum(2)
        near = np.argpartition(d, min(5, len(V) - 1), 1)[:, :6]
        i = np.repeat(np.arange(len(q)), near.shape[1])
        v = near.ravel()
        n = st[v + 1] - st[v]
        i = np.repeat(i, n)
        t = at[np.repeat(st[v], n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)] // 3
        A, B, C = V[T[t, 0]], V[T[t, 1]], V[T[t, 2]]
        P = q[i]
        e1, e2, e0 = B - A, C - A, P - A
        N = np.cross(e1, e2)
        d11, d12, d22, d01, d02 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1), (e0 * e1).sum(1), (e0 * e2).sum(1)
        den = np.maximum(d11 * d22 - d12 ** 2, 1e-18)
        u, w = (d22 * d01 - d12 * d02) / den, (d11 * d02 - d12 * d01) / den
        c = A + e1 * u[:, None] + e2 * w[:, None]
        out = (u < 0) | (w < 0) | (u + w > 1)
        r = np.where(out, np.inf, np.linalg.norm(P - c, axis=1))
        for X, Y in ((A, B), (B, C), (C, A)):
            k = np.clip(((P - X) * (Y - X)).sum(1) / np.maximum(((Y - X) ** 2).sum(1), 1e-18), 0, 1)[:, None]
            z = X + (Y - X) * k
            m = np.linalg.norm(P - z, axis=1)
            b = m < r
            r[b], c[b] = m[b], z[b]
        o = np.lexsort((r, i))
        first = o[np.unique(i[o], return_index=True)[1]]
        best[a:a + 400], where[a:a + 400] = r[first], c[first]
        sign[a:a + 400] = np.where(((P - c) * N).sum(1)[first] < 0, -1, 1)
    return best * sign, where


def gaps(P, least):
    """부품마다 (왼쪽, 오른쪽, 점마다의 차이, 한계, 덩어리들, 열린 끝). 견주지 못하면 차이가 None."""
    name, done = {p.name: p for p in P}, set()
    for p in P:
        if p.name in done:
            continue
        q = name.get(other(p.name), p)
        done |= {p.name, q.name}
        if q is not p and p.V[:, 0].mean() < 0:
            p, q = q, p
        size = np.ptp(p.V, axis=0).max()
        if q is p and abs(p.V[:, 0].min() + p.V[:, 0].max()) > .1 * size:
            yield p, q, None, 0, [], None
            continue
        E, ce, _ = edges(p)
        k = np.flatnonzero(p.V[:, 0] > -1e-3) if q is p else np.arange(len(p.V))
        d = np.zeros(len(p.V))
        d[k] = onto(p.V[k] * [-1, 1, 1], (q.V, q.corner[triangles(q)[0]]))[0]
        lim = least or max(.1, size * 5e-4)
        m = abs(d) > lim
        yield p, q, d, lim, sorted(parts_of(m, E), key=lambda g: -abs(d[g]).max()) if m.any() else [], np.unique(E[np.bincount(ce) == 1])


def uneven(P, least, _=None):
    """좌우가 다른 덩어리를 큰 것부터: (부품, 차이, 점들). 잘린 끝이 다른 것은 뺀다."""
    L = [(p, d, g) for p, q, d, lim, G, rim in gaps(P, least) if d is not None for g in G if not np.isin(g, rim).all()]
    return sorted(L, key=lambda x: -abs(x[1][x[2]]).max())


def shifted(A, B):
    """바뀐 덩어리를 큰 것부터. 면 구성이 다른 부품은 뺀다."""
    a, L = {p.name: p for p in A}, []
    for p in B:
        o = a.get(p.name)
        if o is not None and len(o.V) == len(p.V):
            d = np.linalg.norm(p.V - o.V, axis=1)
            if (d > 1e-3).any():
                L += [(p, d, g) for g in parts_of(d > 1e-3, edges(p)[0])]
    return sorted(L, key=lambda x: -x[1][x[2]].max())


def mirror(P, least):
    """왼쪽과 뒤집은 오른쪽의 표면이 얼마나 다른가. 이름이 .L .R 로 나뉜 것은 서로 견준다."""
    for p, q, d, lim, G, rim in gaps(P, least):
        if d is None:
            print(f'\n■ {p.name}   가운데에 있지 않고 짝도 없어 견주지 않았다')
            continue
        size = np.ptp(p.V, axis=0).max()
        print(f'\n■ {p.name}{"" if q is p else " ↔ " + q.name}   {lim:.2f} mm 넘게 다른 점 {sum(map(len, G))}개, {len(G)}곳   최대 {abs(d).max():.2f} mm')
        for g in G[:15]:
            c, w = (p.V[g].min(0) + p.V[g].max(0)) / 2, np.ptp(p.V[g], axis=0).max()
            k = g[abs(d[g]).argmax()]
            t = sorted(((int(np.isin(v[u > .3], g).sum()), n) for n, (v, u) in p.groups.items()), reverse=True)[:2]
            print(f'  {abs(d[k]):6.2f} mm  {len(g):4d}점  가장 다른 자리 {p.V[k].round(1).tolist()}  {"왼쪽이 더 나옴" if d[k] > 0 else "오른쪽이 더 나옴"}  {", ".join(n for c_, n in t if c_)}{"  (잘린 끝이 서로 다른 것)" if np.isin(g, rim).all() else ""}   --zoom {c[0]:.0f},{c[1]:.0f},{c[2]:.0f},{max(w * 1.6, size / 25):.0f} --mirror')
        if len(G) > 15:
            print(f'  … {len(G) - 15}곳 더')
    print('\n어느 쪽이 맞는지는 이 숫자로 알 수 없다. look.py table … --mirror 로 한 장에 놓고 본다. 좌우가 똑같이 틀린 것은 나오지 않는다.')


def clash(S, a, b):
    P = {p.name: i for i, p in enumerate(S.parts)}
    T = S.V[S.T]
    pr, w = cross(T[S.part == P[a]], T[S.part == P[b]])
    if not len(pr):
        return False
    print(f'\n■ {a} × {b}: 뚫는 삼각형 쌍 {len(pr)}')
    left, r = np.ones(len(w), bool), np.linalg.norm(S.hi - S.lo) / 40
    while left.any():
        c = w[left][0]
        for _ in range(4):
            k = left & (np.linalg.norm(w - c, axis=1) < r)
            c = w[k].mean(0)
        k = left & (np.linalg.norm(w - c, axis=1) < r * 1.2)
        if not k.any():
            k = left & (np.arange(len(w)) == np.flatnonzero(left)[0])
        print(f'  {k.sum():4d}쌍  자리 {c.round(1).tolist()}   보기: --zoom {",".join(f"{v:.0f}" for v in c)},{max(20, 2.4 * np.linalg.norm(w[k] - c, axis=1).max()):.0f} --mats parts,clay')
        left &= ~k
    print('  이음 자리에서 일부러 겹친 것인지, 밖에서 보이는 것인지는 그림으로 가른다.')
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('model'), p.add_argument('--object', nargs='+'), p.add_argument('--hide', nargs='+'), p.add_argument('--verts', nargs='+', help='오브젝트=새좌표.npy : 넣기 전에 검사'), p.add_argument('--before'), p.add_argument('--clash', nargs='+', metavar='이름', help='첫째와 나머지가 서로 뚫는 자리. 별표 가능, 하나만 주면 보이는 것 모두와'), p.add_argument('--with', dest='also', nargs='+', metavar='파일', help='다른 파일의 부품도 함께'), p.add_argument('--mirror', action='store_true', help='좌우 표면을 견준다'), p.add_argument('--least', type=float, help='--mirror 에서 이보다 작은 차이는 뺀다(mm)'), p.add_argument('--mm', type=float), p.add_argument('--up', choices=['y', 'z'])
    o = p.parse_args()
    if o.clash:                                               # 첫째와 나머지. 이름 하나만 주면 보이는 것 모두와
        o.object, o.all = None, True
        P = read(o, o.model).parts
        have = [p.name for p in P]

        def pick(w):
            q = [n for n in have if n == w] or fnmatch.filter(have, w)
            return q or sys.exit(f'--clash: "{w}" 이 없다. 있는 이름: {have[:30]}')
        A = pick(o.clash[0])
        B = [n for w in o.clash[1:] for n in pick(w) if n not in A] or [p.name for p in P if p.visible and p.name not in A]
        S, none = Scene([p for p in P if p.name in A + B]), []
        for a in A:
            for b in dict.fromkeys(B):
                clash(S, a, b) or none.append(f'{a} × {b}')
        none and print(f'\n뚫는 곳 없음 {len(none)}쌍: {", ".join(none[:20])}{" …" if len(none) > 20 else ""}')
        return
    P = read(o, o.model).parts
    if o.mirror:
        return mirror(P, o.least)
    if o.before:
        B = {q.name: q for q in load(o.before, o.object, o.hide or (), o.mm, o.up, quiet=True)}
        still = []
        for q in P:
            if q.name in B:
                changed(B[q.name], q, Scene([B[q.name]]).info[0], Scene([q]).info[0]) and still.append(q.name)
            else:
                print(f'\n■ {q.name}   이전 파일에는 없다')
        still and print(f'\n그대로인 오브젝트 {len(still)}개: {", ".join(still)}')
        for n in B.keys() - {q.name for q in P}:
            print(f'\n■ {n}   새 파일에는 없다  ←')
        return
    S = Scene(P)
    for q, i in zip(P, S.info):
        structure(q, i)


if __name__ == '__main__':
    for q in (sys.stdout, sys.stderr):
        q.reconfigure(encoding='utf-8')
    main()
