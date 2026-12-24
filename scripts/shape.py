"""모양을 만들고 고치는 함수. numpy 만 쓰므로 블렌더 없이 고치고 look.py 로 바로 본다.

  from shape import *
  f = Form(load('사본.blend', ['바디'])[0])          # 좌표는 mm, Z 위, 정면 -Y
  w = f.near((45, 4, 78), 14, hold=f.rim)            # 표면을 따라 14 mm 까지 서서히 줄어드는 세기
  f.push(w * 1.2, 'normal')                          # 가장 센 곳이 1.2 mm 나온다
  f.report()                                         # 옮긴 점 수, 최대 거리, 끝이 움직였는지
  f.save('바디.npy')                                 # look.py --verts 바디=바디.npy 로 보고, bl.py put 으로 넣는다

새로 만들 때: spline, loft, sweep, shell 로 Part 를 만들어 save_npz / save_obj 로 저장한다.
"""
import heapq, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from meshio import Part, from_faces, load, save_npz, save_obj
from look import edges, face_normals, triangles, U

ease = lambda t: (lambda c: c * c * c * (c * (6 * c - 15) + 10))(np.clip(t, 0, 1))      # 0→1, 양 끝이 매끈하다


class Axes:
    """부위의 좌표. o 는 끝, R 은 (옆, 뒤, 길이) 방향."""
    def __init__(s, o, R):
        s.o, s.R = o, R

    def view(s, side='front'):
        """look.py --views 에 줄 각도. front back left right tip"""
        d = {'front': -s.R[1], 'back': s.R[1], 'left': s.R[0], 'right': -s.R[0], 'tip': s.R[2]}[side]
        return f'{np.degrees(np.arctan2(d[0], -d[1])):.0f}/{np.degrees(np.arcsin(np.clip(d[2], -1, 1))):.0f}'


class Form:
    def __init__(s, part):
        s.p, s.V = part, part.V.copy()
        s.V0 = part.V.copy()
        s.E, ce, _ = edges(part)
        cnt = np.bincount(ce, minlength=len(s.E))
        s.rim = np.unique(s.E[cnt == 1])                                     # 열린 가장자리의 점
        n = len(s.V)
        a, b = np.r_[s.E[:, 0], s.E[:, 1]], np.r_[s.E[:, 1], s.E[:, 0]]
        o = np.argsort(a, kind='stable')
        s.adj, s.at = b[o], np.r_[0, np.cumsum(np.bincount(a, minlength=n))]

    # ---- 고르기
    @property
    def normal(s):
        """점마다의 노멀(지금 모양 기준)."""
        q = Part('', s.V, s.p.corner, s.p.start, s.p.size)
        f = np.repeat(face_normals(q), s.p.size, 0)
        return U(np.stack([np.bincount(s.p.corner, f[:, i], len(s.V)) for i in range(3)], 1))

    def group(s, name, least=.5):
        """버텍스 그룹의 점."""
        v, w = s.p.groups[name]
        return v[w >= least]

    def nearest(s, point):
        return int(np.linalg.norm(s.V - point, axis=1).argmin())

    def seeds(s, where):
        """(x, y, z) 튜플이면 가장 가까운 점, 정수 배열이면 그 점들."""
        if isinstance(where, tuple) or (np.shape(where) == (3,) and np.asarray(where).dtype.kind == 'f'):
            return np.array([s.nearest(where)])
        w = np.atleast_1d(where)
        if w.dtype.kind not in 'iu':
            raise ValueError('자리는 (x, y, z) 튜플이나 점 번호(정수)로 준다')
        return w

    def walk(s, seeds, limit=np.inf):
        """표면을 따라 잰 거리. 곧장 재면 옆 손가락이나 반대쪽 면까지 같이 움직인다."""
        d = np.full(len(s.V), np.inf)
        q = [(0., int(i)) for i in np.atleast_1d(seeds)]
        for _, i in q:
            d[i] = 0
        heapq.heapify(q)
        while q:
            r, i = heapq.heappop(q)
            if r > d[i]:
                continue
            for j in s.adj[s.at[i]:s.at[i + 1]]:
                t = r + float(np.linalg.norm(s.V[i] - s.V[j]))
                if t < d[j] and t <= limit:
                    d[j] = t
                    heapq.heappush(q, (t, int(j)))
        return d

    def near(s, where, radius, hold=(), core=0.):
        """where(좌표 하나 또는 점 번호들)에서 1, radius(mm) 에서 0 인 세기. hold 의 점은 0, 그 둘레는 서서히."""
        w = ease(1 - np.maximum(s.walk(s.seeds(where), radius) - core, 0) / max(radius - core, 1e-9))
        if len(hold):
            w = w * ease(s.walk(hold, radius) / (radius * .5))
        return np.nan_to_num(w)

    # ---- 고치기
    def push(s, amount, way='normal'):
        """점마다 amount(mm) 만큼. way 는 'normal' 이나 방향 벡터."""
        s.V = s.V + np.asarray(amount)[:, None] * (s.normal if isinstance(way, str) else U(np.array(way, float)))
        return s

    def slide(s, weight, times=5):
        """간격만 고르게: 표면을 따라서만 움직인다. 볼록함과 골은 깎이지 않는다."""
        for _ in range(times):
            d = s.average(s.V) - s.V
            n = s.normal
            d -= n * (d * n).sum(1)[:, None]
            m = np.isin(np.arange(len(s.V)), s.rim)
            s.V = s.V + d * (.5 * np.where(m, 0, weight))[:, None]
        return s

    def average(s, x):
        """이웃의 평균."""
        i = np.repeat(np.arange(len(s.V)), np.diff(s.at))
        k = np.maximum(np.diff(s.at), 1)
        return np.stack([np.bincount(i, x[s.adj, j], len(s.V)) for j in range(x.shape[1])], 1) / k[:, None]

    def heal(s, where, radius, amount=1., only='both', hold=(), rounds=4):
        """파이거나 튄 자리를 둘레와 매끈하게 잇는다. where 는 좌표 하나, 또는 흠을 따라 고른 점 번호들. radius 는 흠을 다 덮는 반지름(표면을 따라, mm).
        안쪽 점의 휘어짐이 둘레의 휘어짐을 고르게 이어받도록 노멀 방향으로만 옮긴다. 이웃 평균으로 문지르면 볼록한 곳이 깎이지만 이것은 깎이지 않는다.
        only='dent' 는 메우기만, 'bump' 는 깎기만. amount .5 면 절반만."""
        d = s.walk(s.seeds(where), radius)
        a = np.flatnonzero(np.isfinite(d) & ~np.isin(np.arange(len(d)), np.r_[s.rim, np.asarray(hold, int)]))
        if len(a) < 3 or len(a) > 2500:
            raise ValueError(f'radius 안의 점이 {len(a)}개다. 3~2500개가 되게 한다')
        nb = lambda i: s.adj[s.at[i]:s.at[i + 1]]
        eq = np.unique(np.concatenate([a] + [nb(i) for i in a]))              # 식을 세울 점: 안쪽과 바로 바깥 한 줄
        col, start, N0 = {int(v): k for k, v in enumerate(a)}, s.V.copy(), s.normal
        for _ in range(rounds):
            n, H = s.normal, {}

            def bend(i):
                """점 i 의 휘어짐 = 상수 + Σ 계수·h"""
                if i not in H:
                    q, r = nb(i), {}
                    e = s.V[q] - s.V[i]
                    k = 1 / (e ** 2).sum()
                    for j, x in zip(q, n[q] @ n[i]):
                        if int(j) in col:
                            r[col[int(j)]] = r.get(col[int(j)], 0) + k * x
                    if i in col:
                        r[col[i]] = r.get(col[i], 0) - k * len(q)
                    H[i] = (k * (e @ n[i]).sum(), r)
                return H[i]
            A, b = np.zeros((len(eq), len(a))), np.zeros(len(eq))
            for k, i in enumerate(eq):
                c, r = bend(int(i))
                b[k] -= c
                for q, x in r.items():
                    A[k, q] += x
                q = nb(i)
                for j in q:
                    c, r = bend(int(j))
                    b[k] += c / len(q)
                    for z, x in r.items():
                        A[k, z] -= x / len(q)
            h = np.linalg.solve(A.T @ A + np.eye(len(a)) * 1e-9 * np.trace(A.T @ A) / len(a), A.T @ b)
            s.V[a] += np.clip(h, -radius / 4, radius / 4)[:, None] * n[a]
        g = ((s.V - start)[a] * N0[a]).sum(1)
        w = amount * (g > 0 if only == 'dent' else g < 0 if only == 'bump' else np.ones(len(a)))
        s.V[a] = start[a] + (s.V - start)[a] * w[:, None]
        return s

    def axes(s, points, front=None, tip=None):
        """비스듬한 부위(손가락, 팔, 끈)의 자기 좌표. points 는 그 부위의 점 번호.
        길이 방향이 z, 끝이 0 이고 안쪽이 음수다(-8 = 끝에서 8 mm 안). front 는 앞이 될 쪽의 점들이나 방향(손가락이면 손톱).
        tip 은 끝이 있는 쪽의 방향이나 점. 없으면 몸에서 먼 쪽."""
        P = s.V[points]
        c = P.mean(0)
        way = lambda q: None if q is None else U(np.array(q, float) if np.shape(q) == (3,) and np.asarray(q).dtype.kind == 'f' or isinstance(q, tuple) else s.V[np.atleast_1d(q)].mean(0) - c)
        w, E = np.linalg.eigh(np.cov((P - c).T))
        z = E[:, 2]
        z = z * (np.sign(z @ (way(tip) if tip is not None else c - s.V.mean(0))) or 1)
        y = -way(front) if front is not None else E[:, 0]
        y = U(y - z * (y @ z))
        return Axes(c + z * ((P - c) @ z).max(), np.stack([np.cross(y, z), y, z]))

    def _local(s, frame, V=None):
        V = s.V if V is None else V
        return V if frame is None else (V - frame.o) @ frame.R.T

    def _ends(s, keys, frame, part, axis, V=None):
        """높이마다 단면의 (작은 끝, 큰 끝). 나머지 두 축의 순서로."""
        r = []
        for h in keys:
            q = s.section(h, axis, part, frame, V)
            r.append((np.nan * np.ones(3), np.nan * np.ones(3)) if len(q) < 3 else (q.min(0), q.max(0)))
        return np.array(r)

    def proportion(s, keys, width=None, depth=None, center=(0, 0), axis=2, part=None, frame=None):
        """체형: 높이마다 단면 전체를 같은 비율로. keys=높이들, width/depth=그 높이의 배율.
        높이는 그대로라 갈비뼈, 배꼽, 무릎 같은 굴곡의 자리가 지켜진다. part 는 점마다의 세기 0~1(팔이나 반대쪽 다리를 뺄 때 0).
        center 는 고정할 자리 (폭, 두께): 숫자, 또는 'mid' 'front' 'back'(그 높이 단면의 가운데, 앞선, 뒷선). 몸통은 (0, 0), 휜 다리는 ('mid', 'front').
        frame 에 axes() 를 주면 그 부위의 좌표로 한다."""
        P = s._local(frame).copy()
        z = P[:, axis]
        o = np.argsort(keys)
        keys = np.array(keys, float)[o]
        w = np.ones(len(z)) if part is None else np.asarray(part, float)
        ax = [i for i in range(3) if i != axis]
        if any(isinstance(c, str) for c in center):
            hs = np.linspace(keys[0], keys[-1], 26)[1:-1]
            e = s._ends(hs, frame, w > .5, axis)
        for n, (i, k, c) in enumerate(zip(ax, (width, depth), center)):
            if k is None:
                continue
            if isinstance(c, str):
                v = {'mid': e[:, :, i].mean(1), 'front': e[:, 0, i], 'back': e[:, 1, i], 'left': e[:, 1, i], 'right': e[:, 0, i]}[c]
                ok = np.isfinite(v)
                if not ok.any():
                    raise ValueError('그 높이에 단면이 없다. keys 와 part 를 본다')
                c = smooth_curve(hs[ok], v[ok])(z)
            m = smooth_curve(keys, np.array(k, float)[o])(z)
            P[:, i] = c + (P[:, i] - c) * (1 + (m - 1) * w)
        s.V = P if frame is None else P @ frame.R + frame.o
        return s

    def measure(s, keys, part=None, frame=None, axis=2):
        """높이마다 폭과 두께를 처음 모양과 견줘 표로."""
        i, j = [k for k in range(3) if k != axis]
        A, B = [np.diff(s._ends(keys, frame, None if part is None else np.asarray(part) > .5, axis, V), axis=1)[:, 0] for V in (s.V0, s.V)]
        print('   높이 |      폭 처음 → 지금          |     두께 처음 → 지금')
        for h, a, b in zip(keys, A, B):
            if not np.isfinite([a[i], b[i]]).all():
                print(f'{h:7.1f} |   단면 없음')
                continue
            print(f'{h:7.1f} | {a[i]:8.2f} → {b[i]:7.2f} ({(b[i] / a[i] - 1) * 100:+5.1f}%) | {a[j]:8.2f} → {b[j]:7.2f} ({(b[j] / a[j] - 1) * 100:+5.1f}%)')

    # ---- 좌우
    def pairs(s, tol=.05):
        """점마다 거울 자리의 점 번호. 없으면 -1. 처음 모양에서 찾는다."""
        key = lambda P: [tuple(r) for r in np.round(P / tol).astype(int)]
        D = {}
        for i, k in enumerate(key(s.V0)):
            D.setdefault(k, i)
        out = np.full(len(s.V0), -1)
        M = s.V0 * [-1, 1, 1]
        for i, k in enumerate(key(M)):
            c = [D[q] for a in (-1, 0, 1) for b in (-1, 0, 1) for e in (-1, 0, 1) if (q := (k[0] + a, k[1] + b, k[2] + e)) in D]
            if c:
                j = min(c, key=lambda j: np.linalg.norm(s.V0[j] - M[i]))
                out[i] = j if np.linalg.norm(s.V0[j] - M[i]) <= tol else -1
        return out

    def mirror(s, side='+', tol=.05):
        """+X 쪽(캐릭터의 왼쪽)에서 옮긴 만큼을 반대쪽에도. side='-' 면 거꾸로. 원래 비대칭이던 차이는 그대로 남는다."""
        j, sg = s.pairs(tol), 1 if side == '+' else -1
        src = np.flatnonzero((s.V0[:, 0] * sg > tol) & (j >= 0))
        s.V[j[src]] = s.V0[j[src]] + (s.V[src] - s.V0[src]) * [-1, 1, 1]
        lost = int(((s.V0[:, 0] * sg > tol) & (j < 0) & (np.linalg.norm(s.V - s.V0, axis=1) > 1e-6)).sum())
        if lost:
            print(f'주의: 거울 짝이 없는 점 {lost}개는 반대쪽에 옮기지 못했다.')
        return s

    # ---- 재기
    def section(s, height, axis=2, part=None, frame=None, V=None):
        """높이에서 자른 단면의 점들(순서 없음). part 는 쓸 점(세기로 주면 0.5 넘는 것)."""
        P = s._local(frame, V)
        a, b = P[s.E[:, 0]], P[s.E[:, 1]]
        part = None if part is None else np.asarray(part) if np.asarray(part).dtype == bool else np.asarray(part) > .5
        k = (a[:, axis] - height) * (b[:, axis] - height) < 0
        if part is not None:
            k &= part[s.E[:, 0]] & part[s.E[:, 1]]
        t = ((height - a[k, axis]) / (b[k, axis] - a[k, axis]))[:, None]
        return a[k] + (b[k] - a[k]) * t

    def surface(s, points, way=(0, -1, 0), every=False):
        """way 쪽에서 들여다볼 때 각 점 자리에서 처음 만나는 표면의 자리(n,3). 없으면 nan. 앞에서 보면 way=(0,-1,0).
        얹을 자리를 찾거나 두 옷 사이의 틈을 잴 때. every 면 앞에서부터 만나는 깊이를 모두 준다(점마다 목록, 클수록 way 쪽)."""
        w = U(np.array(way, float))
        a = U(np.cross([0, 0, 1.] if abs(w[2]) < .9 else [1., 0, 0], w))
        R = np.stack([a, np.cross(w, a), w])
        T = (s.V @ R.T)[s.p.corner[triangles(s.p)[0]]]
        lo, hi = T[:, :, :2].min(1), T[:, :, :2].max(1)
        P = np.atleast_2d(np.asarray(points, float))
        out, deep = np.full(P.shape, np.nan), []
        for i, q in enumerate(P @ R.T):
            t = T[((lo <= q[:2]) & (hi >= q[:2])).all(1)]
            u, v, o = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0], q[:2] - t[:, 0, :2]
            d = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
            ok = abs(d) > 1e-12
            t, u, v, o, d = t[ok], u[ok], v[ok], o[ok], d[ok]
            b, c = (o[:, 0] * v[:, 1] - o[:, 1] * v[:, 0]) / d, (u[:, 0] * o[:, 1] - u[:, 1] * o[:, 0]) / d
            k = (b >= -1e-9) & (c >= -1e-9) & (b + c <= 1 + 1e-9)
            z = np.sort((t[:, 0, 2] + b * u[:, 2] + c * v[:, 2])[k])[::-1]
            deep.append(z)
            if len(z):
                out[i] = np.r_[q[:2], z[0]] @ R
        return deep if every else out

    def moved(s):
        return np.linalg.norm(s.V - s.V0, axis=1)

    def report(s):
        d = s.moved()
        k = d > 1e-3
        if not k.any():
            return print('옮긴 점이 없다.')
        print(f'옮긴 점 {k.sum()}/{len(d)}   최대 {d.max():.2f} mm (점 {d.argmax()}, 자리 {s.V[d.argmax()].round(1).tolist()})   95% {np.percentile(d[k], 95):.2f} mm   범위 {s.V[k].min(0).round(0).tolist()} ~ {s.V[k].max(0).round(0).tolist()}' + (f'   열린 끝도 최대 {d[s.rim].max():.3f} mm 움직였다' if len(s.rim) and d[s.rim].max() > 1e-3 else ''))
        n0 = face_normals(Part('', s.V0, s.p.corner, s.p.start, s.p.size))
        n1 = face_normals(Part('', s.V, s.p.corner, s.p.start, s.p.size))
        f = np.flatnonzero((n0 * n1).sum(1) < 0)
        if len(f):
            print(f'주의: 뒤집힌 면 {len(f)}개. 한 번에 너무 많이 옮겼거나 범위가 좁다. 자리 {s.V[s.p.corner[s.p.start[f[0]]]].round(1).tolist()}')

    def save(s, path):
        np.save(path, s.V)
        print('저장', path)


# ------------------------------------------------------------------ 곡선과 면
def thin_plate(P, v, loose=0.):
    """흩어진 점 P(n,2) 의 값 v 를 가장 덜 휘게 지나는 면. loose 가 크면 점에 덜 붙고 더 펴진다."""
    P, v = np.asarray(P, float), np.asarray(v, float)
    if len(P) > 900:
        i = np.random.default_rng(0).choice(len(P), 900, False)
        P, v = P[i], v[i]
    k = lambda r2: np.where(r2 > 0, r2 * np.log(np.maximum(r2, 1e-300)), 0)
    K = k(((P[:, None] - P[None]) ** 2).sum(2)) + loose * np.eye(len(P))
    Q = np.c_[np.ones(len(P)), P]
    s = np.linalg.lstsq(np.block([[K, Q], [Q.T, np.zeros((3, 3))]]), np.r_[v, np.zeros(3)], rcond=None)[0]
    return lambda q: k(((np.asarray(q, float)[:, None] - P[None]) ** 2).sum(2)) @ s[:-3] + np.c_[np.ones(len(q)), q] @ s[-3:]


def smooth_curve(x, y):
    """점들을 지나되 출렁이지 않는 곡선(단조 3차). 끝 밖은 끝 값."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2:
        return lambda t: np.full(np.shape(t), y[0])
    h, d = np.diff(x), np.diff(y) / np.diff(x)
    m = np.zeros(len(x))
    for i in range(1, len(x) - 1):
        if d[i - 1] * d[i] > 0:
            a, b = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (a + b) / (a / d[i - 1] + b / d[i])

    def f(t):
        t = np.clip(np.asarray(t, float), x[0], x[-1])
        i = np.clip(np.searchsorted(x, t) - 1, 0, len(h) - 1)
        u = (t - x[i]) / h[i]
        return y[i] * (1 + 2 * u) * (1 - u) ** 2 + m[i] * h[i] * u * (1 - u) ** 2 + y[i + 1] * u * u * (3 - 2 * u) + m[i + 1] * h[i] * u * u * (u - 1)
    return f


def spline(P, n, closed=False, even=True):
    """조절점을 지나는 매끈한 곡선에서 점 n 개. even 이면 길이가 고르게."""
    P = np.asarray(P, float)
    Q = np.vstack([P[-1:], P, P[:2]]) if closed else np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    m = len(P) if closed else len(P) - 1
    t = np.linspace(0, m, max(n * 12, 240))
    i = np.minimum(t.astype(int), m - 1)
    u = (t - i)[:, None]
    a, b, c, d = [Q[i + k] for k in range(4)]
    C = .5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u ** 2 + (3 * b - a - 3 * c + d) * u ** 3)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))] if even else t
    q = np.linspace(0, L[-1], n + 1)[:-1] if closed else np.linspace(0, L[-1], n)
    return np.stack([np.interp(q, L, C[:, k]) for k in range(P.shape[1])], 1)


def bends(P, closed=False):
    """곡선의 점마다 꺾이는 각(도)과, 휘는 방향이 되돌아간 곳. 매끈한 옆선은 각이 고르고 되돌아가는 곳이 거의 없다."""
    P = np.asarray(P, float)
    d = U(np.diff(np.vstack([P, P[:1]]) if closed else P, axis=0))
    a, b = (np.roll(d, 1, 0), d) if closed else (d[:-1], d[1:])
    ang = np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1)))
    c = np.cross(a, b) if P.shape[1] == 3 else np.c_[np.zeros((len(a), 2)), a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]]
    back = np.flatnonzero(((c[1:] * c[:-1]).sum(1) < 0) & (np.minimum(ang[1:], ang[:-1]) > 1.))
    return ang, back + (0 if closed else 1)


def _quads(rows, cols, closed):
    i, j = np.meshgrid(np.arange(rows - 1), np.arange(cols if closed else cols - 1), indexing='ij')
    k = (j + 1) % cols
    return np.stack([i * cols + j, i * cols + k, (i + 1) * cols + k, (i + 1) * cols + j], -1).reshape(-1, 4)


def loft(name, rings, closed=True, caps=(False, False)):
    """점 수가 같은 단면들을 이어 붙인다. 단면은 아래에서 위로, 위에서 볼 때 시계 반대로 돌면 바깥이 앞면이다."""
    R = np.asarray(rings, float)
    n, m = R.shape[:2]
    F = [tuple(f) for f in _quads(n, m, closed)]
    V = R.reshape(-1, 3)
    for on, r in zip(caps, (0, n - 1)):
        if on:                                                              # 가운데 점 하나로 닫는다
            V = np.vstack([V, R[r].mean(0)])
            F += [((r * m + j, len(V) - 1, r * m + (j + 1) % m) if r == 0 else (r * m + (j + 1) % m, len(V) - 1, r * m + j)) for j in range(m if closed else m - 1)]
    return from_faces(name, V, F)


def sweep(name, path, section, size=None, up=(0, 0, 1), twist=None, caps=(True, True)):
    """단면(n,2: 옆, 위)을 길을 따라 밀고 간다. 머리카락 가닥, 끈, 파이프.
    size 는 길 위 자리마다의 배율(하나 또는 (옆, 위)), twist 는 도. 방향은 앞 자리에서 이어받아 갑자기 돌지 않는다."""
    P = np.asarray(path, float)
    n = len(P)
    T = U(np.gradient(P, axis=0))
    u = U(np.array(up, float) - T[0] * (np.array(up, float) @ T[0]))
    k = np.ones((n, 2)) if size is None else np.broadcast_to(np.asarray(size, float).reshape(n, -1), (n, 2))
    tw = np.zeros(n) if twist is None else np.radians(np.broadcast_to(twist, n))
    R = []
    for i in range(n):
        u = U(u - T[i] * (u @ T[i]))
        s = np.cross(T[i], u)
        a, b = s * np.cos(tw[i]) + u * np.sin(tw[i]), u * np.cos(tw[i]) - s * np.sin(tw[i])
        R.append(P[i] + np.asarray(section)[:, :1] * k[i, 0] * a + np.asarray(section)[:, 1:] * k[i, 1] * b)
    return outward(loft(name, R, True, caps))


def cloth(name, grid, thick=1., ends=(True, True)):
    """점 격자 (줄 n, 옆으로 m, 3) 를 두께 있는 닫힌 천으로. 자락, 띠, 리본, 깃.
    양 옆은 두께 0 으로 모이고 ends 는 첫 줄과 끝 줄을 막을지. thick 은 하나, 줄마다(n), 자리마다(n,m). 줄 사이의 주름은 격자에 넣는다."""
    M = np.asarray(grid, float)
    n, m = M.shape[:2]
    t = np.asarray(thick, float)
    t = np.broadcast_to(t[:, None] if t.ndim == 1 else t, (n, m)).copy() / 2
    t[:, [0, -1]] = 0
    N = U(np.cross(np.gradient(M, axis=1), np.gradient(M, axis=0)))
    a, b = M + N * t[..., None], M - N * t[..., None]
    k = 2 * m - 2
    F = [tuple(f) for f in _quads(n, k, True)]
    for on, r in zip(ends, (0, n - 1)):
        for j in range(m - 1) if on else ():
            q = [r * k + j, r * k + j + 1, r * k + (k - j - 1) % k, r * k + (k - j) % k]
            q = [v for i, v in enumerate(q) if v not in q[:i]]
            F.append(tuple(q if r else q[::-1]))
    return outward(from_faces(name, np.concatenate([a, b[:, -2:0:-1]], 1).reshape(-1, 3), F))


def shell(name, part, faces, gap=.8, thick=1.2):
    """고른 면을 띄워 옷감처럼 두께를 준다. 겉, 안, 가장자리로 이루어진다. gap 은 몸과의 틈(mm)."""
    f = np.asarray(faces)
    f = np.flatnonzero(f) if f.dtype == bool else f
    all_ = part.faces
    F = [all_[i] for i in f]
    u, inv = np.unique([v for q in F for v in q], return_inverse=True)
    ix = dict(zip(u.tolist(), range(len(u))))
    F = [tuple(ix[v] for v in q) for q in F]
    N = Form(part).normal[u]
    n = len(u)
    V = np.vstack([part.V[u] + N * (gap + thick), part.V[u] + N * gap])
    e = {}
    for q in F:
        for a, b in zip(q, q[1:] + q[:1]):
            e[(a, b)] = 1
    G = F + [tuple(v + n for v in q[::-1]) for q in F] + [(b, a, a + n, b + n) for a, b in e if (b, a) not in e]
    return from_faces(name, V, G)


def outward(p):
    """닫힌 덩어리의 앞면이 바깥을 보게."""
    c = np.repeat(np.arange(len(p.size)), p.size)
    f = face_normals(p)
    m = np.stack([np.bincount(c, p.V[p.corner, i]) for i in range(3)], 1) / p.size[:, None]
    if (f * (m - p.V.mean(0))).sum() < 0:
        from meshio import _flip
        _flip(p)
    return p
