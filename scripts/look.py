"""모델 파일을 블렌더 없이 여러 각도와 여러 재질로 뽑아 한 장에 늘어놓는다.

  python look.py list  모델.blend                                    오브젝트 이름, 크기, 보임 여부
  python look.py sheet 모델.blend --out 시트.png                      재질 5가지 x 방향 5개
  python look.py sheet 모델.blend --out 손.png --zoom "손 .L" --mats clay,gloss,zebra,toon,wire --views front,45,side,back,top
  python look.py sheet 새.blend --before 이전.blend --out 전후.png     전후를 위아래로, 윤곽 차이와 들고 남까지
  python look.py table 모델.blend --out 표.png                        비교표: 줄 = 볼 자리, 칸 = 재질. 자리는 스스로 고르거나 --zoom 으로
  python look.py table 모델.blend --mirror --out 표.png               좌우가 다른 자리를 큰 것부터, 반대쪽과 두 줄씩 (--before 이전.blend 도)
  python look.py tour  모델.blend --out 폴더                          앞뒤 양옆 위아래를 칸으로 나눠 빠짐없이 확대
  python look.py spots 모델.blend --out 의심.png                      면이 갑자기 튀는 곳을 찾아 확대(볼 곳을 고르는 용도)
  python look.py mats --out 재질.png                                 재질 견본

읽는 형식: .blend .obj .glb .gltf .fbx .stl .ply .npz    필요한 것: numpy, Pillow
방향: front 45 side 135 back -135 -side -45 top bottom low high, 또는 각도 30, 30/15 (돌림/올려다봄은 음수)
      0 = 정면(-Y), 90 = side = +X 쪽에서 봄(캐릭터의 왼쪽)
재질: clay gloss zebra toon rake wire flat bump normal black parts back pole   빛 방향은 toon@-60/20 처럼
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from meshio import load, Part

U = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
step = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
VIEWS = {'front': (0, 0), 'side': (90, 0), 'back': (180, 0), '-side': (-90, 0), 'top': (0, 90), 'bottom': (0, -90), 'low': (30, -35), 'high': (30, 35), 'left': (90, 0), 'right': (-90, 0), '+X': (90, 0), '-X': (-90, 0)}
MATS = dict(clay='점토 · 전체 덩어리', gloss='광택 · 빛줄기의 흐름', zebra='줄무늬 · 면이 도는 속도', toon='툰 · 그늘 경계', rake='옆빛 · 얕은 파임', wire='와이어 · 파랑 샤프, 주황 열린 끝, 빨강 셋 이상 만남', flat='각진 면 · 평면 나눔', bump='요철 · 빨강 볼록, 파랑 오목', normal='노멀 색', black='실루엣', parts='부품별 색', back='뒷면 · 빨강이면 뒤집힘', pole='극점 · 빨강 5갈래 이상, 파랑 3갈래', outline='윤곽 · 빨강 이전, 파랑 지금', move='들고 남 · 빨강 나옴, 파랑 들어감')


def font(n):
    for f in ('C:/Windows/Fonts/malgunbd.ttf', '/System/Library/Fonts/AppleSDGothicNeo.ttc', '/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf', 'DejaVuSans-Bold.ttf'):
        try:
            return ImageFont.truetype(f, n)
        except OSError:
            pass
    return ImageFont.load_default()


# ------------------------------------------------------------------ 메시 준비
def edges(p):
    """변마다 (작은 점, 큰 점), 모서리마다의 변 번호, 모서리의 다음 모서리."""
    n = len(p.corner)
    nxt = np.arange(1, n + 1)
    nxt[p.start + p.size - 1] = p.start
    a, b = p.corner, p.corner[nxt]
    k = np.minimum(a, b) * (len(p.V) + 1) + np.maximum(a, b)
    u, inv = np.unique(k, return_inverse=True)
    return np.c_[u // (len(p.V) + 1), u % (len(p.V) + 1)], inv.ravel(), nxt


def face_normals(p):
    """면적이 곱해진 면 노멀 (뉴웰)."""
    n = len(p.corner)
    nxt = np.arange(1, n + 1)
    nxt[p.start + p.size - 1] = p.start
    c = np.cross(p.V[p.corner] - p.V[p.corner[p.start]].repeat(p.size, 0), p.V[p.corner[nxt]] - p.V[p.corner[p.start]].repeat(p.size, 0))
    return np.add.reduceat(c, p.start, 0) / 2


def triangles(p):
    """면을 삼각형으로. 돌려주는 값: 모서리 번호 (m,3), 면 번호 (m)"""
    T, F = [], []
    for k in np.unique(p.size):
        f = np.flatnonzero(p.size == k)
        s = p.start[f]
        if k < 3:
            continue
        if k == 3:
            T.append(np.stack([s, s + 1, s + 2], 1)), F.append(f)
        elif k == 4:                                         # 오목한 사각형은 다른 대각선으로
            q = p.V[p.corner[s[:, None] + np.arange(4)]]
            n1, n2 = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 0])
            o = (n1 * n2).sum(1) < 0
            A = np.where(o[:, None], [[0, 1, 3]], [[0, 1, 2]]) + s[:, None]
            B = np.where(o[:, None], [[1, 2, 3]], [[0, 2, 3]]) + s[:, None]
            T += [A, B]
            F += [f, f]
        else:
            for i, a in zip(f, s):
                t = _ears(p.V[p.corner[a:a + k]])
                T.append(np.array(t) + a), F.append(np.full(len(t), i))
    return np.concatenate(T), np.concatenate(F)


def _ears(P):
    n = np.zeros(3)
    for i in range(1, len(P) - 1):
        n += np.cross(P[i] - P[0], P[i + 1] - P[0])
    ax = np.argmax(abs(n))
    q = np.delete(P, ax, 1) * ([1, 1] if (n[ax] > 0) == (ax != 1) else [-1, 1])
    cr = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    ix, out = list(range(len(P))), []
    while len(ix) > 3:
        for j in range(len(ix)):
            a, b, c = ix[j - 1], ix[j], ix[(j + 1) % len(ix)]
            if cr(q[a], q[b], q[c]) > 0 and not any(cr(q[a], q[b], q[x]) >= 0 and cr(q[b], q[c], q[x]) >= 0 and cr(q[c], q[a], q[x]) >= 0 for x in ix if x not in (a, b, c)):
                break
        out.append((ix[j - 1], ix[j], ix[(j + 1) % len(ix)]))
        ix.pop(j)
    return out + [tuple(ix)]


def corner_normals(p, fn, E, ce, nxt):
    """샤프 변과 각진 면에서 끊기는 매끈한 노멀. 파일이 준 노멀이 있으면 그것을 쓴다."""
    if p.normal is not None:
        return U(p.normal)
    nc, fo = len(p.corner), np.repeat(np.arange(len(p.size)), p.size)
    prv = np.empty(nc, np.int64)
    prv[nxt] = np.arange(nc)
    a, b, c = p.V[p.corner[prv]] - p.V[p.corner], p.V[p.corner[nxt]] - p.V[p.corner], U(fn)[fo]
    ang = np.arccos(np.clip((U(a) * U(b)).sum(1), -1, 1))
    hard = np.zeros(len(E), bool)
    if len(p.sharp):
        s = np.sort(p.sharp, 1)
        hard = np.isin(E[:, 0] * (len(p.V) + 1) + E[:, 1], s[:, 0] * (len(p.V) + 1) + s[:, 1])
    o = np.argsort(ce, kind='stable')                        # 같은 변을 나누는 두 모서리를 짝짓기
    cnt = np.bincount(ce, minlength=len(E))
    st = np.r_[0, np.cumsum(cnt)[:-1]]
    two = np.flatnonzero((cnt == 2) & ~hard)
    x, y = o[st[two]], o[st[two] + 1]
    ok = ~(p.flat[fo[x]] | p.flat[fo[y]])
    x, y = x[ok], y[ok]
    same = p.corner[x] == p.corner[y]
    A = np.r_[x, nxt[x]]
    B = np.r_[np.where(same, y, nxt[y]), np.where(same, nxt[y], y)]
    lab = np.arange(nc)
    while True:                                              # 이어진 모서리끼리 같은 번호가 될 때까지
        old = lab.copy()
        m = np.minimum(lab[A], lab[B])
        np.minimum.at(lab, A, m), np.minimum.at(lab, B, m)
        if (old == lab).all():
            break
    N = np.stack([np.bincount(lab, c[:, i] * ang, nc) for i in range(3)], 1)[lab]
    bad = np.linalg.norm(N, axis=1) < 1e-9
    N[bad] = c[bad]
    return U(N)


class Scene:
    """여러 부품을 한 묶음의 삼각형으로."""
    def __init__(s, parts):
        s.parts, s.V, T, N, s.real = parts, [], [], [], []
        Fn, Pi, Fi, Mi, cls, nv = [], [], [], [], [], 0
        s.info = []
        for i, p in enumerate(parts):
            E, ce, nxt = edges(p)
            fn = face_normals(p)
            cn = corner_normals(p, fn, E, ce, nxt)
            t, f = triangles(p)
            cnt = np.bincount(ce, minlength=len(E))
            c = np.where(cnt == 1, 3, np.where(cnt > 2, 4, 1))         # 1 보통 2 샤프 3 열린 가장자리 4 셋 이상 만남
            if len(p.sharp):
                q = np.sort(p.sharp, 1)
                c[(c == 1) & np.isin(E[:, 0] * (len(p.V) + 1) + E[:, 1], q[:, 0] * (len(p.V) + 1) + q[:, 1])] = 2
            # 삼각형의 변 j (점 j 의 맞은편) 가 실제 면의 변인가
            e = np.zeros_like(t)
            for j in range(3):
                a, b = t[:, (j + 1) % 3], t[:, (j + 2) % 3]
                e[:, j] = np.where(nxt[a] == b, c[ce[a]], np.where(nxt[b] == a, c[ce[b]], 0))
            T.append(p.corner[t] + nv), N.append(cn[t]), s.V.append(p.V), cls.append(e)
            Fn.append(U(fn)[f]), Pi.append(np.full(len(f), i)), Fi.append(f), Mi.append(p.mat[f])
            s.info.append((E, ce, cnt, fn, cn))
            nv += len(p.V)
        s.V, s.T, s.N, s.cls, s.fn, s.part, s.face, s.mat = np.vstack(s.V), np.vstack(T), np.concatenate(N).astype('f'), np.vstack(cls).astype('i1'), np.concatenate(Fn).astype('f'), np.concatenate(Pi), np.concatenate(Fi), np.concatenate(Mi)
        s.lo, s.hi = s.V.min(0), s.V.max(0)

    def where(s, name):
        """오브젝트나 버텍스 그룹 이름 → 점들. 별표를 쓸 수 있다."""
        import fnmatch
        q = [p.V for p in s.parts if fnmatch.fnmatch(p.name, name)]
        if not q:
            q = [p.V[v[w > .5]] for p in s.parts for g, (v, w) in p.groups.items() if fnmatch.fnmatch(g, name) and (w > .5).any()]
        return np.vstack(q) if q else None


# ------------------------------------------------------------------ 카메라
class Cam:
    def __init__(s, yaw=0, pitch=0, dir=None, up=None):
        if dir is not None:
            d = {'front': (0, -1, 0), 'back': (0, 1, 0), '+X': (1, 0, 0), '-X': (-1, 0, 0), 'top': (0, 0, 1), 'bottom': (0, 0, -1)}.get(dir, dir) if isinstance(dir, str) else dir
            z = U(np.array(d, float))
            u = np.array(up if up is not None else ((0, 1, 0) if abs(z[2]) > .999 else (0, 0, 1)), float)
            s.z, s.x = z, U(np.cross(u, z))
        else:
            y, p = np.radians(yaw), np.radians(pitch)
            s.z, s.x = np.array([np.sin(y) * np.cos(p), -np.cos(y) * np.cos(p), np.sin(p)]), np.array([np.cos(y), np.sin(y), 0])
        s.y = np.cross(s.z, s.x)
        s.R = np.stack([s.x, s.y, s.z])

    def frame(s, center, w, h, px):
        """center(mm) 을 가운데에 두고 w x h mm 를 1 mm = px 픽셀로."""
        s.c, s.w, s.h, s.k = np.array(center, float), w, h, px
        s.W, s.H = max(8, round(w * px)), max(8, round(h * px))
        return s

    def project(s, V, ss=1):
        q = (V - s.c) @ s.R.T
        return np.c_[(q[:, 0] * s.k + s.W / 2) * ss, (-q[:, 1] * s.k + s.H / 2) * ss], q[:, 2]


def cam_of(name):
    if name in VIEWS:
        return Cam(*VIEWS[name])
    try:
        y, _, p = name.partition('/')
        return Cam(VIEWS[y][0] if y in VIEWS else float(y), float(p or 0))
    except ValueError:
        sys.exit(f'모르는 방향: {name}. 이름은 {", ".join(VIEWS)} 또는 30, 30/15, front/-30 같은 각도')


# ------------------------------------------------------------------ 픽셀마다 어느 면인지
def raster(S, cam, ss=2, clip=None):
    """픽셀마다 삼각형 번호, 무게중심 좌표, 깊이(mm)."""
    W, H = cam.W * ss, cam.H * ss
    q, z = cam.project(S.V, ss)
    A = q[S.T]
    Z = z[S.T]
    e1, e2 = A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]
    ar = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    lo, hi = np.maximum(np.ceil(A.min(1) - .5), 0).astype(np.int64), np.minimum(np.floor(A.max(1) - .5), [W - 1, H - 1]).astype(np.int64)
    n = np.maximum(hi - lo + 1, 0)
    n = n[:, 0] * n[:, 1]
    if clip is not None:
        n[Z.min(1) > clip] = 0
    ok = np.flatnonzero((n > 0) & (abs(ar) > 1e-9))
    zb, tb = np.full(W * H, -np.inf, 'f'), np.full(W * H, -1, np.int64)
    bb = np.zeros((W * H, 2), 'f')
    cs = np.cumsum(n[ok])
    cut = np.searchsorted(cs, np.arange(0, cs[-1] + 3e6, 3e6)[1:]) + 1 if len(ok) else []
    a = 0
    for b in cut:
        t = ok[a:b]
        a = max(a, b)
        if not len(t):
            continue
        c = n[t]
        r = np.repeat(np.arange(len(t)), c)
        off = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
        bw = (hi[t, 0] - lo[t, 0] + 1)[r]
        x, y = lo[t, 0][r] + off % bw, lo[t, 1][r] + off // bw
        P = A[t]
        dx, dy, ia = x + .5 - P[:, 0, 0][r], y + .5 - P[:, 0, 1][r], (1 / ar[t])[r]
        w1 = (dx * e2[t, 1][r] - dy * e2[t, 0][r]) * ia
        w2 = (dy * e1[t, 0][r] - dx * e1[t, 1][r]) * ia
        k = (w1 >= -1e-6) & (w2 >= -1e-6) & (w1 + w2 <= 1 + 1e-6)
        r, w1, w2, i = r[k], w1[k], w2[k], (y * W + x)[k]
        d = (Z[t, 0][r] * (1 - w1 - w2) + Z[t, 1][r] * w1 + Z[t, 2][r] * w2).astype('f')
        if clip is not None:
            k = d <= clip
            r, w1, w2, i, d = r[k], w1[k], w2[k], i[k], d[k]
        np.maximum.at(zb, i, d)
        k = d >= zb[i]
        i = i[k]
        tb[i], bb[i, 0], bb[i, 1] = t[r[k]], w1[k], w2[k]
    return Buf(S, cam, ss, W, H, tb, bb, zb, A)


class Buf:
    """찍은 결과 한 장. 재질은 여기서 꺼낸 노멀과 깊이로 칠하므로 몇 가지든 거의 공짜다."""
    def __init__(s, S, cam, ss, W, H, tb, bb, zb, A):
        s.S, s.cam, s.ss, s.W, s.H, s.on, s.zb = S, cam, ss, W, H, np.flatnonzero(tb >= 0), zb
        s.t = tb[s.on]
        w = bb[s.on].astype(float)
        s.b = np.c_[1 - w.sum(1), w]
        g = S.fn[s.t] @ cam.R.T
        s.back = g[:, 2] < 0
        s.g = np.where(s.back[:, None], -g, g)
        n = U((S.N[s.t] * s.b[..., None]).sum(1)) @ cam.R.T
        s.n = np.where(s.back[:, None], -n, n)
        s.A = A

    def image(s, rgb, bg=None):
        """칠한 색을 그림으로. 배경은 위아래로 옅게 바뀌는 회색."""
        g = np.linspace(.93, .80, s.H)[:, None, None] * np.array([.985, .99, 1.]) if bg is None else np.full((1, 1, 3), bg)
        I = np.broadcast_to(g, (s.H, s.W, 3)).copy().reshape(-1, 3)
        I[s.on] = rgb
        I = I.reshape(s.H // s.ss, s.ss, s.W // s.ss, s.ss, 3).mean((1, 3))
        return Image.fromarray((np.clip(I, 0, 1) * 255 + .5).astype('u1'))

    def grid(s, v, fill=0.):
        a = np.full((s.H * s.W,) + v.shape[1:], fill, float)
        a[s.on] = v
        return a.reshape((s.H, s.W) + v.shape[1:])

    def line(s, width=1.):
        """면의 변까지 거리로 선을 만든다. 돌려주는 값: 진하기, 변의 종류"""
        A = s.A[s.t]
        out, kind = np.zeros(len(s.t)), np.zeros(len(s.t), 'i1')
        ar = abs((A[:, 1, 0] - A[:, 0, 0]) * (A[:, 2, 1] - A[:, 0, 1]) - (A[:, 1, 1] - A[:, 0, 1]) * (A[:, 2, 0] - A[:, 0, 0]))
        for j in range(3):
            L = np.linalg.norm(A[:, (j + 1) % 3] - A[:, (j + 2) % 3], axis=1)
            d = s.b[:, j] * ar / np.maximum(L, 1e-9)
            c = s.S.cls[s.t, j]
            w = np.where(c >= 2, 1.9, 1.) * width * s.ss / 2
            a = np.where(c > 0, np.clip(w + .5 - d, 0, 1), 0)
            kind = np.where((a > .02) & (c > kind), c, kind)
            out = np.maximum(out, a)
        return out, kind


LINE = np.array([(.10, .12, .16), (.10, .12, .16), (.10, .35, .95), (.95, .45, .05), (.9, .05, .1)])
ramp = lambda v: np.where(v[:, None] > 0, 1 - np.clip(v, 0, 1)[:, None] * np.array([.10, .72, .80]), 1 + np.clip(v, -1, 0)[:, None] * np.array([.80, .55, .08])) * .96
RNG = np.random.default_rng(4)
HUE = np.array([[.93, .55, .50], [.50, .70, .92], [.60, .82, .55], [.95, .80, .45], [.72, .58, .88], [.45, .80, .80], [.92, .62, .80], [.70, .70, .66], [.85, .68, .52], [.56, .62, .82], [.76, .86, .50], [.88, .50, .66]])


def light(o, d):
    """재질@돌림/높이 → 화면 기준의 빛 방향."""
    if o:
        y, _, p = o.partition('/')
        y, p = np.radians(float(y)), np.radians(float(p or 0))
        d = (np.sin(y) * np.cos(p), np.sin(p), np.cos(y) * np.cos(p))
    return U(np.array(d, float))


def paint(b, mat, scale=None, width=1.):
    """재질 하나를 칠해 그림으로."""
    m, _, o = mat.partition('@')
    n = b.n
    clay = lambda n: np.array([.80, .755, .725]) * (.20 + .80 * np.clip(n @ light(o, (-.45, .55, .70)) * .5 + .5, 0, 1) ** 1.7)[:, None] + .10 * np.clip(n @ U(np.array([.9, -.2, .45])), 0, 1)[:, None] ** 2 * np.array([.7, .85, 1.]) + .10 * np.clip(n @ U(np.array([-.35, .45, .85])), 0, 1)[:, None] ** 40
    if m == 'clay':
        return b.image(clay(n))
    if m == 'flat':
        return b.image(clay(b.g))
    if m == 'gloss':
        # 반사 방향으로 네모난 조명 두 개와 바닥빛을 읽는다
        r = np.c_[2 * n[:, 2] * n[:, 0], 2 * n[:, 2] * n[:, 1], 2 * n[:, 2] ** 2 - 1]
        t = np.degrees(np.arctan2(r[:, 0], r[:, 2] + 1e-9)) - (float(o.partition('/')[0]) if o else 0)
        e = np.degrees(np.arcsin(np.clip(r[:, 1], -1, 1)))
        box = lambda a0, a1, e0, e1, s: step(a0 - s, a0 + s, t) * (1 - step(a1 - s, a1 + s, t)) * step(e0 - s, e0 + s, e) * (1 - step(e1 - s, e1 + s, e))
        v = .07 + .10 * np.clip(n[:, 1] * .5 + .5, 0, 1) + .88 * box(-62, -18, -35, 62, 3) + .34 * box(48, 82, -50, 60, 4) + .30 * step(.55, 1, 1 - n[:, 2]) * .6
        return b.image(v[:, None] * np.array([.97, .985, 1.]))
    if m == 'zebra':
        # 줄 하나 = 면이 10도 도는 폭. @90 이면 세로 줄
        a = np.radians(float(o.partition('/')[0]) if o else 0)
        t = np.degrees(np.arctan2(n[:, 1] * np.cos(a) + n[:, 0] * np.sin(a), n[:, 2]))
        w = abs((t / 20) % 1 - .5) * 2
        v = np.clip((w - .5) * 9 + .5, 0, 1) * .84 + .08
        return b.image(v[:, None] * (.80 + .20 * n[:, 2:3]))
    if m == 'toon':
        d = n @ light(o, (-.70, .45, .55))
        k = step(-.012, .012, d - .20)[:, None]
        return b.image(np.array([.99, .945, .925]) * k + np.array([.80, .665, .69]) * (1 - k))
    if m == 'rake':
        d = n @ light(o, (-.97, .20, .10))
        return b.image(np.clip(.10 + .95 * np.clip(d, 0, 1) ** .75 + .06 * n[:, 2], 0, 1)[:, None] * np.array([1., .985, .96]))
    if m == 'normal':
        return b.image(n * .5 + .5)
    if m == 'black':
        return b.image(np.full((len(n), 3), .05), bg=1.)
    if m == 'back':
        return b.image(np.where(b.back[:, None], [.92, .12, .12], clay(n) * .9 + .05))
    if m == 'parts':
        i = b.S.part[b.t] if len(b.S.parts) > 1 else b.S.mat[b.t]
        return b.image(HUE[i % len(HUE)] * (.45 + .62 * np.clip(n @ U(np.array([-.4, .5, .77])), 0, 1))[:, None])
    if m in ('wire', 'pole'):
        c = clay(n) * .55 + .40
        a, k = b.line(width)
        im = b.image(c * (1 - .88 * a[:, None]) + LINE[k] * .88 * a[:, None])
        return poles(b, im) if m == 'pole' else im
    if m == 'bump':
        k = b.grid(curvature(b)[0])
        v = k.ravel()[b.on]
        s = scale or np.percentile(abs(v), 96) or 1
        return b.image(ramp(v / s) * (.72 + .28 * n[:, 2:3]))
    sys.exit(f'모르는 재질: {m}. 고를 것: {", ".join(MATS)}')


def poles(b, im):
    d, nv = ImageDraw.Draw(im), 0
    front = np.full(len(b.S.V), False)
    front[np.unique(b.S.T[b.t])] = True
    q, _ = b.cam.project(b.S.V)
    for p, (E, ce, cnt, *_) in zip(b.S.parts, b.S.info):
        val = np.bincount(E.ravel(), minlength=len(p.V))
        rim = np.zeros(len(p.V), bool)
        rim[E[cnt != 2].ravel()] = True
        for v in np.flatnonzero((val != 4) & (val > 2) & ~rim & front[nv:nv + len(p.V)]):
            x, y = q[nv + v]
            d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(235, 40, 40) if val[v] > 4 else (40, 90, 240))
        nv += len(p.V)
    return im


def blur(a, w, s):
    """자리(w=1)끼리만 섞는 가우시안."""
    r = max(1, int(3 * s))
    k = np.exp(-.5 * (np.arange(-r, r + 1) / s) ** 2)
    k /= k.sum()

    def one(x):
        for ax in (0, 1):
            y = np.zeros_like(x)
            for i, c in zip(range(-r, r + 1), k):
                A, B = [slice(None)] * 2, [slice(None)] * 2
                A[ax], B[ax] = slice(max(0, i), x.shape[ax] + min(0, i)), slice(max(0, -i), x.shape[ax] + min(0, -i))
                y[tuple(A)] += c * x[tuple(B)]
            x = y
        return x
    return one(a * w) / np.maximum(one(w), 1e-6)


def curvature(b, mm=None):
    """화면에서 노멀이 바뀌는 정도(1/mm). 볼록이 +. 앞뒤로 떨어진 곳 사이는 재지 않는다."""
    n, z = b.grid(b.n), b.zb.reshape(b.H, b.W)
    k = b.cam.k * b.ss
    ok = np.isfinite(z)
    c, w = np.zeros((b.H, b.W)), np.zeros((b.H, b.W))
    for ax, sg in ((1, 1), (0, -1)):
        A, B = [slice(None)] * 2, [slice(None)] * 2
        A[ax], B[ax] = slice(1, None), slice(None, -1)
        A, B = tuple(A), tuple(B)
        with np.errstate(invalid='ignore'):
            j = ok[A] & ok[B] & (abs(z[A] - z[B]) < 6 / k)
        d = np.where(j, (n[A][..., 1 - ax] - n[B][..., 1 - ax]) * sg * k, 0)
        for q in (A, B):
            c[q] += d / 2
            w[q] += j / 4
    t = b.t[::max(1, len(b.t) // 500)]
    u, v = b.A[t, 1] - b.A[t, 0], b.A[t, 2] - b.A[t, 0]
    face = np.median(np.sqrt(abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]))) if len(t) else 0        # 면 하나의 화면 크기
    sig = (mm * k) if mm else float(np.clip(face * .45, max(1.5, min(b.H, b.W) / 260), min(b.H, b.W) / 40))      # 면마다 끊겨 보이지 않을 만큼만 섞는다
    return blur(np.where(w > 0, c, 0), (w > .4).astype(float), sig).ravel()[b.on], sig / k


def contour(b, jump=None):
    """실루엣과 앞뒤로 겹친 윤곽을 줄로 (작은 그림 크기)."""
    z = b.zb.reshape(b.H, b.W).copy()
    z[~np.isfinite(z)] = -1e6
    j = jump or 5 / b.cam.k
    e = np.zeros((b.H, b.W), bool)
    nz = b.grid(np.maximum(b.g[:, 2], .12), 1.)
    d = abs(np.diff(z, axis=1)) > j / np.minimum(nz[:, 1:], nz[:, :-1]) * .8
    e[:, 1:] |= d
    d = abs(np.diff(z, axis=0)) > j / np.minimum(nz[1:], nz[:-1]) * .8
    e[1:] |= d
    f = e.copy()
    for _ in range(max(0, b.ss - 1)):
        f[1:] |= e[:-1]; f[:, 1:] |= e[:, :-1]; f[1:, 1:] |= e[:-1, :-1]
        e = f.copy()
    return f.reshape(b.H // b.ss, b.ss, b.W // b.ss, b.ss).mean((1, 3))


def outline(old, new):
    A, B = np.clip(contour(old) * 1.6, 0, 1)[..., None], np.clip(contour(new) * 1.6, 0, 1)[..., None]
    f = np.isfinite(new.zb).reshape(new.H, new.W).reshape(new.H // new.ss, new.ss, new.W // new.ss, new.ss).mean((1, 3))[..., None]
    I = 1 - .08 * f
    I = I * (1 - A) + np.array([.92, .10, .12]) * A
    I = I * (1 - B * .85) + np.array([.05, .25, .85]) * B * .85
    return Image.fromarray((np.clip(I, 0, 1) * 255).astype('u1'))


def moved(old, new, scale=None):
    """보는 쪽으로 얼마나 나오고 들어갔나(면에 직각인 거리, mm). 면 구성이 달라도 된다."""
    A, S = old.S, new.S
    if A.T.shape == S.T.shape and (A.T == S.T).all():        # 같은 면 구성이면 점끼리. 앞에 가린 것이 섞이지 않는다
        d = ((((S.V - A.V) @ new.cam.R.T)[S.T[new.t]] * new.b[..., None]).sum(1) * new.n).sum(1)
    else:
        with np.errstate(invalid='ignore'):
            d = (new.zb - old.zb)[new.on]
        d = np.where(np.isfinite(d), d, 0) * np.maximum(new.g[:, 2], .15)
    lim = scale or max(float(np.percentile(abs(d), 99.5)), .05)
    return new.image(ramp(d / lim) * (.75 + .25 * new.n[:, 2:3])), d, lim


# ------------------------------------------------------------------ 한 장에 늘어놓기
def aim(S, spec):
    """--zoom 하나 → (가운데, 반지름 mm, 이름)."""
    q = spec.split(',')
    if len(q) == 4:
        try:
            x, y, z, r = [float(v) for v in q]
            return np.array([x, y, z]), r / 2, spec
        except ValueError:
            pass
    name, _, k = spec.rpartition(':')
    try:
        k = float(k) if name else 1.
    except ValueError:
        name = ''
    name, k = (name, k) if name else (spec, 1.)
    P = S.where(name)
    if P is None:
        g = sorted({g for p in S.parts for g in p.groups})
        from difflib import get_close_matches
        sys.exit(f'"{name}" 이라는 오브젝트나 버텍스 그룹이 없다. 비슷한 이름: {get_close_matches(name, [p.name for p in S.parts] + g, 8, .2)}. 자리로 주려면 x,y,z,폭(mm)')
    c = (P.min(0) + P.max(0)) / 2
    return c, np.linalg.norm(P - c, axis=1).max() * 1.08 * k, name


def frames(S, views, height, zoom=None, more=None):
    """방향마다 카메라. 전체를 볼 때는 모든 방향이 같은 배율이라 크기를 서로 비교할 수 있다."""
    C = [cam_of(v) if isinstance(v, str) else v for v in views]
    if zoom:
        c, r, _ = aim(S, zoom)
        return [m.frame(c, 2 * r, 2 * r, height / (2 * r)) for m in C]
    P = np.vstack([S.V] + ([more.V] if more else []))
    B = [((P @ m.R.T).min(0), (P @ m.R.T).max(0)) for m in C]
    h = max((b[1] - b[0])[1] for b in B) * 1.05
    out = []
    for m, (a, b) in zip(C, B):
        out.append(m.frame(((a + b) / 2) @ m.R, max((b - a)[0] * 1.05, h * .30), h, height / h))
    return out


def sheet(cells, rows, cols, out, note=''):
    """cells[행][열] 그림을 이름과 함께 붙인다."""
    f, g = font(17), font(15)
    tall = [max(c.height for c in r if c) + 28 for r in cells]
    if sum(tall) > 1950 and len(cells) > 1:                   # 한 장이 너무 길면 줄여 보게 되므로 나눠 저장한다
        a, n, base = 0, 1, os.path.splitext(out)
        while a < len(cells):
            b = a + 1
            while b < len(cells) and sum(tall[a:b + 1]) <= 1950:
                b += 1
            sheet(cells[a:b], rows[a:b], cols, f'{base[0]}_{n}{base[1]}', note)
            a, n = b, n + 1
        return
    W = [max((r[j].width for r in cells if r[j]), default=0) for j in range(len(cols))]
    X = np.r_[0, np.cumsum([w + 4 for w in W])].astype(int)
    H = [max(c.height for c in r if c) for r in cells]
    Y = np.r_[26, 26 + np.cumsum([h + 28 for h in H])].astype(int)
    I = Image.new('RGB', (max(int(X[-1]) - 4, 520), int(Y[-1]) + (24 if note else 0)), (255, 255, 255))
    d = ImageDraw.Draw(I)
    for j, c in enumerate(cols):
        d.text((X[j] + 6, 3), c, font=f, fill=(20, 20, 20))
    for i, r in enumerate(cells):
        d.text((6, Y[i] + 3), rows[i], font=g, fill=(90, 90, 90))
        for j, c in enumerate(r):
            c and I.paste(c, (int(X[j]), int(Y[i]) + 24))
    note and d.text((6, I.height - 21), note, font=font(13), fill=(120, 120, 120))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    I.save(out)
    print(out, f'{I.width}x{I.height}')
    return I


def overlay_grid(im, cam, mm):
    """mm 눈금. 화면 가로세로가 모델의 어느 좌표인지 가장자리에 적는다."""
    if not mm:
        return im
    im = im.convert('RGB')
    d, f = ImageDraw.Draw(im, 'RGBA'), font(11)
    for ax, L, sg in ((cam.x, im.width, 1), (cam.y, im.height, -1)):
        c0 = cam.c @ ax
        half = L / cam.k / 2
        for v in np.arange(np.ceil((c0 - half) / mm) * mm, c0 + half, mm):
            p = L / 2 + sg * (v - c0) * cam.k
            q = [(p, 0, p, im.height), (0, p, im.width, p)][sg < 0]
            d.line(q, fill=(230, 0, 130, 150 if abs(v) < 1e-6 or round(v / mm) % 5 == 0 else 70))
            d.text((p + 2, im.height - 14) if sg > 0 else (2, p - 13), f'{v:g}', font=f, fill=(170, 0, 100, 255))
    return im


def axis_note(c):
    """눈금의 가로세로가 모델의 어느 축인지."""
    n = lambda v: next((f'{"-" if v[i] < 0 else ""}{"XYZ"[i]}' for i in range(3) if abs(v[i]) > .999), '비스듬한 방향')
    return f'가로 = {n(c.x)}, 세로 = {n(c.y)}'


def many(fn, xs):
    """두 장씩만 동시에. 사용자가 같은 컴퓨터에서 일하고 있다."""
    with ThreadPoolExecutor(2) as e:
        return list(e.map(fn, xs))


def read(o, path):
    P = load(path, o.object, o.hide or (), o.mm, o.up, getattr(o, 'all', False))
    for f in getattr(o, 'also', None) or []:                  # 함께 볼 다른 파일
        P += load(f, None, o.hide or (), o.mm, o.up)
    for a in getattr(o, 'verts', None) or []:
        n, f = a.split('=', 1)
        p = next((p for p in P if p.name == n), None) or sys.exit(f'--verts: 오브젝트 "{n}" 이 없다')
        v = np.load(f)
        if v.shape != p.V.shape:
            sys.exit(f'--verts: 점 수가 다르다 {v.shape} / {p.V.shape}')
        p.V, p.normal = v.astype(float), None
    if getattr(o, 'only', None):
        P = [q for q in (cut(p, o.only) for p in P) if q is not None]
        P or sys.exit(f'--only: 그런 버텍스 그룹이 없다: {o.only}. look.py list --groups 로 이름을 본다')
    return Scene(P)


def other(n):
    """좌우 짝의 이름: 구두.L ↔ 구두.R, Hand_L ↔ Hand_R, LeftArm ↔ RightArm"""
    import re
    m = re.search(r'([._ -])([LRlr])(?=$|[._ -])(?!.*[._ -][LRlr](?=$|[._ -]))', n)
    if m:
        return n[:m.start(2)] + {'L': 'R', 'R': 'L', 'l': 'r', 'r': 'l'}[m.group(2)] + n[m.end(2):]
    for a, b in (('Left', 'Right'), ('left', 'right'), ('왼', '오른')):
        if b in n:
            return n.replace(b, a)
        if a in n:
            return n.replace(a, b)
    return n


def flipped(p):
    """거울에 비춘 부품."""
    from meshio import _flip
    q = Part(p.name, p.V * [-1, 1, 1], p.corner.copy(), p.start, p.size, mat=p.mat, mats=p.mats, flat=p.flat, sharp=p.sharp, normal=None if p.normal is None else p.normal * [-1, 1, 1])
    q.groups = p.groups
    _flip(q)
    return q


def cut(p, names):
    """그 버텍스 그룹의 면만 남긴다. 음영은 자르기 전 것을 그대로 쓴다."""
    import fnmatch
    k = np.zeros(len(p.V), bool)
    for g, (v, w) in p.groups.items():
        if any(fnmatch.fnmatch(g, n) for n in names):
            k[v[w > 0]] = True
    f = np.logical_and.reduceat(k[p.corner], p.start)
    if not f.any():
        return None
    E, ce, nxt = edges(p)
    n, c = corner_normals(p, face_normals(p), E, ce, nxt), np.repeat(f, p.size)
    use = np.unique(p.corner[c])
    new = np.full(len(p.V), -1)
    new[use] = np.arange(len(use))
    sz = p.size[f]
    q = Part(p.name, p.V[use], new[p.corner[c]], np.r_[0, np.cumsum(sz)[:-1]], sz, mat=p.mat[f], mats=p.mats, flat=p.flat[f], sharp=(lambda e: e[(e >= 0).all(1)])(new[p.sharp]) if len(p.sharp) else None, normal=n[c])
    q.src = use                                              # 원래 점 번호
    q.groups = {g: (new[v][new[v] >= 0], w[new[v] >= 0]) for g, (v, w) in p.groups.items()}
    return q


def do_list(o):
    P = load(o.model, o.object, (), o.mm, o.up, True, quiet=True)
    hidden = [p for p in P if not p.visible]
    if hidden and len(hidden) < len(P) and not o.all:
        P = [p for p in P if p.visible]
    for p in sorted(P, key=lambda p: (not p.visible, p.name)):
        n = np.bincount(p.size, minlength=5)
        print(f'{"보임" if p.visible else "숨김"}  "{p.name}"  점 {len(p.V)}  면 {len(p.size)} (삼각 {n[3]}, 사각 {n[4]}, 그 이상 {n[5:].sum()})  크기 {(p.V.max(0) - p.V.min(0)).round(1).tolist()} mm  가운데 {((p.V.max(0) + p.V.min(0)) / 2).round(1).tolist()}' + (f'  계산 안 한 것 {p.skipped}' if p.skipped else ''))
        if o.groups and p.groups:
            print('      그룹:', ', '.join(f'{k}({len(v)})' for k, (v, _) in sorted(p.groups.items())))
    if hidden and len(P) + len(hidden) > len(P) and not o.all and P[0].visible:
        print(f'숨긴 것 {len(hidden)}개 (--all 로 보기): {", ".join(sorted(p.name for p in hidden)[:6])}{" …" if len(hidden) > 6 else ""}')


def beside(o):
    """견줄 것과 두 이름. --before 면 이전 모델, --mirror 면 뒤집은 반대쪽."""
    plain = lambda **k: argparse.Namespace(**dict(vars(o), **k))
    if o.mirror:
        sw = lambda L: [other(n) for n in L] if L else L
        return Scene([flipped(p) for p in read(plain(object=sw(o.object), hide=sw(o.hide), only=sw(o.only)), o.model).parts]), '반대쪽을 뒤집은 것', '이쪽'
    return read(plain(verts=None), o.before) if o.before else None, '이전', '지금'


def do_sheet(o):
    S = read(o, o.model)
    plain = lambda **k: argparse.Namespace(**dict(vars(o), **k))
    B, was, w = beside(o)
    now = [(w, S)]
    if o.trial:                                               # 후보마다 하나씩. 원래 모양이 "이전"
        B = B or S
        now = [(os.path.splitext(os.path.basename(t.split('=', 1)[-1]))[0], read(plain(verts=(o.verts or []) + [t]), o.model)) for t in o.trial]
        S = now[0][1]
    mats = o.mats.split(',')
    for m in mats:
        m.partition('@')[0] in MATS or sys.exit(f'모르는 재질: {m}. 고를 것: {", ".join(MATS)}')
    if o.views_file:
        J = json.load(open(o.views_file, encoding='utf-8'))
        names = o.views.split(',') if o.views else list(J)
        cams = [Cam(dir=J[n]['dir'], up=J[n].get('up')).frame(J[n]['center'], *J[n]['size_mm'], o.height / J[n]['size_mm'][1]) for n in names]
        jobs = [(n, c) for n, c in zip(names, cams)]
    else:
        names = [f'{360 * i / o.turn:g}' for i in range(o.turn)] if o.turn else (o.views or 'front,45,side,back,-135').split(',')
        jobs = [(n if not z or len(o.zoom) == 1 else f'{z} · {n}', c) for z in (o.zoom or [None]) for n, c in zip(names, frames(S, names, o.height, z, B))]
    clip = o.clip
    t = time.time()
    news = [(n, many(lambda j: raster(s, j[1], o.ss, clip), jobs)) for n, s in now]
    new = news[0][1]
    old = many(lambda j: raster(B, j[1], o.ss, clip), jobs) if B else None
    dense = np.median([np.sqrt(abs(np.linalg.det(np.stack([b.A[t, 1] - b.A[t, 0], b.A[t, 2] - b.A[t, 0]], 1)))) for b in new[:1] for t in b.t[::max(1, len(b.t) // 400)]]) / o.ss
    if dense < 4 and mats == ['clay', 'gloss', 'zebra', 'toon', 'wire']:
        mats = mats[:-1]
        print(f'면 하나가 화면에서 약 {dense:.1f} px 이라 와이어는 뺐다. --zoom 으로 확대하면 나온다.')
    elif dense < 4 and any(m in ('wire', 'pole') for m in mats):
        print(f'주의: 면 하나가 화면에서 약 {dense:.1f} px 이라 와이어가 뭉친다. --zoom 으로 부위를 확대한다.')
    scale = o.scale
    if not scale and any(m.startswith('bump') for m in mats):
        scale = float(np.percentile(np.concatenate([abs(curvature(b)[0]) for b in new]), 95))
    cells, rows = [], []
    G = lambda ims: [overlay_grid(i, c, o.grid) for i, (_, c) in zip(ims, jobs)]
    for m in mats:
        nm = MATS[m.partition('@')[0]] + (f'  @{m.partition("@")[2]}' if '@' in m else '')
        if m in ('outline', 'move'):
            continue
        if B:
            cells.append(G(many(lambda b: paint(b, m, scale, o.line), old))), rows.append(was + ' · ' + nm)
        for w, q in news:
            cells.append(G(many(lambda b: paint(b, m, scale, o.line), q))), rows.append((w + ' · ' if B else '') + nm)
    if B:
        for w, q in news:
            cells.append(G([outline(a, b) for a, b in zip(old, q)])), rows.append(MATS['outline'].replace('지금', w).replace('이전', was))
        R = [[moved(a, b) for a, b in zip(old, q)] for _, q in news]
        lim = max(r[2] for q in R for r in q)
        for (w, q), r in zip(news, R):
            cells.append(G([moved(a, b, lim)[0] for a, b in zip(old, q)])), rows.append(f'{w + " · " if o.trial else ""}{MATS["move"]} (가장 진한 색 = {lim:.2f} mm)')
    n = o.wrap or len(jobs)
    if n < len(jobs):                                         # 방향이 많으면 줄을 나눈다
        cells = [r[i:i + n] + [None] * (n - len(r[i:i + n])) for r in cells for i in range(0, len(jobs), n)]
        rows = [f'{r}   [{", ".join(j[0] for j in jobs[i:i + n])}]' for r in rows for i in range(0, len(jobs), n)]
        cols = [''] * n
    else:
        cols = [j[0] for j in jobs]
    if o.each:
        d = os.path.splitext(o.out)[0]
        os.makedirs(d, exist_ok=True)
        for r, nm in zip(cells, rows):
            for c, j in zip(r, cols):
                c and c.save(os.path.join(d, f'{nm.split(" · ")[0] if not B else nm.replace(" · ", "-").split(",")[0]}_{j.replace("/", "_")}.png'))
        print('낱장', d)
    k = jobs[0][1].k
    sheet(cells, rows, cols, o.out, f'1 mm = {k:.2f} px   {os.path.basename(o.model)}   {sum(len(p.size) for p in S.parts)}면')
    print(f'{time.time() - t:.1f}초')


def do_tour(o):
    """앞, 뒤, 양옆, 위, 아래를 바둑판으로 나눠 칸마다 크게."""
    S = read(o, o.model)
    os.makedirs(o.out, exist_ok=True)
    ext = S.hi - S.lo
    tile = o.tile or max(ext) / 5
    k, mats, n = o.height / tile, o.mats.split(','), 0
    for v in (o.views or ('front,side,back,-side' if o.only else 'front,45,side,back,-135,-side,top,bottom')).split(','):
        c = cam_of(v)
        P = S.V @ c.R.T
        a, b = P.min(0), P.max(0)
        nx, ny = [max(1, int(np.ceil((b - a)[i] / tile - .05))) for i in (0, 1)]
        c.frame(((a + b) / 2) @ c.R, nx * tile, ny * tile, k)
        if c.W * c.H * o.ss ** 2 > 6e7:
            sys.exit(f'칸이 너무 많다({nx}x{ny}). --tile 을 키우거나 --height 를 줄이거나 --object 로 부위를 고른다.')
        buf = raster(S, c, o.ss)
        ims = [overlay_grid(paint(buf, m, o.scale, o.line), c, o.grid) for m in mats]
        cov = np.isfinite(buf.zb).reshape(buf.H, buf.W)
        L, cells, rows = round(tile * k), [], []
        for j in range(ny):
            for i in range(nx):
                w = cov[j * L * o.ss:(j + 1) * L * o.ss, i * L * o.ss:(i + 1) * L * o.ss]
                if w.size == 0 or w.mean() < .04:
                    continue
                z = buf.zb.reshape(buf.H, buf.W)[j * L * o.ss:(j + 1) * L * o.ss, i * L * o.ss:(i + 1) * L * o.ss]
                q = c.c + c.x * ((i + .5) - nx / 2) * tile - c.y * ((j + .5) - ny / 2) * tile + c.z * float(np.median(z[w]))
                g = [m.crop((i * L, j * L, (i + 1) * L, (j + 1) * L)) for m in ims]
                d, t = ImageDraw.Draw(g[0]), f'--zoom {q[0]:.0f},{q[1]:.0f},{q[2]:.0f},{tile:.0f}'
                d.rectangle(d.textbbox((5, 3), t, font=font(13)), fill=(255, 255, 255)), d.text((5, 3), t, font=font(13), fill=(170, 0, 100))
                cells.append(g)
        per = max(1, 1900 // (L + 4) // len(mats)) * len(mats)             # 한 줄에 몇 칸
        per = max(per, len(mats))
        q = per // len(mats)
        page = max(1, 1500 // (L + 28)) * q
        for s in range(0, len(cells), page):
            g = cells[s:s + page]
            R = [g[i:i + q] for i in range(0, len(g), q)]
            n += 1
            sheet([sum(r, []) + [None] * (per - len(mats) * len(r)) for r in R], [''] * len(R), (mats * q)[:per], os.path.join(o.out, f'{n:02d}_{v.replace("/", "_")}.png'), f'{v}   한 칸 {tile:.0f} mm')
    if n > 14:
        print('장수가 많다. 먼저 --object 나 --only 로 부위를 나누거나, --views front,side,back 처럼 방향을 줄인다.')
    print(f'{n}장. 모두 열어 보고, 이상한 칸은 왼쪽 위에 적힌 --zoom 을 그대로 sheet 에 넣고 --views 는 그 장의 방향으로, 여러 재질로 다시 본다.')


def roughness(S):
    """이웃과 견줘 혼자 튀거나 꺼진 점. 도(각도)에 가까운 값."""
    out = []
    for i, (p, (E, ce, cnt, fn, cn)) in enumerate(zip(S.parts, S.info)):
        n = len(p.V)
        vn = U(np.stack([np.bincount(p.corner, cn[:, j], n) for j in range(3)], 1))
        a, b = np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]]
        deg = np.maximum(np.bincount(a, minlength=n), 1)
        avg = lambda x: np.bincount(a, x[b], n) / deg
        L = np.bincount(a, np.linalg.norm(p.V[a] - p.V[b], axis=1), n) / deg
        d = ((np.stack([avg(p.V[:, j]) for j in range(3)], 1) - p.V) * vn).sum(1) / np.maximum(L, 1e-9)
        r = d - avg(d)
        stop = np.zeros(n, bool)
        stop[E[cnt != 2].ravel()] = True
        if len(p.sharp):
            stop[p.sharp.ravel()] = True
        near = stop.copy()
        near[a[stop[b]]] = True
        r[near] = 0
        out += [(abs(r[v]) * 114.6, i, v, r[v]) for v in np.argsort(-abs(r))[:1500] if r[v]]
    return sorted(out, reverse=True)


def lopsided(S, R):
    """좌우가 같은 모델에서 거울 자리에는 없는 것인가."""
    val, tree = {}, {}
    for v, i, k, _ in R:
        val.setdefault(i, {})[k] = v
    name = {p.name: i for i, p in enumerate(S.parts)}
    two = {}
    for i, p in enumerate(S.parts):
        j = name.get(other(p.name), i)
        a, b = p.V * [-1, 1, 1], S.parts[j].V
        two[i] = j if abs((a.min(0) + a.max(0) - b.min(0) - b.max(0)) / 2).max() < .03 * np.ptp(b, axis=0).max() and (j != i or np.ptp(p.V[:, 0]) > 0) else None

    def one(v, i, k):
        j = two[i]
        if j is None or (j == i and abs(S.parts[i].V[k, 0]) < 1):
            return False
        q = S.parts[i].V[k] * [-1, 1, 1]
        d = np.linalg.norm(S.parts[j].V - q, axis=1)
        near = np.argsort(d)[:7]
        return max(val.get(j, {}).get(int(n), 0) for n in near) < .5 * v
    return one


def suspects(S, o, count, hid):
    """튀는 자리를 한쪽에만 있는 것부터. (부품, 점, 자리, 폭, 카메라, 그린 것, 설명)"""
    got, big = [], max(S.hi - S.lo)
    R = roughness(S)
    one = lopsided(S, R)
    top = R[:1200]
    alone = {(i, k) for v, i, k, _ in top if one(v, i, k)}
    n = 0
    for v, i, k, sg in sorted(top, key=lambda r: ((r[1], r[2]) not in alone, -r[0])):
        p, info = S.parts[i], S.info[i]
        q = p.V[k]
        e = info[0][(info[0] == k).any(1)]
        size = o.size or float(np.clip(np.linalg.norm(p.V[e[:, 0]] - p.V[e[:, 1]], axis=1).mean() * 14, big / 60, big / 5))      # 면 14개쯤이 한 칸에
        if any(np.linalg.norm(q - g) < size * .5 or np.linalg.norm(q * [-1, 1, 1] - g) < size * .1 for g in got):       # 가까운 것과 좌우 짝은 하나로
            continue
        got.append(q)
        c = facing(p, info, k).frame(q, size, size, o.height / size)
        b = raster(S, c, o.ss, clip=size * .5)
        if b.zb.reshape(b.H, b.W)[b.H // 2 - 3:b.H // 2 + 3, b.W // 2 - 3:b.W // 2 + 3].max() > size * .03:              # 다른 면에 덮여 밖에서 보이지 않는 곳
            hid.append(q)
            continue
        kk = p.src[k] if getattr(p, 'src', None) is not None else k
        n += 1
        yield p, k, q, size, c, b, f'{p.name}  점 {kk}  자리 {q.round(1).tolist()}  {"꺼짐" if sg > 0 else "튀어나옴"} {v:.1f}{"  한쪽에만 있음 ←" if (i, k) in alone else ""}'
        if n >= count:
            break


def facing(p, info, k):
    """그 점을 똑바로 보는 카메라."""
    nn = U(info[4][p.corner == k].mean(0))
    return Cam(dir=nn if abs(nn[2]) < .999 else (0, 0, np.sign(nn[2])))


def angle(c):
    return f'{np.degrees(np.arctan2(c.z[0], -c.z[1])):.0f}/{np.degrees(np.arcsin(np.clip(c.z[2], -1, 1))):.0f}'


spot_at = lambda q, size: ','.join(f'{x:.0f}' for x in (*q, size))


def do_spots(o):
    S, hid = read(o, o.model), []
    mats = o.mats.split(',')
    cells, cols = [[] for _ in mats], []
    for p, k, q, size, c, b, txt in suspects(S, o, o.count, hid):
        for r, m in zip(cells, mats):
            im = paint(b, m, o.scale, o.line)
            ImageDraw.Draw(im).ellipse([o.height / 2 - 16, o.height / 2 - 16, o.height / 2 + 16, o.height / 2 + 16], outline=(230, 0, 130), width=2)
            r.append(im)
        cols.append(f'{len(cols) + 1}')
        print(f'{len(cols):2d}  {txt}  한 칸 {size:.0f} mm  다시 보기: --zoom {spot_at(q, size)} --views {angle(c)}')
    if not cols:
        return print('튀는 점을 찾지 못했다.')
    if len(cols) < o.count:
        print(f'{o.count}곳을 채우지 못했다. 나머지는 가까운 것끼리 합쳤거나 가려져 있다.')
    hid and print(f'다른 면에 덮여 안 보이는 {len(hid)}곳은 뺐다. 그 부품만 보려면 --object 로 고른다.')
    w = o.wrap or max(1, 1900 // (o.height + 4))
    C, rows = [], []
    for s in range(0, len(cols), w):
        for r, m in zip(cells, mats):
            C.append(r[s:s + w] + [None] * (w - len(r[s:s + w]))), rows.append(f'{", ".join(cols[s:s + w])}   {MATS[m.partition("@")[0]]}')
    sheet(C, rows, [''] * w, o.out, f'볼 곳을 고르는 목록이다. 일부러 만든 주름이나 마디도 걸린다.')


def do_table(o):
    """줄 = 볼 자리, 칸 = 재질. 여러 부위를 한 장에서 견준다."""
    S = read(o, o.model)
    B, was, new = beside(o)
    P = []                                                    # (이름, 가운데, 폭, 카메라, 방향 글, 따로 그릴 부품)
    if o.zoom:
        for z in o.zoom:
            spec, _, v = z.strip().rpartition('@')
            v = v.split(',')
            if not spec or not all(x in VIEWS or x.replace('/', '').replace('-', '').replace('.', '').isdigit() or x.partition('/')[0] in VIEWS for x in v):
                spec, v = z.strip(), (o.views or 'front').split(',')
            c, r, name = aim(S, spec)
            P += [(name, c, 2 * r, cam_of(x), x, None) for x in v]
    elif B:
        from check import shifted, uneven
        for p, d, g in (shifted(B.parts, S.parts) if o.before else uneven(S.parts, o.least, S)):
            k = g[abs(d[g]).argmax()]
            ext, size = np.ptp(p.V[g], axis=0).max(), np.ptp(p.V, axis=0).max()
            c = facing(p, S.info[next(i for i, x in enumerate(S.parts) if x is p)], k)
            if ext > size / 8:                                # 넓게 달라진 것은 비껴 봐야 윤곽에 드러난다
                c = Cam(np.degrees(np.arctan2(c.z[0], -c.z[1])) + 60, 0)
            w = min(max(ext * 2.2, size / 12), max(ext * 1.3, size / 4))
            P.append((f'{p.name}  {abs(d[k]):.2f} mm', (p.V[g].min(0) + p.V[g].max(0)) / 2, w, c, angle(c), (p, abs(d[k]))))
            if len(P) >= o.count:
                break
        if not P:
            return print('다른 자리가 없다.' if o.mirror else '바뀐 자리가 없다. 면 구성이 다르면 --zoom 으로 자리를 준다.')
    else:
        P = [(txt.replace('  자리', ' ·').split('[')[0].strip(' ·') + '  ' + txt.split(']')[1].strip(), q, size, c, angle(c), None) for _, _, q, size, c, _, txt in suspects(S, o, o.count, [])]
        if not P:
            return print('튀는 점을 찾지 못했다. --zoom 으로 볼 자리를 준다.')
    mats = (o.mats or ('clay,gloss,zebra,toon,bump,flat' if B else 'clay,gloss,zebra,toon,bump,flat,black,wire')).split(',')
    for m in mats:
        m.partition('@')[0] in MATS or sys.exit(f'모르는 재질: {m}. 고를 것: {", ".join(MATS)}')
    cells, rows, only = [], [], {}
    for n, (name, c, w, cam, v, p) in enumerate(P, 1):
        cam.frame(c, w, w, o.height / w)
        clip = o.clip or (w if not o.zoom else None)
        p, big = p or (None, None)                            # 그 자리의 크기에 맞춰 칠한다
        if p is not None and p.name not in only:              # 옷에 가린 몸도 보이게 그 부품만
            was_ = other(p.name) if o.mirror and any(x.name == other(p.name) for x in B.parts) else p.name
            only[p.name] = Scene([p]), Scene([x for x in B.parts if x.name == was_])
        s, t = only[p.name] if p is not None else (S, B)
        b = raster(s, cam, o.ss, clip)
        sc = o.scale or max(float(np.percentile(abs(curvature(b)[0]), 95)), 1e-4)
        head = f'{n}   {name}   [{v}]'
        if B:
            a = raster(t, cam, o.ss, clip)
            cells += [[paint(a, m, sc, o.line) for m in mats] + [None, None], [paint(b, m, sc, o.line) for m in mats] + [outline(a, b), moved(a, b, big)[0]]]
            rows += [f'{head}   {was}', f'{n}   {new}']
        else:
            cells.append([paint(b, m, sc, o.line) for m in mats]), rows.append(head)
        print(f'{n:2d}  {name}  크게 보기: {f"--object {p.name!r} " if p is not None else ""}--zoom {spot_at(c, w)} --views {v}{" --mirror" if o.mirror else ""}')
    cols = [m.partition('@')[0] + ' ' + MATS[m.partition('@')[0]].split(' · ')[0] for m in mats] + (['윤곽 · 빨강 ' + ('이전' if o.before else '반대쪽'), '들고 남'] if B else [])
    per = max(2, 1900 // (o.height + 28) // 2 * 2)                                 # 짝이 갈리지 않게
    base = os.path.splitext(o.out)
    for i in range(0, len(cells), per):
        sheet(cells[i:i + per], rows[i:i + per], cols, o.out if len(cells) <= per else f'{base[0]}_{i // per + 1}{base[1]}', '줄마다 칸을 가로로 견준다. 한 칸이라도 이상하면 그 줄을 크게 다시 본다.')


def ball():
    """견본용: 작은 파임과 돌기가 있는 덩어리."""
    a, b = 96, 48
    t, p = np.meshgrid(np.linspace(0, 2 * np.pi, a, endpoint=False), np.linspace(.02, np.pi - .02, b))
    D = np.stack([np.sin(p) * np.cos(t), np.sin(p) * np.sin(t), np.cos(p)], -1)
    r = 1 - .035 * np.exp(-((D - U(np.array([-.35, -.9, .25]))) ** 2).sum(-1) / .02) + .035 * np.exp(-((D - U(np.array([.45, -.85, -.1]))) ** 2).sum(-1) / .02)
    V = (D * r[..., None] * [50, 50, 60]).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(b - 1), np.arange(a), indexing='ij')
    q = np.stack([i * a + j, (i + 1) * a + j, (i + 1) * a + (j + 1) % a, i * a + (j + 1) % a], -1).reshape(-1, 4)
    return Part('견본', V, q.ravel(), np.arange(0, q.size, 4), np.full(len(q), 4))


def do_mats(o):
    S = Scene([ball()])
    b = raster(S, frames(S, ['front'], 260)[0], 2)
    n = [m for m in MATS if m not in ('outline', 'move')]
    ims = [paint(b, m) for m in n]
    w = 5
    cells = [ims[i:i + w] + [None] * (w - len(ims[i:i + w])) for i in range(0, len(ims), w)]
    f = font(12)
    for c, m in zip(ims, n):
        ImageDraw.Draw(c).text((5, 3), f'{m}  {MATS[m]}', font=f, fill=(0, 0, 0))
    sheet(cells, [''] * len(cells), [''] * w, o.out, '같은 덩어리에 0.035 배 깊이의 파임(왼쪽 위)과 돌기(오른쪽)')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest='cmd', required=True)

    def common(a, mats, height):
        a.add_argument('model')
        a.add_argument('--object', nargs='+', help='이 오브젝트만(숨긴 것도 됨, 별표 가능). 없으면 창에서 보이는 것 모두')
        a.add_argument('--hide', nargs='+', help='뺄 오브젝트(별표 가능)')
        a.add_argument('--with', dest='also', nargs='+', metavar='파일', help='다른 파일을 함께 놓고 본다. 새로 만든 부품을 원래 옷 위에서 볼 때')
        a.add_argument('--only', nargs='+', help='이 버텍스 그룹의 면만. 손만 떼어 다리에 가리지 않게 볼 때')
        a.add_argument('--verts', nargs='+', help='오브젝트=새좌표.npy : 파일을 바꾸지 않고 점 위치만 갈아 끼워 본다(mm)')
        a.add_argument('--out', required=True)
        a.add_argument('--mats', default=mats, help='쉼표로. ' + ' '.join(MATS))
        a.add_argument('--views', help='쉼표로. front,45,side,back,30/20 …')
        a.add_argument('--height', type=int, default=height, help='칸 높이(px)')
        a.add_argument('--grid', type=float, help='이 간격(mm)의 눈금을 얹는다')
        a.add_argument('--scale', type=float, help='bump 의 가장 진한 색(1/mm). 두 그림을 견줄 때 같게 준다')
        a.add_argument('--line', type=float, default=1., help='와이어 굵기')
        a.add_argument('--ss', type=int, default=2, help='계단 없애기 배수')
        a.add_argument('--mm', type=float, help='파일 1 단위가 몇 mm 인지(블렌더와 glb 는 1000, 그 밖은 1)')
        a.add_argument('--up', choices=['y', 'z'], help='obj 의 위쪽 축(기본 y)')
        a.add_argument('--wrap', type=int, help='한 줄에 몇 칸')
        return a
    a = s.add_parser('list'); a.add_argument('model'); a.add_argument('--object', nargs='+'); a.add_argument('--groups', action='store_true', help='버텍스 그룹까지'); a.add_argument('--all', action='store_true', help='숨긴 것까지'); a.add_argument('--mm', type=float); a.add_argument('--up')
    a = common(s.add_parser('sheet'), 'clay,gloss,zebra,toon,wire', 380)
    a.add_argument('--turn', type=int, help='한 바퀴를 이만큼 나눠')
    a.add_argument('--zoom', nargs='+', help='x,y,z,폭(mm) 또는 오브젝트나 버텍스 그룹 이름(이름:1.3 이면 1.3배 넓게)')
    a.add_argument('--clip', type=float, help='가운데보다 이 거리(mm) 이상 앞에 있는 것은 잘라낸다. 앞을 가리는 다리나 팔을 치울 때')
    a.add_argument('--mirror', action='store_true', help='반대쪽을 뒤집어 나란히: 윤곽 차이와 들고 남까지. 구두.L 을 고르면 구두.R 과 견준다')
    a.add_argument('--try', dest='trial', nargs='+', help='후보 견주기: 오브젝트=a.npy 오브젝트=b.npy … 원래 모양과 후보들을 한 장에')
    a.add_argument('--before', help='이전 모델. 전후를 나란히 놓고 윤곽과 들고 남을 더한다')
    a.add_argument('--views-file', help='design.py 의 views.json. 시안과 같은 각도로')
    a.add_argument('--each', action='store_true', help='낱장도 저장')
    a = common(s.add_parser('tour'), 'clay,gloss', 260); a.add_argument('--tile', type=float, help='한 칸이 몇 mm (기본: 가장 긴 쪽의 1/5)')
    a = common(s.add_parser('spots'), 'clay,gloss,wire', 300); a.add_argument('--count', type=int, default=12); a.add_argument('--size', type=float, help='한 칸이 몇 mm')
    a = common(s.add_parser('table'), None, 200); a.add_argument('--count', type=int, default=8, help='자리를 스스로 고를 때 몇 곳'); a.add_argument('--size', type=float, help='스스로 고른 자리의 한 칸이 몇 mm')
    a.add_argument('--zoom', nargs='+', help='볼 자리@방향. 예: "40,36,235,110@150,side" "손 .L@-90". 없으면 의심 자리를, --mirror 나 --before 면 다른 자리를 스스로 고른다')
    a.add_argument('--clip', type=float), a.add_argument('--before', help='이전 모델과 두 줄씩'), a.add_argument('--mirror', action='store_true', help='뒤집은 반대쪽과 두 줄씩'), a.add_argument('--least', type=float, help='--mirror 에서 이보다 작은 차이는 뺀다(mm)')
    a = s.add_parser('mats'); a.add_argument('--out', required=True)
    argv = sys.argv[1:]                                       # 음수나 -side 가 옵션으로 읽히지 않게
    argv = [' ' + x.replace(' ', '') if i and argv[i - 1] == '--views' else ' ' + x if x[:1] == '-' and (x[1:2].isdigit() or x[1:2] == '.') else x for i, x in enumerate(argv)]
    o = p.parse_args(argv)
    if getattr(o, 'views', None):
        o.views = o.views.strip()
    globals()['do_' + o.cmd](o)


if __name__ == '__main__':
    for s in (sys.stdout, sys.stderr):
        s.reconfigure(encoding='utf-8')
    sys.dont_write_bytecode = True
    main()
