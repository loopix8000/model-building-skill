"""시안을 확대해 눈금을 깔고 재고, 모델과 같은 각도와 배율로 맞대어 본다. 블렌더 없이 돈다.

  python design.py zoom    시안.png --box 640,2050,1100,2320 --out 확대.png [--grid 20]        확대와 눈금(원본 픽셀)
  python design.py ruler   시안.png 정수리=512,80 턱=512,310 발끝=512,1690                       점 사이 길이와 비율
  python design.py auto    시안.png 모델.blend --view front --save views.json                    단색 배경에 그것만 있는 직교 시안: 바깥 상자로 맞춤
  python design.py fit     시안.png 모델.blend --view side --save views.json --pin 0,-82,0=722,2295 0,42,0=974,2295 0,38,61=966,2170
                                                                                                기준점(모델 mm = 시안 px)으로 맞춤
  python design.py compare views.json 모델.blend --out 맞대기.png [--view front --box 0,720,160] [--grid 10]   시안 | 모델 | 겹침
  python design.py profile views.json 모델.blend --view front --out 폭.png [--every 20]           높이마다 폭과 양쪽 끝이 얼마나 다른가
                                                 [--color 46549A --focus "스카프*"]          옷 위에 얹힌 부품만 견줄 때
  python design.py trace   views.json --view front --color 46549A --out 잰곳.png [--every 5]      그 색 부위의 양 끝을 높이마다 mm 로
"""
import argparse, fnmatch, json, os, sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import look
from look import Cam, axis_note, font, paint, raster, contour, overlay_grid, sheet

Image.MAX_IMAGE_PIXELS = None
nums = lambda s: [float(x) for x in s.split(',')]
DIRS = {'front': 'front', 'back': 'back', 'side': '+X', '-side': '-X', '+X': '+X', '-X': '-X', 'top': 'top', 'bottom': 'bottom'}


def rgb(path):
    im = Image.open(path).convert('RGBA')
    return Image.alpha_composite(Image.new('RGBA', im.size, (255, 255, 255, 255)), im).convert('RGB')


def zoom(o):
    im = rgb(o.image)
    x0, y0, x1, y1 = [int(v) for v in nums(o.box)] if o.box else (0, 0, *im.size)
    k = o.scale or max(.05, min(12, 1500 / max(x1 - x0, y1 - y0)))
    c = im.crop((x0, y0, x1, y1)).resize((round((x1 - x0) * k), round((y1 - y0) * k)), Image.LANCZOS if k < 6 else Image.NEAREST)
    m = 46
    I = Image.new('RGB', (c.width + m, c.height + m), (255, 255, 255))
    I.paste(c, (m, m))
    d, f = ImageDraw.Draw(I, 'RGBA'), font(12)
    st = o.grid or next(s for s in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000) if s * k >= 60)
    for ax, (a, b) in enumerate(((x0, x1), (y0, y1))):
        for i, v in enumerate(np.arange(np.ceil(a / st) * st, b + .5, st)):
            q = m + (v - a) * k
            col = (230, 0, 130, 170 if round(v / st) % 5 == 0 else 80)
            if ax == 0:
                d.line((q, m, q, I.height), fill=col), d.text((q - 12, 14 + 14 * (i % 2)), f'{v:g}', font=f, fill=(0, 0, 0))
            else:
                d.line((m, q, I.width, q), fill=col), d.text((3, q - 8), f'{v:g}', font=f, fill=(0, 0, 0))
    I.save(o.out)
    print(f'{o.out}  {k:.2f}배  눈금은 원본 픽셀, 한 칸 {st:g} px')


def ruler(o):
    P = [(a.rpartition('=')[0] or str(i), np.array(nums(a.rpartition('=')[2]))) for i, a in enumerate(o.points, 1)]
    if len(P) < 2:
        sys.exit('점을 두 개 이상 준다: 이름=x,y')
    L = [np.linalg.norm(b[1] - a[1]) for a, b in zip(P, P[1:])]
    base = L[0]
    for (a, p), (b, q), l in zip(P, P[1:], L):
        print(f'{a} → {b}   {l:.1f} px   첫 구간의 {l / base:.3f}배   가로 {q[0] - p[0]:+.1f}  세로 {p[1] - q[1]:+.1f}  기울기 {np.degrees(np.arctan2(p[1] - q[1], q[0] - p[0])):.1f}°')
    if len(P) > 2:
        t = np.linalg.norm(P[-1][1] - P[0][1])
        print(f'{P[0][0]} → {P[-1][0]}   {t:.1f} px   첫 구간의 {t / base:.3f}배')
    print('비율로 적어 두면 모델 크기가 달라도 그대로 쓸 수 있다.')


def mask_of(im, tol=24, bg=None):
    """단색 배경에서 가장 큰 덩어리만 남긴다(글자, 워터마크 제외)."""
    a = np.asarray(im).astype(int)
    b = max(3, min(a.shape[:2]) // 60)
    if bg is None:
        bg = np.median(np.concatenate([a[:b].reshape(-1, 3), a[-b:].reshape(-1, 3), a[:, :b].reshape(-1, 3), a[:, -b:].reshape(-1, 3)]), 0)
    k = abs(a - bg).max(2) > tol
    s = max(1, max(k.shape) // 300)
    h, w = k.shape[0] // s, k.shape[1] // s
    g = k[:h * s, :w * s].reshape(h, s, w, s).mean((1, 3)) > .3
    grow = lambda c: np.pad(c, 1)[1:-1, 1:-1] | np.pad(c, 1)[2:, 1:-1] | np.pad(c, 1)[:-2, 1:-1] | np.pad(c, 1)[1:-1, 2:] | np.pad(c, 1)[1:-1, :-2]
    left, best = g.copy(), np.zeros_like(g)
    while left.any():
        c = np.zeros_like(g)
        c[tuple(np.argwhere(left)[0])] = True
        while True:
            n = grow(c) & g
            if (n == c).all():
                break
            c = n
        left &= ~c
        best = c if c.sum() > best.sum() else best
    if not best.any():
        sys.exit('시안에서 물체를 찾지 못했다. --tol 을 낮추거나 --crop 으로 범위를 준다.')
    keep = np.zeros_like(k)
    keep[:h * s, :w * s] = grow(best).repeat(s, 0).repeat(s, 1)
    return k & keep


def keep_view(o, S, v):
    J = json.load(open(o.save, encoding='utf-8')) if os.path.isfile(o.save) else {}
    c = Cam(dir=v['dir'], up=v.get('up'))
    P = S.V @ c.R.T
    a, b = P.min(0), P.max(0)
    v['center'] = [round(float(x), 2) for x in ((a + b) / 2) @ c.R]
    v['size_mm'] = [round(float(x) * 1.12, 1) for x in (b - a)[:2]]
    v['image'] = os.path.relpath(os.path.abspath(o.image), os.path.dirname(os.path.abspath(o.save))).replace('\\', '/') if os.path.splitdrive(os.path.abspath(o.image))[0] == os.path.splitdrive(os.path.abspath(o.save))[0] else os.path.abspath(o.image)
    J[o.view] = v
    json.dump(J, open(o.save, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(f'{o.save} 에 "{o.view}" 를 적었다. compare 로 겹쳐서 맞았는지 눈으로 본다.')


def direction(o):
    if o.dir:
        return nums(o.dir) if ',' in o.dir else o.dir
    return DIRS.get(o.view) or sys.exit(f'"{o.view}" 의 방향을 모른다. --dir front 또는 --dir 0.8,-0.9,0.3 처럼 준다')


def auto(o):
    S = look.read(o, o.model)
    c = Cam(dir=direction(o))
    P = S.V @ c.R.T
    M = np.array([P.min(0)[:2], P.max(0)[:2]])
    im = rgb(o.image)
    x0, y0, x1, y1 = [int(q) for q in nums(o.crop)] if o.crop else (0, 0, *im.size)
    r, q = np.where(mask_of(im.crop((x0, y0, x1, y1)), o.tol))
    bx = np.array([[q.min() + x0, r.min() + y0], [q.max() + 1 + x0, r.max() + 1 + y0]], float)
    kx, ky = (bx[1] - bx[0]) / (M[1] - M[0])
    px = [bx[:, 0].mean() - ky * M[:, 0].mean(), bx[:, 1].mean() + ky * M[:, 1].mean()]
    print(f'시안 상자 px {bx.astype(int).tolist()}   모델 상자 mm {M.round(1).tolist()}   배율 가로 {kx:.3f} / 세로 {ky:.3f}   차이 {abs(kx / ky - 1) * 100:.1f}%')
    if abs(kx / ky - 1) > .02:
        print('  → 가로세로 배율이 다르다. 형태나 자세가 다르거나, 시안에만 있는 것(머리카락, 소품)이 섞였다. --object 로 시안에 보이는 것만 고르거나 fit 으로 맞춘다.')
    keep_view(o, S, {'dir': direction(o), 'at': [0, 0, 0], 'px': [round(float(v), 2) for v in px], 'px_per_mm': round(float(ky), 4)})


def fit(o):
    S = look.read(o, o.model)
    c = Cam(dir=direction(o))
    A = [a.split('=') for a in o.pin]
    M = np.array([np.array(nums(a)) @ c.R.T for a, _ in A])[:, :2]
    P = np.array([nums(b) for _, b in A])
    if len(A) < 2:
        sys.exit('--pin 을 두 점 이상 준다. 세 점 이상이면 맞았는지도 알 수 있다.')
    s = -1 if o.mirror else 1
    m, p = (M - M.mean(0)) * [s, -1], P - P.mean(0)
    k = (m * p).sum() / (m * m).sum()
    if k <= 0:
        sys.exit('좌우가 뒤집혀 있다. 방향을 다시 보거나 --mirror 를 준다.')
    e = np.linalg.norm(m * k - p, axis=1)
    z = P.mean(0) - k * M.mean(0) * [s, -1]
    print(f'배율 {k:.4f} px/mm   점마다 어긋남 mm {(e / k).round(2).tolist()}' + ('   (두 점뿐이라 맞았는지는 알 수 없다)' if len(A) < 3 else ''))
    if len(A) > 2 and e.max() / k > .01 * np.ptp(S.V @ c.y):
        print('  → 어긋남이 크다. 점을 잘못 짚었거나, 시안에 원근이 있거나, 모델 비율이 다르다. 부위별로 따로 맞춘다(--view 이름을 다르게).')
    v = {'dir': direction(o), 'at': [0, 0, 0], 'px': [round(float(x), 2) for x in z], 'px_per_mm': round(float(k), 4)}
    if o.mirror:
        v['mirror'] = True
    keep_view(o, S, v)


def crop(v, base, cam):
    """시안에서 카메라와 같은 범위를 같은 크기로."""
    im = rgb(os.path.join(base, v['image']))
    s = v['px_per_mm'] / cam.k
    f = -1 if v.get('mirror') else 1
    d = (cam.c - np.array(v.get('at', v['center']), float))
    cx, cy = v['px'][0] + f * (d @ cam.x) * v['px_per_mm'], v['px'][1] - (d @ cam.y) * v['px_per_mm']
    return im.transform((cam.W, cam.H), Image.AFFINE, (f * s, 0, cx - f * cam.W / 2 * s, 0, s, cy - cam.H / 2 * s), Image.BICUBIC, fillcolor=(255, 255, 255))


def tint(im, color):
    """그 색으로 칠한 곳. color 는 46549A 같은 값. 그늘과 밝은 데도 색조가 같으면 들어간다."""
    a = np.asarray(im).astype(float)
    c = np.array([int(color.lstrip('#')[i:i + 2], 16) for i in (0, 2, 4)], float)
    t, q = c - c.mean(), a - a.mean(2, keepdims=True)
    n = np.linalg.norm(q, axis=2)
    if np.linalg.norm(t) < 18:                                # 흰, 회색, 검정은 색조가 없으니 밝기로
        return (abs(a - c).max(2) < 40) & (n < 30)
    return (n > .4 * np.linalg.norm(t)) & ((q @ t) > np.cos(np.radians(28)) * n * np.linalg.norm(t))


def runs(m, least):
    d = np.diff(np.r_[0, m.astype(int), 0])
    return [(int(a), int(b)) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b - a >= least]


def trace(o):
    J, base = json.load(open(o.views, encoding='utf-8')), os.path.dirname(os.path.abspath(o.views))
    v = J.get(o.view) or sys.exit(f'views.json 에 "{o.view}" 가 없다: {list(J)}')
    c = cams(o, J, [o.view])[0]
    im = crop(v, base, c)
    m = tint(im, o.color)
    top, left = c.c @ c.y + c.H / 2 / c.k, c.c @ c.x - c.W / 2 / c.k
    print(f'{axis_note(c)}. 높이마다 그 색이 있는 구간 [시작, 끝] mm. 검은 윤곽선은 빠지므로 선의 가운데까지는 선 굵기 절반을 더한다.')
    for y in np.arange(np.floor(top / o.every) * o.every, top - c.H / c.k, -o.every):
        i = int((top - y) * c.k)
        r = runs(m[i], max(2, o.least * c.k)) if 0 <= i < c.H else []
        if r:
            print(f'{y:7.1f} | ' + '  '.join(f'[{left + a / c.k:.1f}, {left + b / c.k:.1f}]' for a, b in r))
    a = np.asarray(im).astype(float)
    a[m] = a[m] * .45 + np.array([255, 60, 0]) * .55
    sheet([[overlay_grid(im, c, o.every * 2), overlay_grid(Image.fromarray(a.astype('u1')), c, o.every * 2)]], [o.view], ['시안', '주황 = 잰 곳. 다른 부위가 섞였으면 --box 로 좁힌다'], o.out, f'눈금 {o.every * 2:g} mm   {axis_note(c)}')


def cams(o, J, names):
    out = []
    for n in names:
        v = J[n]
        c = Cam(dir=v['dir'], up=v.get('up'))
        ctr, (w, h) = np.array(v['center'], float), v['size_mm']
        if o.box:
            b = nums(o.box)
            ctr = ctr + c.x * (b[0] - ctr @ c.x) + c.y * (b[1] - ctr @ c.y)
            w, h = b[2], b[3] if len(b) > 3 else b[2]
        out.append(c.frame(ctr, w, h, o.height / h))
    return out


def compare(o):
    J, base = json.load(open(o.views, encoding='utf-8')), os.path.dirname(os.path.abspath(o.views))
    names = o.view.split(',') if o.view else [n for n, v in J.items() if v.get('image') and v.get('px_per_mm')]
    for n in names:
        n in J or sys.exit(f'views.json 에 "{n}" 이 없다: {list(J)}')
    if o.box and len(names) > 1:
        print('주의: --box 의 가로는 방향마다 다른 축이다. 부위를 볼 때는 --view 로 하나씩 고른다.')
    S = look.read(o, o.model)
    cells, rows = [], []
    C = cams(o, J, names)
    g = o.grid or next(s for s in (1, 2, 5, 10, 20, 50, 100, 200) if s * C[0].k >= 45)
    for n, c in zip(names, C):
        b = raster(S, c, o.ss)
        ref = crop(J[n], base, c)
        e = np.clip(contour(b) * 1.6, 0, 1)[..., None]
        a = np.asarray(ref).astype(float) / 255
        mix = Image.fromarray(((a * .75 + .25) * (1 - e) * 255 + np.array([235, 0, 110]) * e).astype('u1'))
        r = [ref] + [paint(b, m, None, o.line) for m in o.mats.split(',')] + [mix]
        cells.append([overlay_grid(i, c, g) for i in r[:-1]] + [r[-1]])
        rows.append(n)
    sheet(cells, rows, ['시안'] + ['모델 · ' + m for m in o.mats.split(',')] + ['겹침 · 분홍 = 모델 윤곽'], o.out, f'눈금 {g:g} mm   1 mm = {C[0].k:.2f} px   눈금 숫자는 모델 좌표, {axis_note(C[0]) if len(C) == 1 else "세로는 높이, 가로는 " + ", ".join(n + " " + axis_note(c).split(", ")[0][5:] for n, c in zip(names, C))}')


def profile(o):
    J, base = json.load(open(o.views, encoding='utf-8')), os.path.dirname(os.path.abspath(o.views))
    v = J.get(o.view) or sys.exit(f'views.json 에 "{o.view}" 가 없다: {list(J)}')
    S = look.read(o, o.model)
    c = cams(o, J, [o.view])[0]
    b = raster(S, c, 1)
    B = np.isfinite(b.zb)
    if o.focus:                                               # 다른 부품에 가리고 남은, 그 부품이 보이는 곳만
        k = np.array([any(fnmatch.fnmatch(p.name, n) for n in o.focus) for p in S.parts])
        k.any() or sys.exit(f'--focus: 그런 오브젝트가 없다. 있는 이름: {[p.name for p in S.parts]}')
        B = np.zeros(b.H * b.W, bool)
        B[b.on] = k[S.part[b.t]]
    if bool(o.focus) != bool(o.color):
        print('주의: 옷 위에 얹힌 부품은 --color(시안의 색)와 --focus(모델의 부품)를 함께 줘야 같은 것끼리 견준다.')
    B = B.reshape(b.H, b.W)
    full = rgb(os.path.join(base, v['image']))
    e = np.asarray(full)
    bg = np.median(np.concatenate([e[:8].reshape(-1, 3), e[-8:].reshape(-1, 3), e[:, :8].reshape(-1, 3), e[:, -8:].reshape(-1, 3)]), 0)
    A = tint(crop(v, base, c), o.color) if o.color else mask_of(crop(v, base, c), o.tol, bg)
    top = c.c @ c.y + c.H / 2 / c.k
    left = c.c @ c.x - c.W / 2 / c.k
    ends = lambda m: (np.argmax(m), len(m) - np.argmax(m[::-1])) if m.any() else (None, None)
    print(' 높이 |   시안 폭   모델 폭    차이 |  왼쪽 끝 차이  오른쪽 끝 차이   (mm, +면 모델이 더 바깥)')
    R = []
    for y in np.arange(np.floor(top / o.every) * o.every, top - c.H / c.k, -o.every):
        i = int((top - y) * c.k)
        if 0 <= i < c.H:
            (a0, a1), (b0, b1) = ends(A[i]), ends(B[i])
            if a0 is None or b0 is None:
                continue
            R.append((y, (a1 - a0) / c.k, (b1 - b0) / c.k, (a0 - b0) / c.k, (b1 - a1) / c.k))
    big = max((max(abs(r[3]), abs(r[4])) for r in R), default=0)
    for r in R:
        print(f'{r[0]:6.0f} | {r[1]:8.1f} {r[2]:9.1f} {r[2] - r[1]:+8.1f} | {r[3]:+10.1f} {r[4]:+14.1f}' + ('   ←' if max(abs(r[3]), abs(r[4])) > .7 * big and big > 1 else ''))
    print(f'겹친 넓이 {100 * (A & B).sum() / max((A | B).sum(), 1):.1f}%   바깥 끝끼리만 잰 값이다. 팔과 몸통 사이 같은 안쪽 윤곽은 그림으로 본다.')
    I = np.ones((c.H, c.W, 3))
    I[A & B] = .86
    I[A & ~B] = (.93, .35, .32)
    I[B & ~A] = (.32, .50, .93)
    im = overlay_grid(Image.fromarray((I * 255).astype('u1')), c, o.every)
    sheet([[crop(v, base, c), im]], [o.view], ['시안', '빨강 = 시안에만, 파랑 = 모델에만'], o.out, f'눈금 {o.every:g} mm')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest='cmd', required=True)

    def model(a):
        a.add_argument('--object', nargs='+', help='시안에 보이는 것만(별표 가능)')
        a.add_argument('--hide', nargs='+'), a.add_argument('--with', dest='also', nargs='+', metavar='파일', help='다른 파일을 함께')
        a.add_argument('--verts', nargs='+', help='오브젝트=새좌표.npy')
        a.add_argument('--mm', type=float), a.add_argument('--up', choices=['y', 'z'])
        a.add_argument('--tol', type=int, default=24, help='배경과 이만큼 다르면 물체로 본다')
    a = s.add_parser('zoom'); a.add_argument('image'); a.add_argument('--box', help='x0,y0,x1,y1 (원본 픽셀)'); a.add_argument('--out', required=True); a.add_argument('--scale', type=float); a.add_argument('--grid', type=float, help='눈금 간격(원본 픽셀)')
    a = s.add_parser('ruler'); a.add_argument('image'); a.add_argument('points', nargs='+')
    for n in ('auto', 'fit'):
        a = s.add_parser(n); a.add_argument('image'); a.add_argument('model'); model(a)
        a.add_argument('--view', required=True, help='views.json 에 적을 이름. front back side -side top bottom 이면 방향은 저절로'); a.add_argument('--dir', help='front back +X -X top bottom 또는 x,y,z'); a.add_argument('--save', required=True)
        a.add_argument('--crop', help='시안에서 볼 범위 x0,y0,x1,y1') if n == 'auto' else (a.add_argument('--pin', nargs='+', required=True, help='모델x,y,z=시안x,y'), a.add_argument('--mirror', action='store_true'))
    for n in ('compare', 'profile'):
        a = s.add_parser(n); a.add_argument('views'); a.add_argument('model'); model(a); a.add_argument('--out', required=True)
        a.add_argument('--box', help='부위 확대: 가로,세로,폭[,높이] (그 방향에서 본 mm, 눈금 숫자 그대로)'); a.add_argument('--height', type=int, default=700 if n == 'profile' else 620)
        if n == 'compare':
            a.add_argument('--view', help='방향 이름, 쉼표로. 없으면 모두'); a.add_argument('--mats', default='clay'); a.add_argument('--grid', type=float); a.add_argument('--ss', type=int, default=2); a.add_argument('--line', type=float, default=1.)
        else:
            a.add_argument('--view', required=True); a.add_argument('--every', type=float, default=20)
            a.add_argument('--color', help='시안에서 이 색으로 칠한 곳만 (예: 46549A)'); a.add_argument('--focus', nargs='+', help='모델에서 이 부품이 보이는 곳만(별표 가능)')
    a = s.add_parser('trace'); a.add_argument('views'); a.add_argument('--view', required=True); a.add_argument('--color', required=True, help='부위의 색 (예: 46549A)'); a.add_argument('--out', required=True, help='무엇을 쟀는지 보여 주는 그림'); a.add_argument('--every', type=float, default=5); a.add_argument('--least', type=float, default=.8, help='이보다 좁은 구간은 버린다(mm)'); a.add_argument('--box', help='가로,세로,폭[,높이] mm'); a.add_argument('--height', type=int, default=900)
    o = p.parse_args([' ' + x if x[:1] == '-' and (x[1:2].isdigit() or x in ('-X', '-side')) else x for x in sys.argv[1:]])
    for k in ('view', 'dir'):
        if getattr(o, k, None):
            setattr(o, k, getattr(o, k).strip())
    globals()[o.cmd](o)


if __name__ == '__main__':
    for q in (sys.stdout, sys.stderr):
        q.reconfigure(encoding='utf-8')
    main()
