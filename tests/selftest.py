"""도구가 제대로 도는지 스스로 확인한다. 사용자 파일은 쓰지 않는다.   python tests/selftest.py [--blender]"""
import json, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
S = os.path.join(os.path.dirname(HERE), 'scripts')
sys.path.insert(0, S)
sys.stdout.reconfigure(encoding='utf-8')
from shape import *
from look import Scene, cam_of, raster, curvature, corner_normals, paint, other
from check import cross, onto
from PIL import Image

bad = 0


def ok(name, cond, note=''):
    global bad
    bad += not cond
    print('통과' if cond else '실패', name, note)


def ball(n=48, m=24, r=(40, 40, 40), at=(0, 0, 0)):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    R = [np.c_[np.sin(p) * np.cos(a), np.sin(p) * np.sin(a), np.full(n, np.cos(p))] * r + at for p in np.linspace(np.pi, 0, m + 1)[1:-1]]
    p = outward(loft('공', R, caps=(True, True)))
    p.V[-2:] = np.array([(0, 0, -1), (0, 0, 1)]) * r + at       # 꼭대기 점도 공 위에
    return p


def run(a):
    r = subprocess.run([sys.executable, '-B', os.path.join(S, a[0]), *map(str, a[1:])], capture_output=True, text=True, encoding='utf-8')
    return r.returncode, r.stdout + r.stderr


t0, tmp = time.time(), tempfile.mkdtemp(prefix='mb_test_')
T = lambda f: os.path.join(tmp, f)
B = ball()
sc = Scene([B])

# 그리기: 공의 실루엣 넓이, 깊이, 노멀, 요철은 답을 안다
for v in ('front', '37/20', 'top', 'bottom', '-135'):
    c = cam_of(v).frame((0, 0, 0), 100, 100, 4)
    b = raster(sc, c, 1)
    area = np.isfinite(b.zb).sum() / 16
    ok(f'실루엣 {v}', abs(area / (np.pi * 1600) - 1) < .01, f'{area:.0f} mm²')
    q, z = np.stack(np.unravel_index(b.on, (b.H, b.W))[::-1], 1), b.zb[b.on]
    p = np.c_[(q[:, 0] + .5 - b.W / 2) / 4, -(q[:, 1] + .5 - b.H / 2) / 4, z]
    k = z > 15
    ok(f'노멀 {v}', np.degrees(np.arccos(np.clip((U(p[k]) * b.n[k]).sum(1), -1, 1))).max() < 2 and not b.back.any())
k = curvature(raster(sc, cam_of('front').frame((0, 0, 0), 100, 100, 4), 2))[0]
ok('요철: 공은 볼록 2/R', abs(np.median(k) * 40 / 2 - .5) < .55 and (k > 0).mean() > .97, f'{np.median(k):.4f}')
x = raster(Scene([ball(at=(30, 0, 0), r=(5, 5, 5))]), cam_of('front').frame((0, 0, 0), 100, 100, 2), 1)
ok('+X 는 정면 화면의 오른쪽', (x.on % x.W).mean() > x.W / 2)
x = raster(Scene([ball(at=(0, -30, 0), r=(5, 5, 5))]), cam_of('side').frame((0, 0, 0), 100, 100, 2), 1)
ok('side 에서 정면(-Y)은 화면 왼쪽', (x.on % x.W).mean() < x.W / 2)

# 샤프에서 노멀이 끊긴다
box = from_faces('상자', [(x, y, z) for z in (0, 10) for x, y in ((0, 0), (10, 0), (10, 10), (0, 10))], [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
def cn(p):
    E, ce, nx = edges(p)
    return corner_normals(p, face_normals(p), E, ce, nx)
ok('매끈한 상자', abs(cn(box)[0] - U(np.array([-1., 1, -1]))).max() < 1e-6)
box.sharp = np.array([(0, 1), (1, 2), (2, 3), (3, 0)])
ok('샤프한 바닥', abs(cn(box)[:4] - [0, 0, -1]).max() < 1e-6)

# 읽기와 쓰기
save_npz(T('a.npz'), [B, box]), save_obj(T('a.obj'), [B, box])
for f in ('a.npz', 'a.obj'):
    q = load(T(f), quiet=True)
    ok(f'왕복 {f}', len(q) == 2 and np.allclose(q[0].V, B.V, atol=1e-4) and (q[0].corner == B.corner).all())

# 고치기
f = Form(B)
i = f.nearest((0., -40., 0.))
d = f.walk([i])
ok('표면을 따라 잰 거리', 118 < d[np.isfinite(d)].max() < 140, f'{d.max():.1f} (반 바퀴 125.7)')
f.push(-3 * f.near((0., -40., 0.), 14))
dent = np.abs(np.linalg.norm(f.V, axis=1) - 40).max()
f.heal((0., -40., 0.), 17, only='dent')
left = np.abs(np.linalg.norm(f.V, axis=1) - 40).max()
ok('파임 메우기', dent > 2.9 and left < .25, f'{dent:.2f} → {left:.2f} mm')
g = Form(B)
g.slide(np.ones(len(g.V)), 10)
ok('slide 는 볼륨을 지킨다', np.abs(np.linalg.norm(g.V, axis=1) - 40).max() < 1.2, f'{np.abs(np.linalg.norm(g.V, axis=1) - 40).max():.2f} mm')
g = Form(B)
g.push(g.near((28., -28., 0.), 12)).mirror('+')
m = g.moved() > 1e-6
ok('거울', m[g.V0[:, 0] > 1].sum() == m[g.V0[:, 0] < -1].sum() > 0)
g = Form(B).proportion([-50, 0, 50], width=[1, 1.2, 1])
s = np.ptp(g.section(1.), axis=0)
ok('단면 비율', abs(s[0] - 96) < 1 and abs(s[1] - 80) < 1, f'{s.round(1)}')
a = np.linspace(0, np.pi, 30)
ok('한 방향으로 휜 곡선', len(bends(np.c_[np.cos(a), np.sin(a)])[1]) == 0 and len(bends(np.c_[a, .3 * np.sin(4 * a)])[1]) >= 2)
c = np.add.reduceat(B.V[B.corner], B.start, 0) / B.size[:, None]
h = shell('천', B, c[:, 2] > 10, .8, 1.2)
E, ce, _ = edges(h)
r = np.linalg.norm(h.V, axis=1)
ok('띄운 천은 닫혀 있고 두께가 맞다', (np.bincount(ce) == 2).all() and abs(r.max() - 42) < .05 and abs(r.min() - 40.8) < .05)

g = Form(B).proportion([-30, 0, 30], width=[1, .8, 1], center=('left', 0))
q = g.section(.5)
ok('왼 끝을 붙잡고 줄이기', abs(q[:, 0].max() - 40) < .4 and abs(q[:, 0].min() + 24) < .8, f'{q[:, 0].min():.1f} ~ {q[:, 0].max():.1f}')
k = U(np.array([1., -1, 1]))                                    # 비스듬히 누운 긴 공의 좌표
t = ball(r=(6, 9, 40))
X = np.stack([U(np.cross([0, 0, 1.], k)), np.cross(k, U(np.cross([0, 0, 1.], k))), k])
t.V = t.V @ X + 50 * k
g = Form(t)
g_a = g.axes(np.arange(len(t.V)), front=tuple(-X[1]), tip=tuple(k))
ok('비스듬한 부위의 좌표', np.allclose(abs(g_a.R @ X.T), np.eye(3), atol=.02) and np.linalg.norm(g_a.o - 90 * k) < .1, g_a.view())
g.proportion([-60, -40, -20], width=[1, .7, 1], frame=g_a, center=('mid', 'mid'))
s = np.ptp(g.section(-40., frame=g_a), axis=0)
ok('비스듬한 부위의 비율', abs(s[0] - 8.4) < .3 and abs(s[1] - 18) < .3, f'{s.round(1)}')
s = Form(B).surface([[0, 0, 0], [24, 0, 0], [90, 0, 0]])
ok('앞에서 처음 만나는 자리', np.allclose(s[:2], [[0, -40, 0], [24, -32, 0]], atol=.15) and np.isnan(s[2]).all())
z, u = np.linspace(40, 0, 9), np.linspace(-10, 10, 7)
h = cloth('자락', np.stack([np.tile(u, (9, 1)), np.tile(.03 * u ** 2, (9, 1)) - 5, np.repeat(z[:, None], 7, 1)], -1), np.linspace(2, 1, 9))
E, ce, _ = edges(h)
vol = lambda p: np.einsum('ij,ij->i', *(lambda T: (T[:, 0], np.cross(T[:, 1], T[:, 2])))(p.V[Scene([p]).T])).sum() / 6
ok('두께 있는 천은 닫혀 있고 바깥이 앞면이다', (np.bincount(ce) == 2).all() and vol(h) > 0, f'{vol(h):.0f} mm³')

# 좌우
ok('좌우 짝 이름', [other(n) for n in ('구두.L', 'Hand_R', 'LeftArm', '몸', 'Lamp')] == ['구두.R', 'Hand_L', 'RightArm', '몸', 'Lamp'])
r = onto(np.array([(0., -50, 0), (0, -30, 0)]), (B.V, Scene([B]).T))[0]
ok('표면까지의 거리', abs(r[0] - 10) < .1 and abs(r[1] + 10) < .2, f'{r.round(2)}')

# 뚫림
C = ball(at=(60, 0, 0), r=(25, 25, 25))
tri = lambda p: Scene([p]).V[Scene([p]).T]
ok('겹친 공', len(cross(tri(B), tri(C))[0]) > 20)
ok('떨어진 공', len(cross(tri(B), tri(ball(at=(70, 0, 0), r=(25, 25, 25))))[0]) == 0)

# 명령: 서로 기대지 않으므로 셋씩 함께 돌린다
np.save(T('d.npy'), Form(B).push(-3 * Form(B).near((0., -40., 0.), 14)).V)
save_npz(T('ball.npz'), [B])
c = cam_of('front').frame((0, 0, 0), 120, 120, 5)               # 배율을 아는 시안
Image.fromarray(np.where(np.isfinite(raster(Scene([B]), c, 1).zb).reshape(600, 600, 1), [40, 40, 60], [235, 235, 235]).astype('u1')).save(T('art.png'))
json.dump({'front': dict(dir='front', center=[0, 0, 0], at=[0, 0, 0], size_mm=[100, 100], image='art.png', px=[300, 300], px_per_mm=5)}, open(T('known.json'), 'w'))
D = '공=' + T('d.npy')
np.save(T('m.npy'), Form(B).push(-2 * Form(B).near((28., -28., 0.), 10)).V)         # 왼쪽에만 있는 파임
C.name = '작은 공'
save_npz(T('two.npz'), [C])
A = np.full((600, 600, 3), 240, 'u1')
A[200:400, 150:350] = (70, 84, 154)                              # 폭 40 mm, 높이 40 mm 인 파란 네모
Image.fromarray(A).save(T('blue.png'))
json.dump({'front': dict(dir='front', center=[0, 0, 0], at=[0, 0, 0], size_mm=[100, 100], image='blue.png', px=[300, 300], px_per_mm=5)}, open(T('blue.json'), 'w'))
J = [['look.py', 'sheet', T('ball.npz'), '--before', T('ball.npz'), '--verts', D, '--out', T('s.png'), '--height', 120, '--views', '-45,front,30/-20', '--mats', 'clay,gloss,zebra@90,toon@-60/20,rake,wire,flat,bump,normal,black,parts,back,pole'],
     ['look.py', 'tour', T('ball.npz'), '--out', T('tour'), '--height', 120],
     ['look.py', 'spots', T('ball.npz'), '--verts', D, '--out', T('p.png'), '--height', 120],
     ['look.py', 'mats', '--out', T('m.png')],
     ['check.py', T('a.npz')],
     ['check.py', T('ball.npz'), '--verts', D, '--before', T('ball.npz')],
     ['design.py', 'auto', T('art.png'), T('ball.npz'), '--view', 'front', '--save', T('v1.json')],
     ['design.py', 'fit', T('art.png'), T('ball.npz'), '--view', '-side', '--dir', 'front', '--save', T('v2.json'), '--pin', '-40,0,0=100,300', '40,0,0=500,300', '0,0,40=300,100'],
     ['design.py', 'compare', T('known.json'), T('ball.npz'), '--out', T('c.png')],
     ['design.py', 'profile', T('known.json'), T('ball.npz'), '--view', 'front', '--every', 15, '--out', T('w.png')],
     ['design.py', 'zoom', T('art.png'), '--box', '100,100,300,300', '--out', T('z.png')],
     ['check.py', T('ball.npz'), '--verts', '공=' + T('m.npy'), '--mirror'],
     ['look.py', 'sheet', T('ball.npz'), '--verts', '공=' + T('m.npy'), '--mirror', '--out', T('i.png'), '--height', 120, '--views', 'front/-20', '--mats', 'clay'],
     ['look.py', 'sheet', T('ball.npz'), '--try', D, '공=' + T('m.npy'), '--out', T('t.png'), '--height', 120, '--mats', 'clay', '--views', 'front'],
     ['look.py', 'sheet', T('ball.npz'), '--with', T('two.npz'), '--out', T('u.png'), '--height', 120, '--mats', 'parts', '--views', 'front'],
     ['check.py', T('ball.npz'), '--with', T('two.npz'), '--clash', '작은*'],
     ['look.py', 'table', T('ball.npz'), '--verts', '공=' + T('m.npy'), '--mirror', '--out', T('t1.png')],
     ['look.py', 'table', T('ball.npz'), '--verts', D, '--before', T('ball.npz'), '--out', T('t2.png')],
     ['look.py', 'table', T('ball.npz'), '--verts', D, '--count', 3, '--out', T('t3.png')],
     ['look.py', 'table', T('ball.npz'), '--zoom', '0,-40,0,30@front,30/-20', '공@-90', '-10,-38,0,30', '--out', T('t4.png')],
     ['design.py', 'trace', T('blue.json'), '--view', 'front', '--color', '46549A', '--every', 10, '--out', T('r.png')],
     ['design.py', 'compare', T('blue.json'), T('ball.npz'), '--view', 'front', '--box', '0,0,50', '--out', T('x.png')],
     ['design.py', 'profile', T('blue.json'), T('ball.npz'), '--view', 'front', '--color', '46549A', '--focus', '공', '--out', T('y.png')],
     ['design.py', 'ruler', T('art.png'), 'a=0,0', 'b=0,100', 'c=0,300']]
with ThreadPoolExecutor(3) as ex:
    O = list(ex.map(run, J))
for a, (r, out) in zip(J, O):
    ok(' '.join(a[:2]).replace(tmp, ''), r == 0, '' if r == 0 else out[-600:])
l = O[2][1].splitlines()[0]
ok('spots 가 파임을 먼저 찾는다', '꺼짐' in l and np.linalg.norm(np.array(json.loads('[' + l.split('[')[1].split(']')[0] + ']')) - [0, -37, 0]) < 8, l)
ok('바뀐 범위', '최대 3.000 mm' in O[5][1] and '그대로: 면 구성' in O[5][1])
ok('시안 배율 auto', abs(json.load(open(T('v1.json'), encoding='utf-8'))['front']['px_per_mm'] - 5) < .03)
ok('시안 배율 fit', '5.0000' in O[7][1] and '-side' in O[7][1])
ok('폭 표: 차이가 1 mm 안', all(abs(float(l.split('|')[1].split()[2])) < 1 for l in O[9][1].splitlines()[1:] if l.count('|') == 2))

M = dict(zip((' '.join(map(str, a)) for a in J), (o for _, o in O)))
out = lambda *w: next(o for k, o in M.items() if all(x in k for x in w))
l = next((l for l in out('check.py', 'm.npy', '--mirror').splitlines() if '가장 다른 자리' in l), '')
ok('좌우 비교가 한쪽 파임을 찾는다', l and abs(float(l.split()[0]) - 2) < .05 and '오른쪽이 더 나옴' in l, l.strip())
ok('다른 파일과 함께 뚫림 찾기', '작은 공 × 공: 뚫는' in out('--clash'))
l = [l for l in out('trace').splitlines() if l.strip().startswith('0.0 |')]
ok('색으로 옆선 뽑기', bool(l) and np.allclose(json.loads(l[0].split('|')[1]), [-30, 10], atol=.3), str(l))

near = lambda s, at, r: np.linalg.norm(np.array([float(x) for x in s.split('--zoom ')[1].split(' ')[0].split(',')[:3]]) - at) < r
ok('비교표: 좌우가 다른 자리', near(out('table', '--mirror').splitlines()[0], (28, -28, 0), 6))
ok('비교표: 바뀐 자리', near(out('table', '--before').splitlines()[0], (0, -38, 0), 6) and '3.00 mm' in out('table', '--before'))
ok('비교표: 의심 자리', near(out('table', '--count').splitlines()[0], (0, -37, 0), 8))
ok('비교표: 적은 자리 넷, 재질 여덟', len([l for l in out('t4.png').splitlines() if '크게 보기' in l]) == 4 and Image.open(T('t4.png')).width == 8 * 204 - 4, str(Image.open(T('t4.png')).size))

if '--blender' in sys.argv:
    from bl import find_blender
    subprocess.run([find_blender(), '-b', '--factory-startup', '--python-expr', f'import bpy; bpy.ops.wm.save_as_mainfile(filepath={T("e.blend")!r})'], capture_output=True)
    r, out = run(['bl.py', 'add', T('e.blend'), T('ball.npz'), '--save', T('f.blend')])
    ok('bl.py add', r == 0, out[-300:])
    q = load(T('f.blend'), ['공'], quiet=True)[0]
    ok('넣은 것을 블렌더 없이 읽기', np.allclose(q.V, B.V, atol=1e-3))
    r, out = run(['bl.py', 'put', T('f.blend'), '--verts', '공=' + T('d.npy'), '--save', T('g.blend')])
    ok('bl.py put', r == 0 and np.allclose(load(T('g.blend'), ['공'], quiet=True)[0].V, np.load(T('d.npy')), atol=1e-3), out[-300:])
    r, out = run(['bl.py', 'eval', T('g.blend'), '--object', '공', '--out', T('h.npz')])
    ok('bl.py eval', r == 0 and np.allclose(load(T('h.npz'), quiet=True)[0].V, np.load(T('d.npy')), atol=1e-3), out[-300:])
    r, out = run(['bl.py', 'put', T('f.blend'), '--verts', '공=' + T('d.npy'), '--save', T('f.blend')])
    ok('원본 덮어쓰기는 거절', r != 0)

shutil.rmtree(tmp, ignore_errors=True)
print(f'\n{"모두 통과" if not bad else f"실패 {bad}개"}   {time.time() - t0:.1f}초')
sys.exit(bool(bad))
