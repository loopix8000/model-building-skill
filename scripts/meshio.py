"""모델 파일을 블렌더 없이 읽는다: .blend .obj .glb .gltf .fbx .stl .ply .npz

  M = load('모델.blend')            Part 의 목록. 좌표는 mm, Z 가 위, 정면은 -Y
  save_obj('새모델.obj', M)

.blend 는 저장된 메시를 그대로 읽는다. Mirror 와 셰이프 키 값은 여기서 계산하고, 뼈대 자세나 Subdivision 같은
다른 수정자는 계산하지 못하므로 어떤 것이 빠졌는지 part.skipped 에 적는다. 그때는 bl.py eval 로 뽑은 .npz 를 읽는다.
"""
import ctypes, ctypes.util, glob, json, os, re, shutil, struct, subprocess, sys, tempfile, zlib
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Part:
    name: str
    V: np.ndarray                         # 점 (n,3) mm
    corner: np.ndarray                    # 면 모서리마다의 점 번호
    start: np.ndarray                     # 면마다 첫 모서리
    size: np.ndarray                      # 면마다 각의 수
    mat: np.ndarray = None                # 면마다 재질 칸
    mats: list = field(default_factory=list)
    flat: np.ndarray = None               # 면마다 각진 음영인가
    sharp: np.ndarray = None              # 샤프 변 (k,2)
    normal: np.ndarray = None             # 모서리마다의 노멀. 파일이 준 것(obj, glb, npz)만
    uv: np.ndarray = None                 # 모서리마다의 UV
    groups: dict = field(default_factory=dict)   # 버텍스 그룹 이름 → (점 번호, 세기)
    visible: bool = True
    skipped: list = field(default_factory=list)  # 계산하지 못한 수정자
    local: np.ndarray = None              # 파일 안 좌표 → mm 로 바꾸는 4x4 (bl.py put 이 쓴다)

    def __post_init__(s):
        s.V = np.asarray(s.V, float).reshape(-1, 3)
        s.corner, s.start, s.size = [np.asarray(a, np.int64) for a in (s.corner, s.start, s.size)]
        n = len(s.size)
        s.mat = np.zeros(n, np.int64) if s.mat is None else np.asarray(s.mat, np.int64)
        s.flat = np.zeros(n, bool) if s.flat is None else np.asarray(s.flat, bool)
        s.sharp = np.zeros((0, 2), np.int64) if s.sharp is None else np.asarray(s.sharp, np.int64).reshape(-1, 2)

    @property
    def faces(s):
        return [tuple(s.corner[a:a + k].tolist()) for a, k in zip(s.start, s.size)]


def from_faces(name, V, F, **k):
    size = np.array([len(f) for f in F], np.int64)
    return Part(name, V, np.fromiter((i for f in F for i in f), np.int64, int(size.sum())), np.r_[0, np.cumsum(size)[:-1]] if len(F) else size, size, **k)


# ------------------------------------------------------------------ zstd
def unzstd(b):
    """.blend 압축 풀기. 있는 것 가운데 하나를 쓴다: zstandard, 파이썬 3.14, libzstd, node, 블렌더에 딸린 파이썬"""
    for m in ('compression.zstd', 'backports.zstd', 'pyzstd'):
        try:
            return __import__(m, fromlist=['x']).decompress(b)
        except ImportError:
            pass
    try:
        import zstandard, io
        return zstandard.ZstdDecompressor().stream_reader(io.BytesIO(b), read_across_frames=True).read()
    except ImportError:
        pass
    pf = [os.environ[k] for k in ('ProgramFiles', 'ProgramFiles(x86)', 'LOCALAPPDATA') if os.environ.get(k)]
    git = shutil.which('git')
    c = [ctypes.util.find_library('zstd')] + [os.path.join(p, *q) for p in pf for q in (('Git', 'mingw64', 'bin', 'libzstd.dll'), ('Programs', 'Git', 'mingw64', 'bin', 'libzstd.dll'))]
    c += [os.path.join(os.path.dirname(os.path.dirname(git)), 'mingw64', 'bin', 'libzstd.dll')] if git else []
    c += glob.glob('/opt/homebrew/lib/libzstd.dylib') + glob.glob('/usr/lib/*/libzstd.so.1')
    for p in c:
        if p and (os.path.isfile(p) or os.name != 'nt'):
            try:
                return _libzstd(ctypes.CDLL(p), b)
            except OSError:
                pass
    js = "const f=require('fs'),z=require('zlib');f.writeFileSync(process.argv[2],z.zstdDecompressSync(f.readFileSync(process.argv[1]),{maxOutputLength:4e9}))"
    py = "import sys,io,zstandard;open(sys.argv[2],'wb').write(zstandard.ZstdDecompressor().stream_reader(open(sys.argv[1],'rb'),read_across_frames=True).read())"
    from bl import find_blender
    cmds = [[shutil.which('node'), '-e', js]] if shutil.which('node') else []
    bb = find_blender(quiet=True)
    cmds += [[p, '-c', py] for p in (glob.glob(os.path.join(os.path.dirname(bb), '*', 'python', 'bin', 'python*')) if bb else [])]
    with tempfile.TemporaryDirectory() as t:
        a, o = os.path.join(t, 'a'), os.path.join(t, 'b')
        open(a, 'wb').write(b)
        for x in cmds:
            if subprocess.run(x + [a, o], capture_output=True).returncode == 0 and os.path.isfile(o):
                return open(o, 'rb').read()
    sys.exit('압축된 .blend 를 풀 방법이 없다. "pip install zstandard" 를 하거나 bl.py eval 로 .npz 를 만들어 연다.')


def _libzstd(z, b):
    P, S = ctypes.c_void_p, ctypes.c_size_t
    for f, r, a in (('ZSTD_getFrameContentSize', ctypes.c_ulonglong, [P, S]), ('ZSTD_findFrameCompressedSize', S, [P, S]), ('ZSTD_decompress', S, [P, S, P, S])):
        getattr(z, f).restype, getattr(z, f).argtypes = r, a
    src = np.frombuffer(b, np.uint8)
    base, p, out = src.ctypes.data, 0, []
    while p < len(b):
        m = struct.unpack_from('<I', b, p)[0]
        if 0x184D2A50 <= m <= 0x184D2A5F:                    # 건너뛰는 프레임(찾아보기 표)
            p += 8 + struct.unpack_from('<I', b, p + 4)[0]
            continue
        c, n = z.ZSTD_findFrameCompressedSize(base + p, len(b) - p), z.ZSTD_getFrameContentSize(base + p, len(b) - p)
        if n > 1 << 40 or c > len(b):
            raise OSError('zstd')
        d = np.empty(n, np.uint8)
        if z.ZSTD_decompress(d.ctypes.data, n, base + p, c) != n:
            raise OSError('zstd')
        out.append(d)
        p += c
    return np.concatenate(out).tobytes()


# ------------------------------------------------------------------ .blend
class _Where:
    """저장된 주소 → 파일 안 자리. 지금 보는 데이터블록 것을 먼저 찾는다."""
    def __init__(s):
        s.ids, s.of, s.cur = {}, {}, {}

    def __contains__(s, q):
        return q in s.cur or q in s.ids

    def __getitem__(s, q):
        return s.cur[q] if q in s.cur else s.ids[q]


class Blend:
    """.blend 의 구조표(DNA)를 읽어 이름으로 값을 꺼낸다."""
    PRIM = {'char': 'b', 'uchar': 'B', 'int8_t': 'b', 'uint8_t': 'B', 'bool': '?', 'short': 'h', 'ushort': 'H', 'int': 'i', 'uint': 'I', 'float': 'f', 'double': 'd', 'int64_t': 'q', 'uint64_t': 'Q'}

    def __init__(s, path):
        b = open(path, 'rb').read()
        if b[:4] == b'\x28\xb5\x2f\xfd':
            b = unzstd(b)
        elif b[:2] == b'\x1f\x8b':
            b = zlib.decompress(b, 31)
        m = re.match(rb'BLENDER(\d\d)-\d\d[vV](\d{4})', b)          # 5.0 부터의 머리말
        old = re.match(rb'BLENDER-[vV](\d{3})', b)
        if not m and not old:
            sys.exit(f'64비트 .blend 가 아니거나 너무 오래된 파일이다: {path}')
        s.b, s.version = b, int(m[2]) if m else int(old[1])
        p = int(m[1]) if m else 12
        H = struct.Struct('<4sIQqq' if m else '<4sIQII')
        s.at, s.by, dna, mine = _Where(), {}, None, None
        while True:
            w = H.unpack_from(b, p)
            code, sdna, ptr, ln, nr = w if m else (w[0], w[3], w[2], w[1], w[4])
            p += H.size
            code = code.rstrip(b'\0')
            if code == b'ENDB':
                break
            if code == b'DNA1':
                dna = p
            if code == b'DATA' and mine is not None:                 # 주소는 그것을 가진 데이터블록 안에서만 하나뿐이다
                mine[ptr] = (sdna, p, ln, nr)
            else:
                s.at.ids[ptr] = (sdna, p, ln, nr)
                mine = s.at.of[p] = {}
                s.by.setdefault(code.decode(), []).append((sdna, p, ln, nr, ptr))
            p += ln
        s._dna(dna)

    def _dna(s, q0):
        b, q = s.b, q0 + 8

        def strings(q):
            n, q, o = struct.unpack_from('<I', b, q)[0], q + 4, []
            for _ in range(n):
                e = b.index(b'\0', q)
                o.append(b[q:e].decode())
                q = e + 1
            return o, q0 + (q - q0 + 3) // 4 * 4
        names, q = strings(q)
        types, q = strings(q + 4)
        size = struct.unpack_from(f'<{len(types)}H', b, q + 4)
        q = q0 + (q + 4 + 2 * len(types) - q0 + 3) // 4 * 4 + 4
        n, q = struct.unpack_from('<I', b, q)[0], q + 4
        s.types, s.S, s.size = [], {}, dict(zip(types, size))
        for _ in range(n):
            t, k = struct.unpack_from('<HH', b, q)
            q, off, F = q + 4, 0, {}
            for _ in range(k):
                a, c = struct.unpack_from('<HH', b, q)
                q += 4
                nm = names[c]
                dims = [int(x) for x in re.findall(r'\[(\d+)\]', nm)]
                cnt = int(np.prod(dims)) if dims else 1
                star = nm.lstrip('(').startswith('*')
                key = re.sub(r'[*()]|\[\d+\]', '', nm)
                F[key] = (types[a], off, cnt, star)
                off += (8 if star else size[a]) * cnt
            s.S[types[t]] = F
            s.types.append(types[t])

    def get(s, p, st, path):
        """p 자리의 구조체 st 에서 값 하나. 'id.name' 처럼 안으로 들어갈 수 있다."""
        for i, k in enumerate(path.split('.')):
            if k not in s.S[st]:
                return None
            t, off, cnt, star = s.S[st][k]
            p, st = p + off, t
        if star:
            v = struct.unpack_from(f'<{cnt}Q', s.b, p)
        elif t in s.PRIM:
            if t == 'char' and cnt > 1:
                return s.b[p:p + cnt].split(b'\0')[0].decode('utf-8', 'replace')
            v = struct.unpack_from(f'<{cnt}{s.PRIM[t]}', s.b, p)
        else:
            return p
        return v if cnt > 1 else v[0]

    def use(s, p):
        """이 자리의 데이터블록(장면, 오브젝트, 메시)을 읽기 시작한다."""
        s.at.cur = s.at.of[p]

    def has(s, st, k):
        return st in s.S and k in s.S[st]

    def arr(s, ptr, dtype, n, w=1):
        if not ptr or ptr not in s.at:
            return None
        a = np.frombuffer(s.b, dtype, n * w, s.at[ptr][1])
        return a.reshape(-1, w) if w > 1 else a

    def text(s, ptr):
        if ptr not in s.at:
            return ''
        p = s.at[ptr][1]
        return s.b[p:s.b.index(b'\0', p)].decode('utf-8', 'replace')

    def chain(s, p, st, path):
        """ListBase 를 따라가며 (자리, 구조체 이름)."""
        q = struct.unpack_from('<Q', s.b, s.get(p, st, path))[0]
        while q and q in s.at:
            sd, a, *_ = s.at[q]
            yield a, s.types[sd]
            q = struct.unpack_from('<Q', s.b, a)[0]


ATTR = {0: ('?', 1), 1: ('<i1', 1), 2: ('<i2', 2), 3: ('<i4', 1), 4: ('<i4', 2), 5: ('<f4', 1), 6: ('<f4', 2), 7: ('<f4', 3)}
LAYER = {46: ('<i4', 2), 48: ('<f4', 3), 49: ('<f4', 2), 11: ('<i4', 1), 50: ('?', 1), 10: ('<f4', 1), 45: ('<i1', 1), 54: ('<i4', 2), 52: ('<i4', 2)}


def _attributes(B, p, counts):
    """메시의 속성을 이름으로. 5.0 부터는 attribute_storage, 4.x 는 CustomData 에 있다."""
    out = {}
    if B.has('Mesh', 'attribute_storage'):
        a = B.get(p, 'Mesh', 'attribute_storage')
        n, q = B.get(a, 'AttributeStorage', 'dna_attributes_num'), B.get(a, 'AttributeStorage', 'dna_attributes')
        sz = B.size['Attribute']
        for i in range(n if q in B.at else 0):
            e = B.at[q][1] + i * sz
            t, dom, single = [B.get(e, 'Attribute', k) for k in ('data_type', 'domain', 'storage_type')]
            d = B.get(e, 'Attribute', 'data')
            if t in ATTR and d in B.at:
                st = 'AttributeSingle' if single == 1 else 'AttributeArray'
                dt, w = ATTR[t]
                v = B.arr(B.get(B.at[d][1], st, 'data'), dt, 1 if single == 1 else counts[dom], w)
                if v is not None:
                    out[B.text(B.get(e, 'Attribute', 'name'))] = (dom, np.repeat(v, counts[dom], 0) if single == 1 else v)
    for dom, k in enumerate(('vdata', 'edata', 'pdata', 'ldata')):
        c = B.get(p, 'Mesh', k)
        q = B.get(c, 'CustomData', 'layers')
        for i in range(B.get(c, 'CustomData', 'totlayer') if q in B.at else 0):
            e = B.at[q][1] + i * B.size['CustomDataLayer']
            t, nm, d = [B.get(e, 'CustomDataLayer', x) for x in ('type', 'name', 'data')]
            if t in LAYER and nm not in out:
                v = B.arr(d, LAYER[t][0], counts[dom], LAYER[t][1])
                if v is not None:
                    out[nm] = (dom, v)
            if t == 2 and dom == 0:
                out['#weights'] = (0, d)
    return out


def _euler(r, order):
    c, s = np.cos(r), np.sin(r)
    X, Y, Z = np.array([[1, 0, 0], [0, c[0], -s[0]], [0, s[0], c[0]]]), np.array([[c[1], 0, s[1]], [0, 1, 0], [-s[1], 0, c[1]]]), np.array([[c[2], -s[2], 0], [s[2], c[2], 0], [0, 0, 1]])
    R = np.eye(3)
    for a in order:
        R = {'X': X, 'Y': Y, 'Z': Z}[a] @ R
    return R


def _quat(q):
    w, x, y, z = np.asarray(q) / max(np.linalg.norm(q), 1e-12)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _world(B, objs, ptr, warn):
    p = objs[ptr]
    g = lambda k: np.array(B.get(p, 'Object', k), float)
    mode = B.get(p, 'Object', 'rotmode')
    if mode == 0:
        R = _quat(g('dquat')) @ _quat(g('quat'))
    elif mode == -1:
        ax, an = g('rotAxis'), B.get(p, 'Object', 'rotAngle')
        ax = ax / max(np.linalg.norm(ax), 1e-12)
        R = _quat(np.r_[np.cos(an / 2), ax * np.sin(an / 2)])
    else:
        R = _euler(g('drot') + g('rot'), ['XYZ', 'XZY', 'YXZ', 'YZX', 'ZXY', 'ZYX'][mode - 1])
    M = np.eye(4)
    sc = g('dscale') if B.has('Object', 'dscale') else np.ones(3)
    M[:3, :3], M[:3, 3] = R * (g('size') * sc), g('loc') + g('dloc')
    q = B.get(p, 'Object', 'parent')
    if q in objs:
        if B.get(p, 'Object', 'partype') not in (0, 1, 5) and B.get(p, 'Object', 'partype') & 15:
            warn.append('뼈나 점에 매달린 부모(위치가 틀릴 수 있음)')
        M = _world(B, objs, q, warn) @ np.array(B.get(p, 'Object', 'parentinv'), float).reshape(4, 4).T @ M
    return M


def load_blend(path, mm=None, all_objects=False, names=None):
    B = Blend(path)
    objs = {ptr: p for _, p, _, _, ptr in B.by.get('OB', [])}
    if mm is None:
        mm = 1000.
        for _, p, *_ in B.by.get('SC', [])[:1]:
            u = B.get(p, 'Scene', 'unit.scale_length')
            mm *= u if u else 1.
    shown = {}                                                     # 창에서 보이는가
    glob_ = B.by.get('GLOB', [None])[0]
    cur = B.get(glob_[1], 'FileGlobal', 'curscene') if glob_ else 0
    for _, p, _, _, ptr in B.by.get('SC', []):
        if cur and ptr != cur:
            continue
        B.use(p)
        for v, st in B.chain(p, 'Scene', 'view_layers'):
            for b, _ in B.chain(v, 'ViewLayer', 'object_bases'):
                f = B.get(b, 'Base', 'flag')
                shown[B.get(b, 'Base', 'object')] = shown.get(B.get(b, 'Base', 'object'), False) or bool(f & 16)          # 창에서 실제로 보이는 것
            break
    out = []
    for ptr, p in objs.items():
        if B.get(p, 'Object', 'type') != 1:
            continue
        name = B.get(p, 'Object', 'id.name')[2:]
        vis = shown.get(ptr, False)
        if (names is not None and name not in names) or (names is None and not vis and not all_objects):
            continue
        d = B.get(p, 'Object', 'data')
        if d not in B.at:
            continue
        me, warn = B.at[d][1], []
        B.use(me)
        c = [B.get(me, 'Mesh', k) for k in ('totvert', 'totedge', 'totpoly', 'totloop')]
        A = _attributes(B, me, c)
        if 'position' not in A or '.corner_vert' not in A:
            if c[2]:
                print(f'주의: {name} 은 읽지 못했다(블렌더 3.5 이전 메시). 블렌더에서 다시 저장하거나 glb 로 내보낸다.')
            continue
        V = A['position'][1].astype(float)
        off = B.arr(B.get(me, 'Mesh', 'poly_offset_indices'), '<i4', c[2] + 1)
        off = np.zeros(1, np.int64) if off is None else off.astype(np.int64)
        V = _keys(B, me, V, warn)
        E = A['.edge_verts'][1] if '.edge_verts' in A else np.zeros((0, 2), int)
        sh = E[A['sharp_edge'][1]] if 'sharp_edge' in A else None
        mats = []
        for host, st in ((p, 'Object'), (me, 'Mesh')):
            B.use(host)
            q, n = B.get(host, st, 'mat'), B.get(host, st, 'totcol')
            for i in range(n if q in B.at else 0):
                r = struct.unpack_from('<Q', B.b, B.at[q][1] + 8 * i)[0]
                nm = B.get(B.at[r][1], 'Material', 'id.name')[2:] if r in B.at else ''
                if i >= len(mats):
                    mats.append(nm)
                mats[i] = mats[i] or nm
        W = _world(B, objs, ptr, warn)
        L = np.diag([mm, mm, mm, 1.]) @ W
        uv = next((v for k, (dom, v) in A.items() if dom == 3 and v.ndim == 2 and v.shape[1] == 2 and not k.startswith('.')), None)
        P = Part(name, V, A['.corner_vert'][1], off[:-1], np.diff(off), mat=A['material_index'][1] if 'material_index' in A else None, mats=mats, flat=A['sharp_face'][1] if 'sharp_face' in A else None, sharp=sh, uv=uv, visible=vis, local=L)
        P.groups = _groups(B, me, A, c[0])
        B.use(p)
        for m, st in B.chain(p, 'Object', 'modifiers'):
            on = B.get(m, st, 'modifier.mode') & 1
            t = B.get(m, st, 'modifier.type')
            if on and st == 'MirrorModifierData' and not B.get(m, st, 'mirror_ob'):
                _mirror(P, B.get(m, st, 'flag'), B.get(m, st, 'tolerance'))
            elif on:
                nm = st.replace('ModifierData', '')
                if nm == 'Armature' and not _posed(B, objs, B.get(m, st, 'object')):
                    continue
                warn.append(nm)
        P.V = P.V @ L[:3, :3].T + L[:3, 3]
        if np.linalg.det(L[:3, :3]) < 0:
            _flip(P)
        P.skipped = warn
        out.append(P)
    return out


def _posed(B, objs, arm):
    """뼈대가 기본 자세에서 벗어나 있나."""
    if arm not in objs:
        return False
    was, bad = B.at.cur, False
    B.use(objs[arm])
    q = B.get(objs[arm], 'Object', 'pose')
    for c, st in B.chain(B.at[q][1], 'bPose', 'chanbase') if q in B.at else ():
        m = np.array(B.get(c, st, 'chan_mat'), float)
        if abs(m - np.eye(4).ravel()).max() > 1e-4:
            bad = True
            break
    B.at.cur = was
    return bad


def _keys(B, me, V, warn):
    q = B.get(me, 'Mesh', 'key')
    if q not in B.at:
        return V
    k = B.at[q][1]
    B.use(k)
    bl = list(B.chain(k, 'Key', 'block'))
    if B.get(k, 'Key', 'type') != 1:
        warn.append('절대 셰이프 키')
        B.use(me)
        return V
    D = [B.arr(B.get(a, st, 'data'), '<f4', len(V), 3) if B.get(a, st, 'totelem') == len(V) else None for a, st in bl]
    O = D[0].astype(float).copy() if D and D[0] is not None else V.copy()
    for (a, st), d in list(zip(bl, D))[1:]:
        v, r = B.get(a, st, 'curval'), D[B.get(a, st, 'relative')]
        if d is not None and r is not None and abs(v) > 1e-6 and not B.get(a, st, 'flag') & 1:
            O += v * (d.astype(float) - r)
    B.use(me)
    return O


def _groups(B, me, A, nv):
    d = A.get('#weights', (0, 0))[1]
    if d not in B.at or not B.has('Mesh', 'vertex_group_names'):
        return {}
    names = [B.get(a, st, 'name') for a, st in B.chain(me, 'Mesh', 'vertex_group_names')]
    t = np.frombuffer(B.b, np.dtype([('p', '<u8'), ('n', '<i4'), ('f', '<i4')]), nv, B.at[d][1])
    acc = {}
    wt = np.dtype([('g', '<u4'), ('w', '<f4')])
    for v in np.flatnonzero(t['n']):
        q = int(t['p'][v])
        if q in B.at:
            for g, w in np.frombuffer(B.b, wt, t['n'][v], B.at[q][1]).tolist():
                acc.setdefault(g, ([], []))
                acc[g][0].append(int(v)), acc[g][1].append(w)
    return {names[g]: (np.array(v), np.array(w)) for g, (v, w) in acc.items() if g < len(names)}


def _flip(P):
    """면의 앞뒤를 뒤집는다."""
    i = np.repeat(P.start + P.size, P.size) - 1 - (np.arange(len(P.corner)) - np.repeat(P.start, P.size))
    P.corner = P.corner[i]
    P.uv = P.uv[i] if P.uv is not None else None
    P.normal = P.normal[i] if P.normal is not None else None


def _mirror(P, flag, tol):
    """Mirror 수정자: 축마다 뒤집어 붙이고 가운데 점을 합친다."""
    for ax in range(3):
        if not flag & (8 << ax):
            continue
        n, m = len(P.V), P.V.copy()
        m[:, ax] *= -1
        ids = np.arange(n) + n
        mid = abs(P.V[:, ax]) <= tol if flag & 128 == 0 else np.zeros(n, bool)
        P.V[mid, ax] = 0
        ids[mid] = np.flatnonzero(mid)
        Q = Part(P.name, m, ids[P.corner], P.start, P.size, uv=P.uv, normal=None)
        _flip(Q)
        keep = np.r_[np.arange(n), np.flatnonzero(~mid) + n]
        new = np.full(2 * n, -1)
        new[keep] = np.arange(len(keep))
        P.sharp = np.vstack([P.sharp, new[ids[P.sharp]]]) if len(P.sharp) else P.sharp
        P.start, P.size, P.mat, P.flat = np.r_[P.start, P.start + len(P.corner)], np.tile(P.size, 2), np.tile(P.mat, 2), np.tile(P.flat, 2)
        P.corner = new[np.r_[P.corner, Q.corner]]
        P.uv = np.vstack([P.uv, Q.uv]) if P.uv is not None else None
        P.V = np.vstack([P.V, m])[keep]
        P.normal = None


# ------------------------------------------------------------------ 그 밖의 형식
def _yup(V):
    return np.c_[V[:, 0], -V[:, 2], V[:, 1]]


def load_obj(path, mm=1., up='y'):
    V, VT, VN, parts, cur = [], [], [], [], None
    new = lambda n: dict(n=n, f=[], t=[], nn=[], m=[], mats=[], s=[], on=True)
    mat = ''
    for l in open(path, encoding='utf-8', errors='replace'):
        w = l.split()
        if not w:
            continue
        k = w[0]
        if k == 'v':
            V.append([float(x) for x in w[1:4]])
        elif k == 'vt':
            VT.append([float(x) for x in w[1:3]])
        elif k == 'vn':
            VN.append([float(x) for x in w[1:4]])
        elif k in 'og':
            if cur is None or cur['f']:
                cur = new(' '.join(w[1:]) or 'obj')
                parts.append(cur)
            elif k == 'o':
                cur['n'] = ' '.join(w[1:])
        elif k == 'usemtl':
            mat = ' '.join(w[1:])
        elif k == 's' and cur is not None:
            cur['on'] = w[1:] not in (['off'], ['0'])
        elif k == 'f':
            if cur is None:
                cur = new(os.path.basename(path))
                parts.append(cur)
            q = [(x.split('/') + ['', ''])[:3] for x in w[1:]]
            fix = lambda x, n: (int(x) - 1 if int(x) > 0 else n + int(x)) if x else -1
            cur['f'].append([fix(a, len(V)) for a, _, _ in q])
            cur['t'] += [fix(b, len(VT)) for _, b, _ in q]
            cur['nn'] += [fix(c, len(VN)) for _, _, c in q]
            mat in cur['mats'] or cur['mats'].append(mat)
            cur['m'].append(cur['mats'].index(mat)), cur['s'].append(not cur['on'])
    V = np.array(V, float).reshape(-1, 3) * mm
    V = _yup(V) if up == 'y' else V
    VN = np.array(VN, float).reshape(-1, 3)
    VN = _yup(VN) if up == 'y' and len(VN) else VN
    out = []
    for c in parts:
        if not c['f']:
            continue
        u = np.unique([i for f in c['f'] for i in f])
        ix = np.full(len(V), -1)
        ix[u] = np.arange(len(u))
        t, nn = np.array(c['t']), np.array(c['nn'])
        out.append(from_faces(c['n'], V[u], [[ix[i] for i in f] for f in c['f']], mat=c['m'], mats=c['mats'], flat=c['s'], uv=np.array(VT)[t] if len(VT) and (t >= 0).all() else None, normal=VN[nn] if len(VN) and (nn >= 0).all() else None))
    return out


def save_obj(path, parts, up='y', mm=1.):
    """블렌더의 기본 OBJ 가져오기(Y 위, -Z 앞)로 열면 원래 방향이 된다. 단위는 mm 를 mm 로 나눈 값."""
    with open(path, 'w', encoding='utf-8') as f:
        b = t = 0
        for p in parts:
            V = p.V / mm
            V = np.c_[V[:, 0], V[:, 2], -V[:, 1]] if up == 'y' else V
            f.write(f'o {p.name}\n' + ''.join(f'v {x:.6f} {y:.6f} {z:.6f}\n' for x, y, z in V))
            if p.uv is not None:
                f.write(''.join(f'vt {u:.6f} {v:.6f}\n' for u, v in p.uv))
            last = None
            for i, (a, k) in enumerate(zip(p.start, p.size)):
                m = p.mats[p.mat[i]] if p.mat[i] < len(p.mats) else ''
                if m != last:
                    f.write(f'usemtl {m}\n' if m else '')
                    last = m
                c = p.corner[a:a + k] + b + 1
                f.write('f ' + ' '.join(f'{v}/{a + j + t + 1}' if p.uv is not None else str(v) for j, v in enumerate(c)) + '\n')
            b += len(V)
            t += len(p.corner) if p.uv is not None else 0


def load_glb(path, mm=1000.):
    b = open(path, 'rb').read()
    if b[:4] == b'glTF':
        n = struct.unpack_from('<I', b, 12)[0]
        J, bin0 = json.loads(b[20:20 + n]), b[28 + n:]
    else:
        J, bin0 = json.loads(b), None
    import base64
    base = os.path.dirname(os.path.abspath(path))
    buf = [bin0 if 'uri' not in x else base64.b64decode(x['uri'].split(',', 1)[1]) if x['uri'].startswith('data:') else open(os.path.join(base, x['uri']), 'rb').read() for x in J.get('buffers', [])]
    CT = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}

    def acc(i):
        a = J['accessors'][i]
        w, dt = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}[a['type']], np.dtype(CT[a['componentType']])
        if 'bufferView' not in a:
            return np.zeros((a['count'], w))
        v = J['bufferViews'][a['bufferView']]
        o, st = v.get('byteOffset', 0) + a.get('byteOffset', 0), v.get('byteStride') or w * dt.itemsize
        raw = np.frombuffer(buf[v['buffer']], np.uint8, st * (a['count'] - 1) + w * dt.itemsize, o)
        q = np.lib.stride_tricks.as_strided(raw, (a['count'], w * dt.itemsize), (st, 1)).copy()
        return q.view(dt).reshape(a['count'], w)
    out, zup = [], np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.]])

    def walk(i, M):
        n = J['nodes'][i]
        if 'matrix' in n:
            L = np.array(n['matrix'], float).reshape(4, 4).T
        else:
            L = np.eye(4)
            x, y, z, w = n.get('rotation', (0, 0, 0, 1))
            L[:3, :3], L[:3, 3] = _quat((w, x, y, z)) * np.array(n.get('scale', (1, 1, 1))), n.get('translation', (0, 0, 0))
        M = M @ L
        if 'mesh' in n:
            V, F, N, mt, mats, uv, c = [], [], [], [], [], [], 0
            for p in J['meshes'][n['mesh']]['primitives']:
                if p.get('mode', 4) != 4 or 'POSITION' not in p['attributes']:
                    continue
                v = acc(p['attributes']['POSITION']).astype(float)
                f = acc(p['indices']).ravel().astype(np.int64) if 'indices' in p else np.arange(len(v))
                V.append(v), F.append(f + c)
                N.append(acc(p['attributes']['NORMAL']).astype(float) if 'NORMAL' in p['attributes'] else None)
                uv.append(acc(p['attributes']['TEXCOORD_0']).astype(float) if 'TEXCOORD_0' in p['attributes'] else None)
                nm = J['materials'][p['material']].get('name', '') if 'material' in p else ''
                nm in mats or mats.append(nm)
                mt.append(np.full(len(f) // 3, mats.index(nm)))
                c += len(v)
            if V:
                T = np.diag([mm, mm, mm, 1]) @ zup @ M
                f = np.concatenate(F)
                nn = None if any(x is None for x in N) else (np.concatenate(N) @ np.linalg.inv(T[:3, :3]))[f]
                P = Part(n.get('name') or J['meshes'][n['mesh']].get('name', 'mesh'), np.concatenate(V) @ T[:3, :3].T + T[:3, 3], f, np.arange(0, len(f), 3), np.full(len(f) // 3, 3), mat=np.concatenate(mt), mats=mats, normal=nn, uv=None if any(x is None for x in uv) else np.concatenate(uv)[f])
                if 'skin' in n:
                    P.skipped.append('뼈대(기본 자세로 읽음)')
                if np.linalg.det(T[:3, :3]) < 0:
                    _flip(P)
                out.append(_weld(P))
        for k in n.get('children', []):
            walk(k, M)
    sc = J.get('scenes', [{}])[J.get('scene', 0)]
    for r in sc.get('nodes', range(len(J.get('nodes', [])))):
        walk(r, np.eye(4))
    return out


def _weld(P):
    """UV 나 노멀 때문에 갈라진 같은 자리의 점을 하나로."""
    _, i, inv = np.unique(np.round(P.V, 5), axis=0, return_index=True, return_inverse=True)
    P.V, P.corner = P.V[i], inv.ravel()[P.corner]
    return P


def load_stl(path, mm=1.):
    b = open(path, 'rb').read()
    n = struct.unpack_from('<I', b, 80)[0] if len(b) > 84 else 0
    if len(b) == 84 + 50 * n:
        V = np.frombuffer(b, np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]), n, 84)['v'].reshape(-1, 3).astype(float)
    else:
        V = np.array(re.findall(rb'vertex\s+(\S+)\s+(\S+)\s+(\S+)', b), float)
    k = len(V) // 3
    return [_weld(Part(os.path.basename(path), V * mm, np.arange(3 * k), np.arange(0, 3 * k, 3), np.full(k, 3)))]


def load_ply(path, mm=1.):
    b = open(path, 'rb').read()
    e = b.index(b'end_header') + len(b'end_header')
    e = b.index(b'\n', e) + 1
    fmt, els = None, []
    T = dict(char='i1', int8='i1', uchar='u1', uint8='u1', short='i2', int16='i2', ushort='u2', uint16='u2', int='i4', int32='i4', uint='u4', uint32='u4', float='f4', float32='f4', double='f8', float64='f8')
    for l in b[:e].decode('ascii', 'replace').splitlines():
        w = l.split()
        if w[:1] == ['format']:
            fmt = w[1]
        elif w[:1] == ['element']:
            els.append((w[1], int(w[2]), []))
        elif w[:1] == ['property']:
            q = els[-1][2]
            q.append(w[1:4] + [f'_{len(q)}'] if w[1] == 'list' else [w[1], w[2] if len(w) == 3 and w[2] in ('x', 'y', 'z') else f'_{len(q)}'])
    V, F, p, o = None, [], e, '>' if fmt == 'binary_big_endian' else '<'
    txt = b[e:].split() if fmt == 'ascii' else None
    q = 0
    for nm, n, pr in els:
        lists = [x for x in pr if x[0] == 'list']
        if not lists:
            dt = np.dtype([(x[1], o + T[x[0]]) for x in pr])
            if txt is not None:
                a = np.array(txt[q:q + n * len(pr)], float).reshape(n, -1)
                q += n * len(pr)
                col = {x[1]: a[:, i] for i, x in enumerate(pr)}
            else:
                col = np.frombuffer(b, dt, n, p)
                p += n * dt.itemsize
            if nm == 'vertex':
                V = np.stack([col[k] for k in 'xyz'], 1).astype(float)
        elif txt is not None:
            for _ in range(n):
                k = int(txt[q])
                F.append([int(x) for x in txt[q + 1:q + 1 + k]])
                q += 1 + k + len(pr) - 1
        else:
            pre = np.dtype([(x[1], o + T[x[0]]) for x in pr[:pr.index(lists[0])]]).itemsize
            post = np.dtype([(x[1], o + T[x[0]]) for x in pr[pr.index(lists[0]) + 1:]]).itemsize if len(lists) == 1 else 0
            ct, it = np.dtype(o + T[lists[0][1]]), np.dtype(o + T[lists[0][2]])
            k = int(np.frombuffer(b, ct, 1, p + pre)[0]) if n else 3
            row = np.dtype([('a', f'V{pre}'), ('n', ct), ('i', it, (k,)), ('z', f'V{post}')])
            t = np.frombuffer(b, row, n, p) if p + n * row.itemsize <= len(b) else None
            if t is not None and (t['n'] == k).all():
                f = t['i'].astype(np.int64)
                return [Part(os.path.basename(path), V * mm, f.ravel(), np.arange(0, f.size, k), np.full(n, k))]
            for _ in range(n):
                p += pre
                k = int(np.frombuffer(b, ct, 1, p)[0])
                F.append(np.frombuffer(b, it, k, p + ct.itemsize).tolist())
                p += ct.itemsize + k * it.itemsize + post
    return [from_faces(os.path.basename(path), V * mm, F)]


def load_fbx(path, mm=None):
    b = open(path, 'rb').read()
    if not b.startswith(b'Kaydara FBX Binary'):
        sys.exit('글자로 된 FBX 는 읽지 못한다. 블렌더에서 glb 로 내보낸다.')
    ver = struct.unpack_from('<I', b, 23)[0]
    h = '<QQQB' if ver >= 7500 else '<IIIB'

    def node(p):
        end, n, _, ln = struct.unpack_from(h, b, p)
        if not end:
            return None, p + struct.calcsize(h)
        p += struct.calcsize(h)
        name, p, pr = b[p:p + ln].decode(), p + ln, []
        for _ in range(n):
            t, p = chr(b[p]), p + 1
            if t in 'YCIFDL':
                f = {'Y': '<h', 'C': '<?', 'I': '<i', 'F': '<f', 'D': '<d', 'L': '<q'}[t]
                pr.append(struct.unpack_from(f, b, p)[0])
                p += struct.calcsize(f)
            elif t in 'SR':
                k = struct.unpack_from('<I', b, p)[0]
                pr.append(b[p + 4:p + 4 + k])
                p += 4 + k
            else:
                k, enc, cl = struct.unpack_from('<III', b, p)
                raw = b[p + 12:p + 12 + cl]
                pr.append(np.frombuffer(zlib.decompress(raw) if enc else raw, {'f': '<f4', 'd': '<f8', 'l': '<i8', 'i': '<i4', 'b': 'i1'}[t], k))
                p += 12 + cl
        ch = []
        while p < end:
            c, p = node(p)
            if c is None:
                break
            ch.append(c)
        return (name, pr, ch), end
    top, p = {}, 27
    while p < len(b) - 200:
        c, p = node(p)
        if c is None:
            break
        top[c[0]] = c
    sub = lambda n, k: next((c for c in n[2] if c[0] == k), None)
    props = lambda n: {c[1][0].decode(): c[1][4:] for c in (sub(n, 'Properties70') or ('', [], []))[2]}
    G = props(top['GlobalSettings']) if 'GlobalSettings' in top else {}
    mm = mm or 10. * (G.get('UnitScaleFactor') or [1.])[0]
    up = (G.get('UpAxis') or [1])[0]
    clean = lambda s: s.split(b'\0')[0].decode('utf-8', 'replace')
    O = {c[1][0]: c for c in top['Objects'][2]}
    par, kids, mats = {}, {}, {}
    for c in top['Connections'][2]:
        a, d = c[1][1], c[1][2]
        if a in O and O[a][0] == 'Material':
            mats.setdefault(d, []).append(clean(O[a][1][1]))
        elif a in O and O[a][0] == 'Geometry':
            kids[d] = a
        elif a in O and O[a][0] == 'Model' and (d in O or d == 0):
            par[a] = d

    def mat(i):
        if i not in O or O[i][0] != 'Model':
            return np.eye(4)
        P = props(O[i])
        g = lambda k, d: np.array((P.get(k) or d)[:3], float)
        R = lambda k: _euler(np.radians(g(k, (0, 0, 0))), 'XYZ')
        L = np.eye(4)
        L[:3, :3], L[:3, 3] = R('PreRotation') @ R('Lcl Rotation') @ R('PostRotation').T * g('Lcl Scaling', (1, 1, 1)), g('Lcl Translation', (0, 0, 0))
        return mat(par.get(i, 0)) @ L
    out = []
    for i, gid in kids.items():
        n, P = O[gid], props(O[i])
        v, f = sub(n, 'Vertices'), sub(n, 'PolygonVertexIndex')
        if not v or not f:
            continue
        g = lambda k, d: np.array((P.get(k) or d)[:3], float)
        Gm = np.eye(4)
        Gm[:3, :3], Gm[:3, 3] = _euler(np.radians(g('GeometricRotation', (0, 0, 0))), 'XYZ') * g('GeometricScaling', (1, 1, 1)), g('GeometricTranslation', (0, 0, 0))
        M = mat(i) @ Gm
        V = np.array(v[1][0], float).reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]
        V = (_yup(V) if up == 1 else V) * mm
        f = np.array(f[1][0], np.int64)
        e = np.flatnonzero(f < 0)
        f = np.where(f < 0, ~f, f)
        st = np.r_[0, e[:-1] + 1]
        lm = sub(n, 'LayerElementMaterial')
        m = sub(lm, 'Materials')[1][0] if lm and sub(lm, 'Materials') else None
        m = np.repeat(m, len(st)) if m is not None and len(m) == 1 else m
        nn, ln = None, sub(n, 'LayerElementNormal')
        if ln and sub(ln, 'MappingInformationType')[1][0] == b'ByPolygonVertex':
            a = np.array(sub(ln, 'Normals')[1][0], float).reshape(-1, 3)
            ix = sub(ln, 'NormalsIndex')
            a = a[ix[1][0]] if ix and sub(ln, 'ReferenceInformationType')[1][0] == b'IndexToDirect' else a
            if len(a) == len(f):
                nn = a @ np.linalg.inv(M[:3, :3])
                nn = _yup(nn) if up == 1 else nn
        Q = Part(clean(O[i][1][1]), V, f, st, e - st + 1, mat=m if m is not None and len(m) == len(st) else None, mats=mats.get(i, []), normal=nn)
        if np.linalg.det(M[:3, :3]) < 0:
            _flip(Q)
        out.append(Q)
    return out


def load_npz(path):
    z = np.load(path, allow_pickle=False)
    out = []
    for i, n in enumerate(z['names'].tolist()):
        g = lambda k: z[f'{i}_{k}'] if f'{i}_{k}' in z else None
        P = Part(n, g('V'), g('corner'), g('start'), g('size'), mat=g('mat'), mats=g('mats').tolist() if g('mats') is not None else [], flat=g('flat'), sharp=g('sharp'), normal=g('normal'), uv=g('uv'), local=g('local'))
        if g('gn') is not None:
            gv, gg, gw = g('gv'), g('gg'), g('gw')
            P.groups = {x: (gv[gg == j], gw[gg == j]) for j, x in enumerate(g('gn').tolist()) if (gg == j).any()}
        out.append(P)
    return out


def save_npz(path, parts):
    d = {'names': np.array([p.name for p in parts])}
    for i, p in enumerate(parts):
        for k in ('V', 'corner', 'start', 'size', 'mat', 'flat', 'sharp', 'normal', 'uv', 'local'):
            v = getattr(p, k)
            if v is not None:
                d[f'{i}_{k}'] = v
        d[f'{i}_mats'] = np.array(p.mats or [''])
        if p.groups:
            G = list(p.groups.items())
            d[f'{i}_gn'] = np.array([k for k, _ in G])
            d[f'{i}_gv'], d[f'{i}_gw'] = [np.concatenate([v[j] for _, v in G]) for j in (0, 1)]
            d[f'{i}_gg'] = np.concatenate([np.full(len(v[0]), j) for j, (_, v) in enumerate(G)])
    np.savez_compressed(path, **d)


def load(path, objects=None, hide=(), mm=None, up=None, all_objects=False, quiet=False):
    """파일을 읽어 Part 목록으로. objects 를 주면 숨긴 것이라도 그 이름만 읽는다."""
    if not os.path.isfile(path):
        sys.exit(f'파일이 없다: {path}')
    e = os.path.splitext(path)[1].lower()
    if re.match(r'\.blend\d*$', e):
        P = load_blend(path, mm, all_objects or bool(objects), None)
    elif e == '.obj':
        P = load_obj(path, mm or 1., up or 'y')
    elif e in ('.glb', '.gltf'):
        P = load_glb(path, mm or 1000.)
    elif e == '.fbx':
        P = load_fbx(path, mm)
    elif e == '.stl':
        P = load_stl(path, mm or 1.)
    elif e == '.ply':
        P = load_ply(path, mm or 1.)
    elif e == '.npz':
        P = load_npz(path)
    else:
        sys.exit(f'읽지 못하는 형식이다: {e}. 읽을 수 있는 것: .blend .obj .glb .gltf .fbx .stl .ply .npz')
    if e in ('.obj', '.stl', '.ply') and mm is None:          # 이 형식들은 단위를 적지 않는다
        s = max(np.ptp(np.vstack([p.V for p in P]), axis=0))
        if s <= 10:
            for p in P:
                p.V = p.V * 1000
            quiet or print(f'크기가 {s:.2f} 이라 미터로 보고 mm 로 바꿨다. 다르면 --mm 으로 1 단위가 몇 mm 인지 준다.')
    if objects:
        import fnmatch
        have = [p.name for p in P]
        pick = []
        for o in objects:
            q = [n for n in have if n == o] or fnmatch.filter(have, o)
            if not q:
                from difflib import get_close_matches
                sys.exit(f'오브젝트 "{o}" 이 없다. 비슷한 이름: {get_close_matches(o, have, 8, .3) or have[:20]}')
            pick += q
        P = [p for p in P if p.name in pick]
    if hide:
        import fnmatch
        P = [p for p in P if not any(fnmatch.fnmatch(p.name, h) for h in hide)]
    P = [p for p in P if len(p.size)]
    if not P:
        sys.exit('보여 줄 면이 없다. --object 로 이름을 주거나 list 로 확인한다.')
    miss = {}
    for p in P:
        for s in p.skipped:
            miss.setdefault(s, []).append(p.name)
    if miss and not quiet:
        for k, v in miss.items():
            print(f'주의: {k} 은(는) 계산하지 않았다 → {", ".join(v[:6])}{" 외 %d" % (len(v) - 6) if len(v) > 6 else ""}')
        print('      그 모습까지 보려면: python bl.py eval 모델.blend --out 모습.npz 뒤에 그 .npz 를 연다')
    return P
