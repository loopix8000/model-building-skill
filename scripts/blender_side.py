"""bl.py 가 블렌더 안에서 실행하는 부분. 직접 부르지 않는다."""
import bpy, json, math, os, sys
import numpy as np
from mathutils import Matrix
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import meshio

J = json.load(open(sys.argv[sys.argv.index('--') + 1], encoding='utf-8'))
say = lambda *a: print('·', *a, flush=True)


def stop(*a):
    say(*a)
    sys.stdout.flush()
    os._exit(4)


def obj(n):
    if n not in bpy.data.objects:
        from difflib import get_close_matches
        have = [o.name for o in bpy.data.objects if o.type == 'MESH']
        stop(f'오브젝트 "{n}" 이 없다. 비슷한 이름:', get_close_matches(n, have, 8, .3) or have[:20])
    return bpy.data.objects[n]


def get(col, attr, size, dtype):
    a = np.empty(len(col) * size, dtype)
    col.foreach_get(attr, a)
    return a.reshape(-1, size) if size > 1 else a


def save(path):
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=path, relative_remap=True, compress=True)
    say('저장', path, os.path.getsize(path), '바이트')


def do_eval():
    sc = bpy.context.scene
    if J['frame'] is not None:
        sc.frame_set(J['frame'])

    def show(o):
        o.hide_viewport = False
        if o.name not in bpy.context.view_layer.objects:
            sc.collection.objects.link(o)
        o.hide_set(False)
    pick = [obj(n) for n in J['object']] if J['object'] else [o for o in sc.objects if o.type in ('MESH', 'CURVE', 'SURFACE', 'FONT', 'META') and o.visible_get()]
    for o in pick:
        show(o)
    if J['turn']:
        arms = [o for o in bpy.data.objects if o.type == 'ARMATURE']
        names = [t.split('=')[0] for t in J['turn']]
        used = [m.object for o in pick for m in o.modifiers if m.type == 'ARMATURE' and m.show_viewport and m.object]      # 꺼낼 것이 실제로 따르는 뼈대부터
        order = sorted(arms, key=lambda o: -used.count(o))
        a = bpy.data.objects.get(J['armature']) if J['armature'] else next((o for o in order if all(n in o.pose.bones for n in names)), None)
        if a is None:
            stop('그 뼈를 모두 가진 뼈대가 없다.' if not J['armature'] else f'뼈대 "{J["armature"]}" 이 없다.', '뼈대마다의 뼈:', {o.name: [b.name for b in o.pose.bones][:70] for o in order})
        if a not in used:
            say(f'주의: 꺼낼 오브젝트가 뼈대 "{a.name}" 을 쓰지 않는다. 자세가 바뀌지 않을 수 있다. 쓰는 뼈대: {sorted({x.name for x in used})}')
        show(a)                                      # 뷰 레이어에 없는 뼈대에 자세를 주면 블렌더가 죽는다
        bpy.context.view_layer.update()
        say(f'뼈대 {a.name}')
        if a.animation_data:
            a.animation_data.action = None
        a.data.pose_position = 'POSE'
        for t in J['turn']:
            n, q = t.split('=')
            b = a.pose.bones.get(n) or stop(f'뼈 "{n}" 이 없다:', [x.name for x in a.pose.bones])
            bpy.context.view_layer.update()
            h = a.matrix_world @ b.head
            R = Matrix.Identity(4)
            for ax, d in zip('XYZ', q.split(',')):
                R = Matrix.Rotation(math.radians(float(d)), 4, ax) @ R
            b.matrix = a.matrix_world.inverted() @ Matrix.Translation(h) @ R @ Matrix.Translation(-h) @ a.matrix_world @ b.matrix
        bpy.context.view_layer.update()
    bpy.context.view_layer.update()
    dg, out = bpy.context.evaluated_depsgraph_get(), []
    for o in pick:
        e = o.evaluated_get(dg)
        m = e.to_mesh()
        if m is None or not len(m.polygons):
            continue
        M = np.diag([J['mm']] * 3 + [1.]) @ np.array(e.matrix_world)
        n = np.array([c.vector[:] for c in m.corner_normals]) @ np.linalg.inv(M[:3, :3])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        E = get(m.edges, 'vertices', 2, 'i')
        sh = np.array([d.value for d in m.attributes['sharp_edge'].data], bool) if 'sharp_edge' in m.attributes else np.zeros(len(E), bool)
        P = meshio.Part(o.name, get(m.vertices, 'co', 3, 'f').astype(float) @ M[:3, :3].T + M[:3, 3], get(m.loops, 'vertex_index', 1, 'i'), get(m.polygons, 'loop_start', 1, 'i'), get(m.polygons, 'loop_total', 1, 'i'),
                        mat=get(m.polygons, 'material_index', 1, 'i'), mats=[x.material.name if x.material else '' for x in o.material_slots], sharp=E[sh], normal=n)
        if o.type == 'MESH':
            names, acc = [g.name for g in o.vertex_groups], {}
            for v in m.vertices:
                for g in v.groups:
                    if g.group < len(names):
                        a = acc.setdefault(names[g.group], ([], []))
                        a[0].append(v.index), a[1].append(g.weight)
            P.groups = {k: (np.array(a), np.array(b)) for k, (a, b) in acc.items()}
        if np.linalg.det(M[:3, :3]) < 0:
            meshio._flip(P)
        out.append(P)
        say(f'{o.name}: 점 {len(P.V)}, 면 {len(P.size)}, 수정자 {[x.type for x in o.modifiers if x.show_viewport]}')
        e.to_mesh_clear()
    if not out:
        stop('꺼낼 면이 없다. --object 로 이름을 준다.')
    meshio.save_npz(J['out'], out)
    say('저장', J['out'])


def do_put():
    todo = dict(a.split('=', 1) for a in J['verts'])
    old = {p.name: p for p in meshio.load(J['blend'], list(todo), mm=J['mm'], quiet=True)}
    for n, f in todo.items():
        o, p, new = obj(n), old.get(n) or stop(f'"{n}" 을 읽지 못했다'), np.load(f).astype(float)
        me = o.data
        if new.shape != p.V.shape:
            stop(f'{n}: 점 수가 다르다. 파일 {p.V.shape} / npy {new.shape}. 이 .blend 에서 읽은 메시를 고친 것인지 확인한다.')
        if me.users > 1:
            say(f'주의: {n} 의 메시를 다른 오브젝트도 같이 쓴다(함께 바뀐다):', [x.name for x in bpy.data.objects if x.data is me and x is not o])
        k = len(me.vertices)                         # Mirror 가 있으면 앞의 k 개가 원래 점이다
        if len(new) > k:
            say(f'{n}: Mirror 수정자가 있어 원래 점 {k}개만 넣는다. 반대쪽만 고친 것은 들어가지 않는다.')
        d = (new - p.V)[:k] @ np.linalg.inv(p.local[:3, :3]).T
        r = np.linalg.norm(new - p.V, axis=1)[:k]
        d[r < 1e-3] = 0                              # 안 옮긴 점은 소수점 끝자리까지 그대로
        ks = me.shape_keys
        for b in ks.key_blocks if ks else []:        # 키마다 같은 만큼 옮겨 움직임을 지킨다
            c = np.empty(3 * k, 'f')
            b.data.foreach_get('co', c)
            b.data.foreach_set('co', (c + d.astype('f').ravel()))
        c = get(me.vertices, 'co', 3, 'f')
        me.vertices.foreach_set('co', (c + d.astype('f')).ravel())
        me.update()
        say(f'{n}: 점 {int((r >= 1e-3).sum())}개를 옮겼다, 최대 {r.max():.2f} mm' + (f', 셰이프 키 {len(ks.key_blocks)}개도 같은 만큼' if ks else ''))
        if me.has_custom_normals:
            say(f'주의: {n} 에 사용자 지정 노멀이 있다. 크게 옮긴 자리는 음영이 틀어질 수 있으니 저장한 파일을 렌더로 확인한다.')
    save(J['save'])


def do_add():
    like = obj(J['like']) if J['like'] else None
    for p in meshio.load(J['model'], quiet=True):
        me = bpy.data.meshes.new(p.name)
        me.from_pydata((p.V / J['mm']).tolist(), [], p.faces)
        me.polygons.foreach_set('use_smooth', ~p.flat)
        if len(p.sharp):
            s = {tuple(sorted(e)) for e in p.sharp.tolist()}
            for e in me.edges:
                e.use_edge_sharp = tuple(sorted(e.vertices)) in s
        if p.uv is not None:
            me.uv_layers.new(name='UVMap').data.foreach_set('uv', p.uv.astype('f').ravel())
        if like:
            for m in like.data.materials:
                me.materials.append(m)
        else:
            for m in p.mats:
                me.materials.append(bpy.data.materials.get(m) or bpy.data.materials.new(m) if m else None)
            me.polygons.foreach_set('material_index', p.mat.astype('i'))
        bad = me.validate(verbose=False)
        me.update()
        o = bpy.data.objects.new(p.name, me)
        (like.users_collection[0] if like and like.users_collection else bpy.context.scene.collection).objects.link(o)
        say(f'{o.name}: 점 {len(me.vertices)}, 면 {len(me.polygons)}' + ('  주의: 잘못된 면을 블렌더가 고쳤다' if bad else ''))
    save(J['save'])


{'eval': do_eval, 'put': do_put, 'add': do_add}[J['cmd']]()
