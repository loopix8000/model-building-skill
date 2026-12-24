"""블렌더가 꼭 필요한 세 가지만. 창 없이 돌고, 원본 .blend 는 덮어쓰지 않는다.

  python bl.py eval   모델.blend --out 모습.npz [--object 이름…] [--turn "UpperArm_L=0,-60,0"] [--armature 뼈대] [--frame 10]
                      수정자와 자세까지 계산한 모습을 꺼낸다. look.py 가 그대로 연다.
  python bl.py put    사본.blend --verts 바디=바디.npy --save 새파일.blend
                      고친 점 위치만 넣는다. 면, UV, 웨이트, 재질, 셰이프 키의 움직임은 그대로 둔다.
  python bl.py add    사본.blend 새부품.npz --save 새파일.blend [--like 재질을 빌릴 오브젝트]
                      새로 만든 부품을 오브젝트로 넣는다(.npz .obj .glb …).

블렌더는 스스로 찾는다(BLENDER_BIN 으로 지정 가능). 한 번에 하나만, 낮은 우선순위로 돌린다.
"""
import argparse, glob, json, os, shutil, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))


def find_blender(quiet=False):
    if os.environ.get('BLENDER_BIN'):
        return os.environ['BLENDER_BIN']
    pf = [os.environ[k] for k in ('ProgramFiles', 'ProgramFiles(x86)') if os.environ.get(k)]
    c = [g for p in pf for g in glob.glob(os.path.join(p, 'Steam', 'steamapps', 'common', 'Blender', 'blender.exe'))]
    c += sorted((g for p in pf for g in glob.glob(os.path.join(p, 'Blender Foundation', 'Blender *', 'blender.exe'))), reverse=True)
    c += glob.glob('/Applications/Blender*.app/Contents/MacOS/Blender') + glob.glob(os.path.expanduser('~/.steam/steam/steamapps/common/Blender/blender'))
    c += [w for w in [shutil.which('blender')] if w]
    if not c and not quiet:
        sys.exit('블렌더를 찾지 못했다. BLENDER_BIN 에 실행 파일 경로를 넣는다.')
    return c[0] if c else None


class OneAtATime:
    """블렌더를 동시에 여러 개 띄우지 않는다."""
    def __enter__(s):
        s.k = os.path.join(tempfile.gettempdir(), 'model_building_blender.lock')
        while True:
            try:
                os.mkdir(s.k)
                return s
            except FileExistsError:
                if time.time() - os.path.getmtime(s.k) > 900:
                    os.rmdir(s.k)
                time.sleep(.5)

    def __exit__(s, *a):
        os.path.isdir(s.k) and os.rmdir(s.k)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest='cmd', required=True)
    a = s.add_parser('eval'); a.add_argument('blend'); a.add_argument('--out', required=True); a.add_argument('--object', nargs='+', help='없으면 창에서 보이는 것 모두')
    a.add_argument('--turn', nargs='+', default=[], help='뼈=x,y,z : 뼈머리를 중심으로 월드 축으로 돌린다(도). 적은 순서대로'); a.add_argument('--armature', help='없으면 그 오브젝트가 따르는 뼈대'); a.add_argument('--frame', type=int); a.add_argument('--mm', type=float, default=1000.)
    a = s.add_parser('put'); a.add_argument('blend'); a.add_argument('--verts', nargs='+', required=True, help='오브젝트=좌표.npy (mm)'); a.add_argument('--save', required=True); a.add_argument('--mm', type=float, default=1000.)
    a = s.add_parser('add'); a.add_argument('blend'); a.add_argument('model'); a.add_argument('--save', required=True); a.add_argument('--like'); a.add_argument('--mm', type=float, default=1000.)
    o = p.parse_args()
    for f in [o.blend] + ([x.split('=', 1)[1] for x in o.verts] if o.cmd == 'put' else [o.model] if o.cmd == 'add' else []):
        os.path.isfile(f) or sys.exit(f'파일이 없다: {f}')
    if getattr(o, 'save', None):
        if os.path.abspath(o.save) == os.path.abspath(o.blend):
            sys.exit('원본과 같은 이름으로는 저장하지 않는다. 다른 이름을 준다.')
        o.save = os.path.abspath(o.save)
    if o.cmd == 'put':
        o.verts = [f'{x.split("=", 1)[0]}={os.path.abspath(x.split("=", 1)[1])}' for x in o.verts]
    for k in ('blend', 'out', 'model'):
        if getattr(o, k, None):
            setattr(o, k, os.path.abspath(getattr(o, k)))
    with OneAtATime(), tempfile.TemporaryDirectory(prefix='mbuild_', ignore_cleanup_errors=True) as tmp:
        job = os.path.join(tmp, 'job.json')
        json.dump(vars(o), open(job, 'w', encoding='utf-8'), ensure_ascii=False)
        env = dict(os.environ, BLENDER_USER_RESOURCES=tmp, PYTHONIOENCODING='utf-8', PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1')
        cmd = [find_blender(), '-b', '--factory-startup', o.blend, '--python-exit-code', '3', '--python', os.path.join(HERE, 'blender_side.py'), '--', job]
        flag = {'creationflags': 0x4000} if os.name == 'nt' else {'preexec_fn': lambda: os.nice(10)}
        r = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding='utf-8', errors='replace', **flag)
        tail, bad = [], False
        try:
            for line in r.stdout:
                tail = (tail + [line])[-25:]
                bad |= line.startswith('Traceback')
                if line.startswith('· ') or bad:
                    print(line.rstrip().removeprefix('· '), flush=True)
            code = r.wait()
        finally:                                    # 도중에 끊겨도 우리가 띄운 블렌더만 정리
            if r.poll() is None:
                r.kill()
                r.wait()
        if code:
            if not bad and code != 4:               # 4 는 이미 이유를 말하고 멈춘 것
                print(''.join(tail))
            sys.exit(1)


if __name__ == '__main__':
    for q in (sys.stdout, sys.stderr):
        q.reconfigure(encoding='utf-8')
    main()
