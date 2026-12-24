# 연습용 모델과 시안

| 파일 | 내용 |
|---|---|
| `sailor_dress.blend` | 세일러 원피스. 오브젝트 셋: 원피스, 칼라, 스카프 |
| `sailor_front.jpg` `sailor_side.jpg` | 그 원피스의 시안. 정면과 옆(`-side`) |
| `shoes.blend` | 메리제인 구두 한 켤레. 오브젝트 둘: 구두.L, 구두.R. 베이스 바디의 발에 맞는다(발목을 12° 숙인 상태) |
| `base_body.blend` | 베이스 바디와 뼈대. 손발과 손톱까지, 머리는 없다. 웨이트가 들어 있어 자세를 시험할 수 있다 |

재질과 텍스처는 들어 있지 않다. 명령은 스킬 폴더에서 돌린다. 결과 그림은 `out` 폴더에 모인다.

## 1. 보기
```
python scripts/look.py list  examples/sailor_dress.blend
python scripts/look.py sheet examples/sailor_dress.blend --out out/dress.png
python scripts/look.py sheet examples/sailor_dress.blend --zoom 스카프:1.3 --mats clay,gloss,wire --out out/scarf.png
python scripts/look.py sheet examples/base_body.blend --only "손 .L" --zoom "손 .L" --views side,30,-90 --out out/hand.png
```

## 2. 시안과 맞대기
```
python scripts/design.py auto examples/sailor_front.jpg examples/sailor_dress.blend --view front --save out/views.json
python scripts/design.py auto examples/sailor_side.jpg examples/sailor_dress.blend --view -side --save out/views.json
python scripts/design.py compare out/views.json examples/sailor_dress.blend --out out/compare.png
python scripts/design.py compare out/views.json examples/sailor_dress.blend --view -side --box 100,920,80,150 --out out/scarf_side.png
python scripts/design.py trace out/views.json --view front --color 46549A --box 0,925,130,160 --every 10 --out out/trace.png
```
`scarf_side.png` 를 열면 고칠 것이 보인다. 시안의 스카프 자락은 앞뒤로 깊은데 모델은 종이처럼 납작하다. 정면만 맞춘 결과다. **연습 과제**: `trace` 로 옆선을 뽑고 `cloth` 로 자락을 다시 만든 뒤, `--with` 로 원피스 위에 놓고 비교한다. 방법은 [clothing](../references/clothing.md) 의 "스카프, 리본, 넥타이".

## 3. 고치고 비교하기
종아리를 조금 가늘게:
```python
# out/calf.py
import sys; sys.path.insert(0, 'scripts')
from shape import *
f = Form(load('examples/base_body.blend', ['바디'])[0])
leg = (f.V0[:, 0] > 0) & (f.V0[:, 2] < 450)
k = [1, .97, .95, .975, 1]
f.proportion([120, 150, 225, 272, 292], width=k, depth=k, center=('mid', 'front'), part=leg)
f.measure([124, 180, 226, 270, 290], part=leg)
f.mirror('+').report()
f.save('out/calf.npy')
```
```
python out/calf.py
python scripts/look.py table examples/base_body.blend --verts 바디=out/calf.npy --before examples/base_body.blend --out out/calf_table.png
python scripts/look.py sheet examples/base_body.blend --verts 바디=out/calf.npy --before examples/base_body.blend --zoom 0,10,205,235 --views front,side,150 --mats clay,gloss --out out/calf.png
python scripts/check.py examples/base_body.blend --verts 바디=out/calf.npy --before examples/base_body.blend
```

## 4. 검사
그림은 비교표로 본다. 줄마다 재질을 가로로 견주고, 이상한 줄만 크게 다시 연다.
```
python scripts/look.py table examples/shoes.blend --out out/shoes_table.png
python scripts/look.py table examples/base_body.blend --only "손 .L" --zoom "손 .L@90,30,-90" --out out/hand_table.png
python scripts/look.py table examples/base_body.blend --zoom 45,5,290,120@front,side,back --out out/knee_table.png
python scripts/check.py examples/base_body.blend --mirror
python scripts/check.py examples/shoes.blend
python scripts/look.py sheet examples/shoes.blend --object 구두.L --mirror --views -45/20,front,side --mats gloss,zebra --out out/shoes.png
python scripts/check.py examples/sailor_dress.blend --clash "스카프"
python scripts/look.py table examples/sailor_dress.blend --out out/dress_table.png
```

## 5. 굽힌 자세 (블렌더가 깔려 있을 때)
```
python scripts/bl.py eval examples/base_body.blend --turn "LowerLeg_L=70,0,0" --out out/bend.npz
python scripts/look.py sheet out/bend.npz --zoom 45,20,290,240 --views side,back,-135 --mats clay,gloss --out out/bend.png
```

발목을 12° 숙이면 구두가 맞는다:
```
python scripts/bl.py eval examples/base_body.blend --turn "Foot_L=12,0,0" --out out/foot.npz
python scripts/look.py sheet examples/shoes.blend --object 구두.L --with out/foot.npz --zoom 40,-15,45,150 --views side,-side,-45/20,front --mats parts,clay --out out/fit.png
```
