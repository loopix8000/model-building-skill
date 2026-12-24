---
name: model-building
description: 시안을 보고 3D 모델의 형태를 만들고 고치고 검사하는 방법론과 도구. 시안 확대와 격자 분석, 덩어리부터 만들기, 해부학에 근거한 몸·손·발·얼굴 조형, 옷·신발·머리카락·장식, 부품 잇기, 블렌더 없이 모델 파일(.blend .fbx .glb .obj)을 여러 각도와 매트캡 재질로 바로 뽑아 확대 검사하기까지 다룬다. "모델링 해줘", "시안대로 만들어줘", "신발/옷/머리/소품 만들어줘", "여기 울퉁불퉁해/파였어/튀어나왔어/뭉툭해/뾰족해", "살짝 다듬어줘", "실루엣이 무너져", "비율 맞춰줘", "이어줘", "여러 각도로 보여줘", "매트캡으로 확인", "모델 검사해줘", "전후 비교"처럼 모양 이야기가 나오면 모델링이라는 말이 없어도 먼저 읽는다. Use for building, reshaping, proportion matching and visually inspecting models from concept art, with multi-angle multi-material sheets rendered without Blender. 색과 무늬 그리기, 리토폴로지, 웨이트, UV 작업은 다루지 않는다.
compatibility: Python 3.9+ (numpy, Pillow). Blender 는 넣을 때만 (5.3 에서 시험)
---

# 시안을 보고 모델 만들고 검사하기

세 가지가 핵심이다.

1. **재기 전에 본다.** 시안을 확대해 무엇이 이 디자인을 그렇게 보이게 하는지 말로 적고, 접근을 정한 다음 숫자를 잰다.
2. **한 각도, 한 재질로 판단하지 않는다.** 정면과 옆이 맞아도 사선에서 납작할 수 있고, 점토 재질에서 매끈해도 광택에서 줄이 끊긴다([front_only](images/front_only.png), [same_dent](images/same_dent.png)).
3. **만들고 바로 끝내지 않는다.** 모든 부위를 확대해 직접 본 다음에 완료라고 말한다. 한 장씩 열지 말고 부위와 재질을 한 장에 놓은 **비교표**로 본다([table](images/table.png)). 숫자는 눈으로 고른 것을 확인하는 데 쓴다. 검사를 통과해도 모양이 이상하면 실패다.

경로는 모두 이 폴더 기준이다. 좌표는 mm, Z 가 위, 정면은 -Y, **+X 가 캐릭터의 왼쪽**(블렌더 Right 뷰, `side`)이다.

## 바로 보기 (블렌더 없이 1~2초)

```
python scripts/look.py list  모델.blend [--groups]                               # 이름과 크기, 버텍스 그룹 이름
python scripts/look.py sheet 모델.blend --out 시트.png                            # 재질 5가지 x 방향 5개
python scripts/look.py table 모델.blend --mirror --out 표.png                       # 비교표: 좌우가 다른 자리를 큰 것부터
python scripts/look.py table 모델.blend --out 표.png                                # 비교표: 의심 자리를 스스로 골라
python scripts/look.py table 모델.blend --zoom "손 .L@-90" 40,36,235,110@150,side --out 표.png   # 비교표: 볼 자리@방향
python scripts/look.py table 새.blend --before 이전.blend --out 표.png                # 비교표: 바뀐 자리마다 이전과 지금
python scripts/look.py sheet 모델.blend --zoom "손 .L" --only "손 .L" --out 손.png   # 부위만 떼어 확대
python scripts/look.py sheet 새.blend --before 이전.blend --zoom 45,0,80,75 --out 전후.png
python scripts/look.py sheet 모델.blend --mirror --zoom … --out 좌우.png            # 반대쪽을 뒤집어 나란히
python scripts/look.py sheet 모델.blend --try 바디=a.npy 바디=b.npy --zoom … --out 후보.png   # 후보 견주기
python scripts/check.py 모델.blend --mirror                                      # 좌우가 다른 자리를 큰 것부터
python scripts/look.py tour  모델.blend --object 구두.L --out 폴더                 # 모든 면을 칸으로 나눠 빠짐없이
```
`.blend .fbx .glb .obj .stl .ply .npz` 를 바로 읽는다. 파일을 바꾸지 않으므로 사용자가 블렌더로 열어 둔 파일도 안전하게 본다. 단, **저장된 상태**를 읽는다. 창에서만 고치고 저장하지 않은 것은 보이지 않는다.

## 순서

작은 수정이면 필요한 것만 한다. 그래도 **1, 5, 6** 은 빼지 않는다.

**1. 지금 상태 보기.** `look.py sheet` 로 전체 한 장, 손댈 부위들은 `look.py table` 한 장. 고칠 것이면 이것이 "이전"이 된다. 사용자가 손으로 고친 부분이 있으면 그 최신 저장본이 기준이다. 문제가 모양인지, 노멀인지, 텍스처인지, 재질인지 먼저 가른다: 비교표의 어느 칸에서도 안 보이는데 사용자의 화면에는 보이면 모양 문제가 아니다. 얕은 파임은 `clay` 에서 거의 안 보이므로 점토만 보고 정하지 않는다.

**2. 시안 읽기.** [references/read-design.md](references/read-design.md)
```
python scripts/design.py zoom 시안.png --box 640,2050,1100,2320 --out 확대.png       # 원본 픽셀 눈금
python scripts/design.py auto 시안.png 모델.blend --view front --save views.json    # 배율 맞추기 (안 되면 fit)
```
부위마다 확대해 적는다: 무엇 / 단면 모양 / 어디서 굵고 어디서 가는가 / 무엇에 붙는가 / 다른 부위와의 비율 / 몇 번 시안에 보이나. 시안끼리 어긋나면 어느 장을 따를지 정한다.

**3. 접근 정하기.** 아래 표. 새로 만드는 일인지, 있는 것을 고치는 일인지, 무엇은 그대로 둘지를 먼저 한 문장으로 적는다.

**4. 만들거나 고치기.** 큰 덩어리 → 중간 형태 → 작은 것. 앞 단계가 모든 각도에서 맞기 전에 다음으로 가지 않는다. 새로 만들기는 [building](references/building.md), 고치기는 [editing](references/editing.md). numpy 로 고치면 파일에 넣기 전에 바로 본다:
```
python scripts/look.py sheet 모델.blend --verts 바디=바디.npy --before 모델.blend --zoom … --out 시험.png
```

**5. 같은 각도로 시안과 맞대기.**
```
python scripts/design.py compare views.json 모델.blend --out 맞대기.png [--view front --box 가로,세로,폭]   # 시안 | 모델 | 겹침
python scripts/design.py trace   views.json --view front --color 46549A --out 잰곳.png              # 그 색 부위의 양 끝을 높이마다 mm 로
python scripts/design.py profile views.json 모델.blend --view front --out 폭.png              # 높이마다 폭 차이
```
전체 한 번, 부위마다 확대해서 한 번. 다른 점을 큰 것부터 적고 4로 돌아간다. 두 번 고쳐도 나아지지 않으면 값을 더 만지지 말고 방법을 바꾼다.

**6. 검사.** [references/inspection.md](references/inspection.md)
전체 한 장 → 비교표 `--mirror` → 비교표(의심 자리) → 비교표(손댄 부위) → `check.py` 로 구조 → 새로 만든 것이면 `tour` 로 빠짐없이. 표에서 이상한 줄만 `sheet --zoom` 으로 크게 다시 본다. 뽑은 표는 **모두 열어 본다.** 만들기만 하고 열지 않은 것은 검사한 것이 아니다. 관절이 있는 부위는 굽힌 자세도 본다(`bl.py eval --turn`).

**7. 넘기기.** 사용자의 파일에 넣으라는 말이 있을 때만 넣는다. 넣기 전후로 `check.py --before` 를 돌려 말하지 않은 곳이 바뀌지 않았는지 확인한다. 보고에는 바꾼 것, 바꾸지 않은 것, 확인하지 못한 것을 나눠 적는다.

## "검사만 해줘"라고 하면

고치지 않는다. [references/inspection.md](references/inspection.md) 의 차례를 1부터 8까지 돌고(시안이 없으면 8은 뺀다) 목록만 낸다. 옷에 가린 몸은 `--object` 로 따로 떼어 본다. 목록은 심한 것부터: 부품과 왼쪽·오른쪽 / 자리(mm) / 무엇이 이상한가 / 어느 각도와 재질에서 보였나 / 얼마나 확실한가 / 일부러 한 것일 수 있나. 끝에 보지 못한 것을 적는다.

## 접근 고르기

| 하려는 일 | 방법 | 피할 것 |
|---|---|---|
| 몸에 딱 붙는 옷 | 몸의 면을 골라 띄운다 `shell` → 끝선 다듬기 | 원통을 만들어 몸에 끼우기 |
| 신발, 통, 병처럼 단면이 이어지는 것 | 단면을 줄 세워 잇는다 `loft` | 상자에서 깎기 |
| 끈, 머리카락, 파이프 | 길을 따라 단면을 민다 `sweep` | 면을 하나씩 뽑기 |
| 스카프 자락, 리본, 띠 | 시안에서 양 옆선을 뽑아(`design.py trace`) 그 사이를 휜 격자로 채운다 `cloth` | 납작한 끈으로 밀기(옆에서 종이처럼 보인다) |
| 치마 | 단면 `loft` + 주름은 단면의 물결로 | 물리 시뮬레이션 결과를 그대로 쓰기 |
| 단단한 소품 | 큰 덩어리 → 모서리 다듬기 → 작은 부품은 따로 | 처음부터 작은 것 파기 |
| 몸통, 팔다리, 손가락의 굵기 | 높이마다 단면의 폭·두께 비율 `proportion` | 노멀로 부풀리기([balloon](images/balloon.png)), 점을 옷 쪽으로 밀기 |
| 파임, 튐 | 둘레의 휘어짐을 이어 메운다 `heal` | 이웃 평균으로 문지르기(볼록한 곳이 깎인다) |
| 줄 간격이 울퉁불퉁 | 표면을 따라서만 옮긴다 `slide` | 노멀 방향으로 고르기(근육과 뼈 굴곡이 사라진다) |
| 두 부품 잇기 | 모양이 분명한 쪽은 두고 **상대 점을 옮겨** 맞춘다 | 끈이나 테두리를 휘어서 맞추기 |

## 몸을 만질 때

뼈가 닿는 곳, 근육이 시작하고 끝나는 곳을 먼저 말할 수 있어야 한다. 부위별 표는 [references/anatomy.md](references/anatomy.md), 얼굴과 머리카락은 [references/face-hair.md](references/face-hair.md), 옷과 신발은 [references/clothing.md](references/clothing.md). 양식화한 캐릭터는 뼈를 **드러내지 않되 자리는 지킨다.** 시안이 일부러 과장한 것(가는 손가락, 구부러진 새끼발가락)은 해부학에 맞춘다고 고치지 않는다.

## 판단 기준

- 사용자의 "살짝"은 정말 조금이다. mm 가 아니라 그 부위 크기에 견줘 정한다. 종아리 폭이면 3~5%, 손끝이면 한쪽 0.3 mm 쯤에서 시작해 후보 셋을 보고 고른다. 반대쪽으로 지나치지 않는다. "뾰족하다"를 고치다 뭉툭해지는 일이 가장 흔하다.
- 말한 부위만 바꾼다. 옆에 이상한 것이 보이면 고치지 말고 말한다.
- 고친 것이 원래보다 낫지 않으면 넣지 않는다. 하이폴이나 참고 모델이 늘 정답은 아니다.
- 비교의 "이전"은 처음 손대기 전 상태다. 방금 전 시험본과 비교하면 조금씩 멀어진 것을 놓친다.
- 요청한 단계까지만 한다. 웨이트, UV, 텍스처가 따라 바뀌어야 하면 말해 준다.

## 도구

| 파일 | 하는 일 |
|---|---|
| `look.py` | 비교표, 여러 각도·재질·확대·전후 그림 |
| `design.py` | 시안 확대, 배율, 맞대기, 폭 표, 색으로 옆선 뽑기 |
| `shape.py` | 만들고 고치는 numpy 함수 |
| `check.py` | 구조 검사, 좌우 비교, 바뀐 범위, 부품 뚫림 |
| `bl.py` | 블렌더로 자세·수정자 계산(`eval`), 점 위치 넣기(`put`), 부품 넣기(`add`) |
| `meshio.py` | 파일 읽기와 쓰기 |

옵션, 함수, 안 될 때: [references/tools.md](references/tools.md). 자주 하는 실수와 통한 방법: [references/cases.md](references/cases.md). 고친 뒤에는 `python tests/selftest.py` (약 15초).

연습할 모델과 시안: [examples/README.md](examples/README.md). 처음이면 거기 적힌 명령을 차례로 돌려 본다.

## 지킬 것

- 원본 .blend 를 덮어쓰지 않는다. `bl.py` 는 다른 이름으로만 저장한다. 사용자가 열어 둔 파일에 넣어야 하면 저장 여부를 먼저 확인한다.
- 사용자가 띄운 블렌더를 끄지 않는다. 블렌더는 한 번에 하나만 돌린다.
- 점 번호가 바뀌는 일(지우기, 나누기, 합치기)은 웨이트, UV, 셰이프 키까지 망가뜨릴 수 있다. 위치만 옮겨서 되는지 먼저 본다.
