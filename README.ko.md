# model-building-skill

[English](README.md) · **한국어**

시안을 보고 3D 모델을 만들고, 고치고, 검사하는 AI 에이전트(Claude Code, Codex)용 스킬입니다. **블렌더를 열지 않고** 모델 파일을 여러 각도와 재질로 바로 그려 주는 도구가 들어 있어, 에이전트가 끝났다고 말하기 전에 자기 결과를 직접 볼 수 있습니다.

![여러 각도와 재질로 뽑은 원피스](images/sheet.png)

## 하는 일

- **보기**: `.blend` `.fbx` `.glb` `.obj` `.stl` `.ply` 를 아무 각도에서나 점토, 광택, 줄무늬, 툰, 와이어, 요철 같은 재질로 그립니다. 부위 확대, 전후 비교, 좌우 뒤집어 비교가 됩니다.
- **비교표 한 장**: 줄은 볼 자리, 칸은 재질입니다. 좌우가 다른 자리, 고쳐서 바뀐 자리, 표면이 튀는 자리를 도구가 스스로 골라 놓습니다.
- **시안 읽기**: 눈금을 깔고 확대하고, 시안과 모델의 배율을 맞춰 겹치고, 부위의 색으로 옆선을 mm 로 뽑습니다.
- **고치고 만들기**: 굴곡의 자리를 지키며 비율 바꾸기, 둘레의 휘어짐을 이어 파임 메우기, 단면 잇기, 천 만들기, 몸에서 옷 띄우기.
- **검사**: 구조 문제, 바뀐 곳과 그대로인 곳, 좌우 차이, 부품끼리 뚫는 자리.
- **방법**: 시안 읽는 법, 만드는 순서, 몸·손·발·얼굴의 해부학, 옷과 신발, 자주 하는 실수.

좌우를 견줘 찾은 2 mm 이하의 흠:

![비교표: 세 자리를 여섯 재질로, 반대쪽과 두 줄씩](images/table.png)

시안과 모델을 같은 배율로:

![시안, 모델, 겹침](images/compare.png)

## 설치

Python 3.9 이상과 `numpy`, `Pillow` 가 필요합니다. [Blender](https://www.blender.org/) 는 자세를 잡거나, 수정자를 계산하거나, 결과를 `.blend` 에 넣을 때만 씁니다.

```sh
git clone https://github.com/loopix8000/model-building-skill.git "$HOME/.claude/skills/model-building"
```

Codex 는 `$HOME/.agents/skills/model-building` 에 받습니다. 새 판은 그 폴더에서 `git pull` 로 받습니다.

그다음 필요한 것을 말하면 됩니다: "신발 검사해줘", "스카프를 이 시안대로 만들어줘", "종아리 살짝 가늘게 해줘".

## 명령줄에서

```sh
python scripts/look.py sheet 모델.blend --out 시트.png
python scripts/look.py table 모델.blend --mirror --out 비교표.png
python scripts/look.py table 모델.blend --zoom 0,-80,520,90@front,45 --out 부위.png
python scripts/check.py 모델.blend
```

읽은 파일은 바꾸지 않습니다. 마지막으로 저장된 상태를 읽습니다.

## 샘플

[`examples/`](examples/README.md) 에 세일러 원피스와 그 시안, 뼈대가 든 베이스 바디, 메리제인 구두가 있습니다. 차례로 돌려 볼 명령도 적어 두었습니다.

## 시험한 환경

Windows 11, Python 3.11, Blender 5.3. `python tests/selftest.py` 는 약 15초 걸리고, `--blender` 를 붙이면 블렌더 명령까지 확인합니다. macOS 와 Linux 에서는 돌려 보지 않았습니다.
