# model-building-skill

**English** · [한국어](README.ko.md)

A skill for AI coding agents (Claude Code, Codex) that build, reshape and inspect 3D models from concept art. It comes with tools that draw a model file from any angle in any material **without opening Blender**, so an agent can look at its own work before it says it is done.

The instructions and the tools' messages are written in Korean.

![A dress drawn from four angles in several materials](images/sheet.png)

## What it does

- **Look**: `.blend`, `.fbx`, `.glb`, `.obj`, `.stl` and `.ply` drawn from any angle as clay, gloss, zebra, toon, wireframe, curvature and more. Zoom into a part, put before and after side by side, or fold the left side over the right.
- **Read the art**: zoom with a pixel grid, match the scale of the art to the model, overlay the two, and read a part's outline in millimetres from its colour.
- **Shape**: numpy helpers that change proportions without moving landmarks, fill dents by continuing the curvature around them, build lofts, sweeps and cloth, and lift clothing off a body.
- **Check**: topology problems, what changed and what did not, left and right differences, parts that cut through each other.
- **Method**: how to read a design, the order to build in, anatomy for bodies, hands, feet and faces, clothing and shoes, and mistakes that come up often.

| Art and model at the same scale | One side folded over the other finds a 2 mm dent |
|---|---|
| ![Concept art, model and overlay](images/compare.png) | ![Mirrored comparison](images/mirror.png) |

## Install

You need Python 3.9 or later with `numpy` and `Pillow`. [Blender](https://www.blender.org/) is needed only for posing, evaluating modifiers and writing results back to a `.blend`.

```sh
git clone https://github.com/loopix8000/model-building-skill.git "$HOME/.claude/skills/model-building"
```

For Codex, clone into `$HOME/.agents/skills/model-building` instead. To update, run `git pull` in that folder.

Then ask for what you need: *"Inspect shoes.blend"*, *"Make the scarf match this drawing"*, *"Slim the calves a little"*.

## From the command line

```sh
python scripts/look.py sheet model.blend --out sheet.png
python scripts/look.py sheet model.blend --zoom 0,-80,520,90 --mats clay,gloss,zebra --out zoom.png
python scripts/check.py model.blend --mirror
```

The input file is never changed. The tools read what was last saved.

## Samples

[`examples/`](examples/README.md) has a sailor dress with its concept art, a rigged base body and a pair of Mary Janes, with commands to try in order.

## Tested on

Windows 11, Python 3.11, Blender 5.3. `python tests/selftest.py` takes about 15 seconds; add `--blender` to include the Blender commands. macOS and Linux have not been tried.

## Credits

The hands, feet, nails and armature of the base body are based on [SiroinoSotai](https://booth.pm/ja/items/8268676) by Siroino Works, released under CC0.
