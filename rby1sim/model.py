"""Load the RB-Y1 MuJoCo model shipped in rby1-sdk (Apache-2.0) and add a task scene.

MuJoCo 4 refuses a file that is <include>d twice, and the RB-Y1 files include the wheel and finger
geoms once per side, so the includes are flattened in Python first.
"""
from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco

SDK_ENV = "RBY1_SDK"


def sdk_model_dir(variant: str = "rby1a") -> Path:
    root = os.environ.get(SDK_ENV)
    if not root:
        raise RuntimeError(f"set {SDK_ENV} to a clone of https://github.com/RainbowRobotics/rby1-sdk")
    d = Path(root) / "models" / variant / "mujoco"
    if not d.is_dir():
        raise FileNotFoundError(d)
    return d


def _flatten(path: Path) -> ET.Element:
    root = ET.parse(path).getroot()
    _expand(root, path.parent)
    return root


def _expand(el: ET.Element, base: Path) -> None:
    i = 0
    while i < len(el):
        ch = el[i]
        if ch.tag == "include":
            inc = base / ch.get("file")
            sub = ET.parse(inc).getroot()
            for a in sub.iter():  # asset files are named relative to the file that declares them
                if a.tag in ("mesh", "texture", "hfield") and a.get("file") and not os.path.isabs(a.get("file")):
                    a.set("file", str((inc.parent / a.get("file")).resolve()))
            _expand(sub, base)  # MuJoCo resolves nested includes relative to the top file's dir
            el.remove(ch)
            for j, s in enumerate(list(sub)):
                el.insert(i + j, s)
            i += len(sub)
        else:
            _expand(ch, base)
            i += 1


def build_xml(scene_xml: str, variant: str = "rby1a", top: str = "model_act.xml") -> str:
    d = sdk_model_dir(variant)
    root = _flatten(d / top)
    scene = ET.fromstring(f"<mujoco>{scene_xml}</mujoco>")
    for sec in scene:
        root.append(sec)
    return ET.tostring(root, encoding="unicode")


def load(scene_xml: str = "", **kw) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(build_xml(scene_xml, **kw))
