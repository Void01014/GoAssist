"""Read-only Godot 4 `.tscn` Scene Parser (converts real scenes to GoAssist JSON contract).

GoAssist strictly forbids LLMs from editing raw `.tscn` text. Instead, this parser reads
real permissive Godot 4 (`format=3` / `format=4`) `.tscn` files into:
- nested `scene_tree` JSON (matching `get_scene_tree`)
- atomic `create_nodes` (`NodeSpec`-compatible)
- atomic `connect_signals` (`SignalSpec`-compatible)
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

DEMO_PROJECTS_DIR = Path(r"c:\Users\ycode\Desktop\Youcode\godot-demo-projects")
CORPUS_REPOS_DIR = Path(__file__).resolve().parent / "data" / "corpus" / "repos"
REPO_SPLIT_PATH = Path(__file__).resolve().parent / "data" / "curriculum" / "repo_split.json"

_HEADER_RE = re.compile(r"^\[gd_scene\b([^\]]*)\]", re.M)
_FORMAT_RE = re.compile(r"\bformat\s*=\s*(\d+)")
_SECTION_RE = re.compile(r"^\[([a-z_]+)\b([^\]]*)\]\s*$", re.M)
_ATTR_RE = re.compile(r'([a-z_]+)\s*=\s*"([^"]*)"')
_PROP_LINE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_/]*)\s*=\s*(.+)$")
_VEC2_RE = re.compile(r"^Vector2\(\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\)$")
_VEC3_RE = re.compile(r"^Vector3\(\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*\)$")
_COLOR_RE = re.compile(
    r"^Color\(\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)\s*,\s*([-+0-9.eE]+)(?:\s*,\s*([-+0-9.eE]+))?\s*\)$"
)
_EXT_REF_RE = re.compile(r'^ExtResource\(\s*"([^"]+)"\s*\)$')
_SUB_REF_RE = re.compile(r'^SubResource\(\s*"([^"]+)"\s*\)$')
_NUM_RE = re.compile(r"^[-+]?\d+(?:\.\d+)?$")

_SKIP_PROPS = {"script", "unique_id", "metadata/_edit_group_", "metadata/_edit_lock_", "sprite_frames"}
_ALLOWED_SHAPE_TYPES = {"CircleShape2D", "RectangleShape2D", "CapsuleShape2D"}
_SKIP_DIRS = {".git", ".godot", "node_modules", "__pycache__"}


def _parse_scalar(raw: str, ext_map: dict[str, str], sub_map: dict[str, dict[str, Any]]) -> Any:
    val = raw.strip()
    if val == "true":
        return True
    if val == "false":
        return False
    if val.startswith('"') and val.endswith('"') and len(val) >= 2:
        return val[1:-1]
    if _NUM_RE.match(val):
        return float(val) if "." in val else int(val)
    m = _VEC2_RE.match(val)
    if m:
        return {"type": "Vector2", "x": round(float(m.group(1)), 3), "y": round(float(m.group(2)), 3)}
    m = _VEC3_RE.match(val)
    if m:
        return {
            "type": "Vector3",
            "x": round(float(m.group(1)), 3),
            "y": round(float(m.group(2)), 3),
            "z": round(float(m.group(3)), 3),
        }
    m = _COLOR_RE.match(val)
    if m:
        return {
            "type": "Color",
            "r": round(float(m.group(1)), 3),
            "g": round(float(m.group(2)), 3),
            "b": round(float(m.group(3)), 3),
            "a": round(float(m.group(4)) if m.group(4) is not None else 1.0, 3),
        }
    m = _EXT_REF_RE.match(val)
    if m:
        ext_path = ext_map.get(m.group(1), "")
        if ext_path.startswith("res://") and ext_path.lower().endswith((".png", ".svg", ".webp", ".jpg", ".ogg", ".wav")):
            return ext_path
        return None
    m = _SUB_REF_RE.match(val)
    if m and m.group(1) in sub_map:
        return sub_map[m.group(1)]
    return None


def parse_tscn_text(text: str, source_path: str = "") -> dict[str, Any] | None:
    """Parse a Godot 4 `format=3+` `.tscn` string into SceneTree + atomic MCP specs."""
    hm = _HEADER_RE.search(text)
    if not hm:
        return None
    fm = _FORMAT_RE.search(hm.group(1))
    if not fm or int(fm.group(1)) < 3:
        return None

    sections = list(_SECTION_RE.finditer(text))
    ext_map: dict[str, str] = {}
    sub_map: dict[str, dict[str, Any]] = {}
    raw_nodes: list[dict[str, Any]] = []
    connections: list[dict[str, str]] = []

    for i, sec in enumerate(sections):
        sec_type = sec.group(1)
        attrs = dict(_ATTR_RE.findall(sec.group(2)))
        body_start = sec.end()
        body_end = sections[i + 1].start() if i + 1 < len(sections) else len(text)
        body = text[body_start:body_end].strip()

        if sec_type == "ext_resource":
            rid = attrs.get("id", "")
            rpath = attrs.get("path", "")
            if rid and rpath:
                ext_map[rid] = rpath
        elif sec_type == "sub_resource":
            sid = attrs.get("id", "")
            stype = attrs.get("type", "")
            if sid and stype in _ALLOWED_SHAPE_TYPES:
                shape_dict: dict[str, Any] = {"type": stype}
                for line in body.splitlines():
                    pm = _PROP_LINE_RE.match(line.strip())
                    if not pm:
                        continue
                    pkey, pval = pm.group(1), pm.group(2)
                    if pkey in ("radius", "height") and _NUM_RE.match(pval.strip()):
                        shape_dict[pkey] = round(float(pval.strip()), 3)
                    elif pkey == "size":
                        vm = _VEC2_RE.match(pval.strip())
                        if vm:
                            shape_dict["size"] = {"x": round(float(vm.group(1)), 3), "y": round(float(vm.group(2)), 3)}
                sub_map[sid] = shape_dict
        elif sec_type == "node":
            name = attrs.get("name", "").strip()
            ntype = attrs.get("type", "").strip()
            parent = attrs.get("parent", "")
            if not name:
                continue
            if not ntype:
                # Instanced PackedScene without explicit class type
                if "instance" in attrs:
                    ntype = "Node2D"
                else:
                    continue
            props: dict[str, Any] = {}
            for line in body.splitlines():
                pm = _PROP_LINE_RE.match(line.strip())
                if not pm:
                    continue
                pkey, pval = pm.group(1), pm.group(2)
                if pkey in _SKIP_PROPS or "/" in pkey:
                    continue
                parsed = _parse_scalar(pval, ext_map, sub_map)
                if parsed is not None:
                    props[pkey] = parsed
                if len(props) >= 5:
                    break
            raw_nodes.append(
                {
                    "name": name,
                    "type": ntype,
                    "parent": parent,
                    "properties": props,
                }
            )
        elif sec_type == "connection":
            sig = attrs.get("signal", "").strip()
            src = attrs.get("from", "").strip()
            tgt = attrs.get("to", "").strip()
            method = attrs.get("method", "").strip()
            if sig and src and tgt and method:
                connections.append(
                    {
                        "source_path": src,
                        "signal_name": sig,
                        "target_path": tgt,
                        "method_name": method,
                    }
                )

    if not raw_nodes:
        return None

    # Build nested SceneTree + flat node paths + create_nodes specs
    nodes_by_path: dict[str, dict[str, Any]] = {}
    flat_nodes: list[dict[str, Any]] = []
    create_nodes: list[dict[str, Any]] = []
    root_tree: dict[str, Any] | None = None

    for idx, n in enumerate(raw_nodes):
        parent = n["parent"]
        if idx == 0 or parent == "":
            node_path = "."
        elif parent == ".":
            node_path = n["name"]
        else:
            node_path = f"{parent}/{n['name']}"

        tree_entry: dict[str, Any] = {
            "name": n["name"],
            "type": n["type"],
            "path": node_path,
            "children": [],
        }
        nodes_by_path[node_path] = tree_entry
        flat_nodes.append({"name": n["name"], "type": n["type"], "path": node_path, "properties": n["properties"]})

        if idx == 0 or root_tree is None:
            root_tree = tree_entry
        else:
            parent_entry = nodes_by_path.get(parent) or root_tree
            parent_entry["children"].append(tree_entry)
            create_nodes.append(
                {
                    "parent_path": parent if parent else ".",
                    "node_type": n["type"],
                    "node_name": n["name"],
                    "properties": n["properties"],
                }
            )

    if root_tree is None:
        return None

    # Keep only valid connections whose source & target exist in parsed nodes
    valid_paths = set(nodes_by_path.keys())
    clean_conns = [c for c in connections if c["source_path"] in valid_paths and c["target_path"] in valid_paths]

    return {
        "source_path": source_path,
        "scene_tree": root_tree,
        "flat_nodes": flat_nodes,
        "create_nodes": create_nodes,
        "connect_signals": clean_conns,
        "node_count": len(flat_nodes),
    }


def _walk_tscn_files(root: Path, max_files: int = 600) -> list[Path]:
    if not root.is_dir():
        return []
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for fname in filenames:
            if fname.lower().endswith(".tscn"):
                found.append(Path(dirpath) / fname)
                if len(found) >= max_files:
                    return found
    return found


def collect_real_godot4_scenes(
    demo_dir: Path = DEMO_PROJECTS_DIR,
    repos_dir: Path = CORPUS_REPOS_DIR,
    repo_split_path: Path = REPO_SPLIT_PATH,
    min_nodes: int = 3,
    max_nodes: int = 25,
    max_scenes_per_split: int = 220,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fast `os.walk` extraction of real Godot 4 `.tscn` scenes respecting repo_split.json.

    Official `godot-demo-projects` scenes are strictly placed in `train` only.
    """
    val_repos: set[str] = set()
    if repo_split_path.is_file():
        split_data = json.loads(repo_split_path.read_text(encoding="utf-8"))
        val_repos = set(split_data.get("val_repos", []))

    train_scenes: list[dict[str, Any]] = []
    val_scenes: list[dict[str, Any]] = []

    # 1. Official Godot demo projects (TRAIN ONLY)
    for tscn_path in _walk_tscn_files(demo_dir, max_files=450):
        if len(train_scenes) >= max_scenes_per_split:
            break
        try:
            text = tscn_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        parsed = parse_tscn_text(text, source_path=f"godot-demo-projects/{tscn_path.name}")
        if parsed and min_nodes <= parsed["node_count"] <= max_nodes:
            parsed["repo"] = "godot-demo-projects"
            train_scenes.append(parsed)

    # 2. Cloned permissive corpus repos (strictly partitioned by repo_split.json)
    for tscn_path in _walk_tscn_files(repos_dir, max_files=400):
        try:
            rel = tscn_path.relative_to(repos_dir)
            repo_name = rel.parts[0] if rel.parts else "unknown"
            text = tscn_path.read_text(encoding="utf-8", errors="ignore")
        except (OSError, ValueError):
            continue
        parsed = parse_tscn_text(text, source_path=str(rel).replace("\\", "/"))
        if not parsed or not (min_nodes <= parsed["node_count"] <= max_nodes):
            continue
        parsed["repo"] = repo_name
        if repo_name in val_repos:
            if len(val_scenes) < max_scenes_per_split:
                val_scenes.append(parsed)
        else:
            if len(train_scenes) < max_scenes_per_split:
                train_scenes.append(parsed)

    return train_scenes, val_scenes
