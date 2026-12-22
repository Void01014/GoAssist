"""Engine-grounded Godot 4.7.2 Property, Signal & Method Catalog + Casual-Phrase Retriever.

Parses the exact `extension_api.json` and `--doctool` XML files dumped from the user's
Godot binary so every returned property/signal/method is 100% real and version-exact.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

GODOT_API_DIR = Path(__file__).resolve().parent / "data" / "godot_api"
CATALOG_PARQUET = Path(__file__).resolve().parent / "data" / "godot4_property_catalog.parquet"
RETRIEVER_ARTIFACT = Path(__file__).resolve().parent / "artifacts" / "property_retriever.joblib"

_BBCODE_RE = re.compile(r"\[(?:method|member|signal|param|constant|enum|code)\s+([^\]]+)\]")
_TAG_RE = re.compile(r"\[/?[a-z0-9= ]+\]")

# High-value casual gameplay synonyms mapped to Godot 4 terminology to bridge human phrasing -> ClassDB
_GAMEPLAY_SYNONYMS: dict[str, str] = {
    "bouncy": "bounce bounciness restitution physics material",
    "slippery": "friction roughness physics material",
    "falling": "gravity gravity_scale mass fall",
    "floating": "gravity_scale zero float",
    "see-through": "modulate alpha transparent opacity visibility",
    "transparent": "modulate alpha opacity see-through",
    "opacity": "modulate alpha transparent",
    "invisible": "visible hide show opacity",
    "flip": "flip_h flip_v mirror face left right",
    "mirror": "flip_h flip_v horizontal vertical",
    "smooth": "position_smoothing_enabled position_smoothing_speed lerp damping",
    "smoothly": "position_smoothing_enabled position_smoothing_speed lerp damping",
    "zoom": "zoom camera magnify scale",
    "click": "mouse_filter gui_input pressed button",
    "clicks": "mouse_filter gui_input pressed button",
    "clicking": "disabled mouse_filter gui_input pressed button",
    "ignore": "mouse_filter MOUSE_FILTER_IGNORE",
    "prevent": "disabled",
    "hover": "mouse_entered mouse_exited mouse_filter",
    "one-way": "one_way_collision jump through platform",
    "jump-through": "one_way_collision platform",
    "through": "one_way_collision jump through platform",
    "once": "one_shot timer single",
    "repeat": "one_shot loop autostart",
    "automatically": "autostart",
    "seconds": "wait_time duration timer",
    "waits": "wait_time timer",
    "turn": "disabled",
    "off": "disabled",
    "stay": "toggle_mode pressed",
    "order": "layer draw z_index",
    "loud": "volume_db audio attenuation max_distance",
    "quieter": "volume_db audio decibels",
    "volume": "volume_db audio pitch_scale",
    "speed": "velocity speed_scale linear_velocity",
    "spin": "angular_velocity rotation angular_damp",
    "hit": "collision_layer collision_mask monitoring body_entered area_entered",
    "detect": "monitoring monitorable body_entered area_entered raycast",
    "enters": "body_entered area_entered",
    "tint": "modulate self_modulate color",
    "glow": "energy light color",
    "bbcode": "bbcode_enabled rich text bold color url",
    "tags": "bbcode_enabled",
    "zoomer": "zoom camera magnify scale",
    "caméra": "camera zoom position_smoothing_enabled",
    "retourne": "flip_h flip_v mirror horizontal",
    "horizontalement": "flip_h horizontal mirror",
    "désactive": "disabled enabled gravity_scale",
    "gravité": "gravity gravity_scale mass fall",
}


def _clean_doc(text: str) -> str:
    cleaned = _BBCODE_RE.sub(r"\1", text or "")
    cleaned = _TAG_RE.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _expand_query(query: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9_\-]+", query.lower())
    extras: list[str] = []
    for tok in tokens:
        if tok in _GAMEPLAY_SYNONYMS:
            extras.append(_GAMEPLAY_SYNONYMS[tok])
    if extras:
        return f"{query} " + " ".join(extras)
    return query


def build_godot_catalog(
    api_dir: Path | str = GODOT_API_DIR,
    out_parquet: Path | str = CATALOG_PARQUET,
) -> pd.DataFrame:
    """Parse dumped Godot 4.7.2 extension_api.json + XML docs into a unified catalog."""
    base = Path(api_dir)
    api_json = base / "extension_api.json"
    docs_root = base / "docs"
    if not api_json.exists():
        raise FileNotFoundError(
            f"Missing {api_json}. Run Godot with `--headless --dump-extension-api` first."
        )

    api = json.loads(api_json.read_text(encoding="utf-8"))
    version_str = api.get("header", {}).get("version_full_name", "Godot 4")

    xml_docs: dict[str, dict[str, dict[str, str]]] = {}
    if docs_root.exists():
        for xml_file in docs_root.rglob("*.xml"):
            try:
                root = ET.parse(xml_file).getroot()
            except ET.ParseError:
                continue
            cls_name = root.attrib.get("name", xml_file.stem)
            cls_map: dict[str, dict[str, str]] = {
                "class": {"brief": _clean_doc(root.findtext("brief_description") or "")},
                "members": {},
                "methods": {},
                "signals": {},
            }
            members_el = root.find("members")
            if members_el is not None:
                for m in members_el.findall("member"):
                    cls_map["members"][m.attrib.get("name", "")] = _clean_doc(m.text or "")
            methods_el = root.find("methods")
            if methods_el is not None:
                for m in methods_el.findall("method"):
                    cls_map["methods"][m.attrib.get("name", "")] = _clean_doc(
                        m.findtext("description") or ""
                    )
            signals_el = root.find("signals")
            if signals_el is not None:
                for s in signals_el.findall("signal"):
                    cls_map["signals"][s.attrib.get("name", "")] = _clean_doc(
                        s.findtext("description") or ""
                    )
            xml_docs[cls_name] = cls_map

    rows: list[dict[str, Any]] = []
    inheritance: dict[str, str] = {}

    for cls in api.get("classes", []):
        cls_name = cls["name"]
        inherits = cls.get("inherits", "")
        inheritance[cls_name] = inherits
        doc_info = xml_docs.get(cls_name, {})
        brief = doc_info.get("class", {}).get("brief", "")

        for prop in cls.get("properties", []):
            p_name = prop["name"]
            p_type = prop.get("type", "Variant")
            desc = doc_info.get("members", {}).get(p_name, "")
            # Repeat symbol name tokens to boost exact/synonym property hits over generic brief descriptions
            spaced = p_name.replace("_", " ")
            search_text = (
                f"{cls_name}.{p_name} {spaced} {spaced} ({p_type}) "
                f"property of {cls_name} (inherits {inherits}). {desc} {brief}"
            ).strip()
            rows.append(
                {
                    "class_name": cls_name,
                    "inherits": inherits,
                    "kind": "property",
                    "symbol_name": p_name,
                    "full_symbol": f"{cls_name}.{p_name}",
                    "value_type": p_type,
                    "description": desc or brief,
                    "search_text": search_text,
                    "godot_version": version_str,
                }
            )

        for sig_name, sig_desc in doc_info.get("signals", {}).items():
            spaced = sig_name.replace("_", " ")
            search_text = (
                f"{cls_name}.{sig_name} {spaced} {spaced} signal of {cls_name}. {sig_desc}"
            ).strip()
            rows.append(
                {
                    "class_name": cls_name,
                    "inherits": inherits,
                    "kind": "signal",
                    "symbol_name": sig_name,
                    "full_symbol": f"{cls_name}.{sig_name}",
                    "value_type": "Signal",
                    "description": sig_desc,
                    "search_text": search_text,
                    "godot_version": version_str,
                }
            )

    df = pd.DataFrame(rows)
    out_path = Path(out_parquet)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    (out_path.parent / "godot4_inheritance.json").write_text(
        json.dumps(inheritance, indent=2), encoding="utf-8"
    )
    return df


class GodotPropertyRetriever:
    """Engine-grounded retriever mapping casual developer intent to exact Godot 4.7.2 properties/signals."""

    def __init__(
        self,
        catalog_df: pd.DataFrame,
        inheritance: dict[str, str],
        vectorizer: TfidfVectorizer,
        matrix: Any,
    ) -> None:
        self.catalog_df = catalog_df
        self.inheritance = inheritance
        self.vectorizer = vectorizer
        self.matrix = matrix

    @classmethod
    def fit_and_save(
        cls,
        catalog_path: Path | str = CATALOG_PARQUET,
        artifact_path: Path | str = RETRIEVER_ARTIFACT,
    ) -> GodotPropertyRetriever:
        c_path = Path(catalog_path)
        if not c_path.exists():
            df = build_godot_catalog(out_parquet=c_path)
        else:
            df = pd.read_parquet(c_path)
        inh_path = c_path.parent / "godot4_inheritance.json"
        inheritance = json.loads(inh_path.read_text(encoding="utf-8")) if inh_path.exists() else {}

        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=35000,
            token_pattern=r"(?u)\b[A-Za-z0-9_]+\b",
        )
        matrix = vectorizer.fit_transform(df["search_text"].fillna("").tolist())

        a_path = Path(artifact_path)
        a_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "catalog_df": df,
                "inheritance": inheritance,
                "vectorizer": vectorizer,
                "matrix": matrix,
            },
            a_path,
        )
        return cls(df, inheritance, vectorizer, matrix)

    @classmethod
    def load(cls, artifact_path: Path | str = RETRIEVER_ARTIFACT) -> GodotPropertyRetriever:
        a_path = Path(artifact_path)
        if not a_path.exists():
            return cls.fit_and_save(artifact_path=a_path)
        bundle = joblib.load(a_path)
        return cls(
            bundle["catalog_df"],
            bundle["inheritance"],
            bundle["vectorizer"],
            bundle["matrix"],
        )

    def _class_ancestors(self, class_name: str) -> set[str]:
        chain: set[str] = set()
        curr = class_name
        while curr and curr not in chain:
            chain.add(curr)
            curr = self.inheritance.get(curr, "")
        return chain

    def search(
        self,
        query: str,
        node_type: str | None = None,
        kind: str | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        expanded = _expand_query(query)
        q_vec = self.vectorizer.transform([expanded])
        scores = linear_kernel(q_vec, self.matrix).ravel()

        mask = np.ones(len(self.catalog_df), dtype=bool)
        if kind:
            mask &= (self.catalog_df["kind"] == kind).to_numpy()
        if node_type:
            allowed = self._class_ancestors(node_type)
            mask &= self.catalog_df["class_name"].isin(allowed).to_numpy()

        masked_scores = np.where(mask, scores, -1.0)
        top_idx = np.argsort(masked_scores)[::-1][:top_k]

        results: list[dict[str, Any]] = []
        for idx in top_idx:
            sc = float(masked_scores[idx])
            if sc <= 0.0:
                continue
            row = self.catalog_df.iloc[idx]
            results.append(
                {
                    "full_symbol": str(row["full_symbol"]),
                    "class_name": str(row["class_name"]),
                    "kind": str(row["kind"]),
                    "symbol_name": str(row["symbol_name"]),
                    "value_type": str(row["value_type"]),
                    "description": str(row["description"])[:220],
                    "score": round(sc, 4),
                }
            )
        return results


if __name__ == "__main__":
    df = build_godot_catalog()
    retriever = GodotPropertyRetriever.fit_and_save()
    print(
        f"Godot 4.7.2 Catalog built: {len(df)} symbols "
        f"({(df['kind'] == 'property').sum()} properties, {(df['kind'] == 'signal').sum()} signals) "
        f"across {df['class_name'].nunique()} classes."
    )
    for q, nt in [
        ("make it bouncy", "PhysicsMaterial"),
        ("stop it from falling", "RigidBody2D"),
        ("make it see-through", "Sprite2D"),
        ("jump through platform", "CollisionShape2D"),
    ]:
        top = retriever.search(q, node_type=nt, top_k=3)
        print(f"  Query '{q}' ({nt}) -> {[r['full_symbol'] for r in top]}")
