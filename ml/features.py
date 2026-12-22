"""Reusable domain feature extractor + TF-IDF feature pipeline for Godot 4 prompts."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES: list[str] = [
    "char_len",
    "word_count",
    "has_question_mark",
    "has_error_kw",
    "has_gd3_kw",
    "has_physics_kw",
    "has_signal_ui_kw",
    "has_node_creation_kw",
    "has_arch_kw",
    "has_french_kw",
    "has_code_snippet",
]

_ERROR_RE = re.compile(
    r"\b(error|bug|fix|crash|null|nil|invalid|traceback|exception|corrig|erreur|marche pas|ne fonctionne|broken|warning)\b",
    re.I,
)
_GD3_RE = re.compile(
    r"\b(yield|kinematicbody2d|kinematicbody3d|spatial|export var|onready var|\.instance\(|os\.window_size)\b",
    re.I,
)
_PHYSICS_RE = re.compile(
    r"\b(velocity|move_and_slide|characterbody|rigidbody|gravity|jump|dash|wasd|zqsd|movement|déplacement|saut|vitesse|physics|collision|raycast)\b",
    re.I,
)
_SIGNAL_UI_RE = re.compile(
    r"\b(signal|connect|button|hud|label|richtextlabel|canvaslayer|ui|menu|healthbar|score|progressbar|bouton|interface|emit)\b",
    re.I,
)
_NODE_CREATE_RE = re.compile(
    r"\b(create|add|spawn|instantiate|attach|node|scene|scène|créer|ajoute|sprite2d|camera2d|timer|area2d|collisionshape2d|tilemap)\b",
    re.I,
)
_ARCH_RE = re.compile(
    r"\b(why|how should|best practice|pattern|architecture|difference|différence|compare|versus|vs|singleton|autoload|state machine|pourquoi|quelle est|comment structurer)\b",
    re.I,
)
_FRENCH_RE = re.compile(
    r"\b(créer|ajoute|avec|pour|comment|pourquoi|erreur|corrig|déplacement|bouton|scène|noeud|nœud|script|mon|une)\b",
    re.I,
)


def extract_domain_feature_dict(text: str) -> dict[str, float]:
    """Compute numeric structural/domain features from a single prompt (also used by Evidently AI)."""
    cleaned = text or ""
    return {
        "char_len": float(len(cleaned)),
        "word_count": float(len(cleaned.split())),
        "has_question_mark": 1.0 if "?" in cleaned else 0.0,
        "has_error_kw": 1.0 if _ERROR_RE.search(cleaned) else 0.0,
        "has_gd3_kw": 1.0 if _GD3_RE.search(cleaned) else 0.0,
        "has_physics_kw": 1.0 if _PHYSICS_RE.search(cleaned) else 0.0,
        "has_signal_ui_kw": 1.0 if _SIGNAL_UI_RE.search(cleaned) else 0.0,
        "has_node_creation_kw": 1.0 if _NODE_CREATE_RE.search(cleaned) else 0.0,
        "has_arch_kw": 1.0 if _ARCH_RE.search(cleaned) else 0.0,
        "has_french_kw": 1.0 if _FRENCH_RE.search(cleaned) else 0.0,
        "has_code_snippet": 1.0 if any(tok in cleaned for tok in ("func ", "var ", "@export", "extends ", "()")) else 0.0,
    }


class DomainFeatureExtractor(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer converting prompts into a dense numeric domain feature matrix."""

    def fit(self, X: Any, y: Any = None) -> DomainFeatureExtractor:
        return self

    def transform(self, X: Any) -> np.ndarray:
        rows = []
        for item in X:
            feats = extract_domain_feature_dict(str(item))
            rows.append([feats[name] for name in FEATURE_NAMES])
        return np.asarray(rows, dtype=np.float64)


def build_feature_pipeline() -> FeatureUnion:
    """Combine word TF-IDF, char_wb TF-IDF, and Godot 4 domain structural features."""
    return FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=4000,
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_features=4000,
                    sublinear_tf=True,
                ),
            ),
            (
                "domain_features",
                Pipeline([("extract", DomainFeatureExtractor()), ("scale", StandardScaler())]),
            ),
        ]
    )
