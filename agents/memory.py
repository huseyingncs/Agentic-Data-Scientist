import json
import math
import os
from datetime import datetime, UTC
from typing import Any, Dict, List, Optional


def now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class JSONMemory:
    """
    JSON-backed memory with regime-aware similarity retrieval.
    Backward-compatible with older tests that expect legacy meta-feature keys.
    """

    def __init__(self, path: str = "agent_memory.json"):
        self.path = path
        self.data: Dict[str, Any] = self._load()

    def _default_payload(self) -> Dict[str, Any]:
        return {
            "datasets": {},
            "notes": [],
            "updated_at": now_iso(),
        }

    def _load(self) -> Dict[str, Any]:
        if not os.path.exists(self.path):
            data = self._default_payload()
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            return data

        with open(self.path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            data = self._default_payload()

        data.setdefault("datasets", {})
        data.setdefault("notes", [])
        data.setdefault("updated_at", now_iso())
        return data

    def _save(self) -> None:
        self.data["updated_at"] = now_iso()
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)

    def get_dataset_record(self, fingerprint: str) -> Optional[Dict[str, Any]]:
        return self.data.get("datasets", {}).get(fingerprint)

    def upsert_dataset_record(self, fingerprint: str, record: Dict[str, Any]) -> None:
        datasets = self.data.setdefault("datasets", {})
        old_record = datasets.get(fingerprint, {})

        merged = dict(old_record)
        merged.update(record)
        merged["fingerprint"] = fingerprint
        merged["last_seen"] = record.get("last_seen", now_iso())

        datasets[fingerprint] = merged
        self._save()

    def add_note(self, note: str) -> None:
        notes = self.data.setdefault("notes", [])
        notes.append(
            {
                "timestamp": now_iso(),
                "msg": note,
                "note": note,
            }
        )
        self._save()

    def _imbalance_bucket(self, ratio: float) -> float:
        ratio = float(ratio or 1.0)
        if ratio < 1.5:
            return 0.0
        if ratio < 3.0:
            return 1.0
        if ratio < 8.0:
            return 2.0
        return 3.0

    def _size_regime(self, rows: float) -> float:
        rows = float(rows or 0.0)
        if rows < 200:
            return 0.0
        if rows < 2000:
            return 1.0
        if rows < 20000:
            return 2.0
        return 3.0

    def _feature_modality_ratio(self, num_val: float, cat_val: float) -> float:
        total = num_val + cat_val
        if total <= 0:
            return 0.0
        return float(num_val / total)

    def build_meta_feature_vector(self, profile: Dict[str, Any]) -> Dict[str, float]:
        shape = profile.get("shape", {}) or {}

        rows = float(shape.get("rows", 0) or 0)
        cols = float(shape.get("cols", 0) or 0)
        n_numeric = float(profile.get("n_numeric", 0) or 0)
        n_categorical = float(profile.get("n_categorical", 0) or 0)
        n_classes = float(profile.get("n_classes", 0) or 0)
        total_missing_pct = float(profile.get("total_missing_pct", 0.0) or 0.0)
        imbalance_ratio = float(profile.get("imbalance_ratio", 1.0) or 1.0)
        estimated_ohe_dim = float(profile.get("estimated_ohe_dim", 0) or 0)
        n_high_card = float(profile.get("n_high_cardinality_categoricals", 0) or 0)
        n_constant_cols = float(profile.get("n_constant_columns", 0) or 0)
        is_classification = 1.0 if bool(profile.get("is_classification", True)) else 0.0

        numeric_ratio = self._feature_modality_ratio(n_numeric, n_categorical)

        return {
            # legacy keys expected by tests
            "rows_log": float(math.log1p(rows)),
            "cols_log": float(math.log1p(cols)),
            "n_numeric": n_numeric,
            "n_categorical": n_categorical,
            "n_classes": n_classes,
            "total_missing_pct": total_missing_pct,
            "imbalance_ratio": imbalance_ratio,
            "estimated_ohe_log": float(math.log1p(estimated_ohe_dim)),

            # new regime-aware keys
            "is_classification": is_classification,
            "size_regime": self._size_regime(rows),
            "n_numeric_ratio": numeric_ratio,
            "n_categorical_ratio": 1.0 - numeric_ratio,
            "imbalance_bucket": self._imbalance_bucket(imbalance_ratio),
            "imbalance_ratio_capped": float(min(imbalance_ratio, 20.0)),
            "n_high_cardinality_categoricals": n_high_card,
            "n_constant_columns": n_constant_cols,
        }

    def _vector_dict_to_list(self, vec: Dict[str, float]) -> List[float]:
        ordered_keys = [
            "rows_log",
            "cols_log",
            "n_numeric",
            "n_categorical",
            "n_classes",
            "total_missing_pct",
            "imbalance_ratio",
            "estimated_ohe_log",
            "is_classification",
            "size_regime",
            "n_numeric_ratio",
            "n_categorical_ratio",
            "imbalance_bucket",
            "imbalance_ratio_capped",
            "n_high_cardinality_categoricals",
            "n_constant_columns",
        ]
        return [float(vec.get(k, 0.0) or 0.0) for k in ordered_keys]

    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0

        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(y * y for y in b))

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return float(dot / (norm_a * norm_b))

    def _euclidean_distance(self, a: List[float], b: List[float]) -> float:
        if not a or not b or len(a) != len(b):
            return float("inf")
        return float(math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))))

    def _passes_regime_filters(
        self,
        current_profile: Dict[str, Any],
        record: Dict[str, Any],
    ) -> bool:
        cur_shape = current_profile.get("shape", {}) or {}
        rec_shape = record.get("shape", {}) or {}

        cur_rows = float(cur_shape.get("rows", 0) or 0)
        rec_rows = float(rec_shape.get("rows", 0) or 0)

        cur_is_clf = bool(current_profile.get("is_classification", True))
        rec_is_clf = bool(record.get("is_classification", True))
        if cur_is_clf != rec_is_clf:
            return False

        cur_n_classes = int(current_profile.get("n_classes", 0) or 0)
        rec_n_classes = int(record.get("n_classes", 0) or 0)
        if cur_is_clf and cur_n_classes > 0 and rec_n_classes > 0 and cur_n_classes != rec_n_classes:
            return False

        if cur_rows > 0 and rec_rows > 0:
            size_ratio = max(cur_rows, rec_rows) / max(1.0, min(cur_rows, rec_rows))
            if size_ratio > 50.0:
                return False

        cur_imb = float(current_profile.get("imbalance_ratio", 1.0) or 1.0)
        rec_imb = float(record.get("imbalance_ratio", 1.0) or 1.0)

        cur_bucket = self._imbalance_bucket(cur_imb)
        rec_bucket = self._imbalance_bucket(rec_imb)

        if abs(cur_bucket - rec_bucket) > 2.0:
            return False

        cur_num = float(current_profile.get("n_numeric", 0) or 0)
        cur_cat = float(current_profile.get("n_categorical", 0) or 0)
        rec_num = float(record.get("n_numeric", 0) or 0)
        rec_cat = float(record.get("n_categorical", 0) or 0)

        cur_num_ratio = self._feature_modality_ratio(cur_num, cur_cat)
        rec_num_ratio = self._feature_modality_ratio(rec_num, rec_cat)

        if abs(cur_num_ratio - rec_num_ratio) > 0.75:
            return False

        return True

    def _confidence_label(self, score: float) -> str:
        if score >= 0.90:
            return "high"
        if score >= 0.75:
            return "medium"
        if score >= 0.60:
            return "low"
        return "very_low"

    def find_similar_datasets(
        self,
        current_profile: Dict[str, Any],
        exclude_fingerprint: Optional[str] = None,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        datasets = self.data.get("datasets", {})

        current_vec_dict = self.build_meta_feature_vector(current_profile)
        current_vec = self._vector_dict_to_list(current_vec_dict)

        results: List[Dict[str, Any]] = []

        for fp, record in datasets.items():
            if exclude_fingerprint is not None and fp == exclude_fingerprint:
                continue

            if not self._passes_regime_filters(current_profile, record):
                continue

            stored_vec = record.get("meta_feature_vector")

            if stored_vec is None:
                stored_vec_dict = self.build_meta_feature_vector(record)
            elif isinstance(stored_vec, dict):
                stored_vec_dict = stored_vec
            else:
                try:
                    stored_vec_list = [float(x) for x in stored_vec]
                    cosine_sim = self._cosine_similarity(current_vec, stored_vec_list)
                    euclidean_dist = self._euclidean_distance(current_vec, stored_vec_list)
                    distance_score = 1.0 / (1.0 + euclidean_dist)
                    combined_similarity = 0.65 * cosine_sim + 0.35 * distance_score

                    results.append(
                        {
                            "fingerprint": fp,
                            "best_model": record.get("best_model"),
                            "shape": record.get("shape"),
                            "imbalance_ratio": record.get("imbalance_ratio"),
                            "total_missing_pct": record.get("total_missing_pct"),
                            "cosine_similarity": round(float(cosine_sim), 6),
                            "euclidean_distance": round(float(euclidean_dist), 6),
                            "combined_similarity": round(float(combined_similarity), 6),
                            "memory_confidence": self._confidence_label(combined_similarity),
                        }
                    )
                    continue
                except Exception:
                    continue

            stored_vec = self._vector_dict_to_list(stored_vec_dict)

            cosine_sim = self._cosine_similarity(current_vec, stored_vec)
            euclidean_dist = self._euclidean_distance(current_vec, stored_vec)
            distance_score = 1.0 / (1.0 + euclidean_dist)
            combined_similarity = 0.65 * cosine_sim + 0.35 * distance_score

            results.append(
                {
                    "fingerprint": fp,
                    "best_model": record.get("best_model"),
                    "shape": record.get("shape"),
                    "imbalance_ratio": record.get("imbalance_ratio"),
                    "total_missing_pct": record.get("total_missing_pct"),
                    "cosine_similarity": round(float(cosine_sim), 6),
                    "euclidean_distance": round(float(euclidean_dist), 6),
                    "combined_similarity": round(float(combined_similarity), 6),
                    "memory_confidence": self._confidence_label(combined_similarity),
                }
            )

        results.sort(key=lambda r: r["combined_similarity"], reverse=True)
        return results[:top_k]