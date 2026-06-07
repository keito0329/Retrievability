"""YAML config loading and path resolution."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


class SearchExplainabilityConfig:
    def __init__(self, config_path: str | Path, root: str | Path | None = None):
        config_path = Path(config_path)
        self.root = Path(root) if root else config_path.parent.parent
        with config_path.open() as f:
            self._cfg: Dict[str, Any] = yaml.safe_load(f)

    # ------------------------------------------------------------------
    # Dataset helpers
    # ------------------------------------------------------------------

    def dataset_names(self) -> List[str]:
        return list(self._cfg["datasets"].keys())

    def meta_corpus_path(self, dataset: str) -> Path:
        return self.root / self._cfg["datasets"][dataset]["meta_corpus"]

    def hf_genqueries_dir(self, dataset: str) -> Path:
        return self.root / self._cfg["datasets"][dataset]["hf_genqueries"]

    def bsarec_txt_path(self, dataset: str) -> Path:
        return self.root / self._cfg["datasets"][dataset]["bsarec_txt"]

    def bsarec_maps_dir(self, dataset: str) -> Path:
        return self.root / self._cfg["datasets"][dataset]["bsarec_maps"]

    # ------------------------------------------------------------------
    # Model helpers
    # ------------------------------------------------------------------

    def model_names(self) -> List[str]:
        return list(self._cfg["models"].keys())

    def model_protocol(self, model: str) -> str:
        return self._cfg["models"][model]["protocol"]

    def model_hit_path(self, model: str, dataset: str) -> Optional[Path]:
        tmpl = self._cfg["models"][model].get("hit_path")
        if tmpl is None:
            return None
        return self.root / tmpl.format(dataset=dataset)

    def model_pred_path(self, model: str, dataset: str) -> Optional[Path]:
        tmpl = self._cfg["models"][model].get("pred_path")
        if tmpl is None:
            return None
        return self.root / tmpl.format(dataset=dataset)

    # ------------------------------------------------------------------
    # Metadata text (nlang) config
    # ------------------------------------------------------------------

    def nlang_fields(self) -> List[Dict[str, str]]:
        return self._cfg.get("nlang_fields", [{"field": "title", "prefix": "Title: "}])

    def build_nlang(self, row: Dict[str, Any]) -> str:
        parts = []
        for spec in self.nlang_fields():
            val = row.get(spec["field"], "")
            if val:
                parts.append(spec.get("prefix", "") + str(val))
        return ", ".join(parts) if parts else ""

    # ------------------------------------------------------------------
    # Search parameters
    # ------------------------------------------------------------------

    @property
    def ks(self) -> List[int]:
        return list(self._cfg["search"]["ks"])

    @property
    def anchor_positions(self) -> List[int]:
        return list(self._cfg["search"]["anchor_positions"])

    @property
    def top_m(self) -> int:
        return int(self._cfg["search"]["top_m"])

    def filter_seen(self, protocol: str) -> bool:
        if protocol == "hf":
            return bool(self._cfg["search"].get("filter_seen_hf", False))
        return bool(self._cfg["search"].get("filter_seen_idrec", True))

    # ------------------------------------------------------------------
    # Dense retrieval
    # ------------------------------------------------------------------

    @property
    def dense_enabled(self) -> str:
        return self._cfg.get("dense", {}).get("enabled", "auto")

    @property
    def dense_encoder(self) -> str:
        return self._cfg.get("dense", {}).get("encoder", "intfloat/e5-small-v2")

    @property
    def dense_batch_size(self) -> int:
        return int(self._cfg.get("dense", {}).get("batch_size", 256))

    # ------------------------------------------------------------------
    # Controls
    # ------------------------------------------------------------------

    @property
    def random_anchor_enabled(self) -> bool:
        return bool(self._cfg.get("controls", {}).get("random_anchor", {}).get("enabled", True))

    @property
    def random_anchor_seeds(self) -> List[int]:
        return list(self._cfg.get("controls", {}).get("random_anchor", {}).get("seeds", [0, 1, 2]))

    # ------------------------------------------------------------------
    # Cache / output paths
    # ------------------------------------------------------------------

    def dense_lis_encoders(self) -> List[str]:
        return list(self._cfg.get("dense_lis", {}).keys())

    def dense_lis_path(self, encoder: str, dataset: str) -> Optional[Path]:
        entry = self._cfg.get("dense_lis", {}).get(encoder)
        if entry is None:
            return None
        return self.root / entry["path"].format(dataset=dataset)

    def dense_lis_available_ks(self, encoder: str) -> List[int]:
        entry = self._cfg.get("dense_lis", {}).get(encoder)
        if entry is None:
            return []
        return list(entry.get("available_ks", [5]))

    def cache_dir(self, dataset: str) -> Path:
        return self.root / self._cfg["cache"]["dir"] / dataset

    def output_dir(self, dataset: str | None = None) -> Path:
        base = self.root / self._cfg["output"]["dir"]
        return base / dataset if dataset else base
