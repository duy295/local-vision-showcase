"""
ec_synthesizer.py
─────────────────────────────────────────────────────────────────────
Tổng hợp Exemplar Set (Ec) cho Incremental Classes.

Output JSON khớp base class Ec:
  {
    "class_name": "Geococcyx",
    "class_idx": 101,
    "num_images_in_class": 10,
    "ec_size_requested": 30,
    "ec_size_actual": 28,
    "Ec": [
      {"path": "...", "mean_similarity": 3.0, "rank": 1, "source": "fewshot",
       "mean_similarity_to_fewshot_backbone": 0.812}
    ]
  }
"""

import argparse
import json
import math
import os
import sys
import re
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from backbone.feature_extract import HybridResNetBackbone
from Model.FuzzyModel import FuzzyModel, ScoreCombinerNet as _ScoreCombinerNet
from src.bioclip_plants import (
    class_id_from_folder, encode_class_text, encode_image_batch, exemplar_taxonomy_prompt,
    load_bioclip, read_classes,
)
class ScoreCombinerNet(_ScoreCombinerNet):
    """Compatibility name for the original synthesizer combiner profile."""
    def __init__(self, hidden_dim=64):
        super().__init__(hidden_dim=hidden_dim, dropout=0.2, temperature=0.5)


# ──────────────────────────────────────────────────────────
#  Utilities
# ──────────────────────────────────────────────────────────

def normalize_name(name: Optional[str]) -> str:
    """
    "033.Yellow_billed_Cuckoo" → "yellow_billed_cuckoo"
    Dùng làm dict key / cache filename — KHÔNG dùng để encode CLIP.
    """
    if not name:
        return ""
    s = str(name).strip()
    s = re.sub(r"^\s*\d+\s*[\.\-_]*\s*", "", s)
    s = s.replace("-", "_").replace(" ", "_")
    s = re.sub(r"_+", "_", s)
    return s.lower().strip("_")


def preprocess_for_clip(name: Optional[str]) -> str:
    """
    FIX-1: Chuyển tên class thành chuỗi tự nhiên trước khi CLIP encode.
    "033.Yellow_billed_Cuckoo"  → "Yellow Billed Cuckoo"
    "Fork_tailed_Flycatcher"    → "Fork Tailed Flycatcher"
    "002.Laysan_Albatross"      → "Laysan Albatross"
    """
    if not name:
        return ""
    s = str(name).strip()
    s = re.sub(r"^\s*\d+\s*[\.\-_]+\s*", "", s)
    s = s.replace("_", " ").replace("-", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s.title()


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """a: (N, D), b: (M, D) → (N, M)"""
    return torch.mm(F.normalize(a, p=2, dim=1),
                    F.normalize(b, p=2, dim=1).t())


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_clip_topk_json(topk_json_path: str) -> Dict[str, dict]:
    """
    FIX-2: Lưu cả abs path lẫn basename.
    JSON lưu "E:\\DATASET\\img.jpg" nhưng runtime Linux/relative → basename vẫn tìm được.
    """
    data  = load_json(topk_json_path)
    items = data["results"] if isinstance(data, dict) and "results" in data else data
    if not isinstance(items, list):
        raise ValueError("CLIP topK json must be list or dict with 'results' list")

    mapping: Dict[str, dict] = {}
    for it in items:
        p = (it.get("image_path")
            or it.get("path")
            or it.get("img_path")
            or it.get("image")
            or "")
        if not p:
            continue
        mapping[os.path.normpath(os.path.abspath(p))] = it
        mapping[os.path.basename(p)] = it   # FIX-2: basename fallback

    print(f"Loaded CLIP topK: {len(mapping) // 2} images from: {topk_json_path}")
    return mapping


# ──────────────────────────────────────────────────────────
#  CLIP Feature Extractor
# ──────────────────────────────────────────────────────────

class CLIPExtractor:
    def __init__(self,
                 model_name: str = "ViT-B-32",
                 pretrained: str = "laion2b_s34b_b79k",
                 device: str = "cpu",
                 cache_dir: Optional[str] = None):
        self.device      = device
        self.cache_dir   = cache_dir
        self.model_name  = model_name
        self.pretrained  = pretrained
        self._model      = None
        self._preprocess = None
        self._tokenizer  = None

    def _load_model(self):
        if self._model is not None:
            return
        try:
            import open_clip
        except ImportError:
            raise ImportError("pip install open-clip-torch")
        self._model, _, self._preprocess = open_clip.create_model_and_transforms(
            self.model_name, pretrained=self.pretrained, device=self.device)
        self._model.eval()
        self._tokenizer = open_clip.get_tokenizer(self.model_name)
        print(f"Loaded open_clip {self.model_name} / {self.pretrained}")

    def get_text_feat(self, text: str) -> torch.Tensor:
        """FIX-1: preprocess trước khi encode."""
        clean  = preprocess_for_clip(text)
        c_key  = normalize_name(text)
        c_path = os.path.join(self.cache_dir, f"text_{c_key}.pt") \
            if self.cache_dir else None
        if c_path and os.path.exists(c_path):
            return torch.load(c_path, map_location=self.device, weights_only=True)

        self._load_model()
        with torch.no_grad():
            tokens = self._tokenizer([f"a photo of a {clean}"]).to(self.device)
            feat   = self._model.encode_text(tokens).float()
            feat   = F.normalize(feat, p=2, dim=1)

        if c_path:
            os.makedirs(os.path.dirname(c_path) or ".", exist_ok=True)
            torch.save(feat.cpu(), c_path)
        return feat

    def get_image_feat(self, image_path: str) -> torch.Tensor:
        c_path = os.path.join(
            self.cache_dir, normalize_name(Path(image_path).stem) + ".pt"
        ) if self.cache_dir else None
        if c_path and os.path.exists(c_path):
            return torch.load(c_path, map_location=self.device, weights_only=True)

        self._load_model()
        from PIL import Image
        img = self._preprocess(
            Image.open(image_path).convert("RGB")
        ).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self._model.encode_image(img).float()
            feat = F.normalize(feat, p=2, dim=1)

        if c_path:
            os.makedirs(os.path.dirname(c_path) or ".", exist_ok=True)
            torch.save(feat.cpu(), c_path)
        return feat

    def get_batch_image_feats(self, image_paths: List[str]) -> torch.Tensor:
        return torch.cat(
            [self.get_image_feat(p)
             for p in tqdm(image_paths, desc="CLIP extract", leave=False)],
            dim=0)


class VietForestBioCLIP:
    def __init__(self, model_dir: Path, catalog: dict, device: str):
        self.catalog = catalog
        self.model, self.preprocess, self.tokenizer, self.device = load_bioclip(model_dir.resolve(), device)
        self.text_features = {}

    def get_text_feat(self, class_id: str) -> torch.Tensor:
        if class_id not in self.text_features:
            prompt = exemplar_taxonomy_prompt(self.catalog[class_id])
            _, features = encode_class_text(
                {class_id: {"prompts": [prompt]}}, self.model, self.tokenizer, self.device, 8,
            )
            self.text_features[class_id] = features
        return self.text_features[class_id]

    def get_batch_image_feats(self, image_paths: List[str]) -> torch.Tensor:
        return torch.cat([
            encode_image_batch(image_paths[start:start + 8], self.model, self.preprocess, self.device)
            for start in range(0, len(image_paths), 8)
        ])


# ──────────────────────────────────────────────────────────
#  EC Scorer — Backbone + Relation + Combiner
# ──────────────────────────────────────────────────────────

class ECScorer:
    def __init__(self, weights_dir: str, device: str = "cpu",
                 feat_cache_dir: Optional[str] = None):
        self.device         = device
        self.weights_dir    = weights_dir
        self.feat_cache_dir = feat_cache_dir
        self.backbone  = None
        self.relation  = None
        self.combiner  = None
        self._loaded   = False
        self.fuzzy     = None

    def load(self):
        if self._loaded:
            return
        self.fuzzy = FuzzyModel.load(self.weights_dir, device=self.device, profile="predict")
        self.backbone = self.fuzzy.backbone
        self.relation = self.fuzzy.relation
        self.combiner = self.fuzzy.combiner
        self._loaded = True
        print(f"Loaded EC models from: {self.weights_dir}")

    def _feat_cache_path(self, img_path: str) -> Optional[str]:
        if not self.feat_cache_dir:
            return None
        return os.path.join(self.feat_cache_dir,
                            f"ec_{normalize_name(Path(img_path).stem)}.pt")

    def extract_features(self, img_path: str
                         ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cp = self._feat_cache_path(img_path)
        if cp and os.path.exists(cp):
            s = torch.load(cp, map_location=self.device, weights_only=True)
            return s["feat"], s["global"], s["patch"]

        self.load()
        from PIL import Image
        import torchvision.transforms as T
        transform = T.Compose([
            T.Resize((224, 224)), T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        img = transform(Image.open(img_path).convert("RGB")).unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat, gf, pf = self.backbone(img)
        feat = F.normalize(feat.float(), p=2, dim=1)
        gf   = F.normalize(gf.float(),   p=2, dim=1)
        pf   = F.normalize(pf.float(),   p=2, dim=1)
        if cp:
            os.makedirs(os.path.dirname(cp) or ".", exist_ok=True)
            torch.save({"feat": feat.cpu(), "global": gf.cpu(), "patch": pf.cpu()}, cp)
        return feat, gf, pf

    def extract_batch(self, img_paths: List[str]
                      ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feats, gs, ps = [], [], []
        for p in tqdm(img_paths, desc="EC extract", leave=False):
            f, g, pa = self.extract_features(p)
            feats.append(f); gs.append(g); ps.append(pa)
        return torch.cat(feats, 0), torch.cat(gs, 0), torch.cat(ps, 0)

    @torch.no_grad()
    def score_query_vs_support(
        self,
        q_feat: torch.Tensor, q_global: torch.Tensor, q_patch: torch.Tensor,
        s_feat: torch.Tensor, s_global: torch.Tensor, s_patch: torch.Tensor,
    ) -> Tuple[float, float, torch.Tensor]:
        self.load()
        k   = s_feat.shape[0]
        q_f = q_feat.repeat(k, 1)
        q_g = q_global.repeat(k, 1)
        q_p = q_patch.repeat(k, 1)
        out = self.fuzzy.score_features(
            (q_f, q_g, q_p), (s_feat, s_global, s_patch))
        return float(out.mean()), float(out.sum()), out


# ──────────────────────────────────────────────────────────
#  FIX-3: mean_sim_to_fewshot_backbone (đúng chiều)
# ──────────────────────────────────────────────────────────

@torch.no_grad()
def mean_sim_to_fewshot_backbone(
    ec_scorer: ECScorer,
    exemplar_triplet: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],  # (1,D)x3
    fs_triplet:       Tuple[torch.Tensor, torch.Tensor, torch.Tensor],  # (N,D)x3
) -> float:
    """
    FIX-3: Mỗi few-shot làm QUERY, exemplar làm SUPPORT (K=1).
    → average score qua N few-shot.

    KHÔNG phải ngược lại (exemplar query, N few-shot support)
    vì EC protocol: query=test image, support=Ec.
    """
    ex_f, ex_g, ex_p = exemplar_triplet   # (1, D)
    fs_f, fs_g, fs_p = fs_triplet         # (N, D)
    N = fs_f.shape[0]

    scores = []
    for i in range(N):
        mean_s, _, _ = ec_scorer.score_query_vs_support(
            fs_f[i:i+1], fs_g[i:i+1], fs_p[i:i+1],   # query = few-shot i
            ex_f, ex_g, ex_p,                           # support = exemplar (K=1)
        )
        scores.append(float(mean_s))
    return float(sum(scores) / max(1, N))


# ──────────────────────────────────────────────────────────
#  Base Class EC Loader
# ──────────────────────────────────────────────────────────

@dataclass
class BaseClassEC:
    class_name:  str
    class_key:   str
    image_paths: List[str]
    image_feats: torch.Tensor
    text_feat:   Optional[torch.Tensor]
    ec_feat:     Optional[torch.Tensor] = None
    ec_global:   Optional[torch.Tensor] = None
    ec_patch:    Optional[torch.Tensor] = None


def load_base_ec(
    base_ec_dir: str,
    base_classes: List[str],
    clip_extractor: Optional[CLIPExtractor | VietForestBioCLIP],
    ec_scorer: Optional[ECScorer] = None,
    *,
    keep_class_ids: bool = False,
) -> Dict[str, BaseClassEC]:
    """
    Support 2 layouts:
    (A) Folder per class: base_ec_dir/002.class_name/*.jpg
    (B) JSON per class:   base_ec_dir/002.class_name_Ec.json or class_name_Ec.json
    """
    ec_dict: Dict[str, BaseClassEC] = {}
    print(f"Loading base EC for {len(base_classes)} classes...")

    entries = os.listdir(base_ec_dir)
    has_folders = any(os.path.isdir(os.path.join(base_ec_dir, e)) for e in entries)

    # Build json lookup for both naming styles.
    json_map: Dict[str, str] = {}
    for fn in entries:
        fp = os.path.join(base_ec_dir, fn)
        if not (os.path.isfile(fp) and fn.lower().endswith(".json")):
            continue
        if fn.lower() == "ec_all_classes.json":
            continue

        m_num = re.match(r"^(\d+)\.(.*)_(ec|Ec)\.json$", fn)
        if m_num:
            idx = int(m_num.group(1))
            raw_name = m_num.group(2)
            cls_folder = f"{idx:03d}.{raw_name}"
            json_map[cls_folder] = fp
            json_map[raw_name] = fp
            json_map[normalize_name(raw_name)] = fp
            continue

        m_plain = re.match(r"^(.*)_(ec|Ec)\.json$", fn)
        if m_plain:
            raw_name = m_plain.group(1)
            json_map[raw_name] = fp
            json_map[normalize_name(raw_name)] = fp

    for cls_folder in tqdm(base_classes, desc="Load EC"):
        img_paths: List[str] = []
        class_name_for_text = cls_folder

        jp = json_map.get(cls_folder)
        if jp is None:
            jp = json_map.get(normalize_name(cls_folder))

        if jp is not None:
            try:
                d = load_json(jp)
                class_name_for_text = d.get("class_name", cls_folder)

                ec_list = d.get("Ec", [])
                for it in ec_list:
                    if isinstance(it, dict):
                        p = it.get("path", "")
                        if isinstance(p, str) and p and os.path.isfile(p):
                            img_paths.append(p)
            except Exception as e:
                print(f"[WARN] Failed to read {jp}: {e}")

        if not img_paths and has_folders:
            cls_dir = os.path.join(base_ec_dir, cls_folder)
            if not os.path.isdir(cls_dir):
                cls_dir = os.path.join(base_ec_dir, normalize_name(cls_folder))
            if os.path.isdir(cls_dir):
                img_paths = sorted([
                    os.path.join(cls_dir, f) for f in os.listdir(cls_dir)
                    if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
                ])

        if not img_paths:
            continue

        if keep_class_ids and class_name_for_text != cls_folder:
            raise ValueError(f"VietForest base EC class name must match ID {cls_folder}")
        cls_key = cls_folder if keep_class_ids else normalize_name(class_name_for_text)

        ec_feat = ec_global = ec_patch = None
        if ec_scorer is not None:
            ec_feat, ec_global, ec_patch = ec_scorer.extract_batch(img_paths)

        if clip_extractor is None:
            img_feats, text_feat = ec_feat, None
        else:
            img_feats = clip_extractor.get_batch_image_feats(img_paths)
            text_feat = clip_extractor.get_text_feat(class_name_for_text)

        ec_dict[cls_key] = BaseClassEC(
            class_name=class_name_for_text,
            class_key=cls_key,
            image_paths=img_paths,
            image_feats=img_feats,
            text_feat=text_feat,
            ec_feat=ec_feat, ec_global=ec_global, ec_patch=ec_patch,
        )

    print(f"Loaded {len(ec_dict)} base classes EC")
    return ec_dict

def find_related_classes(
    novel_class_name: str,
    few_shot_feats: torch.Tensor,
    ec_dict: Dict[str, BaseClassEC],
    clip_extractor: Optional[CLIPExtractor],
    top_n: int = 10,
    top_k_per_img: int = 20,
    consensus_threshold: int = 3,
) -> List[Tuple[str, float]]:

    if not ec_dict:
        return []

    device  = few_shot_feats.device
    N       = few_shot_feats.shape[0]
    cls_keys = list(ec_dict.keys())

    mean_feats = torch.stack([ec_dict[k].image_feats.mean(0) for k in cls_keys], dim=0).to(device)
    mean_feats = F.normalize(mean_feats, p=2, dim=1)

    scores = cosine_sim(few_shot_feats, mean_feats)
    if clip_extractor is not None:
        text_feats = torch.cat([ec_dict[k].text_feat for k in cls_keys], dim=0).to(device)
        novel_feat = clip_extractor.get_text_feat(novel_class_name).to(device)
        text_sim = cosine_sim(novel_feat, text_feats)
        scores = 0.4 * text_sim + 0.6 * scores
    _, topk = torch.topk(scores, k=min(top_k_per_img, len(cls_keys)), dim=1)

    votes = torch.zeros(len(cls_keys), device=device)
    for i in range(N):
        votes.scatter_add_(0, topk[i], torch.ones_like(topk[i], dtype=votes.dtype, device=device))

    total = scores.sum(dim=0)  # (C,)

    mask = votes >= consensus_threshold
    if mask.sum() == 0:
        _, fb = torch.topk(votes, min(top_n, len(cls_keys)))
        mask = torch.zeros(len(cls_keys), dtype=torch.bool, device=device)
        mask[fb] = True

    fi = mask.nonzero(as_tuple=True)[0]                 # indices on device
    order = torch.argsort(total[fi], descending=True)   # on device

    top_i = fi[order][:top_n].detach().cpu().tolist()   # <-- avoid cuda->list issue
    result = [(cls_keys[i], float(total[i].item())) for i in top_i]

    print(f"Step 1+2: {len(result)} related (T={consensus_threshold})")
    for k, s in result[:5]:
        print(f"  {ec_dict[k].class_name:<30} score={s:.4f}")
    return result


def find_related_from_topk(
    novel_class_name: str,
    few_shot_paths: List[str],
    ec_dict: Dict[str, BaseClassEC],
    clip_extractor: CLIPExtractor | VietForestBioCLIP,
    clip_topk_map: Dict[str, dict],
    topk_field: str = "final_topk",
    top_n: int = 10,
    top_k_per_img: int = 20,
    consensus_threshold: int = 3,
    alpha: float = 0.4,
    *,
    keep_class_ids: bool = False,
) -> List[Tuple[str, float]]:
    if not ec_dict:
        return []

    novel_feat = clip_extractor.get_text_feat(novel_class_name)   # FIX-1
    prompt = (exemplar_taxonomy_prompt(clip_extractor.catalog[novel_class_name])
              if keep_class_ids else preprocess_for_clip(novel_class_name))
    print(f"  Novel: '{novel_class_name}' → '{prompt}'")

    votes:  Dict[str, int]   = {}
    scores: Dict[str, float] = {}
    n_used = 0

    for img_path in few_shot_paths:
        # FIX-2: abs path then basename fallback
        item = clip_topk_map.get(os.path.normpath(os.path.abspath(img_path)))
        if item is None and not keep_class_ids:
            item = clip_topk_map.get(os.path.basename(img_path))
        if item is None:
            if keep_class_ids:
                raise ValueError(f"Missing exact support path in BioCLIP top-K: {img_path}")
            continue

        topk_list = item.get(topk_field, [])[:max(1, top_k_per_img)]

        cands: List[Tuple[str, float]] = []
        for c in topk_list:
            ck = c.get("class_key", "") or c.get("class_name", "") or c.get("class_display", "")
            ck = ck if keep_class_ids else normalize_name(ck)
            sim = c.get("similarity")
            if sim is None or ck not in ec_dict:
                if keep_class_ids:
                    raise ValueError(f"Invalid BioCLIP top-K candidate {ck!r} for {img_path}")
                continue
            if keep_class_ids and (not math.isfinite(float(sim)) or not -1.000001 <= float(sim) <= 1.000001):
                raise ValueError(f"Invalid BioCLIP cosine for {ck!r} and {img_path}")
            cands.append((ck, float(sim)))
        if not cands:
            if keep_class_ids:
                raise ValueError(f"No BioCLIP top-K candidates for {img_path}")
            continue
        n_used += 1

        cand_text = torch.cat([ec_dict[k].text_feat for k, _ in cands], dim=0)
        text_sims = cosine_sim(novel_feat, cand_text).squeeze(0)

        for (k, img_sim), t in zip(cands, text_sims.tolist()):
            fuzzy = alpha * float(t) + (1 - alpha) * float(img_sim)
            scores[k] = scores.get(k, 0.0) + fuzzy
            votes[k]  = votes.get(k, 0) + 1

    if n_used == 0:
        print("  [WARN] Không match → fallback FULL CLIP")
        return []

    passed = [k for k, v in votes.items() if v >= consensus_threshold]
    if not passed:
        passed = sorted(votes, key=lambda k: votes[k], reverse=True)[:top_n]

    result = sorted(passed, key=lambda k: scores.get(k, 0.0), reverse=True)[:top_n]
    result = [(k, float(scores.get(k, 0.0))) for k in result]

    print(f"Step 1+2 (CLIP topK): {len(result)} related "
          f"(field={topk_field}, used={n_used}/{len(few_shot_paths)}, T={consensus_threshold})")
    for k, s in result[:5]:
        print(f"  {ec_dict[k].class_name:<30} score={s:.4f} votes={votes.get(k,0)}/{n_used}")
    return result


# ──────────────────────────────────────────────────────────
#  Step 3: Segment với Representatives
# ──────────────────────────────────────────────────────────

@dataclass
class Segment:
    class_key:    str
    segment_id:   int
    segment_type: str
    image_paths:  List[str]
    image_feats:  torch.Tensor
    centroid:     torch.Tensor
    ec_feat:      Optional[torch.Tensor] = None
    ec_global:    Optional[torch.Tensor] = None
    ec_patch:     Optional[torch.Tensor] = None


def _pick_representatives(
    paths: List[str],
    feats: torch.Tensor,              # (K, D) sorted near→far centroid
    ec_f: Optional[torch.Tensor],
    ec_g: Optional[torch.Tensor],
    ec_p: Optional[torch.Tensor],
    n_repr: int = 4,
):
    """Chọn near / 1/3 / 2/3 / far — không còn boundary-by-seg_id ngẫu nhiên."""
    K = len(paths)
    if K <= n_repr:
        return paths, feats, ec_f, ec_g, ec_p

    positions = sorted(set([0, max(1, K // 3), max(2, 2 * K // 3), K - 1]))
    extra = [i for i in range(1, K - 1) if i not in positions]
    while len(positions) < min(n_repr, K) and extra:
        positions.append(extra.pop(0))
    positions = sorted(positions)[:n_repr]

    return (
        [paths[i] for i in positions],
        feats[positions],
        ec_f[positions]  if ec_f is not None else None,
        ec_g[positions]  if ec_g is not None else None,
        ec_p[positions]  if ec_p is not None else None,
    )


def segment_base_ec(ec: BaseClassEC, n_segments: int = 5,
                    n_repr_per_seg: int = 4) -> List[Segment]:
    from sklearn.cluster import KMeans

    N = ec.image_feats.shape[0]
    centroid_full = F.normalize(
        ec.image_feats.mean(0, keepdim=True), p=2, dim=1).squeeze(0)

    if N < n_segments:
        dists = 1 - cosine_sim(ec.image_feats, centroid_full.unsqueeze(0)).squeeze(1)
        order = torch.argsort(dists)
        sp, sf, sef, seg_, sep = _pick_representatives(
            [ec.image_paths[i.item()] for i in order],
            ec.image_feats[order],
            ec.ec_feat[order]   if ec.ec_feat   is not None else None,
            ec.ec_global[order] if ec.ec_global is not None else None,
            ec.ec_patch[order]  if ec.ec_patch  is not None else None,
            n_repr_per_seg)
        return [Segment(
            class_key=ec.class_key, segment_id=0, segment_type="single",
            image_paths=sp, image_feats=sf, centroid=centroid_full,
            ec_feat=sef, ec_global=seg_, ec_patch=sep,
        )]

    feats_np = F.normalize(ec.image_feats.cpu(), p=2, dim=1).numpy()
    labels   = KMeans(n_clusters=n_segments, random_state=42, n_init=10).fit_predict(feats_np)

    segments: List[Segment] = []
    for seg_id in range(n_segments):
        idx = np.where(labels == seg_id)[0].tolist()
        if not idx:
            continue
        seg_feats = ec.image_feats[idx]
        centroid  = F.normalize(seg_feats.mean(0, keepdim=True), p=2, dim=1).squeeze(0)

        dists  = 1 - cosine_sim(seg_feats, centroid.unsqueeze(0)).squeeze(1)
        order  = torch.argsort(dists)
        sorted_i = [idx[o.item()] for o in order]

        sp, sf, sef, seg_, sep = _pick_representatives(
            [ec.image_paths[i] for i in sorted_i],
            ec.image_feats[sorted_i],
            ec.ec_feat[sorted_i]   if ec.ec_feat   is not None else None,
            ec.ec_global[sorted_i] if ec.ec_global is not None else None,
            ec.ec_patch[sorted_i]  if ec.ec_patch  is not None else None,
            n_repr_per_seg)

        segments.append(Segment(
            class_key=ec.class_key, segment_id=seg_id, segment_type="middle",
            image_paths=sp, image_feats=sf, centroid=centroid,
            ec_feat=sef, ec_global=seg_, ec_patch=sep,
        ))
    return segments


# ──────────────────────────────────────────────────────────
#  Step 4: Hybrid Borda + Magnitude Scoring
# ──────────────────────────────────────────────────────────

@dataclass
class SegmentScore:
    class_key:           str
    class_name:          str
    segment_id:          int
    segment_type:        str
    total_fuzzy_score:   float
    borda_score:         float
    hybrid_score:        float        # primary sort key
    per_image_scores:    List[float]
    top_exemplar_paths:  List[str]
    top_exemplar_scores: List[float]


def score_segments(
    few_shot_paths: List[str],
    few_shot_feats: torch.Tensor,
    segments: List[Segment],
    ec_dict: Dict[str, BaseClassEC],
    ec_scorer: Optional[ECScorer],
    few_shot_ec_feats: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    top_exemplars_per_seg: int = 5,
    hybrid_lambda: float = 0.6,   # FIX-4: tham số CLI
) -> List[SegmentScore]:
    """
    Hybrid: z-norm(magnitude)*λ + z-norm(Borda)*(1-λ).
    λ=1 → thuần magnitude; λ=0 → thuần Borda.
    """
    N = len(few_shot_paths)
    use_bb = ec_scorer is not None and few_shot_ec_feats is not None
    if use_bb:
        fs_f, fs_g, fs_p = few_shot_ec_feats

    # ── 1) raw scores + exemplar scores ─────────────────
    tmp = []
    for seg in segments:
        has_bb = (use_bb and seg.ec_feat is not None
                  and seg.ec_global is not None and seg.ec_patch is not None)

        if has_bb:
            per_img   = []
            ex_scores = torch.zeros(len(seg.image_paths))
            for i in range(N):
                ms, _, per_sup = ec_scorer.score_query_vs_support(
                    fs_f[i].unsqueeze(0), fs_g[i].unsqueeze(0), fs_p[i].unsqueeze(0),
                    seg.ec_feat, seg.ec_global, seg.ec_patch)
                per_img.append(float(ms))
                ex_scores += per_sup.detach().cpu()
            total = float(sum(per_img))
        else:
            sim_mat   = cosine_sim(few_shot_feats, seg.image_feats)
            per_img   = sim_mat.mean(dim=1).tolist()
            total     = float(sim_mat.sum().item())
            ex_scores = sim_mat.sum(dim=0).detach().cpu()

        top_k = min(top_exemplars_per_seg, len(seg.image_paths))
        tv, ti = torch.topk(ex_scores, top_k)
        tmp.append({
            "seg": seg, "total": total, "per_img": per_img,
            "top_paths":  [seg.image_paths[i.item()] for i in ti],
            "top_scores": tv.tolist(),
        })

    if not tmp:
        return []

    S = len(tmp)

    # ── 2) Borda per few-shot image ──────────────────────
    borda = [0.0] * S
    for i in range(N):
        row   = [tmp[s]["per_img"][i] for s in range(S)]
        order = sorted(range(S), key=lambda s: row[s], reverse=True)
        for r, sidx in enumerate(order, start=1):
            borda[sidx] += float(S - r + 1)

    # ── 3) Hybrid z-norm blend ───────────────────────────
    mag = np.array([tmp[s]["total"] for s in range(S)], dtype=np.float32)
    bor = np.array(borda, dtype=np.float32)

    def z(x):
        if x.size <= 1:
            return np.zeros_like(x)
        return (x - x.mean()) / (x.std() + 1e-8)

    hybrid = hybrid_lambda * z(mag) + (1.0 - hybrid_lambda) * z(bor)

    # ── 4) Build results ─────────────────────────────────
    results: List[SegmentScore] = []
    for sidx in range(S):
        seg = tmp[sidx]["seg"]
        results.append(SegmentScore(
            class_key=seg.class_key,
            class_name=ec_dict[seg.class_key].class_name,
            segment_id=seg.segment_id,
            segment_type=seg.segment_type,
            total_fuzzy_score=float(mag[sidx]),
            borda_score=float(bor[sidx]),
            hybrid_score=float(hybrid[sidx]),
            per_image_scores=[float(x) for x in tmp[sidx]["per_img"]],
            top_exemplar_paths=tmp[sidx]["top_paths"],
            top_exemplar_scores=[float(x) for x in tmp[sidx]["top_scores"]],
        ))

    results.sort(key=lambda x: x.hybrid_score, reverse=True)
    return results


# ──────────────────────────────────────────────────────────
#  Step 5: Voting + De-duplication (FIX-6: backbone dedup)
# ──────────────────────────────────────────────────────────

def select_exemplars(
    segment_scores:      List[SegmentScore],
    ec_dict:             Dict[str, BaseClassEC],
    ec_scorer:           Optional[ECScorer],
    syn_backbone_cache:  Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    consensus_threshold: int   = 2,
    visual_dedup_thresh: float = 0.90,
    max_exemplars:       int   = 30,
) -> Tuple[List[str], List[float], dict]:
    """
    FIX-6: Dedup dùng backbone cosine (avg feat/global/patch) nếu có,
    fallback CLIP cosine.
    """
    votes:  Dict[str, int]          = {}
    scores: Dict[str, float]        = {}
    clips:  Dict[str, torch.Tensor] = {}   # CLIP feats — fallback dedup

    for ss in segment_scores:
        cls_ec = ec_dict[ss.class_key]
        for ep, es in zip(ss.top_exemplar_paths, ss.top_exemplar_scores):
            if ep not in votes:
                votes[ep]  = 0
                scores[ep] = 0.0
                try:
                    idx = cls_ec.image_paths.index(ep)
                    clips[ep] = cls_ec.image_feats[idx]
                except ValueError:
                    continue
            votes[ep]  += 1
            scores[ep] += float(es)

    passed = {ep: scores[ep]
              for ep, v in votes.items()
              if v >= consensus_threshold and ep in clips}
    if not passed:
        passed = {ep: scores[ep] for ep in votes if ep in clips}

    def dedup_sim(a: str, b: str) -> float:
        """FIX-6: backbone cosine avg(feat, global, patch) nếu có, else CLIP."""
        if (ec_scorer is not None
                and a in syn_backbone_cache
                and b in syn_backbone_cache):
            fa, ga, pa = syn_backbone_cache[a]
            fb, gb, pb = syn_backbone_cache[b]
            return (cosine_sim(fa, fb).item()
                    + cosine_sim(ga, gb).item()
                    + cosine_sim(pa, pb).item()) / 3.0
        return cosine_sim(clips[a].unsqueeze(0), clips[b].unsqueeze(0)).item()

    selected_paths:  List[str]   = []
    selected_scores: List[float] = []

    for ep, score in sorted(passed.items(), key=lambda x: x[1], reverse=True):
        if len(selected_paths) >= max_exemplars:
            break
        if ep not in clips:
            continue
        if any(dedup_sim(ep, k) > visual_dedup_thresh for k in selected_paths):
            continue
        selected_paths.append(ep)
        selected_scores.append(score)

    debug = {
        "total_candidates": len(votes),
        "after_voting":     len(passed),
        "after_dedup":      len(selected_paths),
        "dedup_mode":       "backbone" if syn_backbone_cache else "clip",
        "top_segments": [
            {"class": ss.class_name, "seg": ss.segment_id,
             "hybrid": round(ss.hybrid_score, 4),
             "magnitude": round(ss.total_fuzzy_score, 4),
             "borda": round(ss.borda_score, 1)}
            for ss in segment_scores[:10]
        ],
    }
    return selected_paths, selected_scores, debug


# ──────────────────────────────────────────────────────────
#  Main Synthesizer
# ──────────────────────────────────────────────────────────

class ECSynthesizer:
    def __init__(
        self,
        base_ec_dir:            str,
        base_classes:           List[str],
        clip_model:             str   = "ViT-B-32",
        clip_pretrained:        str   = "laion2b_s34b_b79k",
        device:                 str   = "cpu",
        cache_dir:              Optional[str]   = None,
        n_segments:             int   = 5,
        n_repr_per_seg:         int   = 4,
        top_n_classes:          int   = 10,
        top_k_per_img:          int   = 20,
        consensus_threshold:    int   = 3,
        visual_dedup_thresh:    float = 0.90,
        max_exemplars:          int   = 30,
        top_exemplars_per_seg:  int   = 5,
        fewshot_emphasis_weight: float = 3.0,
        hybrid_lambda:          float = 0.6,   # FIX-4
        ec_weights_dir:         Optional[str]   = None,
        ec_feat_cache_dir:      Optional[str]   = None,
        clip_topk_map:          Optional[Dict[str, dict]] = None,
        clip_topk_field:        str = "final_topk",
        no_clip:                bool = False,
        bioclip:                Optional[VietForestBioCLIP] = None,
    ):
        self.top_n_classes           = top_n_classes
        self.top_k_per_img           = top_k_per_img
        self.consensus_threshold     = consensus_threshold
        self.visual_dedup_thresh     = visual_dedup_thresh
        self.max_exemplars           = max_exemplars
        self.top_exemplars_per_seg   = top_exemplars_per_seg
        self.fewshot_emphasis_weight = fewshot_emphasis_weight
        self.hybrid_lambda           = hybrid_lambda
        self.device                  = device
        self.clip_topk_map           = clip_topk_map
        self.clip_topk_field         = clip_topk_field

        if no_clip and (clip_topk_map is not None or not ec_weights_dir
                        or not os.path.isdir(ec_weights_dir)):
            raise ValueError("No-CLIP construction requires EC weights and no CLIP top-k input")
        self.bioclip = bioclip
        self.clip = None if no_clip else bioclip or CLIPExtractor(clip_model, clip_pretrained, device, cache_dir)

        self.ec_scorer: Optional[ECScorer] = None
        if ec_weights_dir and os.path.isdir(ec_weights_dir):
            self.ec_scorer = ECScorer(ec_weights_dir, device, ec_feat_cache_dir)
            print(f"ECScorer ready: {ec_weights_dir}")
        else:
            print("ECScorer không có → fallback cosine CLIP")

        self.ec_dict = load_base_ec(
            base_ec_dir, base_classes, self.clip, self.ec_scorer, keep_class_ids=bioclip is not None)
        if bioclip is not None and set(self.ec_dict) != set(base_classes):
            raise ValueError(f"Missing base EC for VietForest IDs {sorted(set(base_classes) - self.ec_dict.keys())}")

        print("Pre-segmenting base class EC...")
        self.segments: Dict[str, List[Segment]] = {}
        for cls_key, ec in tqdm(self.ec_dict.items(), desc="Segmenting"):
            self.segments[cls_key] = segment_base_ec(ec, n_segments, n_repr_per_seg)

    def synthesize(
        self,
        class_folder_name: str,        # e.g. "101.Geococcyx"
        class_idx:         int,
        few_shot_paths:    List[str],
        ec_size_requested: int  = 30,
        output_dir:        Optional[str] = None,
    ) -> dict:
        # FIX-5: class_name sạch
        m = re.match(r"^\d+\.(.*)", class_folder_name)
        novel_class_name = m.group(1).replace("_", " ") if m else class_folder_name
        if self.bioclip is not None:
            novel_class_name = class_id_from_folder(class_folder_name)

        N = len(few_shot_paths)
        print(f"\n{'='*60}")
        print(f"Synthesizing: {class_folder_name}  (idx={class_idx}, {N} few-shot)")
        print(f"{'='*60}")

        # ── Backbone features cho few-shot (1 lần duy nhất) ─
        few_shot_ec_feats = None
        if self.ec_scorer is not None:
            few_shot_ec_feats = self.ec_scorer.extract_batch(few_shot_paths)

        # ── Step 1+2 ──────────────────────────────────────────
        related: List[Tuple[str, float]] = []
        if self.clip_topk_map is not None:
            related = find_related_from_topk(
                novel_class_name, few_shot_paths, self.ec_dict, self.clip,
                self.clip_topk_map, self.clip_topk_field,
                self.top_n_classes, self.top_k_per_img, self.consensus_threshold,
                keep_class_ids=self.bioclip is not None)

        if self.bioclip is not None and not related:
            raise ValueError(f"No BioCLIP top-K donor classes passed for {novel_class_name}")
        if not related:
            fsf = (few_shot_ec_feats[0] if self.clip is None
                   else self.clip.get_batch_image_feats(few_shot_paths).to(self.device))
            related = find_related_classes(
                novel_class_name, fsf, self.ec_dict, self.clip,
                self.top_n_classes, self.top_k_per_img, self.consensus_threshold)

        if not related:
            print("Không tìm được related class!")
            return {}

        few_shot_feats = (
            torch.zeros((N, 1), device=self.device)
            if self.ec_scorer is not None
            else self.clip.get_batch_image_feats(few_shot_paths).to(self.device)
        )

        # ── Step 3+4 ──────────────────────────────────────────
        all_segs: List[Segment] = []
        for k, _ in related:
            all_segs.extend(self.segments.get(k, []))

        print(f"\nStep 4: {len(all_segs)} segments from {len(related)} related classes")
        seg_scores = score_segments(
            few_shot_paths, few_shot_feats, all_segs,
            self.ec_dict, self.ec_scorer, few_shot_ec_feats,
            self.top_exemplars_per_seg, self.hybrid_lambda)

        print("Top 5 segments:")
        for ss in seg_scores[:5]:
            print(f"  {ss.class_name:<30} seg={ss.segment_id}  "
                  f"hybrid={ss.hybrid_score:.3f}  "
                  f"mag={ss.total_fuzzy_score:.3f}  borda={ss.borda_score:.0f}")

        # ── Step 5: dedup với backbone cache ─────────────────
        # FIX-6: extract backbone 1 lần cho candidates (không bao gồm few-shot)
        candidate_paths = list({ep for ss in seg_scores
                                 for ep in ss.top_exemplar_paths})
        syn_backbone_cache: Dict[
            str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        donor_ids = {}

        if self.bioclip is not None:
            candidates = set(candidate_paths)
            for class_id, _ in related:
                ec = self.ec_dict[class_id]
                for i, path in enumerate(ec.image_paths):
                    if path in candidates:
                        donor_ids[path] = class_id
                        syn_backbone_cache[path] = (ec.ec_feat[i:i+1], ec.ec_global[i:i+1], ec.ec_patch[i:i+1])
        elif self.ec_scorer is not None and candidate_paths:
            c_f, c_g, c_p = self.ec_scorer.extract_batch(candidate_paths)
            for i, p in enumerate(candidate_paths):
                syn_backbone_cache[p] = (c_f[i:i+1], c_g[i:i+1], c_p[i:i+1])

        selected_paths, selected_scores, debug = select_exemplars(
            seg_scores, self.ec_dict, self.ec_scorer, syn_backbone_cache,
            max(1, self.consensus_threshold - 1),
            self.visual_dedup_thresh, self.max_exemplars)

        # ── Step 6: Build Ec ───────────────────────────────────
        emphasis     = self.fewshot_emphasis_weight
        fs_triplet   = few_shot_ec_feats

        # cache few-shot backbone features to disk
        if self.ec_scorer is not None and fs_triplet is not None:
            ff, fg, fp = fs_triplet
            for i, fpath in enumerate(few_shot_paths):
                cp = self.ec_scorer._feat_cache_path(fpath)
                if cp and not os.path.exists(cp):
                    os.makedirs(os.path.dirname(cp) or ".", exist_ok=True)
                    torch.save({"feat":   ff[i:i+1].cpu(),
                                "global": fg[i:i+1].cpu(),
                                "patch":  fp[i:i+1].cpu()}, cp)

        ec_list = []
        rank    = 1

        # Few-shot entries
        for i, p in enumerate(few_shot_paths):
            entry: dict = {
                "path":            p,
                "mean_similarity": float(emphasis)*0.1,
                "rank":            rank,
                "source":          "fewshot",
                "weight":          emphasis,
            }
            # FIX-3: score thực — few-shot[i] làm query, few-shot làm support
            if self.ec_scorer is not None and fs_triplet is not None:
                q = (fs_triplet[0][i:i+1],
                     fs_triplet[1][i:i+1],
                     fs_triplet[2][i:i+1])
                entry["mean_similarity_to_fewshot_backbone"] = round(
                    mean_sim_to_fewshot_backbone(self.ec_scorer, q, fs_triplet), 6)
            ec_list.append(entry)
            rank += 1

        # Synthesized entries
        for p, s in zip(selected_paths, selected_scores):
            entry = {
                "path":            p,
                "mean_similarity": round(float(s), 6)*0.1,
                "rank":            rank,
                "source":          "synthesized",
                "weight":          1.0,
            }
            if self.bioclip is not None:
                entry["donor_class_id"] = donor_ids[p]
            # FIX-3: score thực
            if (self.ec_scorer is not None
                    and fs_triplet is not None
                    and p in syn_backbone_cache):
                entry["mean_similarity_to_fewshot_backbone"] = round(
                    mean_sim_to_fewshot_backbone(
                        self.ec_scorer, syn_backbone_cache[p], fs_triplet), 6)
            ec_list.append(entry)
            rank += 1

        # FIX-5: output format khớp base class Ec
        E_inc = {
            "class_name":          novel_class_name,   # "Geococcyx" ✓
            "class_idx":           class_idx,
            "class_folder":        class_folder_name,
            "num_images_in_class": N,
            "ec_size_requested":   ec_size_requested,
            "ec_size_actual":      len(ec_list),
            "num_fewshot":         N,
            "num_synthesized":     len(selected_paths),
            "donor_cap":           self.max_exemplars,
            "construction_clip":   self.clip is not None,
            "fewshot_emphasis_weight": emphasis,
            "hybrid_lambda":       self.hybrid_lambda,
            "related_base_classes": [
                {"class_key": k, "relevance_score": round(float(s), 4)}
                for k, s in related],
            "Ec":    ec_list,
            "debug": debug,
        }
        if self.bioclip is not None:
            catalog = self.bioclip.catalog
            E_inc.update(vietforest_class_metadata(novel_class_name, catalog))
            image_scores = [
                self.clip_topk_map[os.path.normpath(os.path.abspath(path))]["base_cosine"]
                for path in few_shot_paths
            ]
            E_inc["related_base_classes"] = [
                {
                    **vietforest_class_metadata(class_id, catalog),
                    "class_key": class_id,
                    "prompt": exemplar_taxonomy_prompt(catalog[class_id]),
                    "cosine_similarity": sum(scores[class_id] for scores in image_scores) / N,
                    "relevance_score": round(float(score), 4),
                }
                for class_id, score in related
            ]

        print(f"\nEc = {N} few-shot + {len(selected_paths)} synthesized "
              f"= {len(ec_list)} (requested {ec_size_requested})")

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            # FIX-5: "101.geococcyx_ec.json"
            fname = (f"{novel_class_name}_Ec.json" if self.bioclip is not None
                     else f"{class_idx:03d}.{normalize_name(novel_class_name)}_Ec.json")
            save_json(E_inc, os.path.join(output_dir, fname))
            print(f"Saved: {os.path.join(output_dir, fname)}")

        return E_inc


# ──────────────────────────────────────────────────────────
#  CLI helpers
# ──────────────────────────────────────────────────────────

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def vietforest_class_metadata(class_id: str, catalog: dict) -> dict:
    entry = catalog[class_id]
    return {
        "class_id": class_id,
        "class_name": class_id,
        "scientific_name": entry["scientific_name"],
        "family": entry["family"],
    }


def load_vietforest_topk(topk_path: str, catalog: dict) -> List[str]:
    data = load_json(topk_path)
    base_ids = data.get("base_class_ids")
    if not isinstance(base_ids, list) or not base_ids or len(base_ids) != len(set(base_ids)):
        raise ValueError("BioCLIP top-K JSON must contain a unique list of base_class_ids")
    expected_prompts = {class_id: exemplar_taxonomy_prompt(catalog[class_id]) for class_id in base_ids}
    if data.get("clip_model") != "imageomics/bioclip" or data.get("base_prompts") != expected_prompts:
        raise ValueError("BioCLIP top-K model or base prompts do not match the VietForest taxonomy")
    items = data.get("results")
    if not isinstance(items, list) or not items:
        raise ValueError("BioCLIP top-K JSON must contain support image results")
    paths = set()
    for item in items:
        path = item["image_path"]
        scores = item.get("base_cosine")
        if (not os.path.isabs(path) or path in paths or not isinstance(scores, dict)
                or scores.keys() != expected_prompts.keys()
                or any(not math.isfinite(score) or not -1.000001 <= score <= 1.000001
                       for score in scores.values())):
            raise ValueError(f"Invalid BioCLIP ranking record for {path}")
        paths.add(path)
    return base_ids


def _is_img(f: str) -> bool:
    return f.lower().endswith(IMG_EXTS)

def _get_class_index(folder_name: str) -> Optional[int]:
    m = re.match(r"^(\d+)\.", folder_name.strip())
    return int(m.group(1)) if m else None

def auto_detect_base_classes(base_ec_dir: str, n_base: int = 100) -> List[str]:
    """
    Support 2 layouts:
    (A) Folder per class: 001.xxx/, 002.xxx/, ...
    (B) JSON per class:   001.xxx_Ec.json, 002.xxx_Ec.json, ...
    Also supports plain JSON names: class_name_Ec.json
    """
    entries = os.listdir(base_ec_dir)

    folders = [f for f in entries if os.path.isdir(os.path.join(base_ec_dir, f))]
    folder_classes = sorted(
        [f for f in folders
         if (idx := _get_class_index(f)) is not None and 1 <= idx <= n_base],
        key=_get_class_index
    )
    if folder_classes:
        print(f"Auto-detected {len(folder_classes)} base classes from FOLDERS (1-{n_base})")
        return folder_classes

    jsons = [f for f in entries
             if os.path.isfile(os.path.join(base_ec_dir, f))
             and f.lower().endswith(".json")
             and f.lower() != "ec_all_classes.json"]

    json_classes_num = []
    for fn in jsons:
        m = re.match(r"^(\d+)\.(.*)_(ec|Ec)\.json$", fn)
        if not m:
            continue
        idx = int(m.group(1))
        if 1 <= idx <= n_base:
            json_classes_num.append(f"{idx:03d}.{m.group(2)}")

    json_classes_num = sorted(set(json_classes_num), key=_get_class_index)
    if json_classes_num:
        print(f"Auto-detected {len(json_classes_num)} base classes from JSON (1-{n_base})")
        return json_classes_num

    json_classes_plain = []
    for fn in jsons:
        m = re.match(r"^(.*)_(ec|Ec)\.json$", fn)
        if not m:
            continue
        cls_name = m.group(1).strip()
        if cls_name:
            json_classes_plain.append(cls_name)

    json_classes_plain = sorted(set(json_classes_plain), key=lambda x: x.lower())
    if n_base and n_base > 0:
        json_classes_plain = json_classes_plain[:n_base]

    if json_classes_plain:
        print(f"Auto-detected {len(json_classes_plain)} base classes from JSON (plain names)")
        if n_base and len(json_classes_plain) < n_base:
            print(f"[WARN] Expected {n_base} classes but found {len(json_classes_plain)} in {base_ec_dir}")
        return json_classes_plain

    print(f"Auto-detected 0 base classes from JSON in {base_ec_dir}")
    return []

def auto_detect_incremental_classes(
    inc_root_dir: str, session: int,
    n_base: int = 100, n_per_session: int = 10,
    *, vietforest: bool = False,
) -> List[Tuple[str, str, int]]:
    start = n_base + (session - 1) * n_per_session + 1
    end   = n_base + session * n_per_session
    def session_index(folder: str) -> Optional[int]:
        if not vietforest:
            return _get_class_index(folder)
        class_id = class_id_from_folder(folder)
        return int(class_id) if class_id is not None else None

    result = sorted(
        [(f, os.path.join(inc_root_dir, f), idx)
         for f in os.listdir(inc_root_dir)
         if os.path.isdir(os.path.join(inc_root_dir, f))
         and (idx := session_index(f)) is not None and start <= idx <= end],
        key=lambda x: x[2])
    print(f"Session {session}: {start}–{end} → {len(result)} classes")
    for n, _, _ in result:
        print(f"  {n}")
    return result

def sample_fewshot_images(
    class_dir: str,
    n_shots: int = 10,
    seed: int = 42,
    sampling: str = "random",
) -> List[str]:
    imgs = sorted([os.path.join(class_dir, f)
                   for f in os.listdir(class_dir) if _is_img(f)])
    if not imgs:
        return []
    k = min(n_shots, len(imgs))
    if sampling == "first":
        return imgs[:k]
    if sampling == "random":
        random.seed(seed)
        return random.sample(imgs, k)
    raise ValueError(f"Unsupported few-shot sampling mode: {sampling}")


def main(args):
    if args.no_clip and args.clip_topk_json:
        raise ValueError("--no_clip cannot be combined with --clip_topk_json")
    if args.n_shots <= 0 or args.max_exemplars < 0:
        raise ValueError("Require positive --n_shots and nonnegative --max_exemplars")
    device = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    print(f"Device: {device} | Session: {args.session}")

    bioclip_dir = getattr(args, "bioclip_model_dir", None)
    vietforest_classes = getattr(args, "vietforest_classes", None)
    vietforest = bioclip_dir is not None or vietforest_classes is not None
    catalog = None
    if vietforest:
        if not all([bioclip_dir, vietforest_classes, args.clip_topk_json, args.ec_weights_dir]):
            raise ValueError("VietForest requires --bioclip_model_dir, --vietforest_classes, "
                             "--clip_topk_json and --ec_weights_dir")
        if args.clip_topk_field != "final_topk" or not os.path.isdir(args.ec_weights_dir):
            raise ValueError("VietForest requires final_topk input and an existing EC weights directory")
        catalog = read_classes(vietforest_classes)
        base_classes = load_vietforest_topk(args.clip_topk_json, catalog)
    else:
        base_classes = auto_detect_base_classes(args.base_ec_dir, n_base=args.n_base)
    if not base_classes:
        raise RuntimeError(f"Không tìm thấy base class nào trong {args.base_ec_dir}")

    clip_topk_map = None
    if args.clip_topk_json:
        clip_topk_map = load_clip_topk_json(args.clip_topk_json)

    session_classes = auto_detect_incremental_classes(
        args.inc_root_dir, args.session, args.n_base, args.n_per_session, vietforest=vietforest)
    if not session_classes:
        raise RuntimeError(f"Không tìm thấy class nào cho session {args.session}")
    if vietforest:
        sorted_ids = [class_id_from_folder(folder) for folder, _, _ in session_classes]
        if (len(set(sorted_ids)) != len(sorted_ids) or not set(sorted_ids) <= catalog.keys()
                or set(sorted_ids).intersection(base_classes)):
            raise ValueError("VietForest session requires distinct, known classes outside the base EC")

    synth = ECSynthesizer(
        base_ec_dir=args.base_ec_dir,
        base_classes=base_classes,
        clip_model=args.clip_model,
        clip_pretrained=args.clip_pretrained,
        device=device,
        cache_dir=args.cache_dir,
        n_segments=args.n_segments,
        n_repr_per_seg=args.n_repr_per_seg,
        top_n_classes=args.top_n_classes,
        top_k_per_img=args.top_k_per_img,
        consensus_threshold=args.consensus_t,
        visual_dedup_thresh=args.dedup_thresh,
        max_exemplars=args.max_exemplars,
        top_exemplars_per_seg=args.top_per_seg,
        fewshot_emphasis_weight=args.emphasis,
        hybrid_lambda=args.hybrid_lambda,
        ec_weights_dir=args.ec_weights_dir,
        ec_feat_cache_dir=args.ec_feat_cache_dir,
        clip_topk_map=clip_topk_map,
        clip_topk_field=args.clip_topk_field,
        no_clip=args.no_clip,
        bioclip=VietForestBioCLIP(bioclip_dir, catalog, device) if vietforest else None,
    )

    sampling_mode = args.fewshot_sampling
    if sampling_mode == "auto":
        sampling_mode = "first" if args.clip_topk_json else "random"
    print(f"Few-shot sampling mode: {sampling_mode}")

    all_results = {}
    for cls_folder, cls_dir, cls_idx in session_classes:
        few_shot_paths = sample_fewshot_images(
            cls_dir, args.n_shots, seed=args.seed, sampling=sampling_mode
        )
        if len(few_shot_paths) != args.n_shots:
            raise ValueError(f"{cls_folder} needs {args.n_shots} support images")
        print(f"\n[{cls_folder}]  few-shot: {len(few_shot_paths)} ảnh")
        for fp in few_shot_paths:
            print(f"    {os.path.basename(fp)}")

        res = synth.synthesize(
            class_folder_name=cls_folder,
            class_idx=cls_idx,
            few_shot_paths=few_shot_paths,
            ec_size_requested=len(few_shot_paths) + args.max_exemplars,
            output_dir=args.output_dir,
        )
        res["session"] = args.session
        all_results[res["class_id"] if vietforest else cls_folder] = res

    print(f"\n{'='*60}\nSESSION {args.session} — Tổng kết:\n{'='*60}")
    for cf, res in all_results.items():
        print(f"  {cf:<40} "
              f"fewshot={res.get('num_fewshot',0)} "
              f"syn={res.get('num_synthesized',0)} "
              f"total={res.get('ec_size_actual',0)}")

    summary_path = os.path.join(args.output_dir, f"session_{args.session}_summary.json")
    summary = {
        "session":       args.session,
        "hybrid_lambda": args.hybrid_lambda,
        "construction_clip": not args.no_clip,
        "donor_cap": args.max_exemplars,
        "n_classes":     len(all_results),
        "classes":       list(all_results.keys()),
        "results": {k: {
            "class_name":      v.get("class_name"),
            "class_idx":       v.get("class_idx"),
            "num_fewshot":     v.get("num_fewshot"),
            "num_synthesized": v.get("num_synthesized"),
            "ec_size_actual":  v.get("ec_size_actual"),
            "output_file":     (f"{k}_Ec.json" if vietforest else
                               f"{v.get('class_idx',0):03d}.{normalize_name(v.get('class_name',''))}_ec.json"),
        } for k, v in all_results.items()}
    }
    if vietforest:
        summary["clip_topk_json"] = os.path.abspath(args.clip_topk_json)
        merged_path = os.path.join(args.output_dir, "Ec_all_classes.json")
        merged = load_json(merged_path) if os.path.isfile(merged_path) else {}
        merged.update({class_id: result["Ec"] for class_id, result in all_results.items()})
        save_json(merged, merged_path)
    save_json(summary, summary_path)
    print(f"\nSummary: {summary_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="EC Synthesizer for Incremental Classes",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--base_ec_dir",       type=str, required=True)
    p.add_argument("--inc_root_dir",      type=str, required=True)
    p.add_argument("--output_dir",        type=str, default="output_json/incremental_ec")
    p.add_argument("--cache_dir",         type=str, default=None)
    p.add_argument("--ec_weights_dir",    type=str, default=None)
    p.add_argument("--ec_feat_cache_dir", type=str, default=None)
    p.add_argument("--clip_topk_json",    type=str, default=None)
    p.add_argument("--no_clip", action="store_true",
                   help="Use backbone features instead of CLIP during novel EC construction.")
    p.add_argument("--clip_topk_field",   type=str, default="final_topk",
                   choices=["final_topk", "global_topk"])
    p.add_argument("--clip_model",        type=str, default="ViT-B-32")
    p.add_argument("--clip_pretrained",   type=str, default="laion2b_s34b_b79k")
    p.add_argument("--bioclip_model_dir", type=Path, default=None)
    p.add_argument("--vietforest_classes", type=Path, default=None)
    p.add_argument("--session",           type=int, required=True)
    p.add_argument("--n_base",            type=int, default=100)
    p.add_argument("--n_per_session",     type=int, default=10)
    p.add_argument("--n_shots",           type=int, default=10)
    p.add_argument("--seed",              type=int, default=42)
    p.add_argument("--fewshot_sampling",  type=str, default="auto",
                   choices=["auto", "first", "random"],
                   help="auto: first if --clip_topk_json is set, else random")
    p.add_argument("--n_segments",        type=int,   default=5)
    p.add_argument("--n_repr_per_seg",    type=int,   default=4,
                   help="Số representatives mỗi segment (near/1/3/2/3/far)")
    p.add_argument("--top_n_classes",     type=int,   default=10)
    p.add_argument("--top_k_per_img",     type=int,   default=20)
    p.add_argument("--consensus_t",       type=int,   default=3)
    p.add_argument("--dedup_thresh",      type=float, default=0.90)
    p.add_argument("--max_exemplars", type=int, default=30,
                   help="Maximum number of transferred exemplars, excluding support.")
    p.add_argument("--top_per_seg",       type=int,   default=5)
    p.add_argument("--emphasis",          type=float, default=3.0)
    p.add_argument("--hybrid_lambda",     type=float, default=0.6,
                   help="1.0=thuần magnitude, 0.0=thuần Borda")   # FIX-4
    p.add_argument("--cpu",               action="store_true")
    args = p.parse_args()
    main(args)
