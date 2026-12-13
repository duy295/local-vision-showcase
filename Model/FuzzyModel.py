"""Single owner of the backbone, relation network and fuzzy score combiner.

Checkpoint files and parameter names are unchanged.  The legacy scripts used
different combiner temperatures; callers select an explicit profile rather
than silently changing their existing scores.
"""

from pathlib import Path

import torch
import torch.nn.functional as F
import backbone
from backbone.feature_extract import HybridResNetBackbone
from backbone.relation_net import BilinearRelationNet


class ScoreCombinerNet(torch.nn.Module):
    def __init__(self, hidden_dim=64, dropout=0.3, temperature=1.0):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature
        self.net = torch.nn.Sequential(
            torch.nn.Linear(3, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim, hidden_dim // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, scores1, scores2, scores3):
        output = self.net(torch.stack([scores1, scores2, scores3], dim=1))
        return torch.sigmoid(output.squeeze(-1) / self.temperature) * 0.98


PROFILES = {
    "train": (0.3, 1.0),
    "predict": (0.2, 0.5),
    "ec_generate": (0.2, 1.0),
    "pair_test": (0.2, 1.0),
}


def load_checkpoint(module, path, *, device="cpu", allow_partial=False):
    """Read original separate checkpoints, including DataParallel wrappers."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    state = torch.load(path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {key.removeprefix("module."): value for key, value in state.items()}
    module.load_state_dict(state, strict=not allow_partial)


class FuzzyModel(torch.nn.Module):
    """Original three feature branches followed by one shared relation network.

    ``extract`` returns raw backbone features by default. ``score_features``
    accepts (final, global, patch) triples, including normalized triples used
    by Ec_synthesizer. It never changes the caller's normalization convention.
    """

    def __init__(self, *, profile="train", pretrained=False, use_combiner=True):
        super().__init__()
        if profile not in PROFILES:
            raise ValueError(f"Unknown fuzzy profile: {profile!r}")
        self.profile = profile
        self.backbone = HybridResNetBackbone(pretrained=pretrained)
        self.relation = BilinearRelationNet()
        dropout, temperature = PROFILES[profile]
        self.combiner = (ScoreCombinerNet(dropout=dropout, temperature=temperature)
                         if use_combiner else None)

    @property
    def device(self):
        return next(self.parameters()).device

    @classmethod
    def from_checkpoints(cls, backbone_path, relation_path, combiner_path=None,
                         *, device="cpu", profile="predict", allow_partial=False,
                         use_combiner=None, pretrained=False):
        if use_combiner is None:
            use_combiner = bool(combiner_path)
        if use_combiner and not combiner_path:
            raise ValueError("A trained combiner requires combiner_path")
        model = cls(profile=profile, pretrained=pretrained,
                    use_combiner=use_combiner).to(device)
        load_checkpoint(model.backbone, backbone_path, device=device,
                        allow_partial=allow_partial)
        load_checkpoint(model.relation, relation_path, device=device,
                        allow_partial=allow_partial)
        if combiner_path:
            if model.combiner is None:
                raise ValueError("combiner_path requires use_combiner=True")
            load_checkpoint(model.combiner, combiner_path, device=device,
                            allow_partial=allow_partial)
        return model.eval()

    @classmethod
    def load(cls, weights_dir, *, device="cpu", profile="predict"):
        """Load the three original *_full.pth files, strictly and once."""
        root = Path(weights_dir)
        return cls.from_checkpoints(
            root / "backbone_full.pth", root / "relation_full.pth",
            root / "score_combiner_full.pth", device=device, profile=profile)

    def extract(self, images, *, normalize=False):
        triplet = self.backbone(images.to(self.device))
        if normalize:
            triplet = tuple(F.normalize(x.float(), p=2, dim=1) for x in triplet)
        return triplet

    def score_features(self, query, support):
        if len(query) != 3 or len(support) != 3:
            raise ValueError("Expected (final, global, patch) feature triples")
        scores = []
        for q, s in zip(query, support):
            q, s = q.to(self.device), s.to(self.device)
            if q.shape[0] != s.shape[0]:
                if q.shape[0] == 1:
                    q = q.expand(s.shape[0], -1)
                elif s.shape[0] == 1:
                    s = s.expand(q.shape[0], -1)
                else:
                    raise ValueError("Pair batches must match or have one query/support")
            scores.append(self.relation(q, s))
        if self.combiner is None:
            return torch.clamp(sum(scores) / 3.0, 0.0, 1.0)
        return self.combiner(*scores)

    score = score_features

    def forward(self, query, support):
        if isinstance(query, torch.Tensor):
            query = self.extract(query)
        if isinstance(support, torch.Tensor):
            support = self.extract(support)
        return self.score_features(query, support)
