"""Stream full CIFAR-100 query features from disk into RelationKAN batches."""

import torch


class _LazyQueryFeatures:
    """Expose the indexed part of the existing query-feature tensor contract.

    Each requested row is backed by a content-addressed, memory-mapped cache.
    Only the current mini-batch is copied to the model device.
    """

    def __init__(self, cache, identities, device):
        self.cache = cache
        self.identities = identities
        self.device = torch.device(device)
        self.dtype = torch.float32

    def __len__(self):
        return len(self.identities)

    def __getitem__(self, indices):
        if torch.is_tensor(indices):
            indices = indices.tolist()
        if isinstance(indices, int):
            return self[[indices]][0]
        rows = [self.identities[i] for i in indices]
        return self.cache.get_by_identity(rows).to(self.device)


class CifarQueryBatches:
    """Match QueryBatches' training/evaluation interface without eager features.

    ``items`` contains label-independent CLIP candidate IDs, scores and ranks,
    together with target indices computed after retrieval. All candidate metadata
    fits on the GPU, whereas query feature storage stays memory-mapped on disk.
    """

    def __init__(self, samples, items, bank, identities, cache, args):
        if not samples:
            raise ValueError("Expected at least one CIFAR query")
        self.samples = samples
        self.bank = bank
        self.device = torch.device(args.device)
        self.candidate_ids = items["candidate_ids"].to(device=self.device, dtype=torch.long)
        self.clip_scores = items["clip_scores"].to(device=self.device, dtype=torch.float32)
        self.clip_ranks = items["clip_ranks"].to(device=self.device, dtype=torch.long)
        self.targets = items["target_indices"].to(device=self.device, dtype=torch.long)

        if (self.candidate_ids.ndim != 2 or self.candidate_ids.shape[0] != len(samples)
                or self.clip_scores.shape != (*self.candidate_ids.shape, 2)
                or self.clip_ranks.shape != self.clip_scores.shape
                or self.targets.shape != (len(samples),)):
            raise ValueError("CIFAR candidate tensors do not match query rows")

        paths = [sample["image_path"] for sample in samples]
        refs = cache.ensure(paths, identities)
        self.features = _LazyQueryFeatures(cache, refs, self.device)
        self.support_ids = torch.tensor([
            bank.identity_indices.get(identity, -1) for identity in refs
        ], dtype=torch.long, device=self.device)
        cache.release_model()

    def query_features(self, indices):
        return self.features[indices]

    def forward(self, model, indices, projected_support=None):
        query = self.query_features(indices)
        index = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        return model(query, self.bank.features, self.candidate_ids[index],
                     self.clip_scores[index], self.clip_ranks[index], self.bank.members,
                     self.support_ids[index], projected_support=projected_support)
