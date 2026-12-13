# Compare a trained KAN with an MLP

The comparison loads an existing KAN in evaluation mode, freezes its parameters,
and **trains only the MLP**. It never retrains KAN or creates a KAN optimizer.
Select the reference checkpoint explicitly with `--kan_checkpoint`.

## Existing legacy KAN weights

For checkpoints such as `weights/kan_fusion_ranker.pth`, supply the image-scoring
pipeline explicitly because the legacy checkpoint did not record it:

```powershell
.\env\Scripts\python.exe Modul/KAN_vs_MLP/compare.py train --kan_checkpoint weights/kan_fusion_ranker.pth --train_manifest train_queries.json --weights weights --ec_json_dir training_ec_candidates --embeddings_dir my_fscil_data/output_json/output_json/CUB200 --epochs 50 --output_dir weights/kan_vs_mlp_existing
.\env\Scripts\python.exe Modul/KAN_vs_MLP/compare.py test --test_dir "E:/dataset/test" --labeled --checkpoint_dir weights/kan_vs_mlp_existing --output_json output_json/kan_vs_mlp_test.json
```

`--weights`, `--ec_json_dir`, and `--embeddings_dir` are required for legacy KAN.
Optional pipeline settings include CLIP model/pretrained, top-k and EC limits.
`candidate_pool_k` is taken from the legacy checkpoint; a conflicting override
is rejected. Default CLIP top-k equals that candidate-pool size. Both branches
use the declared pipeline and exactly the checkpoint's normalization and KAN
front-end settings. The legacy weight file is trusted local input, loaded using
the original NumPy checkpoint convention.

The MLP gets a **new** training/validation split from the supplied training
queries (`--seed 42`, `--val_ratio 0.2` by default). It does not refit normalization.
Defaults are 50 MLP epochs, learning rate 0.001, weight decay 0.0001 and patience
10; known auxiliary/loss coefficients are taken from the legacy configuration.
Historical KAN query images, split, seed and pipeline were not saved in these
legacy files. The report therefore records `shared_inputs_verified: true`,
`shared_protocol_verified: false` and `kan_training_provenance_verified: false`.
It does not claim identical historical training or independently verified KAN
test provenance. Current evaluation guards cover MLP training queries and the
declared EC supports only.

## Model-format KAN checkpoints

For a checkpoint created by `Model/Kan-model.py`, pipeline, model settings,
normalization, seed and fixed train/validation indices are inherited directly:

```powershell
.\env\Scripts\python.exe Modul/KAN_vs_MLP/compare.py train --kan_checkpoint weights/kan_from_images.pth --train_manifest original_training_queries.json --epochs 50 --output_dir weights/kan_vs_mlp_existing
```

The provided queries must match all recorded KAN training/validation query
images. Input order is mapped back to the saved order, and content hashes are
checked. Copies under another path are accepted only with identical content and
recorded in the query mapping. EC support paths/content must also match. Missing
targets, invalid split partitions or invalid normalization are rejected.
No normalization is fitted again. Explicit pipeline settings, seed or validation
ratio must match the saved values. Reference checkpoints did not save per-query
labels, so historical label values cannot be checked; the report states this.

For Model-format references, unspecified MLP training settings come from the
reference. `--epochs`, `--lr`, `--weight_decay` and `--patience` can explicitly
change the MLP training budget. Differences are recorded in the reference marker;
the immutable input/split/normalization/loss protocol is still checked.

## Outputs and architecture

Use a fresh output directory that does not contain the reference input. The
command preserves the source and copies it **byte for byte** to `kan.pth`, writes
the trained `mlp.pth`, and reports parameter counts and validation results in
`train_comparison.json`. Legacy runs also write `kan_context.json`: this declares
the current pipeline and evaluation exclusions without inventing KAN history.
Keep that file with both checkpoints. File and weight hashes reject mismatched
KAN/MLP/context pairs. Existing output files and input/output aliases are rejected.

KAN is exactly `Model.kan_model.KANRanker`, an alias of the original canonical
class. MLP retains the revised implementation's modality/attention front-end and
Linear/SiLU/Dropout head. See [the implementation audit](../../docs/KAN_IMPLEMENTATION_AUDIT.md)
for the old/revised front-end checkpoint prefix difference. The source revised
tree, original ranker scripts and backbone are unchanged.

Test computes image signals once for both branches. `--test_image` predicts an
unlabeled image; `--test_manifest` accepts optional labels; directory labels are
used only with `--labeled`. Probabilities are softmax over the candidate pool.
Training queries must be disjoint from support, and test queries must be disjoint
from all recorded current query/support images, including copies. Supply only
training images for MLP training and EC support. Tiny runs check execution and
do not establish that either model is more accurate.

Load a complete comparison, including legacy context, with:

```python
from Modul.KAN_vs_MLP.compare import load_comparison_pair
models, checkpoints = load_comparison_pair("weights/kan_vs_mlp_existing")
```

For an individual MLP checkpoint use `Model.kan_model.load_checkpoint` with this
module's `build_model` factory. Model-format `kan.pth` is also compatible with
`Model/Kan-model.py test`; a raw legacy KAN requires this comparison module's
context and is not silently converted into Model format.
