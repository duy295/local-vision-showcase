# Model API

Run commands from the repository root using `env/Scripts/python.exe` on Windows.
The existing scripts in `train/` remain available.

## FuzzyModel

```python
from Model.FuzzyModel import FuzzyModel
model = FuzzyModel.load("weights", device="cpu", profile="predict")
features = model.extract(image_tensor)  # (final, global, patch), raw by default
scores = model.score_features(query_features, support_features)
```

The model owns one backbone, one shared relation network and a combiner. The
`train`, `predict`, `ec_generate`, and `pair_test` profiles preserve the original
combiner dropout/temperature conventions. Inference `predict` uses temperature
0.5; training and EC generation use 1.0. Checkpoint parameter names are unchanged.

## KAN from images

Training needs a directory containing class subfolders, or a JSON manifest:

```json
[
  {"image_path": "E:/dataset/train/class_a/image1.jpg", "true_class": "class_a"},
  {"image_path": "E:/dataset/train/class_b/image2.jpg", "true_class": "class_b"}
]
```

Relative manifest paths resolve relative to the manifest file. Provide at least
five training query images. Training/validation split and normalization use only
this training input. Training/validation queries must be disjoint from EC support,
including copied image content. Use a separate query directory or manifest that
excludes the EC support images. Train and test are separate commands:

```powershell
.\env\Scripts\python.exe Model/Kan-model.py train --train_dir "E:/dataset/train" --weights weights --ec_json_dir Ec_result --embeddings_dir my_fscil_data/output_json/output_json/CUB200 --checkpoint weights/kan_from_images.pth --report output_json/kan_train.json
.\env\Scripts\python.exe Model/Kan-model.py test --test_image "E:/dataset/test/image.jpg" --checkpoint weights/kan_from_images.pth --output_json output_json/kan_prediction.json
.\env\Scripts\python.exe Model/Kan-model.py test --test_dir "E:/dataset/test" --labeled --checkpoint weights/kan_from_images.pth --output_json output_json/kan_test.json
```

The first command loads CLIP and FuzzyModel, builds final/global embedding banks
for the configured EC classes, computes CLIP top-k, reranks each list with fuzzy
query-to-EC mean scores, and constructs the original 41 ranker features. No
intermediate CLIP/fuzzy JSON scripts need to be run manually. `--novel_ec_dir`
adds incremental EC files. `--num_segments 0` uses all stored EC exemplars.

The KAN class is exactly `train.kan_fusion_ranker.KANRanker`. Softmax yields
probabilities conditional on the selected candidate pool. These probabilities
are not a calibration claim. Labels never select candidates or features. A
training target outside the pool raises an error; a test target outside the
pool counts as incorrect. `--top_k` and `--candidate_pool_k` must be selected
using training data only.

The checkpoint stores pipeline settings, model settings, normalization, train
and validation indices, query/support paths and SHA256 image identities. Test
queries overlapping any recorded training/validation query or support image
are rejected, including copied files. Use training-only EC support and CLIP
description embeddings. Existing fuzzy/CLIP checkpoints must likewise have
been fitted without the evaluation images. This program does not infer their
historical provenance.

For quick checks, `--class_limit` and `--images_per_class` limit query collection
from directories. `--ec_class_limit` limits the configured candidate universe
independently. Defaults use CPU; pass `--device cuda` when appropriate. Test
manifests may omit labels. `--labeled` reads directory names for metrics only;
it never limits the candidate classes.

Reusable API: `PipelineConfig`, `ImageScorePipeline`, `build_group_sample`,
`train_ranker`, `predict_group`, `evaluate_samples`, `save_checkpoint`, and
`load_checkpoint` in `Model.kan_model`. A model factory allows the comparison
module to share the same training/split/normalization implementation.

As of 2026-11-20, the KAN-versus-MLP comparison module loads an existing KAN
checkpoint and trains only MLP. It also supports the original legacy KAN
checkpoint format with explicitly supplied CLIP/fuzzy/EC settings. See
[MLP-only usage and limits](../docs/MLP_ONLY_REPORT.md). The standalone KAN
train/test entry point above retains its original role.
