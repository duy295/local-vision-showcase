# Cosine selection and cosine prediction

These are the two requested cosine counterparts. Original fuzzy scripts remain
available. Neither script loads CLIP, relation or combiner weights. Feature
extraction uses the same frozen HybridResNetBackbone checkpoint, preprocessing
and per-branch L2 normalization as the original synthesizer.

```powershell
.\env\Scripts\python.exe Modul/Cosine/Ec_synthesizer_cosine.py --base_ec_dir Ec_result --base_class_limit 100 --fewshot_dir "E:/dataset/novel_train_fewshot" --n_shots 10 --backbone_pth weights/backbone_full.pth --output_dir output_json/cosine_ec
.\env\Scripts\python.exe Modul/Cosine/test_cosine.py --ec_json_dir Ec_result --ec_class_limit 100 --novel_ec_dir output_json/cosine_ec --test_dir "E:/dataset/test" --labeled --backbone_pth weights/backbone_full.pth --output_json output_json/cosine_predictions.json
```

For synthesis, provide training-only novel few-shot images in class directories,
or `--fewshot_manifest` using `{image_path,true_class}` JSON records. The first
`--n_shots` images per class are used; test images must never be used here. Base
input accepts per-class EC JSON or class image folders. Base/novel classes and
image content must be separate. Output keeps the original EC JSON layout and
`fewshot`/`synthesized` source fields, and adds metric/source provenance.

Related classes use signed cosine of each few-shot **final** backbone feature to
the base-class mean final feature, following the original no-CLIP class-vote
logic. EC pair scoring uses the existing `backbone.calculate_score.cosine_triplet`:

`(mean(cos(final_q,final_s), cos(global_q,global_s), cos(patch_q,patch_s)) + 1) / 2`

This existing helper maps mean cosine to `[0,1]`. Segment formation, class votes,
Borda/magnitude blending and deduplication reuse the original synthesizer.
Deduplication retains the original signed mean-cosine threshold convention.
Legacy field names containing `fuzzy` in debug objects are compatibility fields;
their values in this variant come from cosine. No text/CLIP blending is used.

Test re-ranks every class's supplied EC candidate images using intra-class mean
cosine pair scores, excluding self, before applying `--image_per_ec` (0 means all)
and ranked segment representative selection (`--num_segments 0` means all).
Thus an input file's old fuzzy rank does not choose the representatives. Supplied
EC files define the available candidate images; this cannot recover train images
that were omitted from an earlier EC file. Pass a complete training candidate EC
when a fresh selection from all training images is intended.
`--ec_class_limit` selects EC class files by numeric class prefix before reading
their image paths. For merged EC JSON, it selects class keys before validating
the selected entries. Excluded classes' stale image paths do not affect a run.

Query scoring averages `cosine_triplet` over the selected support images, with no
fuzzy scoring. Output includes selected paths, cosine priorities, class scores,
predictions and optional metrics. Test labels never change the EC class universe.
Single-image and optional-label manifest inputs are also supported. Queries
overlapping any supplied EC image are rejected by path/content hash, including
copied files. Persisted disk feature caches are disabled to avoid stale data or
same-stem collisions.

For a small check, reduce class/query limits and use `--device cpu`. Tiny runs
test execution; they are not benchmark results.
