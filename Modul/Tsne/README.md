# t-SNE for ranked EC sizes

## Compare synthesized EC with original images of the same class

```cmd
python "%CD%\Modul\Tsne\plot_exemplars.py" --synth_ec_dir "%CD%\Ec_result\120.fox_sparrow_Ec.json" --original_data "E:\DATASET-FSCIL\CUB_200_2011\building model\test\120.Fox_Sparrow" --weights "%CD%\weights" --feature final --perplexity 10 --output_dir "%CD%\output_json\tsne_fox_sparrow_original_vs_synth"
```

`--original_data` takes the original image folder of the selected class or
the parent directory that contains it. Use one EC class at a time. For tagged
EC, Top K counts only `source="synthesized"` entries, in rank order. For a legacy
untagged EC JSON, the listed images are treated as the method's selection.
The two plotted groups must have separate image files, including by content.

Orange diamonds show selected EC images and blue circles show all supplied
original images of that class. All points use the same L2-normalized backbone
feature branch. One joint t-SNE fit on the largest EC prefix and the original
images supplies the coordinates for every view.

The horizontal coordinate $z_x$ and vertical coordinate $z_y$ are positions
in the fitted 2D embedding, in arbitrary units. Their orientation has no
intrinsic feature meaning. The shading marks positions where the sum of the
distances to the nearest orange and blue points is at most $r$. The radius
$r$ is the median distance to the third non-self neighbor in the joint
embedding, capped at the last available neighbor for smaller inputs. The same
radius is used for all views. `metadata.json` records it and the number of EC
points within that radius of an original point for each view.

## Compare the distributions with DINOv2 and PCA

```cmd
python "%CD%\Modul\Tsne\compare_distribution.py" --synth_ec_dir "%CD%\Ec_result\120.fox_sparrow_Ec.json" --original_data "E:\DATASET-FSCIL\CUB_200_2011\building model\test\120.Fox_Sparrow" --device cuda --output_dir "%CD%\output_json\ec_distribution_dinov2\cub_fox_sparrow"
```

The script uses pretrained DINOv2 ViT-S/14 in the existing `timm` environment.
It encodes each image at 224 × 224, L2-normalizes the 384-dimensional output,
and fits PCA on the original images. Every Top K reuses those axes. The ellipse
encloses at least 90% of the observed original points in the PCA plane.

`metadata.json` reports the empirical energy statistic in the full feature
space. For each Top K, 500 draws compare EC versus original A and original B
versus original A. The subsets have equal size and A and B are disjoint. The
95th percentile summarizes the real-versus-real draws. Four PNGs and per-image
PCA coordinates are saved alongside the metadata for inputs with at least
20 ranked EC entries.

## Ranked EC and mean features

```cmd
python "%CD%\Modul\Tsne\plot_exemplars.py" --synth_ec_dir "%CD%\Ec_result\003.Sooty_Albatross_Ec.json" --weights "%CD%\weights" --feature final
```

Run this command in CMD from the project root with the project environment
activated. `--synth_ec_dir` accepts a per-class EC JSON, a directory of
`*_Ec.json` files, or a merged class-to-EC JSON. The default sizes are 5, 10,
15 and 20 exemplars per class. Each size takes the first entries by ascending
`rank`, with JSON position used when rank is absent.

Each view uses coordinates from one t-SNE fit on the largest displayed prefix
and the available mean vectors. The views share axis scales, so the same
point appears at the same coordinates in each view that includes it.
`--images_per_class` requests a single view with up to the given count per class.

An orange star marks the arithmetic mean feature of the five highest-ranked
EC images for each class with at least five entries. The same star appears
in every view. Blue circles mark the exemplars. For each star, CSV and metadata
record the five source paths.

When an EC provides `source: "fewshot"` labels, an X marks the arithmetic
mean of all labeled few-shot image features for that class, including those
beyond the largest displayed prefix. An EC with untagged entries, such as the
example above, can be plotted using its ranked images. To add a few-shot
centroid to such an input, pass a few-shot-only file or directory with
`--average_ec_dir`. That option declares untagged entries from the separate
input as few-shot. The declaration and source paths appear in the metadata.

The FuzzyModel backbone extracts L2-normalized image features. `--feature`
chooses `final`, `global`, or `patch`. The two marked means use the arithmetic mean
of these features before projection. The projection uses Euclidean distance
and caps perplexity at the number of fitted points minus one.

The default output directory is `output_json/tsne`. Each size gets its own PNG
named `exemplars_tsne_top5.png`, `exemplars_tsne_top10.png`,
`exemplars_tsne_top15.png`, or `exemplars_tsne_top20.png`. The CSV records each
point's rank, coordinates, view membership and feature distance when available.
The metadata records the input provenance, actual number of images in each view
and available few-shot counts.
