# t-SNE for ranked EC sizes and few-shot averages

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
in every view. Blue circles mark the exemplars. Each view outlines the
closest displayed exemplar per class using Euclidean distance in the original
feature space. For each star, CSV and metadata record the five source paths.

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
