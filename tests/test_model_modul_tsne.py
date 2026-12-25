"""Independent tests for EC parsing, literal averages and one joint t-SNE."""

import csv
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from PIL import Image
import torch
from Modul.Tsne import plot_exemplars as api

torch.set_num_threads(2)


class TSNEExemplarTests(unittest.TestCase):
    def test_per_class_and_merged_sources_preserve_entries_and_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("a.jpg", "b.jpg"):
                (root / name).write_bytes(b"image data is extracted in separate integration check")
            entries = [{"path": "b.jpg", "rank": 2, "source": "synthesized", "weight": 1.},
                       {"path": "a.jpg", "rank": 1, "source": "fewshot", "weight": 3.}]
            single = root / "101.class_a_Ec.json"
            single.write_text(json.dumps({"class_folder": "101.Class_a", "Ec": entries}))
            merged = root / "merged.json"
            merged.write_text(json.dumps({"101.Class_a": entries}))
            a = api.load_ec_entries(single)
            b = api.load_ec_entries(merged)
            self.assertEqual(set(a), {"class_a"})
            for source in (a, b):
                rows = source["class_a"]["entries"]
                self.assertEqual([row["source"] for row in rows], ["fewshot", "synthesized"])
                self.assertEqual(rows[0]["weight"], 3.)
                self.assertEqual(rows[0]["path"], str((root / "a.jpg").resolve()))
                self.assertTrue(rows[0]["source_json"])
            limited = api.load_ec_entries(single, images_per_class=1)
            self.assertEqual(len(limited["class_a"]["entries"]), 1)

    def test_directory_class_limit_and_invalid_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "image.jpg").write_bytes(b"existing path")
            for name in ("a", "b"):
                (root / f"{name}_Ec.json").write_text(json.dumps({"class_name": name, "Ec": ["image.jpg"]}))
            limited = api.load_ec_entries(root, class_limit=1)
            self.assertEqual(len(limited), 1)
            invalid = root / "bad.json"
            invalid.write_text(json.dumps({"class_name": "bad", "Ec": [{"path": "missing.jpg"}]}))
            with self.assertRaises(FileNotFoundError):
                api.load_ec_entries(invalid)
            invalid.write_text(json.dumps({"class_name": "bad", "Ec": []}))
            with self.assertRaises(ValueError):
                api.load_ec_entries(invalid)

    def test_average_is_literal_centroid_in_same_feature_space(self):
        entries = [{"path": "a", "source": "fewshot"}, {"path": "b", "source": "fewshot"},
                   {"path": "donor", "source": "synthesized"}]
        classes = {"bird": {"class_name": "Bird", "entries": entries}}
        features = {"a": np.array([1., 0., 0.], dtype=np.float32),
                    "b": np.array([0., 1., 0.], dtype=np.float32),
                    "donor": np.array([0., 0., 1.], dtype=np.float32)}
        fewshots = {"bird": {"class_name": "Bird", "entries": entries[:2]}}
        vectors, rows = api.build_joint_features(classes, fewshots, features)
        np.testing.assert_array_equal(vectors, [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [.5, .5, 0.]])
        self.assertEqual([row["method"] for row in rows], ["synthesizer_ec"] * 3 + ["average"])
        self.assertEqual(rows[-1]["source_paths"], ["a", "b"])
        self.assertLess(np.linalg.norm(vectors[-1]), 1.)
        self.assertFalse(np.array_equal(vectors[-1], np.stack(list(features.values())).mean(axis=0)))
        explicit = {"bird": {"class_name": "Bird", "entries": [{"path": "a", "source": "fewshot"}]}}
        alternate, _ = api.build_joint_features(classes, explicit, features)
        np.testing.assert_array_equal(alternate[-1], features["a"])
        with self.assertRaises(ValueError):
            api.build_joint_features(classes, {}, features)
        with self.assertRaises(ValueError):
            api.build_joint_features(classes, fewshots, {**features, "a": np.array([np.nan, 0., 0.])})

    def test_projection_fits_all_points_once_and_caps_perplexity(self):
        vectors = np.random.default_rng(12).normal(size=(8, 5)).astype(np.float32)
        with patch.object(api, "TSNE") as tsne:
            tsne.return_value.fit_transform.return_value = np.zeros((8, 2), dtype=np.float32)
            points, effective = api.project_joint(vectors, perplexity=30, seed=17, max_iter=250)
            self.assertEqual(points.shape, (8, 2))
            self.assertEqual(effective, 7.)
            tsne.assert_called_once()
            tsne.return_value.fit_transform.assert_called_once_with(vectors)
            self.assertEqual(tsne.call_args.kwargs["random_state"], 17)
        first, _ = api.project_joint(vectors, perplexity=2, seed=17, max_iter=250)
        second, _ = api.project_joint(vectors, perplexity=2, seed=17, max_iter=250)
        np.testing.assert_array_equal(first, second)
        with self.assertRaises(ValueError):
            api.project_joint(vectors[:2])
        with self.assertRaises(ValueError):
            api.project_joint(vectors, max_iter=249)

    def test_plot_artifact_has_valid_png_and_class_mapping(self):
        points = np.array([[0., 0.], [1., 2.], [0.5, 1.]])
        rows = [{"class_key": "bird", "method": "synthesizer_ec"},
                {"class_key": "bird", "method": "synthesizer_ec"},
                {"class_key": "bird", "method": "average"}]
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "plot.png"
            mapping = api.plot_joint(points, rows, target)
            self.assertEqual(mapping, {0: "bird"})
            with Image.open(target) as image:
                self.assertEqual(image.format, "PNG")
                self.assertGreater(image.width, 1000)
                image.verify()

    def test_provenance_flag_compares_actual_average_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("a.png", "b.png"):
                Image.new("RGB", (4, 4), color="blue").save(root / name)
            selected = {"class_name": "Bird", "Ec": [{"path": "a.png", "source": "fewshot"},
                                                       {"path": "b.png", "source": "fewshot"}]}
            source = root / "selected.json"
            source.write_text(json.dumps(selected))
            same = root / "same_paths.json"
            same.write_text(json.dumps(selected))
            different = root / "different_paths.json"
            different.write_text(json.dumps({"class_name": "Bird", "Ec": [{"path": "a.png", "source": "fewshot"}]}))
            for average, expected in ((source, True), (same, True), (different, False)):
                output = root / average.stem
                with patch.object(api.FuzzyModel, "load") as load, \
                     patch.object(api, "project_joint") as project, \
                     patch.object(api, "plot_joint", return_value={0: "bird"}):
                    load.return_value.extract.return_value = tuple(torch.ones((1, 3)) for _ in range(3))
                    project.side_effect = lambda X, **kwargs: (np.zeros((X.shape[0], 2)), 2.)
                    api.main(["--synth_ec_dir", str(source), "--average_ec_dir", str(average),
                              "--output_dir", str(output)])
                metadata = json.loads((output / "metadata.json").read_text())
                self.assertEqual(metadata["average_uses_same_selected_images"], expected)

    def test_default_average_uses_full_fewshot_set_before_ec_image_limit(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, color in (("a.png", "red"), ("b.png", "green"), ("c.png", "blue")):
                Image.new("RGB", (4, 4), color=color).save(root / name)
            source = root / "selected.json"
            source.write_text(json.dumps({"class_name": "Bird", "Ec": [
                {"path": "c.png", "rank": 1, "source": "synthesized"},
                {"path": "a.png", "rank": 2, "source": "fewshot"},
                {"path": "b.png", "rank": 3, "source": "fewshot"}]}))
            with patch.object(api.FuzzyModel, "load") as load, \
                 patch.object(api, "project_joint") as project, \
                 patch.object(api, "plot_joint", return_value={0: "bird"}):
                def feature(tensor, **kwargs):
                    channel = tensor.mean(dim=(2, 3)).argmax(dim=1)
                    result = torch.eye(3)[channel]
                    return result, result.clone(), result.clone()
                load.return_value.extract.side_effect = feature
                project.side_effect = lambda X, **kwargs: (np.zeros((X.shape[0], 2)), 1.)
                api.main(["--synth_ec_dir", str(source), "--images_per_class", "1", "--output_dir", str(root / "output")])
                features = project.call_args.args[0]
            np.testing.assert_array_equal(features[0], [0., 0., 1.])
            np.testing.assert_array_equal(features[-1], [.5, .5, 0.])
            metadata = json.loads((root / "output/metadata.json").read_text())
            average = [row for row in metadata["points"] if row["method"] == "average"][0]
            self.assertEqual(set(average["source_paths"]), {str((root / "a.png").resolve()), str((root / "b.png").resolve())})
            self.assertTrue(all(entry["source"] == "fewshot" for entry in average["ec_entries"]))

    def test_original_untagged_ec_compares_four_ranked_prefixes_in_one_projection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for rank in range(1, 26):
                Image.new("RGB", (4, 4), color=(rank, rank ** 2 % 256, 0)).save(
                    root / f"image_{rank:02d}.png"
                )
            entries = [{"path": f"image_{rank:02d}.png", "rank": rank}
                       for rank in range(25, 0, -1)]
            source = root / "003.Sooty_Albatross_Ec.json"
            original = json.dumps({"class_name": "003.Sooty_Albatross", "Ec": entries})
            source.write_text(original, encoding="utf-8")
            output = root / "out"
            points = np.arange(42, dtype=np.float32).reshape(21, 2)
            limits_by_plot = {}
            original_savefig = Figure.savefig

            def inspect_plot(figure, filename, **kwargs):
                original_savefig(figure, filename, **kwargs)
                axis = figure.axes[0]
                limits_by_plot[Path(filename).name] = (axis.get_xlim(), axis.get_ylim())
                legend_titles = [legend.get_title().get_text() for legend in figure.findobj(Legend)]
                self.assertNotIn("Class", legend_titles)

            with patch.object(api.FuzzyModel, "load") as load, \
                 patch.object(api, "project_joint", return_value=(points, 20.)) as project, \
                 patch.object(Figure, "savefig", autospec=True, side_effect=inspect_plot):
                load.return_value.extract.side_effect = lambda images, **kwargs: (images[:, :, 0, 0],) * 3
                api.main(["--synth_ec_dir", str(source), "--output_dir", str(output)])

            project.assert_called_once()
            projected_features = project.call_args.args[0]
            self.assertEqual(projected_features.shape, (21, 3))
            self.assertTrue(np.all(np.diff(projected_features[:20, 0]) > 0))
            np.testing.assert_allclose(projected_features[-1], projected_features[:5].mean(axis=0))
            self.assertEqual(load.return_value.extract.call_count, 20)
            self.assertEqual(source.read_text(encoding="utf-8"), original)

            metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
            sizes = [5, 10, 15, 20]
            self.assertEqual(metadata["ec_sizes"], sizes)
            self.assertEqual(metadata["ec_image_counts_by_size"],
                             {str(size): {"sooty_albatross": size} for size in sizes})
            self.assertEqual(metadata["average_input_kind"], "unavailable")
            self.assertEqual(metadata["average_fewshot_counts"], {})
            self.assertEqual(metadata["counts"]["average"], 0)
            self.assertEqual(metadata["counts"]["top5_ec_mean"], 1)

            with (output / "coordinates.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 21)
            for rank, (row, point) in enumerate(zip(rows[:20], points[:20]), 1):
                self.assertEqual(row["method"], "synthesizer_ec")
                self.assertEqual(row["source"], "unspecified")
                self.assertEqual(Path(row["image_path"]).name, f"image_{rank:02d}.png")
                self.assertEqual(int(row["rank"]), rank)
                self.assertEqual(int(row["ec_position"]), rank)
                self.assertEqual(json.loads(row["ec_sizes"]), [size for size in sizes if rank <= size])
                self.assertEqual((float(row["x"]), float(row["y"])), tuple(point))
                expected_distance = np.linalg.norm(projected_features[rank - 1] - projected_features[-1])
                self.assertAlmostEqual(float(row["distance_to_top5_mean"]), expected_distance, places=6)
            centroid = rows[-1]
            self.assertEqual(centroid["method"], "top5_ec_mean")
            self.assertEqual(centroid["source"], "top5_ec_arithmetic_mean")
            self.assertEqual(json.loads(centroid["ec_sizes"]), sizes)
            self.assertEqual(json.loads(centroid["source_paths"]),
                             [row["image_path"] for row in rows[:5]])
            self.assertEqual((float(centroid["x"]), float(centroid["y"])), tuple(points[-1]))
            self.assertEqual(centroid["distance_to_top5_mean"], "")
            names = [f"exemplars_tsne_top{size}.png" for size in sizes]
            self.assertEqual(set(limits_by_plot), set(names))
            self.assertEqual(len(set(limits_by_plot.values())), 1)
            self.assertEqual({path.name for path in output.glob("*.png")}, set(names))
            for name in names:
                with Image.open(output / name) as plot:
                    plot.verify()

    def test_joint_comparison_projects_selected_ec_and_original_images_together(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            train = root / "train"
            originals = train / "120.Fox_Sparrow"
            originals.mkdir(parents=True)
            (train / "119.Other_sparrow").mkdir()
            original_paths = [originals / f"original_{number}.png" for number in range(3)]
            for number, path in enumerate(original_paths):
                Image.new("RGB", (4, 4), color=(0, 20 + number, 190)).save(path)

            donation_paths = [root / f"donor_{rank:02d}.png" for rank in range(2, 23)]
            for rank, path in enumerate(donation_paths, 2):
                Image.new("RGB", (4, 4), color=(190, rank, 0)).save(path)
            entries = [dict(path=path.name, rank=rank, source="synthesized")
                       for rank, path in enumerate(donation_paths, 2)]
            entries.append(dict(path=str(original_paths[0]), rank=1, source="fewshot"))
            source = root / "120.fox_sparrow_Ec.json"
            source.write_text(json.dumps(dict(class_folder="120.Fox_Sparrow", Ec=entries[::-1])),
                              encoding="utf-8")
            output = root / "output"
            points = np.random.default_rng(9).normal(size=(23, 2)).astype(np.float32)
            with patch.object(api.FuzzyModel, "load") as load, \
                 patch.object(api, "project_joint", return_value=(points, 4.)) as project:
                load.return_value.extract.return_value = (torch.ones((1, 3)),) * 3
                api.main(["--synth_ec_dir", str(source), "--original_data", str(train),
                          "--output_dir", str(output)])

            project.assert_called_once()
            self.assertEqual(project.call_args.args[0].shape, (23, 3))
            self.assertEqual(load.return_value.extract.call_count, 23)
            with (output / "coordinates.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual({row["method"] for row in rows}, {"synthesizer_ec", "original_data"})
            self.assertEqual({row["class_key"] for row in rows}, {"fox_sparrow"})
            synthetic_rows = [row for row in rows if row["method"] == "synthesizer_ec"]
            original_rows = [row for row in rows if row["method"] == "original_data"]
            self.assertEqual([Path(row["image_path"]) for row in synthetic_rows],
                             [path.resolve() for path in donation_paths[:20]])
            self.assertEqual({Path(row["image_path"]) for row in original_rows},
                             {path.resolve() for path in original_paths})
            self.assertEqual([int(row["rank"]) for row in synthetic_rows], list(range(2, 22)))
            self.assertEqual(json.loads(synthetic_rows[5]["ec_sizes"]), [10, 15, 20])
            self.assertTrue(all(json.loads(row["ec_sizes"]) == [5, 10, 15, 20] for row in original_rows))
            names = {f"exemplars_tsne_top{size}.png" for size in (5, 10, 15, 20)}
            self.assertEqual({path.name for path in output.glob("*.png")}, names)
            for name in names:
                with Image.open(output / name) as plot:
                    plot.verify()

    def test_shared_local_region_only_draws_where_both_groups_are_nearby(self):
        synthetic = np.array([[0., 0.], [.5, 0.]])
        nearby_original = synthetic + [0., .3]
        distant_original = synthetic + [0., 4.]
        axis = Figure().subplots()
        self.assertFalse(api.draw_shared_local_region(axis, synthetic, distant_original, 1., (0., 2.), 3.))
        self.assertEqual(len(axis.collections), 0)
        self.assertTrue(api.draw_shared_local_region(axis, synthetic, nearby_original, 1., (0., 2.), 3.))
        self.assertGreater(len(axis.collections), 0)

    def test_joint_comparison_rejects_a_selected_image_shared_with_original_data(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            originals = root / "120.Fox_Sparrow"
            originals.mkdir()
            original_paths = [originals / f"original_{number}.png" for number in range(3)]
            for number, path in enumerate(original_paths):
                Image.new("RGB", (4, 4), color=(0, number, 200)).save(path)
            Image.new("RGB", (4, 4), color="orange").save(root / "donor.png")
            copied_original = root / "copied_original.png"
            copied_original.write_bytes(original_paths[0].read_bytes())
            source = root / "120.fox_sparrow_Ec.json"
            for shared_image in (original_paths[0], copied_original):
                with self.subTest(shared_image=shared_image.name):
                    source.write_text(json.dumps(dict(class_folder="120.Fox_Sparrow", Ec=[
                        dict(path=str(shared_image), source="synthesized"),
                        dict(path="donor.png", source="synthesized")])), encoding="utf-8")
                    with patch.object(api.FuzzyModel, "load") as load:
                        with self.assertRaisesRegex(ValueError, "Image appears in both"):
                            api.main(["--synth_ec_dir", str(source), "--original_data", str(originals),
                                      "--output_dir", str(root / "output")])
                        load.assert_not_called()

    def test_missing_fewshot_default_and_explicit_donor_sources_fail(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.new("RGB", (4, 4)).save(root / "a.png")
            source = root / "donor.json"
            source.write_text(json.dumps({"class_name": "Bird", "Ec": [{"path": "a.png", "source": "synthesized"}]}))
            with patch.object(api.FuzzyModel, "load") as load:
                with self.assertRaises(ValueError):
                    api.main(["--synth_ec_dir", str(source), "--output_dir", str(root / "output")])
                load.assert_not_called()
            fewshots = root / "fewshots.json"
            fewshots.write_text(json.dumps({"class_name": "Bird", "Ec": [{"path": "a.png", "source": "fewshot"}]}))
            with patch.object(api.FuzzyModel, "load") as load:
                with self.assertRaises(ValueError):
                    api.main(["--synth_ec_dir", str(fewshots), "--average_ec_dir", str(source),
                              "--output_dir", str(root / "output")])
                load.assert_not_called()

    def test_explicit_untagged_inputs_are_declared_fewshot_with_provenance(self):
        full = {"bird": {"class_name": "Bird", "entries": [
            {"path": "fewshot.jpg", "source": "fewshot"},
            {"path": "donor.jpg", "source": "synthesized"}]}}
        explicit = {"bird": {"class_name": "Bird", "entries": [
            {"path": "different_fewshot.jpg", "source": "unspecified"}]}}
        average = api.select_fewshot_sources(full, explicit)
        entry = average["bird"]["entries"][0]
        self.assertEqual(entry["source"], "fewshot")
        self.assertEqual(entry["source_original"], "unspecified")
        self.assertEqual(entry["fewshot_declaration"], "explicit_average_ec_dir")
        with self.assertRaises(ValueError):
            api.select_fewshot_sources(full, {})
        with self.assertRaises(ValueError):
            api.select_fewshot_sources(explicit)


if __name__ == "__main__":
    unittest.main(verbosity=2)
