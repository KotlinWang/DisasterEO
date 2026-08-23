import ast
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from script.train_disastereo import partition_dataset, write_protocol_record
from script.disastereo.experiment import (
    reliada_component_flags,
    select_post_disaster_evidence,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class LabelWithholdingTests(unittest.TestCase):
    def test_unlabeled_target_dataset_never_requests_a_label_path(self):
        try:
            from dataset.make_data_loader_baseline import (
                MultimodalDamageAssessmentDataset,
            )
        except ModuleNotFoundError as error:
            self.skipTest(f"Project dependencies are not installed: {error.name}")

        opened_paths = []

        def recording_loader(path):
            opened_paths.append(Path(path))
            if "post-event-sar" in Path(path).parts:
                return np.zeros((8, 8), dtype=np.float32)
            return np.zeros((8, 8, 3), dtype=np.float32)

        dataset = MultimodalDamageAssessmentDataset(
            dataset_path="/dataset",
            data_list=["hawaii_0001"],
            crop_size=4,
            type="train",
            data_loader=recording_loader,
            load_labels=False,
        )

        sample = dataset[0]

        self.assertEqual(len(sample), 4)
        self.assertEqual(len(opened_paths), 3)
        self.assertFalse(
            any("target" in path.parts for path in opened_paths),
            opened_paths,
        )

    def test_partition_has_no_training_holdout_with_target_labels(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "train.txt").write_text(
                "source_a\nhawaii_a\n",
                encoding="utf-8",
            )
            (root / "val.txt").write_text(
                "source_b\nlibya_a\nmarshall_a\n",
                encoding="utf-8",
            )
            cfg = {
                "root_dir": str(root),
                "train_list": "train.txt",
                "val_list": "val.txt",
                "target_event_list": ["hawaii", "libya", "marshall"],
            }

            partition_dataset(cfg)

        self.assertEqual(cfg["source_data_name_list"], ["source_a", "source_b"])
        self.assertEqual(
            cfg["target_unlabeled_data_name_list"],
            ["hawaii_a", "libya_a", "marshall_a"],
        )
        self.assertNotIn("holdout_data_name_list", cfg)
        self.assertNotIn("target_data_name_list", cfg)

    def test_protocol_record_declares_fixed_epoch_selection(self):
        cfg = {
            "source_data_name_list": ["source_a"],
            "target_unlabeled_data_name_list": ["hawaii_a"],
            "target_event_list": ["hawaii"],
            "damagenet_epochs": 105,
            "reliada_epochs": 105,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir)
            write_protocol_record(cfg, "config.yaml", output_dir)
            protocol = json.loads(
                (output_dir / "protocol.json").read_text(encoding="utf-8")
            )

        self.assertFalse(protocol["target_labels_used_for_training"])
        self.assertFalse(protocol["target_labels_used_for_model_selection"])
        self.assertEqual(protocol["relia_da_selection"], "final epoch (105)")
        self.assertIn("original ReliaDA", protocol["target_pseudo_label_objective"])
        self.assertIn("original ReliaDA", protocol["domain_alignment_objective"])

    def test_modality_interventions_match_the_declared_table_v_inputs(self):
        optical = object()
        sar = object()

        self.assertEqual(
            select_post_disaster_evidence(optical, sar, "optical_sar"),
            (optical, sar),
        )
        self.assertEqual(
            select_post_disaster_evidence(optical, sar, "optical"),
            (optical, optical),
        )
        self.assertEqual(
            select_post_disaster_evidence(optical, sar, "sar"),
            (sar, sar),
        )

    def test_reliada_ablation_flags_reject_ema_without_a_teacher(self):
        with self.assertRaises(ValueError):
            reliada_component_flags(
                {
                    "reliada_components": {
                        "cpg": False,
                        "dad": True,
                        "ema": True,
                    }
                }
            )


class TrainingEntryPointTests(unittest.TestCase):
    def test_original_training_objectives_are_preserved(self):
        damagenet_source = (
            REPOSITORY_ROOT / "script/disastereo/train_damagenet.py"
        ).read_text(encoding="utf-8")
        reliada_source = (
            REPOSITORY_ROOT / "script/disastereo/train_reliada.py"
        ).read_text(encoding="utf-8")

        self.assertIn("final_loss = final_loss + loss_loc", damagenet_source)
        self.assertIn("labels1 = labels_clf.clone()", damagenet_source)
        self.assertIn("F.mse_loss", damagenet_source)
        self.assertIn("CosineAnnealingWarmRestarts", damagenet_source)

        self.assertEqual(reliada_source.count("self._generate_pseudo_labels("), 2)
        self.assertIn("hard_targets_loc", reliada_source)
        self.assertIn("loss_tgt_ce_loc", reliada_source)
        self.assertIn("loss_src_clf_aux", reliada_source)
        self.assertIn("loss_tgt_ce_clf_aux", reliada_source)
        self.assertIn("def kd_loss", reliada_source)
        self.assertIn("source_label = 0.9", reliada_source)
        self.assertIn("target_label = 0.1", reliada_source)
        self.assertIn("adv_target", reliada_source)
        self.assertIn("CosineAnnealingWarmRestarts", reliada_source)

    def test_original_reliada_hyperparameters_are_preserved(self):
        import yaml

        for name in (
            "disastereo_resnet18.yaml",
            "disastereo_mobilenetv4.yaml",
            "disastereo_pvtv2_b3.yaml",
        ):
            path = REPOSITORY_ROOT / "configs" / name
            config = yaml.safe_load(path.read_text(encoding="utf-8"))
            self.assertEqual(config["sup_only_epoch"], 0, path)
            self.assertEqual(config["ema_update_freq"], 1, path)
            self.assertEqual(config["kd_temperature"], 4.0, path)
            self.assertEqual(config["kd_alpha"], 0.5, path)
            self.assertEqual(config["distillation_start_epoch"], 5, path)

    def test_training_functions_do_not_call_post_training_evaluation(self):
        training_files = [
            REPOSITORY_ROOT / "script/disastereo/train_damagenet.py",
            REPOSITORY_ROOT / "script/disastereo/train_reliada.py",
            *sorted((REPOSITORY_ROOT / "script/adaptation").glob("train_*.py")),
            *sorted((REPOSITORY_ROOT / "script/change").glob("train_*.py")),
            *sorted((REPOSITORY_ROOT / "script/segmentation").glob("train_*.py")),
        ]

        for path in training_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            training_functions = [
                node
                for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef) and node.name == "training"
            ]
            self.assertTrue(training_functions, path)

            for function in training_functions:
                called_methods = {
                    node.func.attr
                    for node in ast.walk(function)
                    if isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                }
                self.assertNotIn("validation", called_methods, path)
                self.assertNotIn("evaluate_after_training", called_methods, path)

                string_literals = {
                    node.value
                    for node in ast.walk(function)
                    if isinstance(node, ast.Constant)
                    and isinstance(node.value, str)
                }
                self.assertFalse(
                    any("best_model.pth" in value for value in string_literals),
                    path,
                )

    def test_adaptation_entry_points_use_unlabeled_target_datasets(self):
        adaptation_files = [
            REPOSITORY_ROOT / "script/disastereo/train_reliada.py",
            *sorted((REPOSITORY_ROOT / "script/adaptation").glob("train_*.py")),
        ]
        for path in adaptation_files:
            source = path.read_text(encoding="utf-8")
            self.assertIn("load_labels=False", source, path)

    def test_every_experiment_matrix_uses_the_fixed_epoch_entry_point(self):
        import yaml

        matrices = sorted(
            (REPOSITORY_ROOT / "configs/experiments").glob("*.yaml")
        )
        self.assertTrue(matrices)
        for path in matrices:
            matrix = yaml.safe_load(path.read_text(encoding="utf-8"))
            ids = [experiment["id"] for experiment in matrix["experiments"]]
            self.assertEqual(len(ids), len(set(ids)), path)
            for experiment in matrix["experiments"]:
                stages = experiment.get("overrides", {}).get(
                    "run_stages",
                    ["damagenet", "reliada"],
                )
                self.assertTrue(set(stages) <= {"damagenet", "reliada"}, path)

    def test_table_iii_manifest_is_explicit_about_executable_and_missing_rows(self):
        import yaml

        path = REPOSITORY_ROOT / "configs/experiments/table_iii.yaml"
        matrix = yaml.safe_load(path.read_text(encoding="utf-8"))
        experiments = matrix["experiments"]
        ids = [experiment["id"] for experiment in experiments]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(matrix["common_arguments"]["train_batch_size"], 4)
        self.assertEqual(matrix["common_arguments"]["crop_size"], 640)
        self.assertEqual(matrix["common_arguments"]["epochs"], 105)
        self.assertTrue(matrix["common_arguments"]["evaluate_after_training"])

        for experiment in experiments:
            entrypoint = REPOSITORY_ROOT / experiment["entrypoint"]
            self.assertTrue(entrypoint.is_file(), entrypoint)
            source = entrypoint.read_text(encoding="utf-8")
            self.assertIn("CosineAnnealingLR", source, entrypoint)
            self.assertNotIn("CosineAnnealingWarmRestarts", source, entrypoint)
            self.assertIn("'--target_event_list', nargs='+'", source, entrypoint)
            self.assertIn("Mean_F1_socore", source, entrypoint)
            self.assertIn("self.deep_model.eval()", source, entrypoint)
            self.assertLess(
                source.index("trainer.training()"),
                source.index("trainer.evaluate_after_training()"),
            )

        unavailable = {
            row["method"] for row in matrix["unavailable_rows"]
        }
        self.assertEqual(
            unavailable,
            {
                "SAM-CD",
                "BGPLL",
                "ReliaDA on UNetFormer",
                "ReliaDA on UrbanSSF",
                "ReliaDA on SiamCRNN",
                "ReliaDA on DamageCAT",
            },
        )


if __name__ == "__main__":
    unittest.main()
