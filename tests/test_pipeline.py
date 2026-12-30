"""Lightweight dataset and evaluation validation tests for RF-Sense.

Run with:
    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder

from src.evaluate_models import (
    EXPECTED_CLASSES,
    EXPECTED_COLS,
    EXPECTED_FEATURES,
    EXPECTED_ROWS,
    METADATA_COLS,
    RANDOM_SEED,
    build_models,
    load_and_validate_dataset,
    run_evaluation,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = REPO_ROOT / "data" / "SDR_Source_Classification_Dataset.csv"
RESULTS_JSON = REPO_ROOT / "results" / "evaluation_summary.json"


class TestDatasetValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df, cls.feature_cols = load_and_validate_dataset(CSV_PATH)

    def test_dimensions_and_feature_count(self) -> None:
        self.assertEqual(self.df.shape, (EXPECTED_ROWS, EXPECTED_COLS))
        self.assertEqual(len(self.feature_cols), EXPECTED_FEATURES)

    def test_metadata_excluded_from_features(self) -> None:
        for col in METADATA_COLS:
            self.assertNotIn(col, self.feature_cols)
        self.assertTrue(all(c.startswith("amplitude_") for c in self.feature_cols))

    def test_classes_and_recording_groups(self) -> None:
        classes = tuple(sorted(self.df["label"].unique().tolist()))
        self.assertEqual(classes, EXPECTED_CLASSES)
        self.assertEqual(self.df["filename"].nunique(), 19)
        counts = self.df.groupby("filename").size()
        self.assertTrue((counts == 40).all(), "Every recording should have exactly 40 segments.")
        self.assertEqual(self.df["label"].value_counts().to_dict(), {"noise": 280, "audio": 240, "random": 240})

    def test_no_missing_or_infinite_values_and_single_constant_col(self) -> None:
        vals = self.df[self.feature_cols].to_numpy(dtype=np.float64)
        self.assertFalse(np.isnan(vals).any())
        self.assertTrue(np.all(np.isfinite(vals)))
        constant_cols = [c for c in self.feature_cols if self.df[c].nunique(dropna=False) <= 1]
        self.assertEqual(constant_cols, ["amplitude_Zero crossing rate"])


class TestSplitAndPipelineIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df, cls.feature_cols = load_and_validate_dataset(CSV_PATH)
        cls.X = cls.df[cls.feature_cols].to_numpy(dtype=np.float64)
        cls.y = LabelEncoder().fit_transform(cls.df["label"].to_numpy())
        cls.groups = cls.df["filename"].to_numpy()

    def test_group_kfold_disjoint_recordings(self) -> None:
        gkf = GroupKFold(n_splits=5)
        for tr, te in gkf.split(self.X, self.y, self.groups):
            overlap = set(self.groups[tr]) & set(self.groups[te])
            self.assertEqual(overlap, set())

    def test_stratified_group_kfold_disjoint_and_all_classes_present(self) -> None:
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        for tr, te in sgkf.split(self.X, self.y, self.groups):
            overlap = set(self.groups[tr]) & set(self.groups[te])
            self.assertEqual(overlap, set())
            self.assertEqual(set(np.unique(self.y[te]).tolist()), {0, 1, 2})

    def test_pipeline_drops_constant_feature_in_fold(self) -> None:
        models = build_models(seed=RANDOM_SEED)
        tr, te = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED).split(self.X, self.y, self.groups))
        pipe = models["Random Forest"]["factory"]()
        pipe.fit(self.X[tr], self.y[tr])
        kept = int(pipe.named_steps["drop_constant"].get_support().sum())
        self.assertEqual(kept, EXPECTED_FEATURES - 1)
        preds = pipe.predict(self.X[te])
        self.assertEqual(preds.shape, (len(te),))

    def test_pipeline_is_deterministic_with_fixed_seed(self) -> None:
        tr, te = next(GroupKFold(n_splits=5).split(self.X, self.y, self.groups))
        p1 = build_models(seed=RANDOM_SEED)["Random Forest"]["factory"]().fit(self.X[tr], self.y[tr])
        p2 = build_models(seed=RANDOM_SEED)["Random Forest"]["factory"]().fit(self.X[tr], self.y[tr])
        np.testing.assert_array_equal(p1.predict(self.X[te]), p2.predict(self.X[te]))

    def test_saved_evaluation_outputs_if_present(self) -> None:
        if not RESULTS_JSON.exists():
            self.skipTest("Run `python -m src.evaluate_models` to generate results/ first.")
        data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        self.assertEqual(data["dataset"]["rows"], EXPECTED_ROWS)
        self.assertEqual(data["dataset"]["num_features"], EXPECTED_FEATURES)
        self.assertIn("group_kfold", data["evaluations"])
        self.assertIn("stratified_group_kfold", data["evaluations"])
        self.assertIn("stratified_kfold_leakage_check", data["evaluations"])
        for split_key in ("group_kfold", "stratified_group_kfold"):
            for fold in data["evaluations"][split_key]["folds"]:
                self.assertEqual(fold["group_overlap_count"], 0)
        # Confirm plots and markdown summary exist
        self.assertTrue((RESULTS_JSON.parent / "evaluation_summary.md").exists())
        self.assertTrue((RESULTS_JSON.parent / "model_comparison.png").exists())
        self.assertTrue((RESULTS_JSON.parent / "confusion_matrices.png").exists())

    def test_end_to_end_temp_output_creation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "res"
            summary = run_evaluation(CSV_PATH, out_dir, seed=RANDOM_SEED)
            self.assertTrue((out_dir / "evaluation_summary.json").exists())
            self.assertTrue((out_dir / "evaluation_summary.md").exists())
            self.assertTrue((out_dir / "model_comparison.png").exists())
            self.assertTrue((out_dir / "confusion_matrices.png").exists())
            self.assertEqual(len(summary["evaluations"]["stratified_group_kfold"]["models"]), 7)


if __name__ == "__main__":
    unittest.main()
