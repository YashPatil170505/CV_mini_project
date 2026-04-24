"""
tests/test_models.py

Unit tests for model components.
Run: python -m pytest tests/ -v
"""

import torch
import numpy as np
import pytest


class TestCNNBackbone:
    """Tests for the CNN feature extractor."""

    def test_output_shape(self):
        """CNN should output (batch, 14, 512) from (batch, 3, 64, 224) input."""
        from model.cnn_backbone import CNNBackbone
        model = CNNBackbone(feature_dim=512)
        model.eval()
        x = torch.randn(2, 3, 64, 224)
        with torch.no_grad():
            out = model(x)
        assert out.shape == (2, 14, 512), f"Expected (2, 14, 512), got {out.shape}"

    def test_single_image(self):
        """Should work with batch size 1."""
        from model.cnn_backbone import CNNBackbone
        model = CNNBackbone(feature_dim=512)
        model.eval()
        x = torch.randn(1, 3, 64, 224)
        with torch.no_grad():
            out = model(x)
        assert out.shape[0] == 1


class TestTransformer:
    """Tests for the Transformer OCR model."""

    def test_forward_shape(self):
        """Logits should be (batch, seq_len, vocab_size)."""
        from model.transformer import PlateTransformer, VOCAB_SIZE, SOS_IDX
        model = PlateTransformer(d_model=512)
        model.eval()
        src = torch.randn(2, 14, 512)
        tgt = torch.tensor([[SOS_IDX, 5, 10], [SOS_IDX, 3, 8]])
        with torch.no_grad():
            logits = model(src, tgt)
        assert logits.shape == (2, 3, VOCAB_SIZE)

    def test_greedy_decode_returns_strings(self):
        """Greedy decode should return a list of strings."""
        from model.transformer import PlateTransformer
        model = PlateTransformer(d_model=512)
        model.eval()
        src = torch.randn(2, 14, 512)
        preds = model.greedy_decode(src)
        assert isinstance(preds, list)
        assert len(preds) == 2
        assert all(isinstance(p, str) for p in preds)

    def test_vocabulary(self):
        """Vocabulary should include all digits and uppercase letters."""
        from model.transformer import VOCAB, VOCAB_SIZE
        assert '0' in VOCAB and '9' in VOCAB
        assert 'A' in VOCAB and 'Z' in VOCAB
        assert '<SOS>' in VOCAB and '<EOS>' in VOCAB
        assert VOCAB_SIZE == 39


class TestSegmentation:
    """Tests for CV preprocessing."""

    def test_thresholding(self):
        """Thresholding should return a binary image."""
        from cv_preprocessing.segmentation import apply_thresholding
        img = np.random.randint(0, 255, (100, 200, 3), dtype=np.uint8)
        binary = apply_thresholding(img)
        assert binary.shape == (100, 200)
        unique_vals = set(binary.flatten().tolist())
        assert unique_vals.issubset({0, 255})

    def test_canny_returns_roi_or_none(self):
        """Canny function should return (roi, bbox) or (None, None)."""
        from cv_preprocessing.segmentation import apply_canny_and_find_plate
        img = np.random.randint(0, 255, (200, 400, 3), dtype=np.uint8)
        roi, bbox = apply_canny_and_find_plate(img)
        # Either found something or returned None
        assert roi is None or isinstance(roi, np.ndarray)

    def test_segment_plate_region_always_returns(self):
        """segment_plate_region should always return something (fallback)."""
        from cv_preprocessing.segmentation import segment_plate_region
        img = np.random.randint(0, 255, (200, 400, 3), dtype=np.uint8)
        roi, bbox, method = segment_plate_region(img)
        assert roi is not None
        assert method in ['canny_contour', 'thresholding', 'fallback']


class TestDuplicateDetection:
    """Tests for duplicate detection logic."""

    def test_exact_duplicate(self):
        """Same plate twice should be detected as duplicate."""
        from postprocessing.duplicate_detection import DuplicateDetector
        det = DuplicateDetector()
        det.add("MH12AB1234")
        is_dup, _ = det.check("MH12AB1234")
        assert is_dup is True

    def test_new_plate(self):
        """Different plate should not be duplicate."""
        from postprocessing.duplicate_detection import DuplicateDetector
        det = DuplicateDetector()
        det.add("MH12AB1234")
        is_dup, _ = det.check("DL09CD5678")
        assert is_dup is False

    def test_levenshtein_similarity(self):
        """Plate with 1 character difference should be caught."""
        from postprocessing.duplicate_detection import DuplicateDetector
        det = DuplicateDetector(similarity_threshold=2)
        det.add("MH12AB1234")
        is_dup, _ = det.check("MH12AB1235")  # 1 char different
        assert is_dup is True


class TestParkingManager:
    """Tests for parking zone management."""

    def test_vehicle_entry(self):
        """Entry should add vehicle and reduce available spots."""
        from postprocessing.location_intelligence import ParkingManager
        pm = ParkingManager()
        pm.vehicle_entry("MH12AB1234", "Zone-A")
        vehicles = pm.get_active_vehicles()
        plates = [v['plate'] for v in vehicles]
        assert "MH12AB1234" in plates

    def test_vehicle_exit(self):
        """Exit should remove vehicle from active list."""
        from postprocessing.location_intelligence import ParkingManager
        pm = ParkingManager()
        pm.vehicle_entry("MH12AB1234", "Zone-A")
        pm.vehicle_exit("MH12AB1234")
        vehicles = pm.get_active_vehicles()
        plates = [v['plate'] for v in vehicles]
        assert "MH12AB1234" not in plates

    def test_occupancy_structure(self):
        """Occupancy should return a list with expected keys."""
        from postprocessing.location_intelligence import ParkingManager
        pm = ParkingManager()
        occ = pm.get_occupancy()
        assert isinstance(occ, list)
        assert len(occ) > 0
        first = occ[0]
        assert 'zone' in first
        assert 'capacity' in first
        assert 'occupied' in first
        assert 'available' in first
