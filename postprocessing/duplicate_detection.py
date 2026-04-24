"""
postprocessing/duplicate_detection.py

Upgraded Duplicate Detection using:
  1. SHA-256 hashing   — stronger than MD5, more secure (O(1) exact match)
  2. Levenshtein distance — catches OCR noise (e.g., "MH12AB1234" vs "MH12AB1235")
"""

import hashlib
from Levenshtein import distance as levenshtein_distance


class DuplicateDetector:
    """
    Tracks seen plates and detects duplicates using SHA-256 + Levenshtein.
    """

    def __init__(self, similarity_threshold=2):
        self.similarity_threshold = similarity_threshold
        self.seen_plates  = {}       # plate_text → metadata dict
        self.plate_hashes = set()    # SHA-256 hashes for fast exact match

    def _hash_plate(self, plate_text):
        """SHA-256 hash of plate string — more secure than MD5."""
        return hashlib.sha256(plate_text.encode()).hexdigest()

    def check(self, plate_text):
        """
        Check if plate is a duplicate.
        Returns: (is_duplicate: bool, matched_plate: str or None)
        """
        plate_clean = plate_text.strip().upper()

        # 1. Exact SHA-256 match (O(1))
        plate_hash = self._hash_plate(plate_clean)
        if plate_hash in self.plate_hashes:
            return True, plate_clean

        # 2. Fuzzy Levenshtein match (catches OCR errors)
        for seen_plate in self.seen_plates:
            dist = levenshtein_distance(plate_clean, seen_plate)
            if dist <= self.similarity_threshold:
                return True, seen_plate

        return False, None

    def add(self, plate_text, metadata=None):
        """Add a plate to the seen list."""
        plate_clean = plate_text.strip().upper()
        self.plate_hashes.add(self._hash_plate(plate_clean))
        self.seen_plates[plate_clean] = metadata or {}

    def get_all_plates(self):
        return dict(self.seen_plates)

    def reset(self):
        self.seen_plates.clear()
        self.plate_hashes.clear()


def plates_are_similar(plate1, plate2, threshold=2):
    """Quick check if two plates are similar (OCR noise tolerance)."""
    return levenshtein_distance(plate1.upper(), plate2.upper()) <= threshold
