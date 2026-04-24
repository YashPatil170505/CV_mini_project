"""
app/routes.py
Flask API routes for the Number Plate Recognition dashboard.
"""

import os
import cv2
import numpy as np
import traceback
from datetime import datetime
from flask import Blueprint, request, jsonify, render_template
from werkzeug.utils import secure_filename

from model.pipeline import NumberPlateRecognizer
from postprocessing.duplicate_detection import DuplicateDetector
from postprocessing.location_intelligence import ParkingManager, PARKING_ZONES

# ─────────────────────────────────────────────────────────────────────────────
# Setup
# ─────────────────────────────────────────────────────────────────────────────

main_bp = Blueprint('main', __name__)

checkpoint_path = 'checkpoints/best_model.pth'
if os.path.exists(checkpoint_path):
    recognizer = NumberPlateRecognizer(model_path=checkpoint_path)
else:
    recognizer = NumberPlateRecognizer()

detector    = DuplicateDetector(similarity_threshold=2)
parking_mgr = ParkingManager()

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# ─────────────────────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────────────────────

@main_bp.route('/')
def index():
    return render_template('index.html')


@main_bp.route('/api/recognize', methods=['POST'])
def recognize_plate():
    """Upload image → recognize plate → return JSON result."""
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image file provided"}), 400

        file = request.files['image']
        if file.filename == '' or not allowed_file(file.filename):
            return jsonify({"error": "Invalid file type"}), 400

        zone = request.form.get('zone', 'Zone-A')

        # Decode image from uploaded bytes
        file_bytes = np.frombuffer(file.read(), np.uint8)
        image_bgr  = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if image_bgr is None:
            return jsonify({"error": "Could not decode image"}), 400

        # Run full pipeline
        result     = recognizer.recognize(image_bgr)
        plate_text = result['plate_text']

        # Duplicate detection
        is_dup, matched = detector.check(plate_text)

        # Parking entry
        parking_status = {}
        if not is_dup:
            detector.add(plate_text, metadata={
                "first_seen": datetime.now().isoformat(),
                "confidence": result['confidence']
            })
            parking_status = parking_mgr.vehicle_entry(
                plate_text, zone, camera_id="WEB-UPLOAD"
            )

        return jsonify({
            "plate_text":            plate_text,
            "confidence":            result['confidence'],
            "is_duplicate":          is_dup,
            "matched_plate":         matched,
            "segmentation_method":   result['segmentation_method'],
            "corners_found":         result['corners_found'],
            "perspective_corrected": result['perspective_corrected'],
            "zone":                  zone,
            "parking_status":        parking_status,
            "timestamp":             datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@main_bp.route('/api/occupancy')
def get_occupancy():
    return jsonify(parking_mgr.get_occupancy())


@main_bp.route('/api/events')
def get_events():
    limit = int(request.args.get('limit', 20))
    return jsonify(parking_mgr.get_recent_events(limit))


@main_bp.route('/api/analytics')
def get_analytics():
    return jsonify(parking_mgr.get_analytics())


@main_bp.route('/api/active-vehicles')
def get_active_vehicles():
    return jsonify(parking_mgr.get_active_vehicles())


@main_bp.route('/api/simulate', methods=['POST'])
def simulate_vehicle():
    try:
        data   = request.get_json(silent=True) or {}
        action = data.get('action', 'entry')
        plate  = data.get('plate', 'MH12AB1234')
        zone   = data.get('zone', 'Zone-A')

        if action == 'entry':
            is_dup, _ = detector.check(plate)
            if not is_dup:
                detector.add(plate)
            status = parking_mgr.vehicle_entry(plate, zone, camera_id="SIMULATE")
            return jsonify({"action": "entry", "plate": plate, "zone": zone, "status": status})

        elif action == 'exit':
            status = parking_mgr.vehicle_exit(plate)
            return jsonify({"action": "exit", "plate": plate, "status": status})

        return jsonify({"error": "Invalid action"}), 400

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
