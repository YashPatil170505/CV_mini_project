"""
run.py — Application Entry Point

Run: python run.py
Then open: http://localhost:5000
"""

import logging
log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)

from app import create_app

app = create_app()

if __name__ == '__main__':
    print("=" * 60)
    print("  NPR System — Number Plate Recognition")
    print("  CNN + Transformer + Computer Vision")
    print("=" * 60)
    print("  Dashboard: http://localhost:5000")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000)
