"""
app/__init__.py
Flask application factory.
"""

from flask import Flask
from flask_cors import CORS


def create_app():
    app = Flask(__name__, template_folder='templates', static_folder='static')
    app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload
    CORS(app)

    from app.routes import main_bp
    app.register_blueprint(main_bp)

    return app
