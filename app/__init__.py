"""Flask application factory."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from app.routes.detection import api
from app.routes.pages import pages
from app.services.scan_history import initialize_database


def create_app(config: dict[str, Any] | None = None) -> Flask:
    project_root = Path(__file__).resolve().parent.parent
    app = Flask(
        __name__,
        instance_path=str(project_root / "instance"),
        instance_relative_config=True,
        template_folder=str(project_root / "frontend" / "templates"),
        static_folder=str(project_root / "frontend" / "static"),
    )
    app.config.from_mapping(
        DATABASE_PATH=os.environ.get("PHISHING_DATABASE_PATH", str(Path(app.instance_path) / "phishing_scans.sqlite3")),
        MODELS_DIR=os.environ.get("PHISHING_MODELS_DIR", str(project_root / "models")),
        MODEL_NAME=os.environ.get("PHISHING_MODEL_NAME", "random_forest"),
        MODEL_FAMILY=os.environ.get("PHISHING_MODEL_FAMILY", "certificate_aware"),
        ANALYSIS_TIMEOUT=float(os.environ.get("PHISHING_ANALYSIS_TIMEOUT", "2.5")),
        MAX_URL_LENGTH=2048,
        MAX_CONTENT_LENGTH=16 * 1024,
        JSON_SORT_KEYS=False,
    )
    if config:
        app.config.update(config)

    initialize_database(app.config["DATABASE_PATH"])
    app.register_blueprint(pages)
    app.register_blueprint(api)

    @app.errorhandler(RequestEntityTooLarge)
    def handle_large_request(_error: RequestEntityTooLarge):
        if request.path.startswith("/api/"):
            return jsonify({"status": "error", "error": {"code": "request_too_large", "message": "Request body is too large."}}), 413
        return _error

    @app.errorhandler(Exception)
    def handle_unexpected_error(error: Exception):
        if isinstance(error, HTTPException):
            if request.path.startswith("/api/"):
                return jsonify({
                    "status": "error",
                    "error": {"code": "http_error", "message": error.description},
                }), error.code
            return error
        app.logger.exception("Unhandled application error")
        if request.path.startswith("/api/"):
            return jsonify({"status": "error", "error": {"code": "internal_error", "message": "The request could not be completed."}}), 500
        return "Internal server error", 500

    return app


__all__ = ["create_app"]
