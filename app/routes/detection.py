"""JSON API routes for phishing scans, health, and statistics."""

from __future__ import annotations

import sqlite3

from flask import Blueprint, current_app, jsonify, request

from app.services.detection_service import ScanInputError, analyze_scan, model_health
from app.services.scan_history import get_statistics

api = Blueprint("api", __name__)


@api.post("/api/analyze")
def analyze():
    if not request.is_json:
        return jsonify({"status": "error", "error": {"code": "unsupported_media_type", "message": "Send a JSON request body."}}), 415
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"status": "error", "error": {"code": "invalid_json", "message": "Expected a JSON object containing a 'url' field."}}), 400
    try:
        body, status = analyze_scan(payload.get("url"), current_app.config)
        return jsonify(body), status
    except ScanInputError as exc:
        return jsonify({"status": "error", "error": {"code": exc.code, "message": str(exc)}}), exc.status_code
    except sqlite3.Error:
        current_app.logger.exception("Scan history database operation failed")
        return jsonify({"status": "error", "error": {"code": "history_unavailable", "message": "Scan history could not be saved."}}), 503


@api.get("/api/health")
def health():
    model = model_health(
        current_app.config["MODEL_NAME"],
        current_app.config["MODELS_DIR"],
        current_app.config.get("MODEL_FAMILY", "certificate_aware"),
    )
    try:
        get_statistics(current_app.config["DATABASE_PATH"], recent_limit=0)
        database = "available"
    except sqlite3.Error:
        database = "unavailable"
    return jsonify({
        "status": "ok" if database == "available" else "degraded",
        "ready": database == "available" and model["available"],
        "database": database,
        "model": model,
    })


@api.get("/api/statistics")
def statistics():
    try:
        requested_limit = int(request.args.get("limit", "10"))
    except ValueError:
        return jsonify({"status": "error", "error": {"code": "invalid_limit", "message": "limit must be an integer."}}), 400
    try:
        stats = get_statistics(current_app.config["DATABASE_PATH"], recent_limit=requested_limit)
    except sqlite3.Error:
        current_app.logger.exception("Statistics database query failed")
        return jsonify({"status": "error", "error": {"code": "history_unavailable", "message": "Scan history is temporarily unavailable."}}), 503
    return jsonify(stats)


__all__ = ["api"]
