"""HTML page routes."""

from flask import Blueprint, render_template

pages = Blueprint("pages", __name__)


@pages.get("/")
def dashboard():
    return render_template("index.html")


@pages.get("/history")
def history():
    return render_template("history.html")


__all__ = ["pages"]
