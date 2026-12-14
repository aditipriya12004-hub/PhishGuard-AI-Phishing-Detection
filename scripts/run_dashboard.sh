#!/bin/sh
set -eu

# Default this launcher to the newly trained URL-only SVM. Values provided by
# the caller remain authoritative, so the certificate-aware family is selectable.
export PHISHING_MODEL_FAMILY="${PHISHING_MODEL_FAMILY:-url_only}"
export PHISHING_MODEL_NAME="${PHISHING_MODEL_NAME:-svm}"

exec .venv/bin/python -m flask --app app run "$@"
