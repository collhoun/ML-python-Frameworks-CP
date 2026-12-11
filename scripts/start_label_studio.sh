#!/usr/bin/env bash
set -euo pipefail

annotation_port="${1:-8080}"

# Homebrew's parent Git repository must not be mistaken for Label Studio's source.
export GIT_CEILING_DIRECTORIES="/opt/homebrew/Cellar:/usr/local/Cellar${GIT_CEILING_DIRECTORIES:+:$GIT_CEILING_DIRECTORIES}"
export LATEST_VERSION_CHECK=false
export COLLECT_ANALYTICS=false
export SENTRY_DSN=''
export FRONTEND_SENTRY_DSN=''
export LABEL_STUDIO_DATA_UPLOAD_MAX_NUMBER_FILES="${LABEL_STUDIO_DATA_UPLOAD_MAX_NUMBER_FILES:-500}"

exec label-studio start \
  --internal-host 127.0.0.1 \
  --port "$annotation_port" \
  --no-browser
