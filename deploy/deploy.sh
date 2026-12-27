#!/usr/bin/env bash

set -Eeuo pipefail

# ================= Configuration =================

PROJECT_DIR="/home/ubuntu/Agentic-Chatbot-using-LangGraph"
IMAGE_REPO="maenqawasmeh/agentic-chatbot"
IMAGE_TAG="${IMAGE_REPO}:latest"
HEALTH_URL="http://127.0.0.1:8501/_stcore/health"

STATE_DIR="/var/lib/agentic-chatbot-deploy"
FAILED_IMAGE="${STATE_DIR}/failed-image"

umask 077

# ================= Helper Functions =================

log() {
    echo "[$(date -Is)] $*"
}

compose() {
    docker compose --env-file .env.docker "$@"
}

get_digest() {
    docker image inspect \
        --format '{{range .RepoDigests}}{{println .}}{{end}}' "$1" |
        awk -v prefix="${IMAGE_REPO}@" \
        'index($0, prefix) == 1 && !found {print; found=1}'
}

persist_image() {
    grep -q '^APP_IMAGE=' .env.docker &&
    sed -i "s|^APP_IMAGE=.*|APP_IMAGE=$1|" .env.docker &&
    chmod 600 .env.docker
}

deploy_image() {
    APP_IMAGE="$1" compose up -d \
        --no-build \
        --no-deps \
        --pull never \
        --force-recreate \
        --wait \
        --wait-timeout 120 \
        app
}

health_check() {
    curl --fail --silent --show-error \
        --max-time 10 "$HEALTH_URL" > /dev/null
}

# ================= Deployment Lock =================

mkdir -p "$STATE_DIR"

exec 9>"${STATE_DIR}/deploy.lock"

if ! flock -n 9; then
    log "Another deployment is already running."
    exit 0
fi

cd "$PROJECT_DIR"

# ================= Current Image =================

CURRENT_CONTAINER="$(compose ps -q app)"

if [ -z "$CURRENT_CONTAINER" ]; then
    log "Application container not found."
    exit 1
fi

CURRENT_ID="$(docker inspect \
    --format '{{.Image}}' "$CURRENT_CONTAINER")"

CURRENT_DIGEST="$(get_digest "$CURRENT_ID")"

if [ -z "$CURRENT_DIGEST" ]; then
    log "Cannot identify current image digest."
    exit 1
fi

health_check

log "Current image: $CURRENT_DIGEST"

# ================= Storage Check =================

AVAILABLE_KB="$(df -Pk / | awk 'NR==2 {print $4}')"

if [ "$AVAILABLE_KB" -lt 4194304 ]; then
    log "Insufficient disk space. Deployment cancelled."
    exit 1
fi

# ================= Pull Latest Image =================

log "Checking Docker Hub for updates..."

docker pull "$IMAGE_TAG"

NEW_ID="$(docker image inspect \
    --format '{{.Id}}' "$IMAGE_TAG")"

NEW_DIGEST="$(get_digest "$NEW_ID")"

if [ -z "$NEW_DIGEST" ]; then
    log "Cannot identify new image digest."
    exit 1
fi

if [ "$CURRENT_ID" = "$NEW_ID" ]; then
    persist_image "$CURRENT_DIGEST"
    log "No new image available."
    exit 0
fi

if [ -f "$FAILED_IMAGE" ] &&
   [ "$(cat "$FAILED_IMAGE")" = "$NEW_DIGEST" ]; then
    log "Skipping previously failed image."
    exit 1
fi

# ================= Preserve Previous Version =================

docker image tag "$CURRENT_ID" "${IMAGE_REPO}:rollback"

persist_image "$CURRENT_DIGEST"

log "Previous image saved for rollback."
log "New image: $NEW_DIGEST"

# ================= Deploy and Validate =================

if deploy_image "$NEW_DIGEST" &&
   health_check &&
   persist_image "$NEW_DIGEST"; then

    rm -f "$FAILED_IMAGE"

    log "Deployment successful."
    exit 0
fi

# ================= Automatic Rollback =================

log "Deployment failed. Starting rollback..."

if persist_image "$CURRENT_DIGEST" &&
   deploy_image "$CURRENT_DIGEST" &&
   health_check; then

    printf '%s\n' "$NEW_DIGEST" > "$FAILED_IMAGE"

    log "Rollback successful."
    exit 1
fi

log "CRITICAL: Rollback failed."
exit 1