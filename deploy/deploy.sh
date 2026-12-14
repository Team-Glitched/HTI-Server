#!/bin/sh
# Runs on the Narackrock Docker host (Proxmox CT 102) as root; Jenkins pipes it over SSH:
#   ssh root@10.42.1.2 sh -s -- <service> <image tag> < deploy/deploy.sh
# The image narackrock-<service>:<tag> must already be built on this host, and
# /opt/narackrock/<service>/compose.yaml written. Moves the Compose project narackrock-<service> to the tag
# and waits for its health check; when that fails, the previous tag is started again and the script fails.
# The api, web and hti projects share the external Docker network "narackrock".
set -eu

service=${1:?service required}
tag=${2:?image tag required}
image=narackrock-$service
dir=/opt/narackrock/$service
current_file=$dir/current-tag
wait_timeout=${WAIT_TIMEOUT:-300}

compose() {
    # $1 image tag, then docker compose arguments.
    image_tag=$1
    shift
    IMAGE_TAG=$image_tag docker compose --project-directory "$dir" --file "$dir/compose.yaml" "$@"
}

docker image inspect "$image:$tag" > /dev/null
docker network inspect narackrock > /dev/null 2>&1 || docker network create narackrock > /dev/null

previous=$(cat "$current_file" 2> /dev/null || true)
echo "Moving $image from ${previous:-nothing} to $tag"
if ! compose "$tag" up --detach --wait --wait-timeout "$wait_timeout"; then
    echo "Health check failed for $image:$tag; last log lines:" >&2
    compose "$tag" logs --no-color --tail 100 >&2 || true
    if [ -n "$previous" ] && docker image inspect "$image:$previous" > /dev/null 2>&1; then
        compose "$previous" up --detach --wait --wait-timeout "$wait_timeout" || true
        echo "Rolled back to $image:$previous" >&2
    fi
    exit 1
fi
printf '%s\n' "$tag" > "$current_file"

# Keep the running image and the newest other tag; remove older ones and week-old build cache.
docker image ls "$image" --format '{{.Repository}}:{{.Tag}}' |
    grep -vxF "$image:$tag" | tail -n +2 | xargs -r docker image rm > /dev/null || true
docker builder prune --force --filter until=168h > /dev/null || true
echo "Deployed $image:$tag"
