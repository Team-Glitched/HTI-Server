#!/bin/sh
set -eu

tag=${1:?image tag required}
case "$tag" in *[!a-f0-9]*) echo "Invalid image tag" >&2; exit 1 ;; esac
dir=/opt/narackrock/hti
app=narackrock-hti
network=narackrock
proxy=$app-proxy
proxy_dir=$dir/proxy
config=$proxy_dir/nginx.conf
inside=/etc/release-proxy/nginx.conf
wait_timeout=300

install -d -m 0755 "$proxy_dir"
exec 9>"$dir/deploy.lock"
flock -x 9
exec 8>/opt/narackrock/release.lock
flock -x 8

docker network inspect "$network" >/dev/null
docker image inspect "$app:$tag" >/dev/null
install -d -m 0750 -o 10001 -g 10001 "$dir/results"
if [ ! -f "$dir/results-imported" ] && docker container inspect narackrock-hti-hti-1 >/dev/null 2>&1; then
    docker cp -a narackrock-hti-hti-1:/service/data/transcriptions/. "$dir/results/"
    touch "$dir/results-imported"
fi
active=
slot=blue
if [ -f "$config" ]; then
    active=$(sed -n '1s/^# active: //p' "$config")
    case "$active" in
        blue) slot=green ;;
        green) slot=blue ;;
        *) echo "Invalid active slot: $active" >&2; exit 1 ;;
    esac
    workers=$(docker top "$proxy" -eo pid,args)
    if printf '%s\n' "$workers" | grep -q 'worker process is shutting down'; then
        echo 'The previous slot still has open connections. Retry after they drain.' >&2
        exit 1
    fi
fi

replaced=$(docker container inspect --format '{{.Config.Image}}' "$app-$slot" 2>/dev/null || true)
compose_slot() {
    image_tag=$1
    shift
    IMAGE_TAG=$image_tag RELEASE_SLOT=$slot docker compose --project-name "$app-$slot" \
        --project-directory "$dir" --file "$dir/compose-blue-green.yaml" "$@"
}

restore_slot() {
    if [ -n "$replaced" ]; then
        compose_slot "${replaced#*:}" up --detach --wait --wait-timeout "$wait_timeout"
    else
        compose_slot "$tag" down
    fi
}

if ! compose_slot "$tag" up --detach --wait --wait-timeout "$wait_timeout" || ! docker exec -i "$app-$slot" python - < "$dir/gpu-smoke.py"; then
    compose_slot "$tag" logs --no-color --tail 60 >&2 || true
    restore_slot || true
    exit 1
fi

next=$(mktemp "$proxy_dir/config.XXXXXX")
trap 'if [ -f "$next" ]; then unlink "$next"; fi' EXIT
cat > "$next" <<EOF
# active: $slot
worker_processes 1;
pid /tmp/nginx.pid;
error_log /dev/stderr warn;
events { worker_connections 1024; }
http {
    access_log /dev/stdout;
    resolver 127.0.0.11 valid=5s ipv6=off;
    client_body_temp_path /tmp/client_temp;
    proxy_temp_path /tmp/proxy_temp;
    fastcgi_temp_path /tmp/fastcgi_temp;
    uwsgi_temp_path /tmp/uwsgi_temp;
    scgi_temp_path /tmp/scgi_temp;
    map \$http_upgrade \$connection_upgrade {
        default upgrade;
        '' close;
    }
    server {
        listen 8000;
        client_max_body_size 26m;
        proxy_read_timeout 300s;
        proxy_send_timeout 300s;
        proxy_http_version 1.1;
        proxy_set_header Host \$http_host;
        proxy_set_header Upgrade \$http_upgrade;
        proxy_set_header Connection \$connection_upgrade;
        proxy_set_header X-Forwarded-For \$remote_addr;
        proxy_set_header X-Forwarded-Proto \$scheme;
        set \$service $app-$slot:8000;
        location = /health {
            add_header X-Release-Slot $slot;
            proxy_pass http://\$service;
        }
        location / {
            proxy_pass http://\$service;
        }
    }
}
EOF
chmod 0644 "$next"

reload() {
    docker exec "$proxy" nginx -t -c "$inside" &&
        docker exec "$proxy" nginx -s reload -c "$inside"
}

start_proxy() {
    if docker container inspect "$proxy" >/dev/null 2>&1; then
        docker start "$proxy" >/dev/null
    else
        docker run --detach --restart unless-stopped --name "$proxy" --network "$network" \
            --network-alias hti-release --mount "type=bind,src=$proxy_dir,dst=/etc/release-proxy,readonly" \
            --read-only --tmpfs /tmp --user 10001:10001 --cap-drop ALL --entrypoint nginx \
            nginx:1.28-alpine -c "$inside" -g 'daemon off;' >/dev/null
    fi
}

probe() {
    for attempt in 1 2 3 4 5 6 7 8 9 10; do
        if reply=$(docker exec "$proxy" wget -S -T 2 -O /dev/null http://127.0.0.1:8000/health 2>&1) &&
            printf '%s\n' "$reply" | grep -Fqi "X-Release-Slot: $slot"; then
            return 0
        fi
        sleep 1
    done
    echo "The proxy did not confirm slot $slot" >&2
    return 1
}

if [ -n "$active" ]; then
    cp "$config" "$proxy_dir/previous.conf"
    mv "$next" "$config"
    if ! reload || ! probe; then
        mv "$proxy_dir/previous.conf" "$config"
        reload || true
        restore_slot || true
        exit 1
    fi
    unlink "$proxy_dir/previous.conf"
else
    mv "$next" "$config"
    if ! start_proxy || ! probe; then
        unlink "$config"
        docker stop "$proxy" >/dev/null 2>&1 || true
        restore_slot || true
        exit 1
    fi
fi

if [ -n "$active" ]; then
    for attempt in 1 2 3 4 5 6 7 8 9 10 11 12; do
        workers=$(docker top "$proxy" -eo pid,args) || break
        if ! printf '%s\n' "$workers" | grep -q 'worker process is shutting down'; then
            docker stop "$app-$active" >/dev/null
            break
        fi
        sleep 5
    done
fi
case "$replaced" in
    "$app":*)
        if [ "$replaced" != "$app:$tag" ] &&
            [ -z "$(docker ps -aq --filter "ancestor=$replaced")" ]; then
            docker image rm "$replaced" >/dev/null || true
        fi
        ;;
esac
echo "$app $slot is serving $tag"
