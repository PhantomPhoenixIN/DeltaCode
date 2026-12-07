#!/usr/bin/env bash
set -euo pipefail

root=$1
snapshot=$2
runtime=$3
venv=$4
jars=$5
shift 5

mount --make-rprivate /
mount -t tmpfs -o size=1g,nosuid,nodev tmpfs "$root"
bind_readonly() {
    mkdir -p "$root$2"
    mount --bind "$1" "$root$2"
    mount -o remount,bind,ro,nosuid,nodev "$root$2"
}
bind_readonly /usr /usr
for name in bin lib lib64; do
    ln -s "usr/$name" "$root/$name"
done
bind_readonly "$runtime" "$runtime"
bind_readonly "$venv" /venv
bind_readonly "$snapshot" /benchmark
bind_readonly "$jars" /jars
mkdir -p "$root/dev" "$root/tmp" "$root/proc"
chmod 1777 "$root/tmp"
for device in null zero random urandom; do
    touch "$root/dev/$device"
    mount --bind "/dev/$device" "$root/dev/$device"
done
mount -t proc -o ro,nosuid,nodev,noexec proc "$root/proc"

exec chroot "$root" /usr/bin/setpriv --bounding-set=-all --inh-caps=-all \
    --ambient-caps=-all --no-new-privs /usr/bin/env -i PATH=/usr/bin HOME=/tmp TMPDIR=/tmp \
    LANG=C PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 \
    /usr/bin/bash -ec '
        grep -q "^CapEff:[[:space:]]*0000000000000000$" /proc/self/status
        grep -q "^NoNewPrivs:[[:space:]]*1$" /proc/self/status
        test "$(awk -F: "NR > 2 {print \$1}" /proc/net/dev | tr -d "[:space:]")" = lo
        test ! -e /home
        printf "DELTACODE_NAMESPACE_READY\n"
        cd /benchmark
        exec "$@"
    ' sandbox "$@"
