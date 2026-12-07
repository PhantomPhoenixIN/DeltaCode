#!/usr/bin/env bash
set -euo pipefail
: "${TMPDIR:?PBS temporary cache is required}"
root=$(cd "$(dirname "$0")/.." && pwd)
cache=$(mktemp -d "$TMPDIR/deltacode-archives.XXXXXX")
mkdir -p "$root/content/datasets/releases"
fetch() {
    local record=$1 file=$2 checksum=$3
    local destination="$root/content/datasets/releases/$file"
    if [[ -f "$destination" ]] && echo "$checksum  $destination" | md5sum -c; then return; fi
    curl -fLsS --retry 2 --max-time 600 "https://zenodo.org/api/records/$record/files/$file/content" -o "$cache/$file"
    echo "$checksum  $cache/$file" | md5sum -c
    cp "$cache/$file" "$destination.partial"
    echo "$checksum  $destination.partial" | md5sum -c
    mv -T "$destination.partial" "$destination"
}
fetch 3653444 sstubs 85dd5e46017a4c46e27b02918d46a36f
fetch 3653444 README.txt c625fed4f8f357daf520a50dfc9ede7e
fetch 10217373 ctssb_data_1M.zip 3c98ff95be8e39b11ad96ea4775bbfff
