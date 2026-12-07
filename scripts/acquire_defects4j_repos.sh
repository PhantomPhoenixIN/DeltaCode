#!/usr/bin/env bash
set -euo pipefail
cd /home/swaminathanj/research_artifacts/DeltaCode
exec >>logs/defects4j_repos_acquisition.log 2>&1
work=$(mktemp -d "${TMPDIR:?}/deltacode-d4j.XXXXXX")
archive=defects4j-repos-v3.zip
destination=content/datasets/releases/$archive
if [[ ! -f "$destination" ]]; then
    curl -fL --retry 3 --connect-timeout 15 --max-time 3600 \
        "https://defects4j.org/downloads/$archive" -o "$work/$archive"
    unzip -tq "$work/$archive"
    cp "$work/$archive" "$destination.partial"
    cmp "$work/$archive" "$destination.partial"
    mv -T "$destination.partial" "$destination"
fi
sha256sum "$destination"
unzip -Z1 "$destination" | awk 'NR <= 12 {print}'
