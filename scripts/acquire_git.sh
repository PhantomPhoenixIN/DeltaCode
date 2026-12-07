#!/usr/bin/env bash
set -euo pipefail
: "${TMPDIR:?PBS temporary cache is required}"
root=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$root/content/datasets" "$root/logs"
cache=$(mktemp -d "$TMPDIR/deltacode.XXXXXX")
exec >>"$root/logs/acquisition.log" 2>&1
while read -r name repository; do
    if [[ -d "$root/content/datasets/$name/.git" ]]; then
        git -C "$root/content/datasets/$name" rev-parse HEAD
        continue
    fi
    checkout=()
    if [[ "$name" == ODSExperiment ]]; then checkout=(--no-checkout); fi
    if GIT_LFS_SKIP_SMUDGE=1 timeout 180 git clone --depth=1 "${checkout[@]}" "$repository" "$cache/$name"; then
        if [[ "$name" == ODSExperiment ]]; then
            git -C "$cache/$name" checkout HEAD -- README.md PatchLabels.csv
        fi
        git -C "$cache/$name" fsck --no-dangling && git -C "$cache/$name" rev-parse HEAD
        project_copy=$(mktemp -d "$root/content/datasets/.$name.partial.XXXXXX")
        cp -a "$cache/$name/." "$project_copy/"
        git -C "$project_copy" fsck --no-dangling
        mv -T "$project_copy" "$root/content/datasets/$name"
    fi
done <<'SOURCES'
QuixBugs https://github.com/jkoppel/QuixBugs.git
defects4j https://github.com/rjust/defects4j.git
bugsinpy https://github.com/soarsmu/bugsinpy.git
TSSB3M https://github.com/cedricrupb/TSSB3M.git
APPT https://github.com/iSEngLab/APPT.git
ODSExperiment https://github.com/ASSERT-KTH/ODSExperiment.git
shibboleth https://github.com/ali-ghanbari/shibboleth.git
DL4PatchCorrectness https://github.com/TruX-DTF/DL4PatchCorrectness.git
SOURCES
