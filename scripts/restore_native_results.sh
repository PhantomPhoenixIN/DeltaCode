#!/usr/bin/env bash
set -euo pipefail

# Restore split native-result archives downloaded from the GitHub release.
# Usage: restore_native_results.sh ARCHIVE_DIRECTORY DESTINATION
src=${1:?archive directory required}
dest=${2:?destination directory required}
mkdir -p "$dest"
parts=("$src"/deltacode-native-results.tar.part-*)
if [[ ! -e "${parts[0]}" ]]; then
  echo "No native-result archive parts found in $src" >&2
  exit 2
fi
cat "${parts[@]}" | tar -xpf - -C "$dest"
echo "Restored native result files under $dest"
