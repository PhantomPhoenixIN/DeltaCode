#!/usr/bin/env bash
# Current manuscript build. Historical generator pipeline is preserved at Git c249751.
set -euo pipefail
exec bash "$(dirname "$0")/qualitative_revision/build.sh"
