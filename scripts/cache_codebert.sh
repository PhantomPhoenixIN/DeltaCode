#!/usr/bin/env bash
set -euo pipefail
revision=99d7ef814601faaf7bdc2f774ffa7dade4f4d828
cache=$(mktemp -d "${TMPDIR:?}/deltacode-codebert.XXXXXX")
destination="content/models/codebert-$revision"
if [[ -d "$destination" ]]; then exit 0; fi
source_snapshot="$HOME/.cache/huggingface/hub/models--microsoft--codebert-base/snapshots/$revision"
for file in config.json merges.txt tokenizer_config.json special_tokens_map.json vocab.json model.safetensors; do
    if [[ -r "$source_snapshot/$file" ]]; then
        cp -L "$source_snapshot/$file" "$cache/$file"
    else
        curl -fLsS --retry 2 --max-time 25 "https://huggingface.co/microsoft/codebert-base/resolve/$revision/$file" -o "$cache/$file"
    fi
    test -s "$cache/$file"
done
(cd "$cache" && sha256sum *.json merges.txt model.safetensors > SHA256SUMS)
cp -a "$cache" "$destination.partial"
(cd "$destination.partial" && sha256sum -c SHA256SUMS)
mv -T "$destination.partial" "$destination"
