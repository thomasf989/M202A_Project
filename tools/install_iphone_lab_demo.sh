#!/bin/bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
app="$repo/ios/WalkingBaseline"
assets="$app/DemoAssets"
resources="$app/Resources"
destination="$resources/Room"
checksum="$assets/lab-room.sha256"
expected="$(awk '{ print $1 }' "$checksum")"
marker="$destination/.lab-demo-sha256"

if [[ -f "$marker" && "$(cat "$marker")" == "$expected" &&
      -f "$destination/Additional/Lab/survey.json" &&
      -d "$destination/Models/RoomExtract.mlmodelc" &&
      -d "$destination/Models/RoomMatch.mlmodelc" ]]; then
    echo "The lab room and Core ML models are already installed."
    exit 0
fi

if [[ -e "$destination" && ! -d "$destination" || -L "$destination" ]]; then
    echo "Move your existing Resources/Room aside before installing the demo." >&2
    exit 1
fi

export LC_ALL=C
parts=("$assets"/lab-room.tar.gz.part-*)
if [[ ! -f "${parts[0]}" ]]; then
    echo "The lab archive is missing. Clone the complete iPhone app branch." >&2
    exit 1
fi

stage="$(mktemp -d "$resources/.lab-demo.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
cat "${parts[@]}" > "$stage/lab-room.tar.gz"
(cd "$stage" && shasum -a 256 -c "$checksum")
tar -xzf "$stage/lab-room.tar.gz" -C "$stage"
printf '%s\n' "$expected" > "$stage/Room/.lab-demo-sha256"
if [[ -d "$destination" ]] && ! rmdir "$destination"; then
    echo "Move your existing Resources/Room aside before installing the demo." >&2
    exit 1
fi
mv "$stage/Room" "$destination"
echo "Installed Lab · Go2 and both Core ML models in ios/WalkingBaseline/Resources/Room."
