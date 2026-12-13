#!/bin/sh
# Regenerates fixtures/model/convert/hashes.tsv with the Java 21 ModelConverter (harness xtask/java/ConvAll.java, compiled in a
# scratch directory outside the repo; never modifies ../src).
#   usage: xtask/scripts/gen-convert-hashes.sh <scratch-dir> [tiny-hf-dir] > hashes.tsv.new
set -e
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
s=$1; hf=${2:-$root/rust/fixtures/cache/tiny-hf}
mkdir -p "$s/cls"
javac --release 21 --enable-preview --add-modules jdk.incubator.vector -sourcepath "$root/src/main/java" -d "$s/cls" "$here/../java/ConvAll.java"
java --enable-preview --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED -Xmx6g -cp "$s/cls" ConvAll "$hf" 2>/dev/null
