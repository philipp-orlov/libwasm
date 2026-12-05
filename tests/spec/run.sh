#!/bin/sh
# Runs the specification's test scripts: run.sh TESTSUITE_DIR SPEC_RUNNER [--interpreter|--explicit|--eager|--no-inline]
# TESTSUITE_DIR is a checkout of https://github.com/WebAssembly/testsuite. Needs node for the conversion.
set -e
suite=$1
runner=$2
shift 2
here=$(cd "$(dirname "$0")" && pwd)
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
status=0
for f in "$suite"/*.wast; do
    n=$(basename "$f" .wast)
    node "$here/wast2json.js" "$f" -o "$out/$n.json"
    "$runner" "$@" "$out/$n.json" | grep -v '^[^ ]*\.json$' || status=1
done
exit $status
