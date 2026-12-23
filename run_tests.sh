#!/bin/sh
# Runs every test file at the same time and prints one summary per file. Fails if any file fails.
cd "$(dirname "$0")" || exit 1
out=$(mktemp -d)
for f in tests/test_*.py; do
  n=$(basename "$f" .py)
  ( uv run pytest -q -p no:cacheprovider "$f" > "$out/$n" 2>&1; echo $? > "$out/$n.code" ) &
done
wait
bad=0
for c in "$out"/*.code; do
  n=$(basename "$c" .code)
  if [ "$(cat "$c")" = 0 ]; then echo "$n: $(tail -1 "$out/$n")"; else bad=1; echo "== $n FAILED"; tail -40 "$out/$n"; fi
done
rm -r "$out"
exit $bad
