#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
LEAN_BIN="${LEAN_BIN:-$(command -v lean || echo "$HOME/.elan/bin/lean")}"

if [ ! -x "$LEAN_BIN" ]; then
  echo "error: Lean 4 compiler not found (set LEAN_BIN or install via elan)" >&2
  exit 1
fi

echo "Using: $("$LEAN_BIN" --version)"

FILES=(
  "$ROOT/pair1/Pair1BitExtract.lean"
  "$ROOT/pair1/Pair1SWAR.lean"
  "$ROOT/nax-i8/FoldedFmaInt8.lean"
  "$ROOT/nax-i8/NaxInt32Bounds.lean"
  "$ROOT/spec1/Hadamard.lean"
  "$ROOT/spec1/HashMaskTable.lean"
  "$ROOT/spec1/TrellisBits.lean"
)

# Verify zero proof holes or unsound escape hatches (ignoring Lean comments)
python3 - "${FILES[@]}" <<'PY'
import re, sys
bad = []
for path in sys.argv[1:]:
    text = open(path, encoding="utf-8").read()
    # Strip block comments /- ... -/ and line comments -- ...
    text = re.sub(r'/-.*?-/', '', text, flags=re.S)
    text = re.sub(r'--[^\n]*', '', text)
    for m in re.finditer(r'\b(sorry|admit|native_decide)\b|^\s*axiom\b', text, flags=re.M):
        bad.append((path, m.group(0)))
if bad:
    for p, tok in bad:
        print(f"error: forbidden token {tok!r} in {p}", file=sys.stderr)
    sys.exit(1)
PY

TOTAL_THEOREMS=0
for f in "${FILES[@]}"; do
  rel="${f#"$ROOT/"}"
  count=$(grep -c '^theorem ' "$f")
  TOTAL_THEOREMS=$((TOTAL_THEOREMS + count))
  printf "Checking %-40s (%2d theorems) ... " "$rel" "$count"
  "$LEAN_BIN" "$f"
  echo "OK"
done

echo "All ${#FILES[@]} Lean 4 modules verified ($TOTAL_THEOREMS public theorems, 0 sorry, 0 custom axioms)."
