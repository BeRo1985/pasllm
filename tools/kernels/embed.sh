#!/usr/bin/env bash
# Writes src/PasLLM.Kernels.pas from the GUSL sources in src/kernels: every kernel and every library module in
# src/kernels/lib becomes an array of its lines, so the units build with FPC and Delphi without the files.
#   embed.sh           writes the unit
#   embed.sh --check   exits with 1 when the unit differs from what the sources give
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
kernels="$root/src/kernels"
target="$root/src/PasLLM.Kernels.pas"
header="$(sed -n '1,/^unit /p' "$root/src/PasLLM.Graph.pas" | sed '$d')"

# Identifier part of a file: rows -> Rows, lib/rows -> LibraryRows
identifier() {
  local name="$1" prefix=""
  if [[ "$name" == lib/* ]]; then
    prefix="Library"
    name="${name#lib/}"
  fi
  echo "${prefix}${name^}"
}

generate() {
  local files=() file name id count
  while IFS= read -r file; do
    files+=("$file")
  done < <(cd "$kernels" && find . -name '*.gusl' | sed 's|^\./||; s|\.gusl$||' | LC_ALL=C sort)

  printf '%s\n' "$header"
  cat <<'EOF'
unit PasLLM.Kernels;
{$i PasLLM.inc}

interface

uses PasLLM.Types;

// The GUSL sources of the GPU kernels and of their library modules. This unit is generated from src/kernels by
// tools/kernels/embed.sh; edit the .gusl files and run the script again.

EOF
  printf 'const PasLLMCountKernelSources=%d;\n\n' "${#files[@]}"
  cat <<'EOF'
// The name of a source by its index: a kernel by its file name, a library module with the prefix lib/
function PasLLMKernelSourceName(const aIndex:TPasLLMInt32):TPasLLMUTF8String;

// The text of a source by its name, false for an unknown one
function PasLLMKernelSource(const aName:TPasLLMUTF8String;out aSource:TPasLLMUTF8String):Boolean;

implementation

EOF
  for name in "${files[@]}"; do
    id="$(identifier "$name")"
    count="$(wc -l < "$kernels/$name.gusl")"
    printf "// src/kernels/%s.gusl\n" "$name"
    printf "const PasLLMKernel%sLines:array[0..%d] of TPasLLMUTF8String=\n" "$id" "$((count-1))"
    printf "       (\n"
    sed "s/'/''/g; s/^/        '/; s/\$/',/" "$kernels/$name.gusl" | sed '$ s/,$//'
    printf "       );\n\n"
  done
  cat <<'EOF'
// The lines joined with line feeds
function JoinLines(const aLines:array of TPasLLMUTF8String):TPasLLMUTF8String;
var Index:TPasLLMInt32;
begin
 result:='';
 for Index:=0 to length(aLines)-1 do begin
  result:=result+aLines[Index]+#10;
 end;
end;

function PasLLMKernelSourceName(const aIndex:TPasLLMInt32):TPasLLMUTF8String;
begin
 case aIndex of
EOF
  local index=0
  for name in "${files[@]}"; do
    printf "  %d:begin\n   result:='%s';\n  end;\n" "$index" "$name"
    index=$((index+1))
  done
  cat <<'EOF'
  else begin
   result:='';
  end;
 end;
end;

function PasLLMKernelSource(const aName:TPasLLMUTF8String;out aSource:TPasLLMUTF8String):Boolean;
begin
 result:=true;
EOF
  local first=1
  for name in "${files[@]}"; do
    id="$(identifier "$name")"
    if [[ $first -eq 1 ]]; then
      printf " if aName='%s' then begin\n" "$name"
      first=0
    else
      printf " end else if aName='%s' then begin\n" "$name"
    fi
    printf "  aSource:=JoinLines(PasLLMKernel%sLines);\n" "$id"
  done
  cat <<'EOF'
 end else begin
  aSource:='';
  result:=false;
 end;
end;

end.
EOF
}

if [[ "${1:-}" == "--check" ]]; then
  if ! diff -q <(generate) "$target" > /dev/null; then
    echo "src/PasLLM.Kernels.pas is out of date, run tools/kernels/embed.sh"
    exit 1
  fi
  exit 0
fi
generate > "$target"
echo "wrote $target"
