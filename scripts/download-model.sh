#!/usr/bin/env bash
#
# Scarica il checkpoint NVFP4 W4A4 di Qwen3.8-27B con testa MTP in ./models.
# ~20,6 GB. Riprende i download interrotti; rieseguirlo salta i file completi.
#
# Repo Apache 2.0, nessun token necessario. Se servisse: HF_TOKEN=hf_xxx ./download-model.sh
set -euo pipefail

REPO="${REPO:-sakamakismile/Qwen3.8-27B-MTP-NVFP4}"
DEST="${DEST:-$(cd "$(dirname "$0")" && pwd)/models/$(basename "$REPO")}"
BASE="https://huggingface.co/${REPO}/resolve/main"

mkdir -p "$DEST"
AUTH=()
[ -n "${HF_TOKEN:-}" ] && AUTH=(-H "Authorization: Bearer ${HF_TOKEN}")

say() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }

# Elenco dei file dal manifest della repo: niente lista hardcoded che invecchia.
say "Elenco file di $REPO"
mapfile -t FILES < <(
    curl -sL --fail --retry 5 "${AUTH[@]}" \
        "https://huggingface.co/api/models/${REPO}?blobs=true" \
    | python3 -c '
import json, sys
d = json.load(sys.stdin)
for f in sorted(d["siblings"], key=lambda x: -(x.get("size") or 0)):
    name = f["rfilename"]
    if name.startswith(".git"):
        continue
    print(f"{name}\t{f.get('"'"'size'"'"') or 0}")
'
)
[ "${#FILES[@]}" -gt 0 ] || { echo "ERRORE: manifest vuoto" >&2; exit 1; }
printf '%s file da scaricare\n' "${#FILES[@]}"
df -h "$DEST" | tail -1

for entry in "${FILES[@]}"; do
    name="${entry%%$'\t'*}"
    want="${entry##*$'\t'}"
    out="${DEST}/${name}"
    mkdir -p "$(dirname "$out")"

    if [ -f "$out" ] && [ "$want" != "0" ] && [ "$(stat -c%s "$out")" = "$want" ]; then
        printf '  ok   %-42s %s byte\n' "$name" "$want"
        continue
    fi

    say "$name  ($(numfmt --to=iec --suffix=B "$want" 2>/dev/null || echo "$want B"))"
    curl -L --fail --retry 8 --retry-delay 5 --retry-all-errors \
         --continue-at - --progress-bar \
         "${AUTH[@]}" -o "$out" "${BASE}/${name}"

    if [ "$want" != "0" ]; then
        have="$(stat -c%s "$out")"
        [ "$have" = "$want" ] || {
            echo "ERRORE: $name incompleto ($have != $want). Rilancia lo script." >&2
            exit 1
        }
    fi
done

# I .safetensors iniziano con la lunghezza dell'header JSON seguita da '{':
# intercetta una pagina HTML di errore salvata al posto dei pesi.
for st in "$DEST"/*.safetensors; do
    [ -f "$st" ] || continue
    head -c 200 "$st" | grep -q '{"' || {
        echo "ERRORE: $(basename "$st") non sembra un safetensors valido." >&2
        exit 1
    }
done

say "Completato"
du -sh "$DEST"
ls -lh "$DEST"
