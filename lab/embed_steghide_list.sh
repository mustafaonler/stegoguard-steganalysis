#!/usr/bin/env bash
# steghide ile toplu gömme – iş listesi dosyadan okunur (her görsele farklı yük boyutu).
#
#   bash lab/embed_steghide_list.sh jobs.csv results.csv
#   jobs.csv satırları (başlıksız):  kapak_yolu,çıktı_yolu,yük_bayt
#
# Yük: /dev/urandom (şifreli veri gibi rastgele), -Z: sıkıştırma kapalı (boyut tam bilinir),
# her görsele farklı rastgele parola. Şifreleme: steghide varsayılanı AES-128 (rijndael-128 cbc).
set -u
JOBS="$1"
RESULTS="$2"
command -v steghide >/dev/null || { echo "steghide bulunamadı"; exit 1; }
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
echo "out,status" > "$RESULTS"
total=$(wc -l < "$JOBS")
n=0; ok=0
while IFS=, read -r cover out bytes; do
    n=$((n + 1))
    mkdir -p "$(dirname "$out")"
    head -c "$bytes" /dev/urandom > "$TMP/payload.bin"
    pass=$(head -c 12 /dev/urandom | od -An -tx1 | tr -d ' \n')
    if steghide embed -cf "$cover" -ef "$TMP/payload.bin" -sf "$out" -p "$pass" -Z -f -q 2>"$TMP/err"; then
        echo "$out,ok" >> "$RESULTS"; ok=$((ok + 1))
    else
        echo "$out,fail:$(tr -d ',\n' < "$TMP/err")" >> "$RESULTS"; rm -f "$out"
    fi
    if [ $((n % 200)) -eq 0 ]; then echo "  $n/$total (başarılı: $ok)"; fi
done < "$JOBS"
echo "Bitti: $ok/$total başarılı → $RESULTS"
