#!/usr/bin/env bash
# Adım 2 – steghide ile enfekte (stego) kopyalar üretir.
# Kali'de ya da Docker içindeki Debian'da çalışır.
#
#   bash lab/embed_steghide.sh [covers_klasörü] [çıktı_klasörü] [yük boyutları (bayt)...]
#   bash lab/embed_steghide.sh datasets/covers datasets/stego/steghide 128 256 512 1024 2048
#
# Her temiz görsel, her yük boyutu için bir kez gömülür:
#   datasets/stego/steghide/p512/boss_01234_steghide_p512.jpg
#
# Yük: /dev/urandom'dan rastgele baytlar. Şifreli veri istatistiksel olarak rastgele
# veriden ayırt edilemez; -Z (sıkıştırma kapalı) sayesinde gömülen boyut tam olarak
# bildiğimiz değerdir. Şifreleme steghide'ın varsayılanı: rijndael-128 cbc (AES-128).
set -u

COVERS="${1:-datasets/covers}"
OUT="${2:-datasets/stego/steghide}"
if [ $# -gt 2 ]; then
    shift 2
    SIZES=("$@")
else
    SIZES=(128 256 512 1024 2048)
fi

command -v steghide >/dev/null || { echo "steghide bulunamadı: sudo apt install steghide"; exit 1; }
mkdir -p "$OUT"
LOG="$OUT/manifest.csv"
echo "file,cover,payload_bytes,status" > "$LOG"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

total=$(ls "$COVERS"/*.jpg | wc -l)
for size in "${SIZES[@]}"; do
    mkdir -p "$OUT/p$size"
    ok=0; fail=0
    for cover in "$COVERS"/*.jpg; do
        name=$(basename "$cover" .jpg)
        rel="p$size/${name}_steghide_p$size.jpg"
        head -c "$size" /dev/urandom > "$TMP/payload.bin"
        pass=$(head -c 12 /dev/urandom | od -An -tx1 | tr -d ' \n')   # her görsele farklı parola
        if steghide embed -cf "$cover" -ef "$TMP/payload.bin" -sf "$OUT/$rel" \
                -p "$pass" -Z -f -q 2>"$TMP/err"; then
            echo "$rel,$(basename "$cover"),$size,ok" >> "$LOG"
            ok=$((ok + 1))
        else
            # En sık neden: "cover file is too short" (kapasite yetersiz)
            echo "$rel,$(basename "$cover"),$size,fail:$(tr -d ',\n' < "$TMP/err")" >> "$LOG"
            rm -f "$OUT/$rel"
            fail=$((fail + 1))
        fi
    done
    echo "yük $size bayt: $ok/$total başarılı, $fail başarısız"
done
echo "Bitti → $OUT  (kayıt: $LOG)"
