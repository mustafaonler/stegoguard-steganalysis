"""Adım 14 – Uzman modeller: her gömme ailesine kendi dedektörü, eşikler birlikte ayarlanır.

  steghide/±1 uzmanı : Markov 648 özelliği; steghide + ±1 gömme ile eğitilir
  F5 uzmanı          : kalibre özellikler + F5 β tahmini (1376); yalnız F5 ile eğitilir
  JSteg              : model gerekmez – kayan ki-kare testi %96–100 yakalar, yanlış alarm 0

Eşikler TEST setine bakılmadan, eğitim ailelerinde 5 katlı ÇAPRAZ DOĞRULAMA ile seçilir:
iki uzman birlikte (biri alarm verirse alarm) türler ortalamasında yanlış alarm ≤ %5 ve
hiçbir türde > %15 olmayacak şekilde, ortalama tespiti en yüksek eşik çifti.

  python lab/train_specialists.py            # eğit + eşik seç
  python lab/train_specialists.py --reuse    # kayıtlı modeller ve katlama dışı oylarla yalnız eşik seç
  → models/steghide_pm1_specialist.npz, models/f5_specialist.npz
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "lab")]
from stegoguard.classifier import EnsembleFLD  # noqa: E402
from stegoguard.features import extract, f5_beta  # noqa: E402
from train_diverse import KIND_TR, RATES  # noqa: E402

KINDS = ["single", "double", "resize", "double_resize", "high_quality", "camera", "web", "whatsapp_sim"]
KIND_TR = {**KIND_TR, "high_quality": "yüksek kalite (88-98)"}
FA_TARGET = 0.05          # türler ortalamasında en fazla yanlış alarm
KIND_CAP = 0.15           # tek bir türde en fazla yanlış alarm (ör. kamera fotoğrafları)
N_FOLDS = 5


def load(*names) -> dict:
    parts = [dict(np.load(ROOT / "datasets/features" / n)) for n in names if (ROOT / "datasets/features" / n).exists()]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    cover_of = {(f, k): p for f, k, p, l in zip(d["family"], d["kind"], d["path"], d["label"]) if l == 0}
    d["path_cover"] = np.array([cover_of[(f, k)] for f, k in zip(d["family"], d["kind"])])
    return d


def train_set(d, mask, algos, rng):
    """Seçilen her temiz görsel + her algoritmadan rastgele oranlı bir enfekte kopyası (dengeli)."""
    by = {}
    for i in np.flatnonzero(mask & (d["label"] == 1) & np.isin(d["algo"], algos)):
        by.setdefault((d["path_cover"][i], d["algo"][i]), []).append(i)
    idx = []
    for c in np.flatnonzero(mask & (d["label"] == 0)):
        for a in algos:
            if (d["path"][c], a) in by:
                idx += [c, rng.choice(by[(d["path"][c], a)])]
    return d["X"][np.array(idx)], d["label"][np.array(idx)]


def avg_fa(alarm, d, m):
    return np.mean([alarm[m & (d["label"] == 0) & (d["kind"] == k)].mean()
                    for k in KINDS if (m & (d["label"] == 0) & (d["kind"] == k)).any()])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    reuse = "--reuse" in sys.argv          # modelleri yeniden eğitme, yalnız eşikleri seç
    a = load("diverse.npz", "diverse_hq.npz", "diverse_rw2.npz", "diverse_rw2s.npz")
    b = load("diverse_cc1368.npz", "diverse_cc1368_hq.npz", "diverse_cc1368_rw2.npz", "diverse_cc1368_rw2s.npz")
    for k in ("label", "algo", "rate", "split", "path"):
        assert np.array_equal(a[k], b[k]), f"örnek sırası uyuşmuyor: {k}"
    b["X"] = np.hstack([b["X"], f5_beta(b["X"])])           # ccbeta1376
    real = (a["label"] == 0) & np.isin(a["kind"], ["camera", "web", "whatsapp_sim"])
    print(f"{len(a['X'])} örnek; gerçek temiz fotoğraf: eğitim {int((real & (a['split'] == 'train')).sum())}, "
          f"test {int((real & (a['split'] == 'test')).sum())}")

    # 5 katlı çapraz doğrulama: eğitim aileleri 5 gruba bölünür; her grup, kendisini görmeyen
    # modellerle puanlanır (katlama dışı oy). Eşikler bu oylarla seçilir; test setine dokunulmaz.
    tr, te = a["split"] == "train", a["split"] == "test"
    fams = np.unique(a["family"][tr])
    np.random.default_rng(5).shuffle(fams)
    fold = np.full(len(a["X"]), -1)
    for f, chunk in enumerate(np.array_split(fams, N_FOLDS)):
        fold[tr & np.isin(a["family"], chunk)] = f

    def make(rng, mask):
        s1 = EnsembleFLD(seed=31, name="steghide/±1 uzmanı").fit(*train_set(a, mask, ["steghide", "pm1"], rng))
        s2 = EnsembleFLD(subspace=300, seed=32, feature_set="ccbeta1376", name="F5 uzmanı").fit(
            *train_set(b, mask, ["f5"], rng))
        return s1, s2

    oof_file = ROOT / "datasets/features/specialists_oof.npz"
    if reuse:
        s1 = EnsembleFLD.load(ROOT / "models/steghide_pm1_specialist.npz")
        s2 = EnsembleFLD.load(ROOT / "models/f5_specialist.npz")
        o = np.load(oof_file)
        o1, o2 = o["o1"], o["o2"]
    else:
        rng = np.random.default_rng(7)
        o1, o2 = np.zeros(len(a["X"])), np.zeros(len(a["X"]))
        for f in range(N_FOLDS):
            m1, m2 = make(rng, tr & (fold != f))
            o1[fold == f], o2[fold == f] = m1.votes(a["X"][fold == f]), m2.votes(b["X"][fold == f])
            print(f"  katlama {f + 1}/{N_FOLDS} bitti", flush=True)
        s1, s2 = make(rng, tr)                                  # son modeller: tüm eğitim aileleri
        np.savez_compressed(oof_file, o1=o1, o2=o2)
    v1, v2 = s1.votes(a["X"]), s2.votes(b["X"])

    # Eşik çifti: katlama dışı oylarda ortalama yanlış alarm ≤ FA_TARGET ve her türde ≤ KIND_CAP;
    # bu koşullarda ortalama tespiti en yüksek olan çift.
    def kind_fa(alarm, k):
        m = tr & (a["label"] == 0) & (a["kind"] == k)
        return alarm[m].mean()
    grid = np.round(np.arange(0.50, 1.0, 0.02), 2)
    best = None
    stego_tr = tr & (a["label"] == 1)
    for t1 in grid:
        for t2 in grid:
            alarm = (o1 > t1) | (o2 > t2)
            if avg_fa(alarm, a, tr) > FA_TARGET or any(kind_fa(alarm, k) > KIND_CAP for k in KINDS):
                continue
            det = np.mean([alarm[stego_tr & (a["algo"] == g) & np.isclose(a["rate"], r)].mean()
                           for g in ("steghide", "pm1", "f5") for r in RATES])
            if best is None or det > best[0]:
                best = (det, t1, t2)
    _, t1, t2 = best
    s1.threshold, s2.threshold = float(t1), float(t2)
    s1.save(ROOT / "models/steghide_pm1_specialist.npz")
    s2.save(ROOT / "models/f5_specialist.npz")
    alarm = (o1 > t1) | (o2 > t2)
    print(f"Seçilen eşikler (çapraz doğrulama): steghide/±1 uzmanı %{100 * t1:.0f}, F5 uzmanı %{100 * t2:.0f}")
    print("   çapraz doğrulamada yanlış alarm: ortalama %" + format(100 * avg_fa(alarm, a, tr), ".1f") + "; "
          + ", ".join(f"{k} %{100 * kind_fa(alarm, k):.0f}" for k in KINDS))
    vo = EnsembleFLD.load(ROOT / "models/steghide_diverse.npz").votes(a["X"])
    old = vo > 0.5

    # Karşılaştırma: ESKİ araç (steghide_diverse @ %50) vs YENİ (iki uzman); ikisinde de JSteg testi ayrıca var
    new = (v1 > t1) | (v2 > t2)
    # Adil karşılaştırma: eski aracın eşiği, test yanlış alarmı yeni sisteme eşit olacak şekilde
    # (yalnız raporlama içindir – ROC eğrisinde aynı noktayı okumak gibi; hiçbir modeli değiştirmez)
    fa_new = avg_fa(new, a, te)
    t_eq = min(np.arange(0.30, 0.95, 0.01), key=lambda t: abs(avg_fa(vo > t, a, te) - fa_new))
    old_eq = vo > t_eq

    def pct(x):
        return "%" + format(100 * x, ".0f")

    hdr = f"eski araç   eski (eşik %{100 * t_eq:.0f})   YENİ (uzmanlar)"
    print("\nYANLIŞ ALARM – temiz test görselleri          " + hdr)
    for k in KINDS:
        m = te & (a["label"] == 0) & (a["kind"] == k)
        print(f"   {KIND_TR[k]:<24}{'(n=' + str(m.sum()) + ')':>9}{pct(old[m].mean()):>12}{pct(old_eq[m].mean()):>17}{pct(new[m].mean()):>17}")
    print(f"   {'ORTALAMA':<33}{pct(avg_fa(old, a, te)):>12}{pct(avg_fa(old_eq, a, te)):>17}{pct(fa_new):>17}")
    print("\nTESPİT ORANI – enfekte test görselleri        " + hdr)
    for g in ("steghide", "pm1", "f5"):
        for r in RATES:
            m = te & (a["algo"] == g) & np.isclose(a["rate"], r)
            print(f"   {g + f' {r:.2f}':<33}{pct(old[m].mean()):>12}{pct(old_eq[m].mean()):>17}{pct(new[m].mean()):>17}")
    print("   (JSteg: her iki araçta da kayan ki-kare testiyle %96–100, bkz. eval_system.py)")

    print("\nKali'deki gerçek örnek:")
    for f in ["veriler/images(sifresiz).jpeg", "veriler/images.jpeg"]:
        o1 = s1.votes(extract(ROOT / f, s1.feature_set))[0]
        o2 = s2.votes(extract(ROOT / f, s2.feature_set))[0]
        print(f"   {f:<32} steghide/±1 uzmanı %{100 * o1:.0f} (eşik %{100 * t1:.0f})   "
              f"F5 uzmanı %{100 * o2:.0f} (eşik %{100 * t2:.0f})   → "
              f"{'ENFEKTE' if o1 > t1 or o2 > t2 else 'TEMİZ'}")


if __name__ == "__main__":
    main()
