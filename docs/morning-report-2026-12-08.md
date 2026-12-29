# Gece raporu: 2026-12-08, expert iteration / AWR (Alakazam PPO)

## Özet
- **Gönderime hazır aday:** `submissions/ei_r1_alakazam.tar.gz` (bundle: `bots/ei_r1`). Kaggle'a **gönderilmedi**.
- Kassadin'e (public PPO + alakazam_1074, greedy) karşı **3 bağımsız A/B'nin üçünde de önde**. Her test kol başına 600 oyun:

| test | ei_r1 WR | kassadin WR | fark | %95 GA |
|---|---|---|---|---|
| seed 42 | 42.4% | 39.3% | +3.1pp | [-0.7, +6.2] |
| seed 7  | 44.8% | 40.7% | +4.1pp | [-2.5, +10.2] |
| seed 99 | 41.0% | 38.3% | +2.7pp | [-0.3, +6.3] |
| **ortalama** | | | **+3.3pp** | z ≈ 3 |

Rakip başına ortalama fark (3 test):

| rakip | fark |
|---|---|
| Hydrapple | +4.3 |
| Kawatta | +3.7 |
| Lopunny | ~0 (hâlâ ~%10 WR, en zayıf eşleşme) |
| Petit | +2.0 |
| Tyr | +1.0 |
| Alakazam mirror | +8.9 |

## Ne yapıldı
1. **Search A/B (1200 oyun):** SearchAgent turn-search açıkken -2.4pp ve 7 kat daha yavaş. Search'ten vazgeçildi.
2. **Veri toplama r1:** `bots/kassadin_rec` ile temp=1.0 örnekleme. 7000 oyun, 736 bin karar satırı (`data/ei/r1_t10`, 163 MB).
3. **Eğitim r1 (GPU, RTX 4060):**
   - AWR, GAE(λ=0.9) avantajı ile; normalize, w = min(e^A, 5).
   - KL(π_old‖π_new) çapası 0.5, value 0.1, lr 3e-5.
   - Epoch başına ~17 dk.
   - Epoch 1 (= `bots/ei_r1`): +3.3pp.
   - Epoch 2: -3.0pp, yani fazla epoch overfit ediyor. Doğru ayar tek epoch.
4. **Round 2:**
   - `ei_r1` ile 4895 oyun toplandı (`data/ei/r2_t10`).
   - `ei_r1`'den başlayıp 1 epoch eğitildi → `bots/ei_r2`.
   - Sonuç: -3.3pp ve 0.0pp. **İyileşme yok**, `ei_r2`'yi gönderme.

## Öneri (karar senin)
- `ei_r1` ladder'da kassadin'den (1035) biraz yukarı çıkabilir.
- Ladder'da yerel sonuçlarla birebir uyuşmayan rakipler var. Kural "son 2 gönderim sayılır", o yüzden bir slotu güvenilir anchor olarak tut.
- Takım skoru şu an 923.6. `ei_r1`'i gönderirsen beklenen ~1035+.
- Uyarılar:
  - Bu, public PPO'nun ince ayarı. Ödev 2'de "kendi ajanımız" olarak anlatılabilir (AWR ince ayar boru hattı bizim), ama baz modelin public olduğu açıkça yazılmalı.
  - Lopunny eşleşmesi hâlâ kötü (~%10). Deste değişmeden bu kapanmaz.

## Sonraki adımlar
- Round 2 başarısız oldu. Olası neden: on-policy veri azaldıkça avantaj sinyali gürültüye boğuluyor. Denenebilecekler:
  - r1 ve r2 verisini birlikte kullanmak, β=2 ile daha yumuşak ağırlık,
  - ya da daha fazla oyun (≥15 bin).
- Lopunny'ye karşı rakip ağırlığı (`--opp-weight mega_lopunny_yarki=2`).

## Dosyalar
- Bundle'lar:
  - `bots/ei_r1`: aday.
  - `bots/ei_r1_e1`: aynı ağırlıklar.
  - `bots/ei_r1_e2`, `bots/ei_r2`: başarısız.
  - `bots/kassadin_rec`, `bots/ei_r1_rec`: kaydedici bot'lar.
- Sonuçlar: `results/search_ab_v1.json`, `results/ei_r1_e1_ab.json`, `results/ei_r1_e1_ab_s7.json`, `results/ei_r1_ab_s99.json`, `results/ei_r1_e2_ab.json`, `results/ei_r2_ab.json`, `results/ei_r2_ab_s7.json`.
- Epoch checkpoint'leri: `C:\Users\Fariz\ptcg_work\ei_r1_epochs`, `ei_r2_epochs`.
- Loglar: `C:\Users\Fariz\ptcg_work\*.log`.
- Araçlar: `tools/ei_collect.py`, `tools/ei_train.py` (GPU venv: `C:\Users\Fariz\ptcg_work\gpuenv`), `tools/search_ab.py`.
- `data/ei/` (~300 MB) OneDrive içinde. Senkron şişirmesin diye taşımak isteyebilirsin.
- Hiçbir şey commit edilmedi, Kaggle'a hiçbir şey gönderilmedi.
