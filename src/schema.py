"""Ortak şema: insan (Kaggle) ve simülasyon verisi aynı sütunlarla tutulur.

Bir satır = bir oyuncu. Her başlangıç köyü, değdiği 3 alanın (sayı, kod) çiftidir:
L odun, C tuğla, W tahıl, O cevher, S yün, D çöl, B deniz/boş, 3G 3:1 liman, 2X X için 2:1 liman.
Çöl, deniz ve limanların sayısı 0'dır.
"""

RESOURCES = ["L", "C", "W", "O", "S"]
SETTLEMENT_COLS = [f"s{s}_{kind}{i}" for s in (1, 2) for i in (1, 2, 3) for kind in ("n", "r")]
BASE_COLS = ["source", "game_id", "seat", "points", "won", "finished"]
# haritadaki toplam pip, en iyi köy yerinin pipi, yan yana 6/8 var mı; yalnız simülasyonda var
BOARD_COLS = [f"board_pips_{r}" for r in RESOURCES] + ["board_best_spot", "board_red_adjacent"]
# map_mode: random (tamamen rastgele) / official (kitap sarmalı) / red_rule (rastgele, 6 ve 8 yan yana değil)
SIM_COLS = ["map_mode", "map_seed", "game_seed", "policy", "turns"]
# Oyun sonunda belli olanlar: başlangıç modeline girmez (sızıntı), ayrı istatistik analizi için.
DICE_COLS = [f"dice_{n}" for n in range(2, 13)]  # o oyunda her toplamın kaç kez geldiği (oyun başına aynı)
END_COLS = ["end_settlements", "end_cities", "end_roads", "end_longest_road", "end_largest_army",
            "end_knights", "end_vp_cards", "end_road_length"]  # yalnız simülasyonda
COLUMNS = BASE_COLS + SETTLEMENT_COLS + BOARD_COLS + SIM_COLS + DICE_COLS + END_COLS
LEAKY_COLS = ["points", "turns"] + DICE_COLS + END_COLS

PIPS = {2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 8: 5, 9: 4, 10: 3, 11: 2, 12: 1}
