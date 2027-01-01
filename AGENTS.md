---
description: HKJC Predictor project rules enforcing consistent multi-race BET notification format, simulation win/place rate reporting, and offline-safe engineering standards.
---

# HKJC Predictor — Project Rules

## 1. Race-Day Analysis & Scheduled Notification Output Standard

Every race-day analysis summary or scheduled notification (`create_trigger`) generated for this project MUST follow this consistent structure in **Cantonese / Traditional Chinese**:

### A. Full-Meeting Overview (唔好只顯示一場)
- Evaluate **all races** on the meeting card (do not limit output to a single race unless the user explicitly asks for one specific race).
- Open with a concise overview:
  - Date, venue (`ST` 沙田 / `HV` 跑馬地), total races on the card.
  - Count and list of all races qualifying as `BET` (e.g. `今晚共 9 場，共有 3 場符合 BET 高信心條件：R3、R5、R8`).

### B. All `BET` Races with Multiple Horses per Race
- List **every qualifying `BET` race**, ranked from highest to lowest confidence (`top_prob_margin_pct`).
- For **each `BET` race**, display:
  - Race number (`R#`), HKT post time, venue, distance, and conviction tier (`BET` + `confidence_tier` + `勝率差`).
  - **★ 首選 (Primary Pick)**: `#馬號 馬名`（騎師／練馬師，檔位）、最新獨贏／位置賠率（連 `steamer` / `drifter` 異動）、市場去水勝率、模型估算勝率、建議玩法（`獨贏 Win` / `位置 Place`，預設 HK$10 參考）。
  - **• 副選／配腳 #2（及可選 #3 冷腳）**: At least 1–2 additional contenders in the same `BET` race (e.g. model Rank #2 and/or notable `steamer`) with odds, de-vigged fair probability, and model win probability.
- If **zero races** qualify as `BET`, state honestly that no race meets the `BET` threshold (`建議觀望 / SKIP`) and list the **top 2–3 `WATCH` races** (with 2 horses each) instead of forcing a pick.

### C. Simulation Estimated Win / Place Rate (必須包含模擬估算勝率)
- Always run `python -m src.cli simulate` (with `--only-bet` when `BET` races exist) or `python -m src.cli analyze --print-notification` to report:
  - **獨贏模擬勝率 (Simulation Win Hit Rate)** and **最長連輸 (Max Losing Streak)**
  - **位置模擬勝率 (Simulation Place Hit Rate)** and **最長連輸 (Max Losing Streak)**

### D. Late Scratchings, Market Movers & Disclaimer
- List any official late scratchings (`退出`) and notable `steamer` / `drifter` odds moves.
- End with a brief reminder that all model probabilities and simulated rates are for statistical reference and entertainment only.

---

## 2. Engineering & Testing Consistency Rules

- Keep [`src/reporter.py`](src/reporter.py) (`build_meeting_notification_summary` / `build_notification_summary`), [`src/simulator.py`](src/simulator.py), and [`src/cli.py`](src/cli.py) (`analyze --print-notification` and `simulate`) aligned with the output format above.
- Never implement automated betting, never store or hardcode HKJC login credentials or API tokens.
- All unit tests (`pytest -v`) must remain 100% offline-executable and passing before committing.
