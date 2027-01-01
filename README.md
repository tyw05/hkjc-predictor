# HKJC Predictor — 香港賽馬賠率及勝率分析小工具

輕量、模組化嘅香港賽馬數據分析工具，支援離線示範數據（`mock`）、本地排位檔（`csv` / `json`）以及可插拔外部 API（`live`），自動扣除馬會抽水（overround）計算市場去水隱含勝率、結合基本面與市場訊號估算 Benter-style Softmax 模型勝率、期望值（EV%）、分數凱利（Fractional Kelly）建議注碼，以及可直接貼上 Gemini 複核嘅精簡分析摘要。

---

## 核心功能

- **多模式數據匯入**：透過 `RaceDataProvider` 抽象介面切換 `mock`、`csv`（支援 CSV / JSON）及 `live`（環境變數設定外部 REST / GraphQL adapter，內建 rate limit、retry 與本地快取 fallback）。
- **賠率快照與異動偵測**：透過 SQLite（`data/snapshots.db`）記錄 T-180 / T-60 / T-30 / T-15 / T-0 賠率時間序列，自動標記 `steamer`（跌幅 $\ge 20\%$）與 `drifter`（升幅 $\ge 25\%$）。
- **勝率與期望值引擎**：
  - 自動過濾退賽馬匹（`non_starter=true`）及無效賠率（`win_odds <= 1.0`）。
  - 市場去水隱含勝率歸一化（$\sum P^{\text{mkt}}_i = 1.0$）並估算抽水率。
  - 融合 `form_score`、`jt_score`、檔位/負磅分數及市場 log-odds 計算 Softmax 模型勝率（$\sum P^{\text{model}}_i = 1.0$）。
  - 計算 Edge%、EV% 與分數凱利注碼（四捨五入至最接近 HK\$10，負 EV 必為 `0`，單注上限嚴格 $\le 25\%$ 本金）。
- **三種選馬策略與多元輸出**：支援 `ev`、`win`、`kelly` 策略；提供 CJK 對齊終端機表格、JSON / CSV 匯出、Gemini 複核 Prompt 以及支援 CORS 嘅 FastAPI JSON Endpoints。

---

## 快速開始

### 1. 安裝依賴

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. CLI 指令範例

```bash
# 1. 使用離線示範數據執行分析
python -m src.cli analyze --provider mock --strategy ev --bankroll 10000 --kelly 0.25

# 2. 讀取本地排位 CSV 並匯出 JSON / CSV / Gemini 複核摘要 / 賽前通知卡（含模擬估算勝率）
python -m src.cli analyze --provider csv --input data/sample_race.csv \
  --export-json out/result.json \
  --export-csv out/result.csv \
  --print-gemini-prompt \
  --print-notification

# 3. 記錄賠率快照入 SQLite（供賽馬日排程 T-60 / T-30 / T-15 使用）
python -m src.cli snapshot --provider csv --input data/sample_race.csv --minutes-to-post 30

# 4. 查詢已儲存嘅賽事賠率歷史
python -m src.cli history --race-id ST_20261229_R03

# 5. 離線蒙地卡羅模擬（Win / Place、--only-bet 高信心篩選、--edge 優勢測試）
python -m src.cli simulate --trials 500 --bets 30 --stake 10 --bet-type win --only-bet
python -m src.cli simulate --trials 500 --bets 30 --stake 10 --bet-type place --only-bet
python -m src.cli simulate --trials 500 --bets 30 --stake 10 --bet-type win --edge 0.6 --export-json out/sim.json

# 6. 用真實歷史賽果 CSV 回測模擬（CSV 需包含 won 或 result 欄位）
python -m src.cli simulate --input path/to/historical_results.csv --bets 30 --stake 10 --bet-type place --only-bet
```

### 3. 啟動 FastAPI 服務

```bash
uvicorn src.api:app --reload --port 8000
```

可用 Endpoints：
- `GET /health` — 服務狀態與 SQLite 快照筆數
- `GET /analyze?provider=mock&strategy=ev&bankroll=10000&kelly=0.25` — 即時分析指定數據源
- `POST /analyze/csv` — 上載 CSV 檔案（`multipart/form-data` 欄位 `file`），即時回傳分析 JSON
- `GET /races/{race_id}/snapshots` — 取得該場歷史賠率時間序列（同時提供 `by_horse` 結構方便接 Chart.js）
- `GET /simulate?trials=500&bets=30&stake=10&bet_type=place&only_bet=true` — 執行離線蒙地卡羅模擬並回傳 JSON 分佈結果

### 4. 設定外部 Live Adapter（可選）

複製 `.env.example` 為 `.env` 或直接設定環境變數（**切勿硬編碼任何私密 token**）：

```bash
export HKJC_API_URL="https://your-proxy-or-scraper-endpoint.example/races"
export HKJC_API_KEY="your-api-key"
export HKJC_API_MODE="rest" # 或 "graphql"
python -m src.cli analyze --provider live --strategy ev
```

### 5. 執行單元測試（完全離線可跑）

```bash
pytest -v
```

---

## 目錄結構

```text
hkjc-predictor/
├── README.md
├── requirements.txt
├── config.yaml                  # 權重、凱利系數、本金、steamer/drifter 門檻
├── .env.example                 # 外部 Live Adapter 環境變數範本
├── data/
│   └── sample_race.csv          # 示範排位數據（確保離線可跑）
├── src/
│   ├── __init__.py
│   ├── config.py                # YAML 設定載入與 Pydantic 驗證
│   ├── models.py                # Pydantic schemas (Race, Runner, Snapshot, Prediction)
│   ├── providers/
│   │   ├── base.py              # RaceDataProvider 抽象介面
│   │   ├── mock_provider.py     # 離線示範數據
│   │   ├── csv_provider.py      # 讀取本地 CSV / JSON 排位及賠率
│   │   └── hkjc_adapter.py      # 可插拔外部 REST / GraphQL adapter（含 rate limit / retry / cache）
│   ├── storage.py               # SQLite 快照寫入與查詢
│   ├── engine.py                # 去水、Softmax/Benter 評分、EV、Kelly 計算
│   ├── simulator.py             # 蒙地卡羅與歷史 CSV 回測模擬引擎
│   ├── reporter.py              # CLI 表格、CSV/JSON 匯出、Gemini 摘要生成
│   ├── cli.py                   # argparse CLI 入口
│   └── api.py                   # FastAPI endpoints（支援 CORS）
└── tests/
    ├── test_engine.py
    ├── test_csv_provider.py
    ├── test_simulator.py
    ├── test_storage_api.py
    └── test_hkjc_adapter.py
```

---

## 合規與風險聲明

- 本工具**不會**進行自動落注或使用任何馬會登入憑證。
- 香港賽馬會（HKJC）並無公開官方開發者 API。如日後接駁第三方 scraper 或自建 GraphQL proxy，請自行控制請求頻率、遵守相關使用條款，並僅作個人數據研究用途。
- 所有勝率、EV 與凱利注碼均屬統計模擬參考，並不構成任何投注建議；實際賽果受臨場場地、步速、意外及彩池變化影響。
