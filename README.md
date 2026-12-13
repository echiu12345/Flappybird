# Flappy Bird — DQN / Double DQN

以 12 維正規化狀態訓練 MLP（12 → 256 → 256 → 2），比較 DQN 與 Double DQN。
主要操作介面為 `notebooks/`；每份 Notebook 直接包含對應程式碼與 Markdown 說明，
不透過匯入專案 `.py` 隱藏模型或訓練實作。

## 專案分類

```text
Flappybird/
├── notebooks/
│   ├── 01_Setup_and_Environment.ipynb  # 路徑、環境、狀態欄位及正規化
│   ├── 02_Model.ipynb                  # MLP、Replay Buffer、完整 DQN / DDQN Agent
│   ├── 03_Training.ipynb               # 超參數、Loss、分段訓練、checkpoint
│   ├── 04_Evaluation.ipynb             # 模型選擇與獨立 Greedy 測試
│   └── 05_Results_Analysis.ipynb        # CSV 分析、退化與多種子比較
├── src/                               # 原始 Python 版本與測試用對照實作
│   └── tests/
├── models/
│   ├── model_registry.json            # 權重位置、模型維度與實驗資料連結
│   └── <run_name>/                     # .pt、checkpoints/（只保留本機）
├── data/
│   ├── experiments/<run_name>/         # config、訓練/驗證 CSV、summary、checkpoint JSON
│   ├── evaluations/                    # 獨立測試結果
│   └── processed/                      # 12 維狀態範例
├── reports/
│   ├── figures/<run_name>/             # 訓練與 Greedy 曲線
│   ├── figures/architecture/           # 系統架構圖
│   ├── analysis/                       # 分析 Notebook 輸出的比較表及圖
│   ├── references/                     # 參考 PDF
│   └── archive/                        # 舊說明與先前的包裝版 Notebook（本機備份）
├── requirements.txt
├── requirements-notebook.txt
└── .gitignore
```

同一實驗以相同 `run_name` 對應 data、models、reports。
舊檔案已搬移分類，沒有重新訓練或更改既有結果；舊 JSON / CSV 裡的絕對路徑
保留為歷史資訊，新位置請使用 `models/model_registry.json` 與上述目錄。

## 啟動

在儲存庫根目錄的 PowerShell 執行（Python 3.10 以上，建議 3.12）：

```powershell
python -m venv .venv-notebook
.\.venv-notebook\Scripts\python.exe -m pip install -r requirements-notebook.txt
.\.venv-notebook\Scripts\python.exe -m jupyterlab
```

已安裝好的環境只需最後一行。VS Code 可直接開啟 Notebook，選擇
`.venv-notebook\Scripts\python.exe` 作為 Kernel。

## Notebook 使用順序

1. **01**：閱讀環境與正規化定義；執行 `inspect_state()` 查看 12 個欄位。
2. **02**：閱讀／修改 MLP、ReplayMemory、DQNAgent；執行 `inspect_model()` 查看架構。
3. **03**：選擇 DQN 或 DDQN，建立 Session。將 `RUN_SEGMENT=True`，重複執行該格追加訓練。
4. **04**：選擇 `models/<run>/` 的權重，設定測試種子，將 `RUN_EVALUATION=True` 執行獨立測試。
5. **05**：直接分析既有 CSV，修改 `ANALYSIS_DIR`、`COMMON_STEP`、`COMPARISON_RUNS` 選擇實驗。

02～04 用 `%run` 載入前面 Notebook 的定義，因此可各自使用獨立 Kernel，
**不需要先手動執行其他 Notebook，也不會自動訓練**。
01、02 的檢查範例保留為函式呼叫，載入時不會建立額外模型。
不要在正在訓練的 Kernel 裡重跑 01 / 02；只重跑 03 的訓練儲存格。

預設快速模式為每段 2,000 步、每次驗證 5 回合；`QUICK_START=False` 改為每段
100,000 步並驗證 100 回合。`RUN_SEGMENT` 預設 False，避免 Run All 誤啟動長訓練。
每個新 Session 建立唯一實驗目錄，重跑初始化格會保留目前 Session。

同一 Kernel 的分段訓練會保留模型、Optimizer、Replay Buffer、探索率及未完成回合。
**重啟 Kernel 後無法只靠 .pt 精確續訓**；.pt 僅含推論權重。
Interrupt 會保存權重並捨棄未完成回合，建議在每段自然結束時停止。

原始 Python 腳本位於 src，保留供對照；它們的相對輸出位置仍依原 CLI 設定。
新分類的訓練輸出以 03 Notebook 為準。

## 模型與版本控制

模型資訊見 [models/README.md](models/README.md)，實驗資料見 [data/README.md](data/README.md)。
權重、虛擬環境、快取與 Git 備份不納入 Git。新 clone 可直接分析已追蹤的 CSV，
模型權重則需自行取得或重新訓練。原 Python 定義與 Notebook 是兩份可獨立修改的程式碼，
Notebook 修改不會自動同步到 src，修改模型後應在新的實驗目錄訓練並保存設定。

對照實作測試：

```powershell
cd src
..\.venv-notebook\Scripts\python.exe -m unittest discover -s tests -v
```
