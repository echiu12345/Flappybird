# Model information

每個實驗使用一個子資料夾，名稱與 `data/experiments/` 相同。

| 項目 | 位置／意義 |
|---|---|
| 最佳權重 | `<run_name>/best_flappy_bird_dqn.pt`；依當次實驗的驗證規則選擇 |
| 最新權重 | `<run_name>/flappy_bird_dqn_final.pt` |
| 中間權重 | `<run_name>/checkpoints/checkpoint_<step>.pt` |
| 模型清單 | `model_registry.json`；由現有權重實際張量形狀讀取維度 |
| 超參數 | `../data/experiments/<run_name>/config.json` |
| 訓練／評估資料 | 同一實驗資料夾內的 CSV / JSON |
| 圖表 | `../reports/figures/<run_name>/` |

目前新模型使用 MLP：12 → 256 → 256 → 2、ReLU、線性 Q 值輸出。
DQN 與 DDQN 的差異在訓練目標值計算，權重架構本身相同，應由實驗 config 辨識演算法。
`legacy/` 保留舊根目錄權重，可能使用 180 維 LIDAR；請以 registry 或權重形狀為準。

`.pt` 只含模型參數，不含 Replay Buffer、Optimizer 或環境狀態，不能精確續訓。
權重檔被 `.gitignore` 排除；registry 是本次整理時的清單，不代表新 clone 已下載這些權重。
新 Notebook 實驗會在 config / summary 中記錄各分類輸出路徑；registry 不會自動更新。
