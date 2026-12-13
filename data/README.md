# Experiment data

- `experiments/<run_name>/config.json`：演算法、種子與超參數。
- `training_metrics.csv`：逐回合 reward、通過水管數、探索率與 Loss。
- `checkpoint_evaluation.csv`：固定種子、epsilon=0 的定期驗證。
- `checkpoints/evaluation_<step>.json`：每回合明細。
- `summary.json`：本次訓練摘要。
- `evaluations/`：獨立模型測試結果；應與挑選 checkpoint 的驗證種子分開。
- `processed/example_state.json`：12 維正規化狀態範例。

強化學習資料由環境互動產生，不另建立虛構的 raw / embedding 資料夾。
歷史檔案內容保留原樣，其中的舊絕對路徑不再代表目前位置。
不同步數的最佳分數不可直接當作固定預算下的演算法比較。
