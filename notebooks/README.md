# Notebook index

| Notebook | 實際包含的程式碼 |
|---|---|
| 01_Setup_and_Environment.ipynb | 路徑、依賴、make_env、configure_runtime、狀態欄位 |
| 02_Model.ipynb | DQN MLP、ReplayMemory、完整 DQNAgent、Target Q / Loss / Adam / Soft Update |
| 03_Training.ipynb | Greedy 驗證函式、繪圖、NotebookConfig、完整 Session、分段執行格 |
| 04_Evaluation.ipynb | Greedy 評估函式、模型位置、測試設定與 JSON 輸出 |
| 05_Results_Analysis.ipynb | CSV 讀取、退化分析、固定預算多種子比較、圖表輸出 |

本系列載入其他 Notebook 的定義，不匯入 src 的 .py。03 建立一個 Session 後，
只需重複執行 RUN_SEGMENT 所在儲存格，就會延續訓練。跨 Notebook 不共享不同 Kernel 的記憶體。
若要從 03 的 Session 評估目前模型，可使用它自己的 RUN_VALIDATION 儲存格；
04 則是重新從磁碟權重載入的獨立測試。
