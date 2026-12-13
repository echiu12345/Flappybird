# Model card — Flappy Bird DQN / Double DQN

## 架構

| 層 | 輸入 → 輸出 | 激活函數 | 參數數量 |
|---|---|---|---:|
| Fully connected 1 | 12 → 256 | ReLU | 3,328 |
| Fully connected 2 | 256 → 256 | ReLU | 65,792 |
| Output | 256 → 2 | Linear | 514 |
| 合計 | | | 69,634 |

這是 MLP，沒有卷積層。兩個輸出為 `Q(s,0)`、`Q(s,1)`，並非機率。
模型完整程式碼位於 `notebooks/02_Model.ipynb`，原始 Python 對照位於 `src/dqn.py`、`src/agent.py`。

## 輸入／輸出

| 維度（1 起算） | 特徵 | 正規化 |
|---|---|---|
| 1、4、7 | 三組水管的水平位置 | 除以畫面寬，預設 288 |
| 2、5、8 | 缺口上緣 | 除以畫面高，預設 512 |
| 3、6、9 | 缺口下緣 | 除以畫面高，預設 512 |
| 10 | 小鳥高度 | 除以畫面高 |
| 11 | 小鳥垂直速度 | 除以 10；負值為上升 |
| 12 | 小鳥旋轉角度 | 除以 90 |

動作：0 不拍翅、1 拍翅。訓練用 epsilon-greedy，驗證／測試用 epsilon=0。

## 訓練設定

| 項目 | Notebook 預設 |
|---|---|
| 演算法 | DQN；切換 double_dqn=True 為 DDQN |
| Optimizer | Adam，learning rate 1e-4 |
| Loss | Smooth L1，beta=1，batch mean |
| Replay Buffer | 100,000；均勻抽樣 |
| Batch size | 128 |
| Gamma | 0.99 |
| Gradient clipping | 整體 L2 norm 上限 1.0 |
| Target update | Soft update，tau=0.005，每次優化後更新 |
| Warm-up／頻率 | 先收集 1,000 步，每 4 個環境步數優化一次 |
| Epsilon | 0.1 起，每回合乘 0.999，最低 0.01 |

實際模型請以對應實驗 config 為準，以上不能取代歷史實驗設定。
DQN 以 Target Network 同時選擇及評估下一動作；DDQN 以 Online 選擇、Target 評估。
Bellman target 只在 `terminated` 時停止 bootstrap，`truncated` 保留下一狀態 Q 值。

## 評估及限制

正式比較採相同環境步數、相同驗證種子與多個訓練種子，避免挑選各自最佳 checkpoint 當作終點比較。
獨立測試應使用未參與 checkpoint 挑選的環境種子。短時間 smoke test 不能代表收斂。
Q 值是折扣累積回報估計；分數提高不代表已直接驗證 Q 值高估減少。

`legacy/` 的舊權重可能有 180 維輸入，不能套用本卡的 12 維架構；請查閱 model_registry.json。
模型檔案只含權重，無法單獨精確續訓。
