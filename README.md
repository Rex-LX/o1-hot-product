# O1 爆品早知道 · 新品冷启动动销潜力预测

SHEIN AI 创新挑战赛 · O1 赛道参赛仓库。

## 方案摘要

- **任务**：根据商品属性、店铺画像与类目趋势，预测新品上架后的动销档位（S/A/B/C/D）。
- **模型**：LightGBM 五分类；文本 TF-IDF + SVD；店铺历史与类目趋势按批次严格截止拼接。
- **排序**：`score = Σ(p_t × gain_t) / 15 ∈ [0,1]`，进入 NDCG 排序分。
- **决策**：按 `cost_matrix` 计算放行 / 驳回的期望代价，取小者；放行侧偏置 0.5。
- **验证**：按 `listing_batch` 时间切分（B01–B04 训练、B05 验证），批次外客观总分 **0.3347**。

## 文件说明

| 文件 | 说明 |
|---|---|
| `predict.py` | 可提交的预测脚本，接口与官方一致 |
| `requirements.txt` | 依赖版本（对齐官方沙箱） |
| `submission_public.csv` | 公开榜提交结果（3,000 行） |
| `作品说明单.md` | 作品说明单 |
| `AI协作记录.md` | AI 协作记录 |

## 运行方式

```bash
python3 predict.py --data-dir <数据目录> --out submission.csv
```

输入目录需包含：`train.csv`、`test.csv`、`shop_hist_monthly.csv`、`category_trend.csv`
（`cost_matrix.csv` 可选，存在时以其为准）。

输出三列：`item_id,score,decision`（UTF-8）。

## 约束与确定性

- 只读取 `--data-dir` 内的文件，不联网。
- 固定 `seed=42`、`num_threads=1`、`deterministic=True`；同一输入两次运行逐字节一致。
- CPU 运行约 11 秒，内存 < 1 GB。
- 仅依赖 pandas / numpy / scipy / scikit-learn / lightgbm。

## 数据合规

- 全部数据来自官方 O1 资料包，未引入站外商品级数据。
- 历史类特征严格按 `batch <= 当前上架批次` 取数，不使用未来信息。
- 未使用平台机审分、真实销量或图像数据。
- 仓库内不含任何验证集真值或验证衍生文件。
