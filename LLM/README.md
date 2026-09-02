# LLM Summary-Card 合成数据协议

本目录保存 ChatGPT、DeepSeek 和 Grok 根据 S4 Summary Card 生成的合成训练数据。每个提供方、每个数据集只提交一次请求：一次上传该数据集的三个 replicate Card，并在同一次响应中返回三份独立 CSV。

LLM 只参加 S4 access-matched 比较；S1--S4 最低发布信息实验由本地生成器完成。总文件数为 `3 个提供方 × 3 个数据集 × 3 个 replicate = 27`。

## Replicate 与目录

主实验统一使用 replicate seeds `{0, 1, 2}`。每个 LLM 文件只与同号 S4 Card、真实训练规模和标签配额绑定。API 的可选 sampling seed 仅作为 provider provenance 保存，不构成第二个实验 seed 轴。

```text
LLM/synthetic_data/
  uci_both_early/{ChatGPT,DeepSeek,Grok}/
  oulad_week8/{ChatGPT,DeepSeek,Grok}/
  mooc_harvardx_day28_50k/{ChatGPT,DeepSeek,Grok}/
```

固定文件名：

```text
{dataset_instance}_replicate{replicate_seed}_S4.csv
```

CSV 列顺序必须严格等于相应 Card 的：

```text
target_col, categorical_cols（Card 顺序）, numeric_cols（Card 顺序）
```

不要添加索引、ID、解释列或其他字段。分类值只能来自 Card 公布的 levels；数值在非缺失时必须为有限值并位于 Card 公布的边界内。

## 通用提示词

将下列提示词、同一数据集的三张 S4 Card，以及后文对应的数据集参数一起发送。三个输出必须独立生成，不能先生成一份再复制或仅替换 replicate 编号。

```text
Use the three attached S4 Summary Cards to generate three independent synthetic
CSV datasets in one response, one for each requested replicate.

For each Card:
1. Produce exactly the requested number of rows and exact target-class counts.
2. Use exactly this column order: target_col, categorical_cols in Card order,
   then numeric_cols in Card order.
3. Use only categorical levels published in that Card.
4. Keep every present numeric value finite and within the Card's released
   bounds. Match the released missingness, quantiles, means, standard
   deviations, target-conditioned moments, count tables, and S4 intersections
   as closely as possible.
5. Do not add an index, identifier, explanation column, or any other field.
6. Validate filename, row count, column names and order, target counts,
   categorical support, numeric types, finite values, and bounds.

Return three downloadable UTF-8 CSV files and a short validation table. Do not
paste CSV rows into the response.
```

## UCI 请求参数

```text
Dataset instance: uci_both_early

Replicate 0:
- Card: uci_both_early_seed0_S4.json
- Filename: uci_both_early_replicate0_S4.csv
- Exact rows: 731
- Exact at_risk=0: 570
- Exact at_risk=1: 161

Replicate 1:
- Card: uci_both_early_seed1_S4.json
- Filename: uci_both_early_replicate1_S4.csv
- Exact rows: 731
- Exact at_risk=0: 570
- Exact at_risk=1: 161

Replicate 2:
- Card: uci_both_early_seed2_S4.json
- Filename: uci_both_early_replicate2_S4.csv
- Exact rows: 731
- Exact at_risk=0: 570
- Exact at_risk=1: 161
```

## OULAD 请求参数

```text
Dataset instance: oulad_week8

Replicate 0:
- Card: oulad_week8_seed0_S4.json
- Filename: oulad_week8_replicate0_S4.csv
- Exact rows: 18,488
- Exact at_risk=0: 10,766
- Exact at_risk=1: 7,722

Replicate 1:
- Card: oulad_week8_seed1_S4.json
- Filename: oulad_week8_replicate1_S4.csv
- Exact rows: 18,490
- Exact at_risk=0: 10,766
- Exact at_risk=1: 7,724

Replicate 2:
- Card: oulad_week8_seed2_S4.json
- Filename: oulad_week8_replicate2_S4.csv
- Exact rows: 18,489
- Exact at_risk=0: 10,769
- Exact at_risk=1: 7,720
```

## MOOC 请求参数

```text
Dataset instance: mooc_harvardx_day28_50k

Replicate 0:
- Card: mooc_harvardx_day28_50k_seed0_S4.json
- Filename: mooc_harvardx_day28_50k_replicate0_S4.csv
- Exact rows: 35,000
- Exact at_risk=0: 11,660
- Exact at_risk=1: 23,340

Replicate 1:
- Card: mooc_harvardx_day28_50k_seed1_S4.json
- Filename: mooc_harvardx_day28_50k_replicate1_S4.csv
- Exact rows: 35,000
- Exact at_risk=0: 11,661
- Exact at_risk=1: 23,339

Replicate 2:
- Card: mooc_harvardx_day28_50k_seed2_S4.json
- Filename: mooc_harvardx_day28_50k_replicate2_S4.csv
- Exact rows: 34,999
- Exact at_risk=0: 11,659
- Exact at_risk=1: 23,340
```

## 验收、失败修复与 manifest

从仓库根目录运行：

```powershell
python -B scripts/validate_llm_synthetic.py `
  --experiment_root outputs/main `
  --llm_root LLM/synthetic_data `
  --manifest LLM/validation_manifest.json
```

验收器要求恰好 27 个 CSV，并检查文件名、schema/列顺序、精确行数与标签配额、分类支持、数值类型、有限值和边界，同时记录 Card 与输出 SHA-256。任何文件失败时，只重新生成失败文件，随后重新验收全部 27 个文件；不得根据 held-out AUROC 选择重试结果或手工修改行。

Manifest 至少保存：`dataset_instance`、`provider`、`replicate_seed`、Card 路径与 SHA-256、输出路径与 SHA-256、provider/model snapshot、可选 provider sampling setting、prompt hash、retry count、validation status。统计不确定性的独立单位是三个 replicate，不是生成行或 API 重试。
