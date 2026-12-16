# 数织提示识别 v2（模板 1-NN + advance 分组）

> 本仓库是 `shuzhi-hint-recognition`（旧仓库 `f425eec`，v3.5.1）之后的新版独立仓库。
> 旧仓库暂不改动；本仓库自带运行所需的冻结源码与模板库，可独立运行。

## 识别方式（注意：**不含 OCR**）

本仓库**没有使用 OCR**，识别仍然沿用 M3-B.1 冻结的**字形模板 1-NN**：

1. `src/layout.py`：找棋盘 → 定位上方 15 块列提示板 + 左侧 15 块行提示板
2. `src/inkmask.py`：非底板色即笔画的前景掩膜 + 残渣清理
3. `src/char_bands.py`：投影法切出字块（bands）
4. `src/m3_templates.py`：`N1_h24_center` 归一化到 32×32 二值
5. `src/m3b1_classifier.py`：Hamming / IoU / 欧氏最近邻，从 94 份 S16 模板里取 1-NN
6. **v2 新增** `tools/run_recognize_v2.py`：按字距 `advance = 后一块起点 − 前一块起点` 分组
   - `advance ≤ 16` → 同一条线索（多位数，如 `1`,`1` → `11`）
   - `advance ≥ 17` → 另起一条线索
   - 依据：两位数内部 advance=12~13；独立线索之间 advance=17~25（15×15），30~37（10×10）。
     不能用 edge_gap 代替（独立线索的 gap 可以小到 2~6，会误合并）。

> 之前讨论过的 PaddleOCR / Tesseract / MLKitOCR 是在另一台机器上的实验，不属于本仓库。

## 复现

```
python tools/run_recognize_v2.py
```

依赖：Python 3.13 + numpy + opencv-python + matplotlib。

输入为 `samples/` 下的 6 张截图，输出写入 `results/v2_results.json`（含逐板字块、advance/gap、改前/改后线索与真值对比）和 `results/F_095555_R12_grouped.png`。

## 回归结果（6 张图 160 块板）

| 图片（samples 名） | 关卡 | 布局 ok | 板级正确（旧 → 新） | 分组改动 |
|---|---|---|---|---|
| level18_crop.png | 15×15 第18关（裁剪） | True | 28/30 → 28/30 | 0 |
| level18.png | 15×15 第18关（全屏） | True | 28/30 → 28/30 | 0 |
| level22.png | 15×15 第22关 | True | 29/30 → 30/30 | 1（R12: `1 1 1 1` → `1 11 1`） |
| level19_10x10.png | 10×10 第19关 | False* | 17/20 → 17/20 | 0 |
| level20_10x10.png | 10×10 第20关 | False* | 18/20 → 18/20 | 0 |
| level21_10x10.png | 10×10 第21关 | False* | 20/20 → 20/20 | 0 |
| 合计 | | | 140/160 → 141/160 | 1 |

\* 冻结的 `layout.py` 把 `ok` 判定硬编码为 15+15，10×10 关卡仅作额外观察，不算已验证支持。

**结论**：只加了分组一步；之前判对的板 0 块变错，唯一改动是修正第22关 R12 的 `1 11 1`。

## 已知局限（未在 v2 修改）

- `9` 零模板、`6`/`8` 各 1 份模板 → 第18关 R00(`6`→8)、R01(`9`→8)，第19关 R04(`9`→0)、R05(`6`→8)，第20关 C01(`9`→0) 仍错。
- 两位数粘连成单块的 `10` 仍未拆分（第19关 R08、第20关 R09）；旧仓库的 `m3_split.py` 只适配 S16 的 29×25 块，10×10 关卡的块是 43px 宽。
- 列轴（垂直）两位数没有真实样本，阈值 16 为占位、未经样本验证。
- 10×10 棋盘未支持（layout 硬编码 15×15）。

## 目录

```
src/      冻结模块（来自旧仓库 f425eec 的 03_src，未改动）
templates/digits/   94 份 N1 模板（来自旧仓库 05_templates）
tools/run_recognize_v2.py   v2 识别脚本
samples/  6 张测试截图
results/  v2_results.json + F_095555_R12_grouped.png
docs/     v2_grouping_report.md（详细报告）
```