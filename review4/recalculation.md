# 独立复算记录

数据文件 `results/member2_1215/01-local.json`

SHA-256 `d355aad6d318a439d719d3a7c0f85ac2359053fdef4a952ed36a2725235d1281`

条件 `4096-layer-35-head`，字段 `error_norms.attention_rel_l2`。

公式 `diff_norm / max(reference_norm, 1e-12)`。

代入 `9.422718048095703 / max(167.73251342773438, 1e-12) = 0.056177051518132605`，百分比为 5.617705151813261%。

独立计算后与原始 attention_rel_l2 比较，并用 0.50 筛查门槛验收。原始分子分母均来自 JSON，未使用组员汇总值。
