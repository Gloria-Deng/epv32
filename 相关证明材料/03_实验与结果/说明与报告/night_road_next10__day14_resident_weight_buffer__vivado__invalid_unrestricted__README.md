# 作废的无范围限制候选

这里的报告来自只按低四位 C 缓存、没有只读范围限制的旧候选。它会让常驻固件的 conv1、KWS 或栈读取进入缓存，不能发布。旧位流已删除，避免误打包。最终候选使用 `vivado/resident`、`vivado/independent` 和 `vivado/current10_resident` 下的范围明确位流。
