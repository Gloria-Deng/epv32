# 02_验证与工具/编译器AutoTile

EPV-AutoTile 源码到源码 INT8 编译器，把项目模型映射到 EPV32 指令并生成可验证的裸机程序。

- 前端与搜索：parser.py、ir.py、search.py、regalloc.py、codegen.py。
- 验证与驱动：reference.py、bench.py、runner.py、gate.py、run.py、cli.py、__main__.py。
- 模型适配：kws.py、tflite_bridge.py、verify_tflm_compat.py、verify_ternary_layer.py、make_compilation_passport.py。
- models/：模型描述输入与生成的模型 JSON。
- tests/：AutoTile 单元测试与集成测试。
