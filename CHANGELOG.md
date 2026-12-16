# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Uni-Mol2 纯 PyTorch 轻量适配（无 Uni-Core）：
  - `unimol_lite.model.unimol2` / `unimol2_config` / `unimol2_layers`：与官方 `UniMol2Model` 参数名和形状一致的 two-track transformer，支持官方 84M/164M/310M/570M/1.1B checkpoint 载入（`UniMol2Model.from_official_checkpoint`）、HF 风格保存/加载以及 `convert_official_unimol2_checkpoint`（保存 config + 转换权重 + meta）；
  - `unimol_lite.data.prepare_unimol2_item` / `collate_unimol2`：官方 Uni-Mol2 特征字段（`src_token/src_pos/atom_feat/atom_mask/edge_feat/shortest_path/degree/pair_type/attn_bias`）与批处理 padding；
  - `unimol_lite.training.unimol2`：`UniMol2FinetuneDataset`、`UniMol2FinetuneModule`（PyTorch Lightning 分类/回归微调，支持冻结 backbone + 训练头）；
  - L3 API：`featurize_unimol2`、`load_unimol2_model`、`forward_unimol2_features`。
- 三层前端特征化架构（MoleculeRecord → ConformerPolicy/ConformerSet → ModelInputScheme）：
  - L1 `MoleculeRecord` 统一 full-H 原子顺序与 heavy/polar-H/all-H 视图；
  - L2 `ConformerPolicy` / `generate_conformer_set` 支持多构象、ETKDG/ETKDGv3、MMFF/UFF/none、`timeout`/`total_timeout`、`on_timeout`（fallback_2d/error/skip）、`enable_fallback` 与部分成功保留；
  - L3 `UniMol1InputPolicy/build_unimol1_item`（no_h/all_h/polar_h）与 `UniMol2InputPolicy/build_unimol2_item`（重原子、多构象选择、drop_feat、max_atoms cropping）；
  - 既有 `smiles2coords` / `smiles2unimolitem` / `smiles2unimol2item` 保持兼容入口。
- 四层解决方案结构：文档（`docs/{en,zh-CN}/10-solution-layers.md`）与顶层导出面按 L1 架构 / L2 训练 / L3 标准调用 / L4 最简使用分组；新增职责边界声明（本库产出分子特征 pre-alignment，跨模态对齐不属本库）。
- 新增 `unimol_lite.api` 标准调用面：`featurize`（与批量入口共享 `timeout=30.0` 默认与失败语义）、`featurize_batch`、`build_model`、`load_model`、`forward_features`（返回 `(encoder_rep, pair_rep)`，无梯度、自动 eval、拒绝训练态模型）。
- 新增 `unimol_lite.dataspec`：SMS-DataSpec（`spec_version=1.0.0`）parquet-block 容器的独立实现——三表契约、分块写/批式读、envelope 与契约指纹、`smiles`/`pregenerated` 两种分子记录类型、content-hash / smiles_hash / inchikey_skeleton、一致性校验器与 C1–C8 测试套件。需要新增可选依赖 `dataspec`（polars + pyarrow）；预训练 LMDB 保持上游格式豁免。
- 新增 L4 示例 `examples/minimal_features.py`（加载/构建模型 → 特征化 → 前向）与 `examples/container_records.py`（容器写入 → 校验 → 读取）。

### Changed

- 顶层 `unimol_lite.__all__` 按层重排并新增 L1/L3 导出；既有导入路径（`unimol_lite.data`、`unimol_lite.batch`、`unimol_lite.model`）保持不变。

## [0.2.2] - 2026-10-22

### Changed

- 文档重构为编号式 `docs/{en,zh-CN}/`，新增文档总览与语言索引页；每页带 Level/Prerequisites/Next。
- README 改为英文优先的双语主页；恢复并突出 Uni-Mol 论文引用，并写入 `CITATION.cff` 与 `NOTICE`。
- 新增 `AGENTS.md`、`AUTHORS`、`NOTICE`、`CITATION.cff` 与 `Makefile`。
- 项目元数据只保留 `authors`，移除 `maintainers`；`license` 改为 LICENSE 文件，补充 classifiers、项目主页与 sdist 文件清单。
- 统一 Python 版本说明为 `>=3.10,<3.12`，并注明与 `smiles2class` 的组合安装范围一致。

## [0.2.1] - 2026-10-22

### Changed

- 安装说明指向 `v0.2.1`。

## [0.2.0] - 2026-10-22

### Added

- 新增 `unimol_lite.training`：掩码原子预训练的数据变换、LMDB 数据集、PyTorch Lightning 模块与损失。
- 新增 CLI：`unimol-lite prepare-lmdb`、`unimol-lite featurize`、`unimol-lite pretrain`、`unimol-lite selftest`。
- 新增 `train` 可选依赖（`pytorch-lightning`、`pyyaml`、`safetensors`）。
- 新增中英双语[预训练](docs/zh-CN/06-training.md)、[命令行接口](docs/zh-CN/07-cli.md)与[引用与声明](docs/zh-CN/09-references.md)文档。

### Changed

- `UniMolConfig` 新增 `x_norm_loss` 字段。
- 模型在无 padding 的单分子输入下也能计算坐标预训练分支。
- 预训练导出为 Hugging Face 风格的 `pretrained/` 目录，`config.json` 的 `mode` 为 `infer`。
- 版本号更新为 `0.2.0`。

## [0.1.1] - 2026-10-21

### Changed

- 统一 README 与文档中的安装、运行时说明。

## [0.1.0] - 2026-10-21

### Added

- `smiles2coords` / `smiles2unimolitem` 新增 `coord_mode`（`"auto"` / `"3d"` / `"2d"`）、`timeout`、`on_timeout`（`"fallback_2d"` / `"error"` / `"skip"`）与 `return_meta`。
- 新增 `meta` 状态：`status`（`ok` / `degraded_2d` / `timeout_error` / `invalid` / `skipped` / `error`）、`coord_mode`、`reason`、`elapsed_s`。
- 新增批量入口 `featurize_batch(...)`：并行特征化、与输入等长保序、默认 `workers=min(8, cpu)`，每项返回 `(item | None, meta)`。
- 新增 `FeaturizationTimeout` 异常（`on_timeout="error"` 且 `return_meta=False` 时抛出）。
- 新增中英双语文档 `docs/`，根 README 增加文档导航。
- 新增 `CHANGELOG.md` 与 `LICENSE`（MIT）。

### Changed

- `use_3d` 弃用：映射到 `coord_mode`（`True` → `"3d"`，`False` → `"auto"`）并发出 `DeprecationWarning`。
- 默认坐标模式为 `"auto"`：≤400 原子走 3D，>400 原子走 2D。依赖超大分子 3D 结果的调用方需显式 `coord_mode="3d"`。
- 特征化不再读写全局 `np.random` 状态，每次调用使用独立的随机数生成器。
- 3D 构象失败或超时按 `on_timeout` 处理，不再进行无界重试。
- `timeout` 覆盖构象生成与 MMFF 优化；超预算同样按 `on_timeout` 降级/报错/跳过。
- 批量层对非法参数（`coord_mode` / `on_timeout` / `timeout` / `workers` / `window`）在提交前抛 `ValueError`；单行异常隔离为 `status="error"`，不中断整批。

### Runtime

- 大分子可能因 3D 构象生成失败而自动降级 2D。
- 启用 `timeout` 后，单个分子的构象生成受预算约束。

### Tests

- 新增 `coord_mode`、超时/降级、局部 RNG、批量并行与回归测试。
