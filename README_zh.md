# CC-EGR 复现代码

本仓库对应当前论文 **Candidate-Constrained Endpoint Reranking for Privacy-Preserving Security Alert Prioritization**，包含论文实际使用的主机报告级差分隐私原型检测器和候选约束端点重排。这里没有替换基础检测器，也没有加入后续探索方法。

## 先检查什么

建议先验证测试和已有结果汇总，再决定是否重跑完整实验。环境需要 Python 3.10 或以上，不要求 GPU。

```bash
python -m pip install -e ".[test]"
python -m pytest
python -m cc_egr.demo
python -m cc_egr.summarize --input reference_results --output reports/reference
```

最后一条命令只读取仓库中的数值结果，重新计算汇总，不训练、不下载数据。`requirements-tested.txt` 记录本地验证时的依赖版本。

## 完整复现

数据必须从原始提供方取得，本仓库不包含流量数据和主机标识。

1. 将 UNSW-NB15 原始第 2、3、4 个分片放入 `data/raw/unsw/`。不能替换成官方另行提供的 training-set、testing-set 两个文件。
2. 将 CTU-13 的 `.binetflow` 文件分别放入 `data/raw/ctu/1/` 至 `data/raw/ctu/13/`，每个场景恰好一个文件。
3. 按 [英文说明](README.md) 的 `prepare` 命令准备数据，再执行三种固定协议。

默认配置为 ε=1、2、4、8，每组 20 个随机种子。UNSW 主协议、UNSW 严格时间协议和 CTU 严格时间协议分开保存。对照统一为 Matched flat、CC-EGR、H3、Unrestricted 和十次打乱结果的指标均值。

```bash
python -m cc_egr.run --protocol unsw-main --prepared data/prepared/unsw --output runs/unsw-main --sensitivity
python -m cc_egr.run --protocol unsw-temporal --prepared data/prepared/unsw --output runs/unsw-temporal
python -m cc_egr.run --protocol ctu-temporal --prepared data/prepared/ctu --output runs/ctu-temporal
```

可以先加 `--prepare-only` 检查数据划分和场景资格，不执行模型发布。也可以加 `--scene unsw_nb15_s2_analysis --epsilons 4 --seeds 0` 做单组验证。这种子集运行不等于完整正式实验。

同一命令再次执行，会校验并跳过已完成结果。改变代码、依赖、输入数据或协议时，程序会拒绝混用结果，应另建输出目录。每组实验保存独立日志、结果、打乱对照、校验信息和本地缓存。普通运行错误记录后继续，数据损坏及完整性错误则停止。

## 论文结果的对应关系

- `reference_results/` 是既有冻结实验的数值证据，不是本次重新运行得到的结果。
- UNSW 主实验先在同一攻击族—分片单元内平均，再对 25 个单元做宏平均。
- CTU 考虑全部 13 个场景，7、11 按冻结资格规则排除，最终为 11 个场景、880 个发布配置。
- Shuffled 是十次打乱后分别计算指标，再取均值，不是先平均预测分数。
- AP、AUC 使用相同严格排序规则，F1@10% 恰好选择前 k 条，避免并列分数使告警数量超额。
- 保留 H3 接近 CC-EGR、CTU 中 Unrestricted 更高、严格时间结果较弱等现象，不根据结果删场景或换参数。

更完整的规则见 [实验协议](docs/PROTOCOL.md)。

## 隐私范围

保护对象是固定主机集合中单个有界训练主机报告。查询流量、端点标识和查询侧关系不属于这项隐私保证。候选约束限制可改变的排序范围，不限制读取整个查询窗口中的辅助信息。

公开随机种子仅用于公开数据上的实验复现。真实私有部署不能公开噪声种子、原始报告或本地实验缓存。当前实现不是加固的生产隐私库，详见 [隐私说明](docs/PRIVACY.md)。

## 上传 GitHub

只上传发布压缩包内的代码仓库内容，不上传旧项目，也不上传本机 `data/`、`runs/`、`reports/` 和缓存。发布包会排除这些目录。`.gitignore` 是辅助防护，手动拖拽上传时仍需检查所选文件。

本地整理不会自动创建远程仓库，也不会公开上传。当前没有替作者选择软件许可证，正式开放复用前应与合作者确认许可方式及署名。若投稿采用匿名评审，还应按会议当届要求处理仓库身份信息。
