# RoDeltaNet-Key 与 RoDeltaNet 的 340M 预训练

这里收录两套从随机初始化开始的 SlimPajama 预训练代码。两者共享[模型骨架](rodeltanet/model.py)、[训练循环](train.py)和[分块并行扫描](rodeltanet/parallel.py)。用 `--variant` 选择更新规则。

| 模型 | 启动参数与原始配置 | 分块实现 | 原实验名 |
| --- | --- | --- | --- |
| RoDeltaNet-Key（论文中的 RoDeltaNet-K） | [`rodeltanet-key`](configs/rodeltanet-key.json) | [key.py](rodeltanet/key.py) | `prevexit-key-r128-s42` |
| RoDeltaNet | [`rodeltanet`](configs/rodeltanet.json) | [full.py](rodeltanet/full.py) | `rku1x-gdnref-s42` |

**复现论文评测点时使用 `--stop-at 28672`，保留 30,000 步的学习率计划。** 每步输入 256 × 2,048 个词元，第 28,672 步累计 15,032,385,536 个输入词元。每个窗口有 2,047 个下一词预测目标。完整训练到第 30,000 步。

## 先在 CPU 上跑通

在本地克隆仓库，进入仓库根目录。CPU 测试使用 Python 3.10 及以上版本，只依赖 PyTorch 和 NumPy。已有可用环境时可以跳过安装。

```bash
git clone https://github.com/KateWang2004/RoDeltaNet.git
cd RoDeltaNet
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python train.py --smoke --variant rodeltanet-key --run-dir runs/key-demo --stop-at 1
python train.py --smoke --variant rodeltanet-key --run-dir runs/key-demo --resume
python train.py --smoke --variant rodeltanet --run-dir runs/full-demo
```

`--smoke` 使用 5 层小模型、合成词元和 FP32。每个窗口含三个 64 词元分块，能覆盖跨块引用。两组命令完成后，两个目录的 `status.json` 都应显示 `step=2`、`window_cursor=4`。重新测试请换空目录。

## 两个更新规则有什么区别

两版都用独立的 GDN 参考分支计算修正。每个分块开始时固定参考矩阵，首块的参考矩阵为零，主状态在分块之间连续传递。

- **RoDeltaNet-Key** 用上一个分块从零开始计算的 GDN 出口状态作参考。令参考矩阵为 $C$，则 $z=(v-\alpha kC)C^\top$，写入键为 $k+\eta z$。预测残差仍用原键，读取仍用原查询。R128 对应完整的 128 维值空间。
- **RoDeltaNet** 的参考分支跨块传递状态。它先归一化修正方向，再用同一谱变换调整旧状态、键和查询。实现采用三列分块求解，谱截断区间为 $[-1,2]$。原实验标识为 `gdnref`，容易与另一个 `two_column` 消融混淆。

[测试文件](tests/test_pretrain.py)实现了逐词元递推，用于独立核对两个分块算子的输出和输入梯度。正式训练调用分块并行实现。

## 数据

**已有原始数据池时**，把 `DATA` 设为含 `manifest.json` 的目录，在每台机器检查一次。下方路径都是示例。

```bash
export DATA=/data/slimpajama_16b_2048_v1
python prepare_data.py --data "$DATA"
```

运行时读取 `manifest.json`、`train.bin`、`monitor.bin`、`final.bin`，以及 monitor 和 final 各自的 `*_sources.bin`、`*_document_ids.bin`。加上 `--archive` 可额外检查原始归档中的三份文档日志和去重数据库。校验依据为[原实验数据清单](configs/data_manifest.json)。

**从原始分片重建时**，另行准备以下文件，按清单中的版本和相对路径放入 `$RAW`。重建脚本只读取本地文件。

- [SlimPajama-627B_Reupload](https://huggingface.co/datasets/gmongaras/SlimPajama-627B_Reupload/tree/c34c22dbb10ae6b264a2f357a909d1a537141b36/data) 的 `data/validation-00000-of-00030.parquet` 和 `data/train-00000-of-00250.parquet` 至 `data/train-00005-of-00250.parquet`。
- [transformer-1.3B-100B](https://huggingface.co/fla-hub/transformer-1.3B-100B/tree/d6f66f4181fa669e5863327815b44533e3a395e7) 的 `tokenizer.json`，放在 `$RAW` 根目录。

```bash
export RAW=/data/raw
export DATA=/data/slimpajama_rebuilt
python -m pip install pyarrow tokenizers
python prepare_data.py --raw "$RAW" --data "$DATA"
```

重建时 `$DATA` 必须是新目录。脚本依次打包 monitor、final、train，按完整文档的 UTF-8 字节去重。每篇文档加 BOS，不自动加 EOS。词元以小端 uint16 保存，允许跨文档拼接。训练池共有 7,812,500 个不重叠窗口，尾部 695 个词元不用。七个二进制文件的 SHA-256 全部匹配后才写入清单。重建只生成运行所需文件，`--archive` 仅适用于完整历史归档。

## 在两台昇腾机器上预训练

原作业为 2 节点 × 8 张 Ascend 910B，使用 HCCL、DDP 和 NPU 图模式三角求解器。训练记录中的 PyTorch 为 `2.7.1+cpu`，昇腾扩展为 `torch_npu 2.7.1.post2`。请在两台机器加载匹配的 CANN 和 PyTorch 环境，使用同一份代码。CPU 测试的 requirements 文件不用于配置昇腾环境。

[启动器](launch.py)在每台已分配的主机上调用一次 `torch.distributed.run`，并设置确定性与精度相关环境变量。两台机器使用相同的主节点地址、端口和共享输出目录。每台机器都要能读取数据池。启动器不申请机器，也不连接原实验的云存储。

在两台机器上分别设置变量。主节点用 `NODE_RANK=0`，另一台用 `NODE_RANK=1`。将 `node0` 替换为两台机器都能访问的主机名或 IP。每个模型使用独立的输出目录。

```bash
export NODE_RANK=0
export MASTER_ADDR=node0
export DATA=/data/slimpajama_16b_2048_v1
export OUT=/shared/rodeltanet-runs
export MODEL=rodeltanet-key

run_pretrain() {
  python launch.py --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" \
    --master-port 29500 --variant "$MODEL" --data "$DATA" "$@"
}
```

先检查命令，再做一次精度检查。第一条只打印命令。第二条在每张卡上各取一个真实窗口，对比 FP32 与混合精度的预测、损失、梯度和各层数据类型，结果写入 `precision.json`。

```bash
run_pretrain --run-dir "$OUT/$MODEL" --dry-run
run_pretrain --run-dir "$OUT/$MODEL-precision" --precision-check
```

精度检查通过后，在两台机器执行同一阶段。首条命令训练到论文评测点，第二条从该点继续到计划终点。

```bash
run_pretrain --run-dir "$OUT/$MODEL" --stop-at 28672
run_pretrain --run-dir "$OUT/$MODEL" --resume --stop-at 30000
```

切换到完整模型时，在两台机器执行 `export MODEL=rodeltanet`，再运行上述检查和训练命令。直接训练到 30,000 步可在空目录执行 `run_pretrain --run-dir "$OUT/$MODEL"`，第 28,672 步也会按周期保存。

## 配置与输出

| 项目 | 两版共用的设置 |
| --- | --- |
| [模型结构](configs/architecture_340m.json) | 341,791,296 个参数，24 层，宽度 1,024，8 个 128 维头，FFN 宽度 2,816，因果卷积宽度 4 |
| 词表与上下文 | 32,000，输入与输出嵌入共享，窗口长 2,048，块长 64 |
| 初始化与样本顺序 | seed 42，对整个训练窗口池做一次固定排列，各 rank 交错取样 |
| 批次 | 16 卡 × 每卡 16 条 × 累积 1 次，全局 256 条 |
| 优化器 | AdamW，β 为 (0.9, 0.95)，ε 为 1e-8，统一权重衰减 0.01，梯度范数上限 1 |
| 学习率 | 峰值 4e-4，预热 1,024 步，保留原计划的一个平台步，随后余弦衰减，最低比例 0.1 |
| 修正系数 | 两版 η 均为 0.003528460949266985 |
| 混合精度 | 前 4 层完整 FP32，其余层使用 BF16 自动混合精度。递推、归一化、残差、交叉熵及 AdamW 矩保持 FP32 |

- `run_metadata.json` 记录实际配置、环境、初始化和样本顺序摘要。`training.jsonl` 每步记录损失、学习率、梯度范数和数据游标。
- 第 0 步保存初始状态。前 1,024 步每 128 步保存和验证一次，随后每 512 步保存、每 1,024 步验证。另在阶段终点保存并验证。论文检查点是 `step_00028672.pt`。完整模型的修正统计位于 `r_monitor/`，Key 版位于 `direction_*.json`。
- 当前版本保留全部检查点，每份含 AdamW 状态的文件约 4.23 GB。完整运行建议每个模型为输出预留至少 300 GB，另计数据和临时空间。
- 暂停时在输出目录创建空文件 `STOP`。等 `status.json` 显示 `paused`，移走 `STOP`，再带 `--resume` 启动。仅加载可信的运行目录。恢复时会验证 `latest.json`、检查点摘要、代码、配置、环境、数据顺序和游标。
- `--resume` 适用于本目录代码生成的断点。原云作业的模型参数可严格加载，旧作业的启动器、云存储路径和断点身份信息与这里不同。

## 核验范围

两份配置取自原始发布包，均已与正式运行记录核对。整理版将两套入口合并，使用本地或共享文件系统保存结果。仓库不包含语料、权重、私有存储地址或凭据。

- CPU 小模型通过分块递推、输入梯度、混合精度边界、监控和断点恢复测试。两版连续训练两步与保存后恢复到第二步的模型、AdamW 状态逐值相同。
- 在同一 CPU 环境中，两版第 28,672 步的原始权重分别读入原版和整理版。同一条真实 2,048 词元窗口的全部 logits 逐值相同。
- 本地 PyTorch 2.9.1 的随机初始化与同环境原版一致，但与历史昇腾作业的初始化摘要不同。正式训练保留原始摘要检查，若失败请先核对运行环境。已校验现有完整数据池及验证集重打包结果。尚未从原始 Parquet 重建整个训练池，也未在 16 张 NPU 上重跑整理版。
