# GPU 复现说明

这里保留了训练、评测和推理对照代码。只想核对数字时在上一级运行 `python3 review.py`，不需要模型或 GPU。下面的命令仅用于重新跑完整实验，建议在新的空目录中执行。没有真机控制入口。

## 模型和数据

- 基座为 [LeRobot π0.5-LIBERO](https://huggingface.co/lerobot/pi05_libero_base/tree/5fcf06fc42b6717e22ab885fd381a096574b12c7) 的 FP32 `model.safetensors`，SHA-256 为 `21b8711787c4a75861b02cff6aa81675a3a943d32b435a68262ac4461e476ba4`。设置环境变量 `PI05_WEIGHTS` 为文件绝对路径。加载器也支持按起始偏移命名、每片 8 MiB 的本地分片目录。
- `PI05_TOKENIZER` 指向 [PaliGemma 分词器](https://storage.googleapis.com/big_vision/paligemma_tokenizer.model)，SHA-256 为 `8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6`。
- 把 [OpenPI 归一化统计](https://storage.googleapis.com/openpi-assets/checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json) 放在工作目录的 `stats.json`，SHA-256 为 `b3a44bb2810436fb62917decaea58bd4d9110255df527dea21e8fd40c960bd84`。
- 在 `data/` 放入 [人类示教](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/tree/f13aa24a3da8c43c7225569f28c562979fa0e35a/libero_goal) 的三个 HDF5 文件，分别以 `put_the_bowl_on_the_plate`、`put_the_bowl_on_the_stove` 和 `put_the_bowl_on_top_of_the_cabinet` 开头，以 `_demo.hdf5` 结尾。数据、模型和图像不随代码分发。
- `LIBERO_ROOT` 指向安装的 LIBERO 中同时含 `bddl_files` 和 `init_files` 的路径。安装并配置 [场景资源](https://huggingface.co/datasets/lerobot/libero-assets)，按 LIBERO 的要求将 `LIBERO_CONFIG_PATH` 指向含 `config.yaml` 的目录。需要六个任务的物体和场景。仅加载可信的官方初始状态文件，脚本会先与 `init-hashes.json` 核对。
- 本次使用 Python 3.11、PyTorch 2.11.0+cu128、NumPy 1.26.4、h5py 3.16、SentencePiece 0.2.1、hf-libero 0.1.6、robosuite 1.4.0、bddl 1.0.1、gymnasium 0.29.1、Pillow 和 EGL。推理使用自定义 PyTorch 算子拼接，未做完整官方运行时逐元素对齐。

## 实验顺序

先设好上述环境变量和文件，再把 `CODE` 指向本目录的绝对路径。工作目录会写入缓存、模型和结果，请为不同试验使用独立目录，避免复用旧标记。仅运行计时时仍然需要前面生成的适配器和验证帧。

```bash
set -eu
export MUJOCO_GL=egl OMP_NUM_THREADS=3 RESIDENT=2 LANES=15
mkdir -p data runs cache results held_results merged_results bench config
for task in plate stove cabinet; do
    python3 -B "$CODE/cache.py" "$task"
done
python3 -B "$CODE/train.py"
python3 -B "$CODE/evaluation.py"
RESIDENT=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 -B "$CODE/retention.py"
python3 -B "$CODE/diagnose.py"
HOT=6 python3 -B "$CODE/benchmark.py"
python3 -B "$CODE/merged_eval.py"
python3 -B "$CODE/batch_probe.py"
python3 -B "$CODE/cabinet_probe.py"
python3 -B "$CODE/scene_latency.py"
python3 -B "$CODE/export.py" new_evidence
python3 -B "$CODE/../review.py" new_evidence
```

- `cache.py` 从已记录的模拟状态重渲染图像，核对方向与动作归一化，保存冻结的 K/V 和末层归一化输入。训练时仍对末层 LoRA 求梯度。变更语言主干的可训练层后，必须同步调整缓存边界。
- `train.py` 对每个种子配对训练两种适配器，每 100 步评估一次。只使用验证速度误差选权重。已完成的权重会跳过。两套闭环脚本分开启动，三条放碗指令共用盘子任务的起点，保留能力评测使用每个任务自己的起点。
- `benchmark.py` 取种子 41，每任务使用三张双视角验证观测，每次输入都重新计算视觉前缀。默认按空闲显存选择常驻层数，使用 `HOT` 指定相同层数。双缓冲和图重放分别检查与对应参考动作的逐位一致性。合并权重另算误差。`merged_eval.py` 在未合并组保存好配对参考后，另外测试合并的 joint-41 权重，写入独立的 merged_results 目录。
- 不同环境的渲染、浮点运算与批次形状可能改变轨迹。参考结果要求每个配对起点的稳定后物理状态和首帧一致。首帧不一致时仅允许在策略执行前重置，超过重试上限停止。计时不包括模型加载、图捕获、图像采集和控制通信。

这份公开代码把实验时的本地分片、依赖路径和输出目录改为可配置路径。已在本地验证导入、六个任务初始状态和关键权重读取。原始实测来自实验机上的独立工作目录，未在全新机器完整重跑。

本机的汤罐和抽屉任务使用两层常驻，切换到空间选碗时在首次前向分配中断，随后保持相同的 15 路批次，改为零层常驻并开启可扩展显存分配，完成该任务的全部七组评测。上述复现命令给三项保留能力测试统一采用较低显存的设置。其余单请求计时独立运行，默认仍为两层常驻。

`batch_probe.py` 只需要基座、抽屉资源和随附的两份首轮动作。它重建 6 号起点并核对双视角图像，分别改变前缀和动作专家的批量，复算九个组合。硬件或渲染库变化时，像素哈希可能不符，脚本会中止。

`export.py` 从新的数值记录重建汇总，逐回合检查权重、起点、首帧、动作长度、随机种子和终止条件，逐请求检查输出与计时。独立的历史蒸馏及通用基座对照不在这个流程内。请保持 Python 的 assert 启用。

`cabinet_probe.py` 只复测选定的柜顶 21 号起点，固定 batch 1 和 3 层常驻，重放 CUDA Graph 时逐次对比相同输入的普通动作采样。这个诊断发生在看过 45 个配对结果后，单独报告。

`scene_latency.py` 在柜顶场景已渲染首帧、EGL 上下文仍占用显存时轮换测量联合组的两层常驻对照和三层常驻优化方案。计时仍使用与独立测试相同的九组双视角验证输入，不包含渲染耗时。
