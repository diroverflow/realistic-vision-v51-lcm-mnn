# Realistic Vision V5.1 + LCM · MNN INT4 Block64

用于 Muse 的 CPU / MNN 模型。**这是 UNet 替换组件，不是全套 SD 运行时。** 它沿用 Muse 已有的 batch-1 TokForge CLIP、tokenizer、LCM 调度器和 VAE（或者 Muse 已验证的 TAESD），不重新安装旧项目，不覆盖原 INT8 权重。

## 1. Clone 并恢复完整模型

本仓库为私人仓库。请先在 Muse 环境通过 GitHub 正常登录有权限的账号（如 `gh auth login` / 配置 Git credential helper；如已连接 GitHub，使用现有权限）。不要在聊天、命令参数或 Git URL 里粘贴 token。

```sh
git clone --depth 1 https://github.com/diroverflow/realistic-vision-v51-lcm-mnn.git
cd realistic-vision-v51-lcm-mnn
python3 prepare_model.py
```

GitHub 普通 Git 文件大小有限制，因此原始 `unet.mnn.weight` 无损拆成 10 份，每份 ≤48 MiB，直接存于 Git 仓库中；不使用 ZIP、Git LFS、Release 下载或额外收费存储。恢复脚本不下载任何文件，用每次最多 4 MiB 的缓冲区读取并核对每片 SHA-256，再校验重组后的整体 SHA-256 和 MNN 图。模型写入本目录，文件若已存在则核验，拒绝覆盖不匹配的原始文件。预留约 2GB 磁盘用于 Git objects、分片和完整权重。

原始图与完整权重：
- `unet.mnn`: 1,660,888 bytes
- `unet.mnn.weight`: 478,772,508 bytes
- SHA-256：见 [SHA256SUMS](SHA256SUMS)。两者应与原量化产物字节完全一致。

## 2. 先在 Muse 验收，保留 INT8

依赖：x86-64 Linux、MNN 3.6.3、NumPy、Pillow；不需要 PyTorch/GPU 进行推理。指定 Muse 已有的 INT8 模型目录，例如：

```sh
# 按实际情况修改，不要直接执行示例占位路径。
ORIGINAL="$HOME/realistic-vision-mnn/models"
INT4="$HOME/realistic-vision-mnn-model-int4"
# 原目录须包含 text_encoder.mnn、vae_decoder.mnn、vocab.json、alphas.txt 等原资源。
sh install-muse.sh "$ORIGINAL" "$INT4"
# 先确认实际可用内存至少 1 GiB，且符合 cgroup/VM 约束。
MUSE_PYTHON=python3 sh test-muse.sh "$ORIGINAL" "$HOME/rv51-int4-validation-256"
```

`MUSE_PYTHON` 可填 Muse 已有 Python 虚拟环境解释器绝对路径。若 MNN 版本不同，先确认其低内存配置及 ABI 兼容。脚本创建新目录，使用符号链接复用旧 CLIP/VAE/tokenizer/调度数据；拒绝覆盖原目录。不要移动克隆目录，否则链接会失效。测试输出目录不能已存在。测试脚本固定 256×256、种子 20261230、四步 LCM、CFG1、24×24 latent 重叠分块，顺序启动三个独立进程，保留阶段日志与示例 PNG。Muse 当前推理程序应继续用 Module API 和分阶段子进程；从其启动器副本切换为新目录。

## 3. 512×512 可选低内存测试

```sh
MUSE_PYTHON=python3 sh extras/512-tiled/test512.sh "$PWD" "$ORIGINAL" "$HOME/rv51-int4-validation-512"
```

此实验使用 24×24 latent 的 UNet 重叠分块与 32×32 latent 的完整 VAE 重叠分块。它不是最终的高质量方案：全局构图会损失，示例出现内容重复和变形。若追求写实与构图一致性，请优先 256×256 整图推理。运行前仍保留内存保护。

## 4. 实测与限制

此前转换机（x86-64、AMD Ryzen 7 5800H、27.8 GiB 总内存），从原始 FP32 权重融合 LCM-LoRA，再导出 ONNX 并用 MNNConvert 4-bit/Block64 非对称权重量化；没有二次量化 INT8。转换峰值 7.21 GiB；单一输入的 UNet FP32/INT4 对照余弦相似度 0.998935。两份模型文件可用模块接口实测推理、生成 PNG。

| CPU 测试 | 峰值 RSS（各独立阶段最大值） | 说明 |
| --- | ---: | --- |
| 256×256 整图 | 784.98 MiB | 样图最佳，约 823 MB，略超过严格 800 MB |
| 256×256 分块 | 613.78 MiB（初测）/ 647.12 MiB（包内脚本复测） | 更低内存，画质有所退化 |
| 512×512 整图 | 4715.04 MiB | 内存不达标 |
| 512×512 UNet + VAE 分块 | 647.13 MiB（约 678.6 MB） | 约 80 秒；明显全局构图退化 |

这些是转换机的进程内存实测，不是 Muse 虚拟机配置的保证。不要在仅约 0.55 GiB 可用内存时强跑。MNN 3.6.3 runtime manager 的 memory 配置用整数 `2`（Memory_Low），字符串 `"low"` 会被忽略；`precision=2`；Winograd hint `set_hint(3,0)`。详细记录见 [validation.txt](validation.txt)、[README-Muse.txt](README-Muse.txt)、[MUSE-LOW-MEMORY.txt](MUSE-LOW-MEMORY.txt) 和 [512 测试数据](extras/512-tiled/validation-512.jsonl)。

## 5. 目录与许可

- `weight.parts/`：原始量化权重无损切片，`WEIGHT-PARTS.sha256` 为片段校验。
- `rebuild/`：Linux CPU 转换与数值/生成验证脚本；仅复现转换时使用，Muse 不必执行。
- `extras/512-tiled/`：512 分块测试及样图。
- `apple-256.png` / `apple-512.png` 为整图结果，`apple-256-tile24.png` 为分块示例。
- 模型基于 [SG_161222 Realistic Vision V5.1](https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE)、[LCM-LoRA](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5)，兼容 [TokForge-SD15-LCM-Photoreal-b1](https://huggingface.co/darkmaniac7/TokForge-SD15-LCM-Photoreal-b1)。请遵守 [LICENSE.txt](LICENSE.txt)（CreativeML Open RAIL-M）与原作者许可：注明来源、不得出售模型或合并模型，衍生作品保留同样的许可。见 [SOURCES.txt](SOURCES.txt)。

LCM-LoRA 上游模型卡声明 CreativeML Open RAIL++-M；完整许可见 [LICENSE-LCM-OpenRAIL-PlusPlus.md](LICENSE-LCM-OpenRAIL-PlusPlus.md)，衍生权重同时遵守其使用与再分发限制。
