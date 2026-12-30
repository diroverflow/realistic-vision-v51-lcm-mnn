Realistic Vision V5.1 + SD 1.5 LCM-LoRA / CPU MNN INT4 UNet
=============================================================
This is the UNet replacement (graph + external weights); not a complete model installation.
Pairs with the existing TokForge batch-1 CLIP, tokenizer, scheduler and decoder in Muse.
The base UNet was loaded from high-precision weights, the public LCM LoRA was merged in float32,
and the ONNX graph was converted with port names matching the original. The INT8 UNet
was NOT used to generate these weights. The conversion asks MNN to quantize eligible weights
to 4 bits with asymmetric block size 64. Not every operator/auxiliary constant is 4-bit.

Muse 导入：把本 ZIP 传入 Muse，解压到一个不会再移动的目录，保持 unet.mnn 和
unet.mnn.weight 同目录，先运行 sha256sum -c SHA256SUMS。找到现有 INT8 目录（包含
text_encoder.mnn、vae_decoder.mnn、unet.mnn），执行：
    sh install-muse.sh /实际的/INT8模型目录 /新的/INT4模型目录
两个新路径必须不同；脚本拒绝覆盖。新模型目录复用旧版 tokenizer、CLIP 和 VAE；
可继续使用现有 TAESD。让现有生成器以新目录运行；若原脚本没有模型目录参数，
只在启动器副本里修改路径，不要覆盖原 generate.sh 或 INT8 权重。

输入：sample float32 NCHW [1,4,h,w]，timestep int32 [1]，encoder_hidden_states float32
[1,77,768]；输出：out_sample。使用 Module API，CPU，低内存模式，batch=1、CFG=1、
LCM 4 步 [999,759,499,259]。首次在 Muse 使用 256×256，先检查可用内存，分阶段独立进程；
保留原来的内存保护。800 MB 是推理峰值目标，不是权重大小；目标机未测前不要假定满足。
测试结果在 validation.txt；在转换机完成的检查不等价于 Muse 实测。

可直接运行的 Muse 冒烟测试（只读原模型，不依赖 PyTorch；需要现有 Python 的
MNN 3.6.3、numpy 和 Pillow）。在解压目录执行，最后一个参数必须是尚不存在的目录：
    MUSE_PYTHON=python3 sh test-muse.sh /实际的/INT8模型目录 /新的/测试输出目录
它顺序启动三个独立进程，默认固定 256×256、4 步、CFG1、24×24 latent 分块，
保留每个阶段的日志与 apple-256.png。不要在内存不足时移除保护。
