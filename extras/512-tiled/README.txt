512×512 可选验证：Realistic Vision V5.1 LCM INT4 Block64，x86-64，MNN CPU。
此包不含模型，配合 RV51-LCM-MNN-INT4-Block64.zip 和 Muse 已有的 INT8 目录。
先解压主包、解压此补充件，在补充件目录里运行：
  MUSE_PYTHON=python3 sh test512.sh /主包解压目录 /现有INT8模型目录 /全新的测试输出目录
需要现有 Python 的 MNN 3.6.3、numpy、Pillow。会分别在子进程里执行 CLIP、
UNet 24×24 重叠分块、完整 VAE 32×32 重叠分块。4 步 CFG1；只读原模型。
固定提示词「a red apple on a wooden table」，seed=20261230；这是验收/集成样例，
不是声称分块后的质量与原模型整图推理相同。全局注意力的缩小可能引起内容重复，
VAE 分块融合也可能改变颜色或纹理。如果历史 VM 仍仅约 0.55 GiB 可用，请勿硬跑。
