# matmul_emu_bf16x9 Example

## 概述

本示例演示基于 Blaze 框架的 FP32 仿真 BF16x9 矩阵乘：在只有 BF16 cube 的硬件上，把 FP32 输入拆成 3 路 BF16 分量，
用 9 个 BF16 mmad 完成 FP32 精度的 `C = A · B`。数据经 GM workspace 中转，AIV 拆分、AIC 计算、AIV 合并三个相位
串行执行，相位之间用 SyncAll 全核屏障同步。

- **算子**: mat_mul
- **场景**: matmul_emu_bf16x9
- **算法特点**: 无损归一化拆分（残差放大到 2^8 域再舍入），3 个尺度桶，TwoSum 精确合并；M/N/K 任意正数，支持转置源和可选 bias
- **参考实现**: 基于 Blaze 框架 `blaze/gemm/kernel/kernel_matmul_fp32_emu_bf16.h`

## 支持架构

| 架构 | SoC | 支持状态 |
|------|-----|----------|
| dav-3510 | Ascend950 | ✅ |

## 使用约束

- 输入 A shape: `[M, K]`（transX=0）或 `[K, M]`（transX=1）
- 输入 B shape: `[K, N]`（transW=0）或 `[N, K]`（transW=1）
- 输出 C shape: `[M, N]`
- 数据类型: A、B、C 均为 float32，bias 为 float32 `[N]`
- 输入必须连续存储
- tile 几何需满足片上预算，见 `blaze/gemm/block/block_mmad_matmul_fp32_emu_bf16x9.h`
- 设备为 MIX 1 AIC : 2 AIV 拓扑

## CSV 驱动测试

### 执行方式

```bash
bash examples/acl/common/run.sh --ops=mat_mul --target=matmul_emu_bf16x9
```

`run.sh` 负责整条流程：按 `matmul_emu_bf16x9.csv` 逐用例调用算子级的 `gen_data.py` 生成输入和 CPU golden，
带参数启动可执行文件，再调用 `verify_result.py` 比对 `output/npu_out.bin`。参数路由由
`matmul_emu_bf16x9.conf` 定义：

```ini
[gen_data]
params=m,k,n,transX,transW,=float32,bias

[kernel]
params=m,k,n,kSplit,singleKT,baseM,baseN,kL1,transX,transW,bias,accCnt

[verify]
params=m,n,=float32
```

数据类型固定为 float32；`bias` 是 bias 的长度（0 或 n），gen_data 按 n 生成 `input/bias.bin`。

### 测试用例定义

```csv
casename,m,k,n,bias,transX,transW,kSplit,singleKT,baseM,baseN,kL1,accCnt
matmul_emu_bf16x9_256x2048x256,256,2048,256,0,false,false,1,0,128,128,128,1
matmul_emu_bf16x9_512x4096x512_chunk,512,4096,512,0,false,false,1,4,128,128,128,1
matmul_emu_bf16x9_256x20480x512_ksplit,256,20480,512,0,false,false,4,4,128,128,128,4
matmul_emu_bf16x9_1024x4096x256,1024,4096,256,0,false,false,1,4,128,64,128,4
matmul_emu_bf16x9_nt_bias,512,1152,512,512,false,true,1,8,128,96,192,4
matmul_emu_bf16x9_tt,512,1152,512,0,true,true,1,4,128,96,192,4
matmul_emu_bf16x9_ksplit4_acc8,256,4096,512,0,false,false,4,4,64,64,128,8
matmul_emu_bf16x9_smalltile,48,2048,32,0,false,false,1,4,16,32,128,4
matmul_emu_bf16x9_m1,1,4096,300,0,false,false,1,0,16,128,64,1
matmul_emu_bf16x9_52x29x23146,52,29,23146,0,false,false,1,4,64,128,32,1
matmul_emu_bf16x9_1024cube,1024,1024,1024,0,false,false,1,0,128,128,128,1
```

用例覆盖整组 chunk 与分段 chunk、K 分组、累加器链、转置源、bias、小 tile、M=1、非对齐 shape（M/N/K 均不是 16 的倍数）。
`verify_result.py` 对 float32 的判据是：`|a-b|/max(|a|,|b|) > 1e-4` 的点占比不超过 1e-4。

## 手动运行

可执行文件也可以直接用命令行参数驱动。此时没有 `input/` 下的输入文件，样例自己生成输入（`EMU_DATA_MODE`
选择分布），并和 CPU FP64 参考比对。

### 编译

在仓库根目录，加载 CANN 环境变量后执行：

```bash
cmake -B examples/build -DCMAKE_PREFIX_PATH=$ASCEND_HOME_PATH/x86_64-linux/tikcpp/ascendc_kernel_cmake \
      -DASCEND_HOME_PATH=$ASCEND_HOME_PATH -DASCEND_SOC=ascend950 examples
cmake --build examples/build --target matmul_emu_bf16x9 -j
```

可执行文件位于 `examples/build/acl/mat_mul/matmul_emu_bf16x9`。

### 运行

```bash
./matmul_emu_bf16x9 <m> <k> <n> [kSplit=1] [singleKT=0] [baseM=128] [baseN=128] [kL1=64]
                    [transX=false] [transW=false] [bias=0] [accCnt=1]
```

| 参数 | 含义 |
|------|------|
| `m` / `k` / `n` | 问题规模，任意正整数 |
| `kSplit` | K 组数，1 表示不分组 |
| `singleKT` | gemm 每个 chunk 累加的段数，0 表示整组一个 chunk |
| `baseM` / `baseN` / `kL1` | tile 几何，16 的倍数；`baseK` 由样例按 L0 容量自动推导 |
| `transX` / `transW` | 源矩阵存储序，`true` 表示转置存储（也接受 0/1） |
| `bias` | bias 长度，0 或 n |
| `accCnt` | 每个 (桶, 组, tile) 的交错 GM 累加器链数 |

环境变量：

| 变量 | 说明 |
|------|------|
| `EMU_VERIFY` | 置 0 跳过 CPU FP64 参考比对 |
| `EMU_DUMP_C` | 把 FP32 C 写入指定文件，供离线评估 |
| `EMU_INPUT` | 置 `ref` 时使用与其它 bf16x9 参考实现相同的 LCG 输入，便于对比 |
| `EMU_DATA_MODE` | 自己生成输入时的分布：0 均匀 `[-1, 1]`，1 宽动态范围，2/3 极小值，4/5 次正规残差场景 |
| `EMU_WARMUP` / `EMU_ITERS` | 计时前的预热次数和计时迭代次数，默认 3 / 10 |

示例：

```bash
# 4096^3，默认 tile 和切分
./matmul_emu_bf16x9 4096 4096 4096

# K 分 4 组、每个 chunk 4 段、64x64 tile、8 条累加器链
./matmul_emu_bf16x9 256 20480 512 4 4 64 64 128 0 0 0 8
```

输出先打印执行摘要（shape、切分、tile、workspace、最大绝对/相对误差、平均相对误差和 PASS/FAIL），
末行是可解析的记录：

```
RESULT pass=1 time_ms=... best_ms=... tflops=... tile=M/N/K baseK=... kSplit=... singleKT=... accCnt=... buckets=3 data=0
```

无论哪种运行方式，结果都写到 `output/npu_out.bin`。FP64 参考比对的判据为 `rtol 2e-4`、`atol 2e-3`，
比对失败时退出码为 1。

## 代码结构

```
matmul_emu_bf16x9/
├── matmul_emu_bf16x9.cpp    # host 侧（参数解析、输入读取或生成、golden、计时）+ device 侧 kernel
├── matmul_emu_bf16x9.conf   # 参数路由配置
├── matmul_emu_bf16x9.csv    # CSV 测试用例
└── README.md                # 本文档
```

构建配置在 op 层 `examples/acl/mat_mul/CMakeLists.txt` 中统一管理。

## Blaze 组件

| 组件 | 头文件 | 职责 |
|------|--------|------|
| Kernel | `blaze/gemm/kernel/kernel_matmul_fp32_emu_bf16.h` | kernel 入口与 AIV 拆分（`BlockPrologueMatmulFp32EmuBf16`） |
| Block MMAD | `blaze/gemm/block/block_mmad_matmul_fp32_emu_bf16x9.h` | AIC 侧 9 个 mmad 与累加器链 |
| Block Scheduler | `blaze/gemm/block/block_scheduler_matmul_fp32_emu_bf16.h` | 三相位 unit 解码（布局量由 host 预计算） |
| Epilogue | `blaze/epilogue/block/block_epilogue_fp32_emu_bf16.h` | AIV 侧精确合并 |
| Dispatch Policy | `blaze/gemm/policy/dispatch_policy.h` | MatmulFp32EmuBf16Policy |

## 参考性能

Ascend950（32 AIC + 64 AIV），e2e 计时含 launch：1024³ 约 0.09 ms，2048³ 约 0.57 ms，4096³ 约 4.19 ms。
