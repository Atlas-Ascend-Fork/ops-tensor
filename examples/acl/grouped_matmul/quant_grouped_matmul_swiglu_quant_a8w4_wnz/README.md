# A8W4 WeightNZ Grouped MatMul SwiGLU Quant 样例

本样例在 Ascend950 上直接组装 Blaze 整数 GMMSQ Kernel，完成 INT8 输入与 INT4 权重的分组矩阵乘、SwiGLU mode 0 及 INT8 per-token 动态量化，输出 `Y`（INT8）和 `YScale`（FP32）。

## 执行流程

```text
Python：生成逻辑 INT4 权重 -> 打包 W4 NZ -> 展开为 W8 NZ
                                           |
C++：读取 INT8 X、W8 NZ、输入 scales 和 groupList
                                           |
       Blaze INT32 分组矩阵乘 -> FP32 反量化/跨 K 组累加
                                           |
                   FP32 SwiGLU -> GM 中间结果 S
                                           |
                 整行动态量化 -> INT8 Y + FP32 YScale
                                           |
Python：分别与 FP64 数学 Golden 比较
```

Python 数据脚本预先完成 INT4 NZ 打包及向 W8 NZ 的展开，C++ 侧直接调用 `ops-tensor` 内核执行 W8 NZ 矩阵乘与后处理（不包含设备侧 W4 解包）。

设备端复用 `BlockMmad<MatmulWithScaleMix<...>>`、`BlockEpilogueDequantSwiglu`、`BlockEpiloguePerTokenQuant`、整数 `GemmUniversal` 特化和 `BlockSchedulerGmmSwatWithTailSplit`。

## 数据与数学定义

`n` 为 SwiGLU 前的完整宽度，`H = n / 2`；`groupNum = E` 为专家数；`groupK` 为 K 轴量化组宽，`G = k / groupK` 为每个专家的 K 量化组数（`groupK = k` 为 per-channel，`groupK < k` 为 per-group）。

| 文件 | 逻辑或物理 shape | 类型与含义 |
| --- | --- | --- |
| `input_x.bin` | `[m, k]` | INT8，ND |
| `input_weight_w4.bin` | `[E, n/64, k/16, 16, 32]` 字节 | INT4 NZ，偶数列在低半字节；C++ 不读取 |
| `input_weight.bin` | `[E, n/32, k/16, 16, 32]` | 展开后 INT8 NZ，数值范围 `[-8, 7]` |
| `weight_scale.bin` | `[E, G, n]` | UINT64，低 32 位为 FP32 scale 位模式，高 32 位为零 |
| `x_scale.bin` | `[m]` | FP32，每个 token 一个 scale |
| `group_list.bin` | `[E]` | INT64，累计行结束位置 |
| `golden_y.bin` / `npu_y.bin` | `[m, H]` | INT8 |
| `golden_y_scale.bin` / `npu_y_scale.bin` | `[m]` | FP32 |

多字节文件采用小端序。W8 权重在设备上按专家顺序连续存储。`weight_scale.bin` 的文件格式对两种模式一致：`singleWeight=1` 时上传为一个连续张量，`singleWeight=0` 时按专家分别上传，并将 scale TensorList 描述符传给 Kernel。每个专家的计算公式为：

```text
P[:, j] = xScale[:] * sum_q(INT64_dot(X[:, q段], W[q段, j]) * weightScale[q, j])
left, right = P[:, :H], P[:, H:]
S = (left * sigmoid(left)) * right
YScale = max(abs(S), axis=1) / 127
Y = round_to_nearest_even(S / YScale[:, None])
```

数学 Golden 使用精确 INT64 点积和 FP64 后处理，最终将 scale 转为 FP32；全零行直接输出全零 INT8 `Y` 和零 FP32 `YScale`。设备端执行 INT32 点积与 FP32 后处理。

## 支持范围与固定 tiling

- Ascend950，`MIX_AIC_1_2`；`X` 为 ND、权重为非转置 NZ，SwiGLU mode 0。
- `1 <= groupNum <= 1024`，`m > 0`；`16 <= k < 20000` 且 `k % 16 == 0`。
- `64 <= n <= 10240` 且 `n % 64 == 0`。
- `groupK > 0` 且 `k % groupK == 0`；允许奇数或非 32 对齐的组宽。
- `groupList` 包含 `E` 个非降累计 offset，范围 `[0, m]`，末项等于 `m`；重复值表示空专家。
- 支持按专家传入权重 scale TensorList。W8 权重使用连续 NZ 缓冲区；样例不支持 bias、权重转置及非连续输入。
- 固定基础块 `baseM/baseH/baseK = 128/128/256`（`baseH` 为 SwiGLU 单分支列数），Kernel 按专家实际行数动态均衡 M。
- `kAL1`/`kBL1` 选择规则：per-channel 模式（`groupK == k`）在 `groupK >= 1024` 且半个 L1 可容纳单槽 A、B 数据时取 `kAL1 = kBL1 = 1024`；其余情况先将 `groupK` 向上对齐到 32，对齐值小于 128 时取该值，否则在 128、256、512 中取不超过对齐值的最大档位。
- 第二阶段 `quantRowsPerPass` 由 ACL 样例 Host 按每个 AIV 分到的行数、DMA 搬运上限和单槽 UB 容量计算，设备侧再按双槽实际占用收紧行数。

第一阶段满块时 L0A、L0B 双槽有效数据各为 64 KiB，L0C 双槽为 128 KiB；`kAL1 = kBL1 = 1024` 时 L1 双槽有效数据合计 512 KiB。每个 AIV 处理 64 行时 UB 用量为 199,936 字节（6 个 32,768 字节平面、3,072 字节权重 scale 和 256 字节 token scale）。GM 中间区 `S` 按 `m * H * sizeof(float)` 向上对齐到 512 字节分配；W8 设备缓冲区在尾部多分配并清零 512 字节，防止 `K % 32 == 16` 尾块时 32 元素 K 预取越界读到无效数据。

## 精度标准

每条用例单独判定，`Y` 和 `YScale` 两个输出均须通过：

- `Y`：转为 INT32 后相减，所有元素满足 `abs(actual - golden) <= 1`。
- `YScale`：双千分之一标准。在 FP64 下计算相对误差 `r = abs(actual - golden) / max(abs(actual), abs(golden))`，`r > 1e-3` 的元素数不超过 scale 总元素数的 `1e-3`（不足 1000 个 scale 时不允许超阈值点，1024 个 scale 时允许 1 个）。双零误差为 0，单零误差为 1，正负零等价。
- 出现 NaN/Inf、文件缺失或字节数与 `m`/`n` 不符直接失败；两个输出分别校验，不以 `Y * YScale` 乘积代替判定，避免误差相互抵消。

## 内置用例

`quant_grouped_matmul_swiglu_quant_a8w4_wnz.csv` 包含 19 条用例，覆盖小批次、多 token、宽投影、长 K、均衡/不均衡专家分配，以及尾块、空专家、奇数组宽和全零行。用例名中的 `pc` 表示 per-channel，`pg` 后的数字表示 K 量化组宽。

64 专家的 per-group 用例为每个专家分配 2 个 token。

`pc_max_k` 覆盖最大合法 K 值 19984。`pg64_tensorlist_scales` 与 `pg64_empty_experts` 使用相同输入、专家分配和 golden，分别通过 TensorList 和连续缓冲区读取 scale。

| 维度 | 覆盖值 |
| --- | --- |
| token 数 `m` | 2、16、17、32、64、65、97、128、129、256、257、512、1024、4096 |
| SwiGLU 前完整宽度 `n` | 64、256、512、704、960、1024、1536、2048、10240 |
| 输入宽度 `k` | 16、256、512、768、1008、1024、2048、8192、19984 |
| 专家数 `groupNum` | 1、2、3、4、8、64 |
| per-group 组宽 `groupK` | 1、48、63、64、128、256 |
| 专家分布 | 均衡、不均衡、首/中/尾空专家 |

数据生成脚本按每条用例的 `seed` 生成可复现输入：`random` 用例生成正负混合的 INT8 输入与 INT4 权重，并按步长 17 将部分输入行置零（验证全零行处理）；`zeros` 用例将全部输入 `X` 置零。大尺寸用例在 CPU 侧计算 INT64 点积和 FP64 Golden 耗时较长。

## CSV 字段

| 字段 | 含义 |
| --- | --- |
| `caseName` | 用例名称 |
| `groupNum` | 专家数量，范围 `[1, 1024]` |
| `m`/`n`/`k` | 总 token 数 M、SwiGLU 前完整宽度 N、输入宽度 K；输出宽度为 `n / 2` |
| `groupK` | K 轴量化组宽，须整除 `k`；等于 `k` 为 per-channel，小于 `k` 为 per-group |
| `groupList` | 各专家的累计 M offset，分号分隔；含 `groupNum` 个非降值，末项为 `m` |
| `seed` | 随机数种子 |
| `pattern` | 输入模式：`random` 或 `zeros` |
| `singleWeight` | 权重 scale 寻址模式：`1` 为连续张量，`0` 为按专家分配的 TensorList。手动运行可执行文件时，该参数放在最后，省略时取 `1`。 |

新增用例须满足前述支持范围。

## 编译和运行

在已加载 CANN `set_env.sh` 的 `ops-tensor` 仓库根目录执行（数据生成与校验脚本依赖 Python 3 和 NumPy）：

```bash
# 编译并运行全部 19 条用例
bash examples/acl/common/run.sh --ops=grouped_matmul \
    --target=quant_grouped_matmul_swiglu_quant_a8w4_wnz

# 仅编译
bash examples/acl/common/run.sh --ops=grouped_matmul \
    --target=quant_grouped_matmul_swiglu_quant_a8w4_wnz --build-only

# 运行第一条用例（--ti 从 0 开始）
bash examples/acl/common/run.sh --ops=grouped_matmul \
    --target=quant_grouped_matmul_swiglu_quant_a8w4_wnz --ti=0

# 跳过编译，直接运行全部用例
bash examples/acl/common/run.sh --ops=grouped_matmul \
    --target=quant_grouped_matmul_swiglu_quant_a8w4_wnz --skip-build
```

- 样例使用逻辑设备 0，可通过 `ASCEND_RT_VISIBLE_DEVICES` 指定物理设备。
- 校验结果保存为样例目录下的 `quant_grouped_matmul_swiglu_quant_a8w4_wnz_result.csv`；运行结束后公共 runner 会清理 `input/` 和 `output/` 目录。

如需保留中间输入、Golden 和实际输出，可在 `--build-only` 编译后手动分三步执行（以首条用例为例）：

```bash
mkdir -p ./a8w4-data ./a8w4-output
python3 examples/acl/grouped_matmul/scripts/gen_gmmsq_a8w4_weightnz_data.py \
    --group-num 1 --m 16 --n 2048 --k 1024 --group-k 1024 \
    --group-list '16' --seed 2101 --pattern random --output-dir ./a8w4-data
./examples/build/acl/grouped_matmul/quant_grouped_matmul_swiglu_quant_a8w4_wnz \
    1 16 2048 1024 1024 ./a8w4-data \
    ./a8w4-output/npu_y.bin ./a8w4-output/npu_y_scale.bin
python3 examples/acl/grouped_matmul/scripts/verify_gmmsq_a8w4_weightnz_result.py \
    ./a8w4-data/golden_y.bin ./a8w4-output/npu_y.bin \
    ./a8w4-data/golden_y_scale.bin ./a8w4-output/npu_y_scale.bin --m 16 --n 2048
```

## 目录结构

```text
quant_grouped_matmul_swiglu_quant_a8w4_wnz/
├── quant_grouped_matmul_swiglu_quant_a8w4_wnz.cpp
├── quant_grouped_matmul_swiglu_quant_a8w4_wnz.conf
├── quant_grouped_matmul_swiglu_quant_a8w4_wnz.csv
└── README.md
```

样例由 `examples/acl/grouped_matmul/CMakeLists.txt` 注册，配套脚本位于 `examples/acl/grouped_matmul/scripts/`：

- `gen_gmmsq_a8w4_weightnz_data.py`：生成输入、展开权重并计算 Golden。
- `verify_gmmsq_a8w4_weightnz_result.py`：读取输出，分别校验 INT8 `Y` 和 FP32 `YScale`。
