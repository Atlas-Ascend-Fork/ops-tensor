# gemm_symm_inplace_basic

对称GEMM的**inplace（输入对称）**示例，演示ops-tensor Symm kernel的新接口：

```text
C = alpha * (A_sym @ B) + beta * C
```

- `a`：`(batch, m, m)`对称矩阵；只有`fill`指定的三角（含对角）有效，镜像三角可为任意数据，kernel不会读取。
- `b`：`(batch, m, n)`稠密。
- `c`：`(batch, m, n)`稠密；`cIn`与`c`绑定同一buffer，**原地更新**（与aclnn同址绑定一致）。

支持数据类型：`float16`、`bfloat16`。

## 演示的新接口

- `Blaze::Gemm::Block::BlockMmad<MatmulSymm<FillMode_, Side_>, ...>` —— 参数`block` / `baseN` / `baseK`；`FillMode_`/`Side_`为dispatch policy模板参数
- `Blaze::Gemm::Block::BlockSchedulerMatmulSymm<...>` —— 参数`block` / `baseN` / `isHf32`
- `Blaze::Gemm::Kernel::GemmUniversal<..., BlockSchedulerMatmulSymm>`

`BlockMmad`的`baseN`（dense N块）与`baseK`（≤ block的L0 K步）是原本新增的字段；`0`时回落为`block`。

> 本示例采用**保守的方阵L0配置**（`baseN == baseK == block`），是合法的Symm配置且便于移植。生产host tiling（ops-nn `GemmSymmInplaceBaseTiling`）会为大M选择独立的dense `baseN`和更薄的`baseK`；如需触发这两条路径，按host tiling计算出的值设置`baseN/baseK`即可。

## 编译

示例由`examples/CMakeLists.txt`中的`add_subdirectory(acl/gemm_symm)`注册，使用ASC工具链：

```bash
cd ops-tensor/examples
cmake -S . -B build -DASCEND_SOC=ascend950
cmake --build build --target gemm_symm_inplace_basic
```

> [!NOTE]说明
> 本示例依赖examples构建系统提供的`kernel_basic_intf.h`/`data_utils.h`与ASC编译器，需要在具备ASC工具链的环境构建验证。

## 运行

```bash
./gemm_symm_inplace_basic <m> <n> [batch] [alpha] [beta] [float16|bfloat16] [up|low]
```

输入（放在运行目录`./input/`）：

- `input_a.bin`：`batch * m * m`个元素，对称A（仅`fill`三角有效，镜像区填999毒值）。
- `input_b.bin`：`batch * m * n`，稠密B。
- `input_c.bin`：`batch * m * n`，稠密C（beta项；与输出同址原地更新）。

输出：`./output/npu_out.bin`（`batch * m * n`）。

## 批量用例与验证

- 数据生成：`scripts/gen_data.py m n batch alpha beta dtype fill`
- 结果校验：`scripts/verify_result.py m n batch dtype`（比对`output/npu_out.bin`与`output/golden_c.bin`）
- 用例表：`gemm_symm_inplace_basic.csv`，参数映射：`gemm_symm_inplace_basic.conf`
- 统一入口：`bash examples/acl/common/run.sh --ops=gemm_symm`

验证范围：fp16/bf16、`alpha/beta`（含`beta=0`）、`fill=up/low`、尾块（m/n非16对齐）、多batch。

## UT

```bash
cd ops-tensor
bash build.sh --opkernel -u --ops=gemm_symm
# 或仅编译、单独运行 gtest
bash build.sh --opkernel --ops=gemm_symm
./build/kernel_ut/ops_tensor_kernel_ut_ascend950 --gtest_filter='GemmSymmTest.*'
```

默认仅验证kernel执行退出状态；设置`GEMM_SYMM_UT_VERIFY_OUTPUT=1`可在模拟器提交结果的主机上额外比对fp32 golden。验证范围覆盖fp16/bf16、`fill=up/low`、`beta=0`、尾块与多核。

## 关键约束（host tiling需保证）

- L1方阵A图：`baseM == mL1 == kL1 == block`；L1单stage镜像`(block^2 + block·baseN)·dtype`落在L1的`1/l1Stages`。
- L0C单累加器：`block^2·sizeof(float) ≤ L0C/2`；L0B：`baseK·baseN ≤ L0B/2`；L0A：`block·baseK ≤ L0A/2`。
- 对角workspace：`coreNums · pairsPerCore · block^2 · dtype`字节（本示例按tiling的连续分块逻辑计算`pairsPerCore`）。
- N网格`ceil(n/baseN)`（非`ceil(n/block)`）；kernel对角workspace的`nBlocks`与epilogue N上界都用`baseN`。
