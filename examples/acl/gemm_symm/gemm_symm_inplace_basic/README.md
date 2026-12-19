# gemm_symm_inplace_basic

对称 GEMM 的 **inplace（输入对称）** 示例，演示 ops-tensor Symm kernel 的新接口：

```
C = alpha * (A_sym @ B) + beta * C
```

- `a`：`(batch, m, m)` 对称矩阵；只有 `fill` 指定的三角（含对角）有效，镜像三角可为任意数据，kernel 不会读取。
- `b`：`(batch, m, n)` 稠密。
- `c`：`(batch, m, n)` 稠密；`cIn` 与 `c` 绑定同一 buffer，**原地更新**（与 aclnn 同址绑定一致）。

支持数据类型：`float16`、`bfloat16`。

## 演示的新接口

- `Blaze::Gemm::Block::BlockMmad<MatmulSymm<FillMode_, Side_>, ...>` —— 参数 `block` / `baseN` / `baseK`；`FillMode_`/`Side_` 为 dispatch policy 模板参数
- `Blaze::Gemm::Block::BlockSchedulerMatmulSymm<...>` —— 参数 `block` / `baseN` / `isHf32`
- `Blaze::Gemm::Kernel::GemmUniversal<..., BlockSchedulerMatmulSymm>`

`BlockMmad` 的 `baseN`（dense N 块）与 `baseK`（≤ block 的 L0 K 步）是原本新增的字段；`0` 时回落为 `block`。

> 本示例采用**保守的方阵 L0 配置**（`baseN == baseK == block`），是合法的 Symm 配置且便于移植。生产 host tiling（ops-nn `GemmSymmInplaceBaseTiling`）会为大 M 选择独立的 dense `baseN` 和更薄的 `baseK`；如需触发这两条路径，按 host tiling 计算出的值设置 `baseN/baseK` 即可。

## 编译

示例由 `examples/CMakeLists.txt` 中的 `add_subdirectory(acl/gemm_symm)` 注册，使用 ASC 工具链：

```bash
cd ops-tensor/examples
cmake -S . -B build -DASCEND_SOC=ascend950
cmake --build build --target gemm_symm_inplace_basic
```

> 说明：本示例依赖 examples 构建系统提供的 `kernel_basic_intf.h`/`data_utils.h` 与 ASC 编译器，需要在具备 ASC 工具链的环境构建验证。

## 运行

```bash
./gemm_symm_inplace_basic <m> <n> [batch] [alpha] [beta] [float16|bfloat16] [up|low]
```

输入（放在运行目录 `./input/`）：

- `input_a.bin`：`batch * m * m` 个元素，对称 A（仅 `fill` 三角有效，镜像区填 999 毒值）。
- `input_b.bin`：`batch * m * n`，稠密 B。
- `input_c.bin`：`batch * m * n`，稠密 C（beta 项；与输出同址原地更新）。

输出：`./output/npu_out.bin`（`batch * m * n`）。

## 批量用例与验证

- 数据生成：`scripts/gen_data.py m n batch alpha beta dtype fill`
- 结果校验：`scripts/verify_result.py m n batch dtype`（比对 `output/npu_out.bin` 与 `output/golden_c.bin`）
- 用例表：`gemm_symm_inplace_basic.csv`，参数映射：`gemm_symm_inplace_basic.conf`
- 统一入口：`bash examples/acl/common/run.sh --ops=gemm_symm`

验证范围：fp16/bf16、`alpha/beta`（含 `beta=0`）、`fill=up/low`、尾块（m/n 非 16 对齐）、多 batch。

## UT

```bash
cd ops-tensor
bash build.sh --opkernel -u --ops=gemm_symm
# 或仅编译、单独运行 gtest
bash build.sh --opkernel --ops=gemm_symm
./build/kernel_ut/ops_tensor_kernel_ut_ascend950 --gtest_filter='GemmSymmTest.*'
```

默认仅验证 kernel 执行退出状态；设置 `GEMM_SYMM_UT_VERIFY_OUTPUT=1` 可在模拟器提交结果的主机上额外比对 fp32 golden。验证范围覆盖 fp16/bf16、`fill=up/low`、`beta=0`、尾块与多核。

## 关键约束（host tiling 需保证）

- L1 方阵 A 图：`baseM == mL1 == kL1 == block`；L1 单 stage 镜像 `(block^2 + block·baseN)·dtype` 落在 L1 的 `1/l1Stages`。
- L0C 单累加器：`block^2·sizeof(float) ≤ L0C/2`；L0B：`baseK·baseN ≤ L0B/2`；L0A：`block·baseK ≤ L0A/2`。
- 对角 workspace：`coreNums · pairsPerCore · block^2 · dtype` 字节（本示例按 tiling 的连续分块逻辑计算 `pairsPerCore`）。
- N 网格 `ceil(n/baseN)`（非 `ceil(n/block)`）；kernel 对角 workspace 的 `nBlocks` 与 epilogue N 上界都用 `baseN`。
