# MxQuant（Tile级MX动态量化）

> [代码位置](../../../../../include/blaze/epilogue/tile/arch35/mx_quant.h)

## 功能说明

`MxQuant`将UB中的BF16数据按每32个元素一组量化为FP8/FP4，并生成E8M0 scale。各接口可独立调用：

- **GroupMaxExp**：提取每组最大指数（OCP）或最大绝对值（cuBLAS / DynDtypeRange），以`uint16_t`位编码输出。
- **GroupMaxAndScale**：满足条件时在一次VF调用中完成组最大值与OCP scale计算；其他配置复用两阶段实现。
- **GenScale**：生成E8M0 scale和BF16倒数，倒数以`uint16_t`位编码存储。
- **Quantize**：将输入乘以对应组的倒数，转换并打包为FP8/FP4。
- **TransScaleLayout**：将紧凑scale重排为32字节行距。
- **PadScaleRows**：按32字节行距重排scale，并清零指定的尾列。
- **TransFp4OutLayout**：将FP4输出从`Align16(n/2)`字节行距重排为`Align32(n/2)`字节行距。

公共接口接收UB Tensor，校验类型和布局后调用VF；Block负责缓冲、同步和GM写回。

## 特殊约束

### 架构

面向dav-3510，经[compute.h](../compute.md)引入。

### 数据类型

`DataTypeOut`支持`fp8_e4m3fn_t` / `fp8_e5m2_t` / `fp4x2_e2m1_t` /
`fp4x2_e1m2_t`（通过类级`static_assert`校验）。FP8与FP4量化路径由`DataTypeOut`
编译期分派（`if constexpr`），FP4舍入模式（RINT / FLOOR / ROUND）由
`Quantize`的运行时参数分派到模板Vf。

### 运行时算法配置（MxQuantConfig）

```cpp
enum class MxScaleAlg : uint8_t { OCP = 0, CUBLAS = 1, DYN_DTYPE_RANGE = 2 };

struct MxQuantConfig {
    MxScaleAlg alg{MxScaleAlg::OCP};
    uint16_t fpEmax{0};             // E4M3:0x0400  E5M2:0x0780  E2M1:0x0100  E1M2:0x0000
    float invDstTypeMax{1.0f};      // cuBLAS: 1/dstTypeMax（host 可覆盖）
    uint16_t addValueBits{0x003f};  // Dyn: dstTypeMax==7 ? 0x001f : 0x003f
    bool zeroScaleOnZeroExp{false}; // OCP zeroMask 判据（见下）
};
```

Block在`Init`中保存标量配置，在计算函数内构造`MxQuantConfig`。
主机编译时`compute.h`不引入Tile类型，因此Block的成员声明使用标量类型。

### OCP与cuBLAS算法选择

- `OCP`根据组内最大指数生成2的整数次幂scale。归一化结果超过目标类型范围时，由后续FP8转换处理。
- `CUBLAS`根据组内最大绝对值和目标最大有限值计算scale，并将E8M0指数向上取整，降低边界值溢出的风险。
- 两者均按32个元素分组，区别在于scale的计算方式。

### OCP零值处理（zeroScaleOnZeroExp）

`sharedExp = max(maxExp, fpEmax) - fpEmax`，其中`maxExp`、`fpEmax`均为BF16指数域编码。

| 配置 | 清零条件与范围 |
| --- | --- |
| `false` | `sharedExp == 0`时将reciprocal置零 |
| `true` | 原始`maxExp == 0`时将yScale和reciprocal置零 |

当`0 < maxExp <= fpEmax`时，两种配置生成的reciprocal编码分别为`0`和`0x7f00`。
此时yScale的E8M0编码均为`0x00`，表示`2^-127`。
各Block的配置见下文。DynDtypeRange忽略此参数，在`sharedExp == 0`时将reciprocal置零。

### 张量约束

- **元素类型**：src为`bfloat16_t`；maxExp / reciprocal为`uint16_t`；
  yScale / y / 转置输入输出为`int8_t`
- **内存位置**：所有张量必须为UB
- **排布**：所有张量必须为`nd_ext_layout_ptn`（仅支持ND）
- **连续存储**：量化阶段按totalCount / totalScale连续扫描，行距由Block保证。
  GELU/Swish激活区行距为Align32(n)，SwiGLU为Align64(n)
- **maxExp每组一个**：`totalScale = CeilDiv(totalCount, 32)`；totalCount可为非32倍数，尾组通过mask限定有效元素。
- **yScale打包**：`DIST_PACK_B16`（每寄存器vlHalf/2条），调用方buffer按
  totalScale字节预留
- **y打包**：`DIST_PACK4_B32`（每块64元素），FP4输出的N尾部无效元素由调用方清零。
- **TransScaleLayout**：src每行紧凑存储scaleBlockN个scale，dst行距为32字节。
  接口只写有效列；若后续搬运包含行尾补齐字节，调用方须先将这些字节清零。
- **PadScaleRows**：src/dst为基址32B对齐且不重叠的UB缓冲，行距分别为`scaleCols`和32字节。
  列数及读取范围要求见[接口说明](#mxquantpadscalerows)。

## 特殊类型

### MxQuant

```cpp
template <typename DataTypeOut_>
class MxQuant {
public:
    template <typename SrcTensor, typename MaxExpTensor>
    __aicore__ inline void GroupMaxExp(const SrcTensor& srcTensor, const MaxExpTensor& maxExpTensor,
                                         uint32_t totalCount, bool useAbs);

    template <typename MaxExpTensor, typename ScaleTensor, typename ReciprocalTensor>
    __aicore__ inline void GenScale(const MaxExpTensor& maxExpTensor, const ScaleTensor& yScaleTensor,
                                        const ReciprocalTensor& reciprocalTensor, const MxQuantConfig& cfg,
                                        uint32_t totalScale);

    template <typename SrcTensor, typename ReciprocalTensor, typename YTensor>
    __aicore__ inline void Quantize(const SrcTensor& srcTensor, const ReciprocalTensor& reciprocalTensor,
                                    const YTensor& yTensor, uint32_t totalCount,
                                    MxQuantFp4RoundMode fp4RoundMode = MxQuantFp4RoundMode::RINT);

    template <typename ScaleTensor, typename ScaleBlockTensor>
    __aicore__ inline void TransScaleLayout(const ScaleTensor& srcTensor, const ScaleBlockTensor& dstTensor,
                                            uint16_t mSize, uint16_t scaleBlockN);

    template <typename ScaleTensor, typename ScaleBlockTensor>
    __aicore__ inline void PadScaleRows(const ScaleTensor& srcTensor, const ScaleBlockTensor& dstTensor,
                                        uint16_t mSize, uint32_t scaleCols, uint32_t scaleCopyCols);

    template <typename YTensor, typename YBlockTensor>
    __aicore__ inline void TransFp4OutLayout(const YTensor& srcTensor, const YBlockTensor& dstTensor,
                                             uint16_t mSize, uint16_t nSize);
};
```

### MxQuant::GroupMaxExp

| 参数 | 类型 | 说明 |
|------|------|------|
| srcTensor | SrcTensor | 输入UB Tensor，bfloat16_t，连续totalCount元素 |
| maxExpTensor | MaxExpTensor | 输出UB Tensor，uint16_t，totalScale = CeilDiv(totalCount, 32) 组 |
| totalCount | uint32_t | 连续有效元素数，可为非32倍数 |
| useAbs | bool | false → 指数位掩码（OCP）；true → 绝对值掩码（cuBLAS/Dyn） |

### MxQuant::GenScale

| 参数 | 类型 | 说明 |
|------|------|------|
| maxExpTensor | MaxExpTensor | 输入UB Tensor，uint16_t |
| yScaleTensor | ScaleTensor | 输出UB Tensor，int8_t（E8M0打包写入） |
| reciprocalTensor | ReciprocalTensor | 输出UB Tensor，uint16_t |
| cfg | MxQuantConfig | 算法配置（alg三选一分派） |
| totalScale | uint32_t | 组数（= CeilDiv(totalCount, 32)） |

### MxQuant::GroupMaxAndScale

```cpp
template <typename SrcTensor, typename MaxTensor, typename ScaleTensor, typename ReciprocalTensor>
__aicore__ inline void GroupMaxAndScale(const SrcTensor& src, const MaxTensor& maxima,
    const ScaleTensor& scale, const ReciprocalTensor& reciprocal, const MxQuantConfig& cfg,
    uint32_t totalCount, uint32_t totalScale);
```

| 参数 | 类型 | 说明 |
| --- | --- | --- |
| src | SrcTensor | UB中的连续BF16输入，totalCount个元素 |
| maxima | MaxTensor | UB中的uint16_t组最大值缓冲，类型由static_assert检查；保留回退所需空间 |
| scale | ScaleTensor | UB中的int8_t输出，按字节存储E8M0 scale |
| reciprocal | ReciprocalTensor | UB中的uint16_t输出，存储BF16倒数位编码 |
| cfg | MxQuantConfig | 与GenScale相同的量化配置 |
| totalCount | uint32_t | 输入元素数，与缓冲容量一致 |
| totalScale | uint32_t | 组数，应为CeilDiv(totalCount, 32) |

仅当`cfg.alg == MxScaleAlg::OCP`、`zeroScaleOnZeroExp == false`，且
`totalCount`为`2 * asc::te::get_vf_len() / sizeof(bfloat16_t)`的整数倍时使用融合VF。
融合路径仍将组最大值写入`maxima`，再通过局部存储屏障保证后续scale计算可读取；
收益来自合并VF调用，不代表消除了这次UB中间读写。
不满足条件时依次调用已有`GroupMaxExp`和`GenScale`，因此cuBLAS等算法仍受支持。
两条路径都生成`scale`和`reciprocal`，不改变调用方的量化配置与输出语义。
缓冲的UB位置、类型、容量与连续布局约束沿用上述两阶段接口；该接口不负责
跨流水同步、量化结果转换或GM回写，这些操作仍由Block组织。

### MxQuant::Quantize

| 参数 | 类型 | 说明 |
|------|------|------|
| srcTensor | SrcTensor | 输入UB Tensor，bfloat16_t，连续totalCount元素 |
| reciprocalTensor | ReciprocalTensor | 输入UB Tensor，uint16_t（GenScale输出） |
| yTensor | YTensor | 输出UB Tensor，int8_t（DataTypeOut打包写入） |
| totalCount | uint32_t | 连续元素总数 |
| fp4RoundMode | MxQuantFp4RoundMode | FP4舍入（RINT/FLOOR/ROUND，FP8忽略） |

### MxQuant::TransScaleLayout / TransFp4OutLayout

| 参数 | 类型 | 说明 |
|------|------|------|
| srcTensor | SrcTensor | 输入UB Tensor，int8_t |
| dstTensor | DstTensor | 输出UB Tensor，int8_t |
| mSize | uint16_t | 行数 |
| scaleBlockN | uint16_t | 每行有效scale数（TransScaleLayout） |
| nSize | uint16_t | 每行元素数（TransFp4OutLayout，行距内部推导） |

### MxQuant::PadScaleRows

| 参数 | 类型 | 说明 |
|------|------|------|
| srcTensor | ScaleTensor | 输入UB Tensor，int8_t，mSize行紧凑存储，每行scaleCols字节 |
| dstTensor | ScaleBlockTensor | 输出UB Tensor，int8_t，预留mSize × 32字节 |
| mSize | uint16_t | 行数 |
| scaleCols | uint32_t | 每行有效scale字节数，同时作为源行距 |
| scaleCopyCols | uint32_t | 每行写入及后续复制到GM的字节数；配对补零时为scaleCols + 1 |

要求`0 < scaleCols <= scaleCopyCols <= 32`。每行复制`[0, scaleCols)`，
清零`[scaleCols, scaleCopyCols)`，其余字节保持原值。Block负责缓冲、同步和GM写回。

有效数据mask与写出mask分开设置，避免将下一行的scale误写到本行padding。
当`mSize > 0`时，从源基址开始至少须有以下字节数的UB可读：

```text
readableBytes = AlignDown((mSize - 1) * scaleCols, 32) + 256 + 32
```

[LoadUnAlign](https://asc.gitcode.com/api/SIMD-API/basic_api/reg_vector_compute/reg_data_load/LoadUnAlign_continuous.html)
读取256B向量和32B缓存块，mask不限制源读取范围。

## 使用示例

```cpp
#include "blaze/epilogue/tile/compute.h"

// Block 层持有 UB 字节偏移（geluResUbOffset_ / maxExpUbOffset_ ...）
const uint32_t alignedN = Gemm::CeilAlign(nSize, AscendC::ONE_BLK_SIZE);
const uint32_t totalData = mSize * alignedN;
const uint32_t totalScale = Gemm::CeilDiv(totalData, AscendC::ONE_BLK_SIZE);

auto dataLayout = Gemm::MakeNDExtLayout<int8_t>(1, totalData, totalData);
auto scaleLayout = Gemm::MakeNDExtLayout<int8_t>(1, totalScale, totalScale);
auto actTensor = asc::te::make_tensor(
    asc::te::make_mem_ptr<asc::te::location::ub, bfloat16_t>(geluResUbOffset_), dataLayout);
auto maxExpTensor = asc::te::make_tensor(
    asc::te::make_mem_ptr<asc::te::location::ub, uint16_t>(maxExpUbOffset_), scaleLayout);
// ... yScaleTensor / reciprocalTensor / yTensor 同理

MxQuantConfig cfg{};              // 函数体内组装（禁止作为 Block 类成员）
cfg.alg = MxScaleAlg::OCP;
cfg.fpEmax = fpEmax_;
cfg.zeroScaleOnZeroExp = false;

Blaze::Epilogue::Tile::MxQuant<DataTypeOut> mx;
mx.GroupMaxExp(actTensor, maxExpTensor, totalData, false);
mx.GenScale(maxExpTensor, yScaleTensor, reciprocalTensor, cfg, totalScale);
mx.Quantize(actTensor, reciprocalTensor, yTensor, totalData);
mx.TransScaleLayout(yScaleTensor, yScaleBlockTensor, mSize, scaleBlockN);
```

## 数据流

```text
激活结果（bf16, UB, totalCount = mSize × Align32(n)）
    │
    ↓ GroupMaxExp（每 32 元素组取最大指数位/绝对值）
maxExp（uint16, totalScale = CeilDiv(totalCount, 32) 组）
    │
    ↓ GenScale（OCP / cuBLAS / DynDtypeRange 三算法之一）
yScale（E8M0, DIST_PACK_B16 打包）+ reciprocal（uint16, BF16 倒数位编码）
    │                                   │
    ↓ Quantize（×reciprocal → SAT cast） │
y（FP8/FP4, DIST_PACK4_B32 打包）        ↓ TransScaleLayout（ceil(N/32) 有效值
                                         │   → 每行 32B 行块布局）
                                         yScale（GM 搬运布局）
```

## 与Block层的关系

调用组件及其配置：

- [BlockEpilogueGeluTanhMxQuant](../../block/block_epilogue_gelu_tanh_mx_quant.md)：
  三算法全支持，`zeroScaleOnZeroExp = false`
- [BlockEpilogueGeluMxQuant](../../block/block_epilogue_gelu_mx_quant.md)：
  三算法 + FP4输出转置（`TransFp4OutLayout`），`zeroScaleOnZeroExp = false`
- [BlockEpilogueFlatQuant](../../block/block_epilogue_flat_quant.md)：
  三算法全支持（dstTypeMax 0/6,7/其他分派），`zeroScaleOnZeroExp = true`，
  eMax的abs/exp路径由dstTypeMax ∈ [6,12] 区间判定

- [BlockEpilogueSwigluMxQuant](../../block/block_epilogue_swiglu_mx_quant.md)：
  OCP/cuBLAS，`zeroScaleOnZeroExp = false`。

- [BlockEpilogueSwishMxQuant](../../block/block_epilogue_swish_mx_quant.md)：
  OCP/cuBLAS、FP8 RINT，`zeroScaleOnZeroExp = false`。

- [BlockEpilogueSigmoidMulMxQuant](../../block/block_epilogue_sigmoid_mul_mx_quant.md)：
  sigmoid结果与升为FP32的BF16输入逐元素相乘，乘积RINT转BF16后量化，OCP/cuBLAS、FP8 RINT，`zeroScaleOnZeroExp = false`。

Block根据输出类型和Host参数选择配置，管理UB布局、同步、尾部补零和GM写回。
