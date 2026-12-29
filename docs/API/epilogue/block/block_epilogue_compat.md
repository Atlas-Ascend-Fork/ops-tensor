# Block Epilogue编译期兼容适配

头文件：`blaze/epilogue/block/block_epilogue_compat.h`

该头文件供`9.2.0`已有Kernel兼容不同版本的自定义Epilogue，不要求新增Epilogue提供旧式初始化接口。`operator()`保持各Epilogue原有入参形式，不引入`ExecParams`。

## 接口检测

| 类型 | 用途 |
|------|------|
| `HasParamsOnlyInit<BlockEpilogue, Params>` | 检测是否支持`Init(const Params&)` |
| `HasGetAccumulatorTensor<BlockEpilogue>` | 检测是否提供`GetAccumulatorTensor`及对应参数类型 |

检测结果为静态成员`value`，用于`if constexpr`分支。初始化与UB Tensor获取按接口能力适配，执行阶段始终沿用原有`operator()`调用。

## 初始化适配

新接口先将`problemShape`写入`Params`，再调用单参数`Init`；旧接口调用`Init(params, problemShape)`，不访问旧`Params`中不存在的字段。调用方在局部`Params`对象上补齐字段时，必须保证该对象的生命周期覆盖Epilogue的后续使用。
