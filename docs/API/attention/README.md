# Attention模板

Attention目录存放FA类混合AIC/AIV公共模板，与GEMM模板体系隔离。

当前组件：

- [BlockAttnResPrepare新增对外接口说明](./block_attn_res_prepare_public_api.md)
- [BlockAttnResPrepare代码分层结构说明](./block_attn_res_prepare_layered_architecture.md)
- [BlockAttnResPrepare Kernel](./kernel/kernel_block_attn_res_prepare.md)
- [BlockAttnResPrepare Scheduler](./block/block_scheduler_block_attn_res_prepare.md)
- [BlockAttnResPrepare Epilogue](../epilogue/block/block_epilogue_block_attn_res_prepare.md)

Attention模板可以单向组合GEMM的底层矩阵乘组件，但GEMM不依赖Attention，也不在
`GemmUniversal`或GEMM dispatch policy中注册Attention算子。
