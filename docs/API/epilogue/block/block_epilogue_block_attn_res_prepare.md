# BlockAttnResPrepare BlockEpilogue

> [代码位置](../../../../include/blaze/epilogue/block/block_epilogue_block_attn_res_prepare.h)

`BlockEpilogueBlockAttnResPrepare`位于与Attention同级的公共Epilogue层，负责AIV后处理：

1. 分D tile搬入`V[validN,D]`并累计每个N行的平方和；
2. 计算`rms[n] = sqrt(sumSquare[n] / D + epsilon)`；
3. 用RMS归一化MM1 dot；
4. 在有效N范围内计算max、exp和expSum，并把E写入workspace；
5. 在`validN <= 0`时把numerator/max/sum写0。

## 参数与接口

Epilogue定义自己的`Params`，只保存后处理需要的GM地址、D切分、UB/workspace容量和`epsilon`。
`epsilon`默认值为`1.0e-6F`。

- `Init(params)`：建立UB区域布局并计算`1 / D`；
- `ReduceV(vTensor)`：完成V平方和归约；
- `FinalizeSoftmax(dotTensor, eWorkspaceTensor, maxTensor, sumTensor)`：完成RMS、softmax和结果搬运；
- `ProcessEmptyInput(outputTensor, maxTensor, sumTensor)`：写空输入结果。

阶段接口只接收Tensor。有效形状、stride和存储位置均由Tensor Layout携带，不暴露UB offset或长度参数。
GM/UB搬运使用标准Tensor API `MakeCopy + Copy`；寄存器计算统一通过Epilogue Tile层的
`compute.h`引入对应架构实现，空输入清零复用GEMM Tile
聚合头`compute.h`提供的`FillUb`。
