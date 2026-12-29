# RotateQuant Example

本样例演示Ascend950（`dav-3510`，AIC:AIV = 1:2）上RotateQuant的Blaze模板组装，
普通模式使用`BlockSchedulerMatmulBasic`、TBMM `GemmUniversal`和FixpipeOpti `BlockMmad`，
分组模式使用`BlockSchedulerGmmNoQuant`、GMM `GemmUniversal`和同一FixpipeOpti `BlockMmad`。
两种模式均组装`BlockEpilogueRotateQuant`，不依赖ops-nn仓或ACLNN接口。

## 计算语义

记`X`为`[M,N]`，`Q=N/K`，将每行划分为Q个连续的K元素片段：

```text
Z[m,q*K:(q+1)*K] = X[m,q*K:(q+1)*K] @ rotation[e, b]
```

- 普通模式：`groupList=none`，忽略公式中的e。
- 分组模式：按`groupList`沿X的M轴分组，e为原始组下标；空组仍占用一个rotation下标。
- `B=1`：所有N轴片段共享该组的同一个`[K,K]`旋转矩阵。
- `B=Q`：第q个片段使用该组的第q个旋转矩阵，即`b=q`。

| 模式 | rotation的逻辑shape |
| --- | --- |
| 普通，B = 1 | `[K,K]` |
| 普通，B = Q | `[Q,K,K]` |
| 分组，B = 1 | `[E,K,K]` |
| 分组，B = Q | `[E,Q,K,K]` |

Cube用FP16/BF16输入和FP32累加，Fixpipe将完整结果转为BF16后送到AIV。
对于每连续32个元素组成的MX量化组，若BF16 alpha满足`0<alpha<1`，
先计算BF16阈值`limit=alpha*max(abs(Z))`，再截断到`[-limit,limit]`。
随后计算E8M0 scale并量化为MX-FP4 E2M1。双AIV平台上，普通和分组模式均按M分担同一块，
使用两条单目标Fixpipe分别交付各自的BF16分片；单AIV平台由AIV0消费完整块。
普通模式在容量与任务数满足条件时启用Fixpipe UB DB，分组模式按容量选择单／双槽。
双槽使用两个UB半区，每个半区容纳完整后处理工作区；跨组保持槽位和缓存状态。
Epilogue统一接收四元`(M,N,K,B)`块形状。

## 本样例配置

| 项目 | 配置 |
| --- | --- |
| 输入 | 连续ND；X为`[M,N]`，X与rotation同为FP16或BF16 |
| K | 32、64、128、256，且N能被K整除 |
| 输出 | Y逻辑shape为`[M,N]`；FP4打包存储为M行、每行N/2字节 |
| scale | E8M0字节，逻辑shape `[M,ceil(N/64),2]`；有效区每行N/32字节，padding为0 |
| 量化属性 | `axis=-1`、`roundMode=rint`、`scaleAlg=2`、`dstTypeMax=6`、`trans=false` |
| alpha | BF16标量；`none`不传入alpha；0和1不启用clamp |
| groupList | `none`为普通模式；分组模式为1～1024个INT64值，用分号分隔 |
| groupListType | 0为cumsum，1为count；允许空组、全部为空及只覆盖M的前缀 |

本样例要求`M,N>0`、`M*N<=INT32_MAX`。这些是样例的输入限制；本样例没有穷举
RotateQuant模板支持的全部输出dtype、量化属性或输入维度。

每块最多处理16个K元素行。Host查询设备容量，校验L1/L0/UB空间，并按L0B
双缓冲容量选择`baseK`；K = 256时可分多段MMAD，累加完成后再Fixpipe。
最多启动8个AIC任务组，实际有效核和分组尾块由Scheduler决定。
这是便于阅读的样例分块，不复刻ops-nn的性能Tiling策略。

## 编译与执行

使用仓库examples的公共环境：CANN Toolkit >= 9.1.0、Ascend950、`bisheng`、
CMake和初始化后的Tensor API子模块。Python参考环境为
`numpy==2.5.3`、`ml_dtypes==0.6.0`，不需要PyTorch。
数据生成使用`ml_dtypes.bfloat16`；校验脚本按固定的FP4 E2M1编码表解码，
仅依赖NumPy，不要求`ml_dtypes`提供`float4_e2m1fn`类型。

在ops-tensor仓库根目录执行：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
python3 -m pip install numpy==2.5.3 ml_dtypes==0.6.0
bash examples/acl/common/run.sh --ops=rotate_quant --target=rotate_quant
```

也可以使用仓库入口：

```bash
./build.sh --examples --ops=rotate_quant --target=rotate_quant
```

仅编译或选择第0～3条用例：

```bash
bash examples/acl/common/run.sh --ops=rotate_quant --target=rotate_quant --build-only
bash examples/acl/common/run.sh --ops=rotate_quant --target=rotate_quant --skip-build --ti=0-3
```

单独运行一条分组用例：

```bash
data_dir=examples/acl/rotate_quant/rotate_quant/output
python3 examples/acl/rotate_quant/scripts/gen_data.py \
  --m 65 --n 384 --k 128 --b 3 --dtype float16 \
  --group-list-type 0 --group-list '17;17;40;65' --alpha 0.5 --output-dir "$data_dir"
examples/acl/build/acl/rotate_quant/rotate_quant \
  65 384 128 3 float16 0 '17;17;40;65' 0.5 "$data_dir"
python3 examples/acl/rotate_quant/scripts/verify_result.py \
  --golden-dir "$data_dir" --actual-dir "$data_dir" --m 65 --n 384
```

## 数据与校验

`gen_data.py`使用固定seed 20261026，生成随机输入和QR分解得到的旋转矩阵。
NumPy用实际FP16/BF16输入的FP32值计算矩阵乘，再转BF16并执行可选clamp。
本样例使用有限、正常范围随机数据，不覆盖NaN/Inf/subnormal输入。

| 文件 | 内容 |
| --- | --- |
| `input_x.bin`、`input_rotation.bin` | 按输入dtype存储的连续16位输入数据 |
| `input_alpha.bin` | BF16标量；alpha = none时该文件仍存在，但kernel不读取 |
| `input_group_list.bin` | INT64分组列表；普通模式写一个占位0，kernel不读取 |
| `golden_ref.bin` | 转BF16并执行clamp后的参考值，以FP32存储 |
| `golden_scale.bin` | 根据参考值独立计算的DYN scale字节，含每行padding |
| `case.json` | shape、分组、有效行数、属性、seed和Python库版本 |
| `npu_y.bin`、`npu_scale.bin` | 设备输出 |
| `verify_metrics.json` | 公共批跑框架读取的校验结果 |

校验方式参考FlatQuant example，属于样例级检查：

- 将FP4打包值解码，以设备输出的scale反量化，与参考值比较；
  误差界为`1.1*scale+1e-9`。FP4 E2M1最大半ULP为一个scale，额外余量覆盖BF16舍入。
- scale与CPU参考的指数编码最多相差1，覆盖矩阵乘累加差异使BF16 amax跨过指数阈值的情况。
  有限输入不允许输出scale = 255。
- 有效行的scale padding必须为0。
- Host在启动前将Y和scale填为`0xa5`。未覆盖行的全部输出字节必须保留该值；
  全空分组时所有输出都应保持不变。

这套检查不替代需求STC的全场景精度和性能验收，也不提供性能对比结论。

## 用例与目录

`rotate_quant.csv`提供14条用例，覆盖两种输入dtype、四种K、四种rotation shape、
单轮/多轮、M尾块、K = 32的scale padding、count/cumsum、空组、部分覆盖和可选clamp。

```text
examples/acl/rotate_quant/
├── CMakeLists.txt
├── scripts/
│   ├── gen_data.py
│   └── verify_result.py
└── rotate_quant/
    ├── rotate_quant.cpp
    ├── rotate_quant.conf
    ├── rotate_quant.csv
    └── README.md
```
