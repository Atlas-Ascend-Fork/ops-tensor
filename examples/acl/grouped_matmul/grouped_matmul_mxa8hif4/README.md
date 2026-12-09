# Grouped Matmul MxA8HiF4 示例

[示例程序](grouped_matmul_mxa8hif4.cpp) 在 Ascend 960（`dav-9201`）上直接调用 Blaze 的 `GroupedMatmulWithScaleMx<0>`，计算 FP8 E4M3FN 激活与 HiF4 权重的分组矩阵乘。输入按 M 分组，权重使用转置 NZ（Blaze ZN）布局，输出 FP16 或 BF16。可选 bias 与输出类型相同，按专家、输出列广播。

## 编译与运行

加载支持 Ascend 960 的 CANN 环境，在 ops-tensor 根目录执行：

```bash
python3 -m pip install numpy ml_dtypes
bash examples/acl/common/run.sh --soc=ascend960 --ops=grouped_matmul --target=grouped_matmul_mxa8hif4
```

统一 runner 按 [conf](grouped_matmul_mxa8hif4.conf) 读取 [CSV](grouped_matmul_mxa8hif4.csv)，逐条生成数据、启动 device 0 的 AIC Kernel、校验完整输出。添加 `--build-only` 仅编译，`--ti=0` 选择首条用例，`--skip-build` 使用已有构建产物。数据保存在本示例的 `output/`。

## 输入布局与分组

E 为专家数，M 为输入总行数，K 为归约长度，N 为输出列数。K、N 必须为 64 的整数倍，令 `S=K/64`。CSV 的 `layout` 固定为 `nz`。

| 文件 | 类型 | 物理布局 |
| --- | --- | --- |
| `input_a.bin` | FP8 E4M3FN | ND `[M,K]` |
| `input_b.bin` | HiF4 | 每专家 ZN `[K/64,N/16,16,64]`，每字节两个 HiF4 |
| `scale_a.bin` | E8M0 | `[M,S,2]`，一对分别覆盖 K64 的前后 K32 |
| `scale_b.bin` | HIFLOAT4_SCALE | DN `[E,N,S]`，每项 32 位 |
| `bias.bin` | FP16 或 BF16 | 可选 `[E,N]`，与输出类型相同 |
| `group_list.bin` | INT64 | `[E]` |
| `golden_c.bin`、`npu_out.bin` | FP16 或 BF16 | ND `[M,N]` |

`listType=1` 传各组行数，如 `33;0;50`；`listType=0` 传累计行数，如 `33;33;83`。空组保留对应专家的权重、scale 和 bias 位置。所有组的行数之和为 M。

## 用例与校验

[数据生成器](../scripts/gen_qgmm_hif4_data.py) 固定 seed，为同一个 K64 生成不同的两个 E8M0 scale，并生成带非零 Eb/Ec 的 HiF4 scale。golden 分别按 A 侧 K32 和 B 侧 K64/K8/K4 解码，以 FP32 累加并加 bias，再转成输出类型。HiF4 编码及半字顺序见 [HiF4 示例](../quant_grouped_matmul_hif4/README.md)。

CSV 的 `biasDtype=none` 省略 bias，否则必须等于 `outputDtype`。`dbL0C` 为 1 或 2，`cores` 为 AIC 启动核数且不能超过设备可用核数，`outputRows` 等于 M。Kernel 的 A/B scale 窗口均为 2048 个 K 元素。随附用例覆盖两种 groupList、空组、FP16/BF16、可选 bias、单双 L0C 缓冲、多核和 K=2112/4160 的跨窗口计算。

[校验脚本](../scripts/verify_grouped_weight_antiquant.py) 检查文件长度、有限值及逐元素误差 `abs(actual-golden) <= atol + rtol*abs(golden)`，容差来自 CSV。这是示例的数值检查，产品精度和性能验收需另行执行。两个示例共用的 [序列化测试](../quant_grouped_matmul_hif4/tests/test_hif4_data.py) 可在无 NPU 环境执行。
