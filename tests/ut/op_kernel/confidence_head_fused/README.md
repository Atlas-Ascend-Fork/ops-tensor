# ConfidenceHeadFused Kernel UT

## 运行方式

在仓库根目录加载CANN环境后执行：

```bash
bash build.sh --opkernel -u --ops=confidence_head_fused
```

使用Google Test与tikicpulib，注册目标为ascend950pr_9599。

## 覆盖范围

| 用例组 | 用例数 | 覆盖内容 |
| --- | --- | --- |
| 非空K | 5 | FP16/BF16、N/K尾块、双缓冲、多轮K加bias、markov-only、batch bias。 |
| 零K | 2 | bias/零logits、温度零值回退和单侧截断。 |
| 空输出 | 1 | N = 0时直接返回，不进入调度和跨核同步。 |
| Sigmoid | 1 | FP32/FP16/BF16输出实例化。 |

共9条用例。Kernel用例检查启动与同步，保留batch bias、N尾块和空输出覆盖。CPU模拟器不完整模拟MMAD/Reg数值，设备精度由[端到端示例](../../../../examples/acl/confidence_head_fused/confidence_head_fused_mix/README.md)和NN ST校验。
