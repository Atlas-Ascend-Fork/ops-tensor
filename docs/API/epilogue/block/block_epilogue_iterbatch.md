# BlockEpilogue Iterbatch

> [代码位置](../../../../include/blaze/epilogue/block/block_epilogue_iterbatch.h)

## 功能说明

IterBatch ND_FIXPIPE_1_2模式的AIV侧后处理Block。从AIC经多帧fixpipe写入UB的批量矩阵乘结果中，按奇偶门控消费路由到自身UB窗口的tile，按ND格式输出到GM（自动跳过行尾padding）。BMN保持整tile批量搬出；MBN按batch帧搬出，复用相同同步协议。可选`innerBatch`指定MBN输出组内的batch数（未拆分时为B，拆分时为B/S），默认1保持原BMN行为。

## 同步协议

MODE_4 flag id空间按sub-block划分（`FLAG_ID_MAX = 16`，框架保留12/13）。`slot = l0CEventId & 0x1`为tile奇偶（即fixpipe `sub_block_id`路由目标）：

| 方向 | 机制 | 发起侧flag id | 对端表现 |
|------|------|---------------|---------|
| AIC→AIV（UB数据就绪） | `Sync::NotifyVector<MODE_4, PIPE_FIX>` | `slot * FLAG_ID_MAX`（0/16） | 目标AIV sub-block本地flag 0 |
| AIV→AIC（槽位释放） | `Sync::NotifyCube<MODE_4, PIPE_MTE3>` | `SYNC_OFFSET`（2） | AIC侧`SYNC_OFFSET + slot * FLAG_ID_MAX`（2/18） |

- AIC在覆写同奇偶sub-block的UB窗口前`Sync::WaitForVector`该sub-block的释放flag（首个tile免等，`l0cEventId > 1`守卫）；fixpipe完成后`NotifyVector`就绪flag。
- AIV在拷出后仅当`l0CEventId + SYNC_OFFSET < totalTiles`才`Set`释放flag（每个sub-block全launch的最后一个tile抑制释放）；两个sub-block的`l0CEventId`计数器保持锁步，set/wait flag次数精确配对（`totalTiles`由kernel以相同的tile遍历规则预计算）。

## 约束

- 双sub-block奇偶门控：每个AIV sub-block仅消费路由到自身UB窗口的tile（`l0CEventId & 0x1 == subBlockIdx`），窗口单tile复用（fixpipe目的偏移0，整窗一次持有一个tile）。
- 槽内布局：帧距`curM × alignN`元素（紧凑帧——`alignM`行帧的padding行被下一帧覆盖，各帧有效`curM`行密集排布），行宽`alignN`（含16对齐填充列，搬出时自动跳过填充列，有效列宽为`n`）。
- 仅由AIC侧`BlockMmadIterbatch`（ND_FIXPIPE_1_2）驱动，不独立使用。
