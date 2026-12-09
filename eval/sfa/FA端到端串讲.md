# Flash Attention 接入与实现串讲

## 实现问题与待确认事项（2026-12-09）

以下为用户提供的实现观察与讨论清单，保留原始勾选状态；勾选不等同于端到端运行或数值验证通过。本节未新增源码、架构规范或实测证据，限制归属与性能判断仍需后续核实。

本节用语：PE 指处理单元，tileB 指矩阵乘的 B 操作数 tile，M32/N8 指讨论中的 tile 布局标记；UB/smem/SRAM 指讨论中的片上缓冲或共享存储，cellreg 指计算使用的寄存器存储，shared 指共享 tile 存储，subview 指原 tile 的局部视图。DV/NV 沿用用户对平台的简称，具体范围待确认。下列 tload、tmov、tcvt、trowexpandmuls、tci、mgather 为讨论中使用的加载、搬移、类型转换、行扩展乘法、索引生成与索引读取操作名称，其精确支持范围以待核对的 API/ISA 为准；FP4/FP4x2 分别指 4 位浮点元素及两个元素的打包形式，BF16 指 16 位 Brain Float 格式。

1. [x] 反量化结果到 tileB 存在语义缺口。
   - 反量化后，PE local 做 matmul 不支持 M32 → N8。
   - 直接加载 N8 tile，不支持 tcvt 等 TileOp；不确定是架构约束还是编译器遗漏。
   - 目前走通的方法是：单个 PE 用 M32 做反量化，再 tmov 到 shared；能过编译，还没运行。
2. [x] Window 是一个环形 buffer，tload 可能无法连续读取，例如 `127, 128, 0, 1`，最后可能还是需要 gather。
   - 此处索引序列保留讨论原例，实际回绕点取决于 buffer 容量及寻址规则，待核对。
3. [ ] 反量化的数据加载：DV 和 NV 都是一次加载到 UB/smem 上，再拆分加载到寄存器中做反量化乘法。
   - [ ] 思路一：先 load 到 SRAM，再分两次 load 到 cellreg，是否近似等价？加载到 SRAM 是连续的，应该没有带宽利用不足的问题；SRAM → cellreg 的 scale 加载依然可能存在带宽利用不足，`1 B × 512`、`0.5 B × 512` 的 data 和 scale 都打不满 SRAM → cellreg 带宽。以上为待验证的带宽判断。
   - [ ] 思路二：统一按照 data 的数据类型一起 load 到 cellreg，再拆分 `subview + tcvt + trowexpandmuls`。
4. [ ] 按行、列加权规约是否可以用 CUBE（矩阵计算单元）来做？Vector（向量计算部分）目前似乎没有相应 API，只能用 for 循环逐行累加；需确认 API 支持情况。
5. [ ] reshape 怎么做？用 subview 取，还是由编译器转换成 subview？
6. [ ] matmul 数据是按照 float 类型驻留在 cellreg，还是以 BF16 写出、再读回来反量化更好？
7. [ ] idx（索引）去重怎么做？使用标量处理？
8. [ ] tci 目前只支持 RowMajor（行主序布局）。
9. [ ] mgather 取 FP4 时，需要确认 idx tile 比 data tile 更大是否合理，以及应该按 FP4 元素还是 FP4x2 打包单位取数据。

---

本文以 `wse-kernel-lib` PR #16 的提交 `00a2738c79ae81e86aed4782f4f254f74319b4da` 为代码基准，结合 `pto-wse-sim` 当前本地 Runtime 源码解释执行机制。源码链接固定到该提交；本文是代码梳理，不代表重新完成数值验收。

阅读顺序：第一章确定层类型；第二章看 core 切分；第三章看 FA 内部流程；第四章沿各类层的 API 串联上下游。

## 0. DeepSeek整层切核全景与本次扩展范围

来源：用户提供的 `deepseek切核.png`，原图保存为 [deepseek切核-原始.png](deepseek切核-原始.png)。下图用于描述整层切核、通信及候选数据流；图中的时延、带宽、SRAM统计和方案比较属于图示测算，不作为本文已验证的硬件性能结论。原图未标注对应源码提交，正文核查内容另附代码依据。

![用户提供的DeepSeek整层切核全景图](deepseek切核.png)

图中`SFA`（Sparse Flash Attention，稀疏Flash注意力）对应此前重点解释的注意力主体；本次增加`mla_prolog`（MLA注意力前处理）操作清单，见4.1节。局部图与操作清单见4.1节。

## 1. 哪些层使用这个算子

| 类型 | 对应层号，从 0 开始 | layer 目录模板 | 压缩 KV / selection 来源 |
| --- | --- | --- | --- |
| SWA | 0、1 | `l0_swa` | 仅窗口，无压缩 KV |
| C2 full | 2、8、14 | `l2_c2_full` | 本层生成 cache 和 selection |
| C2 reuse | 3–7、9–13、15–19 | `l3_c2_reuse` | 复用最近的 C2 full 层 |
| C1 full | 20 | `l20_c1_full` | L20 生成 cache 和 selection |
| C1 reindex | 24、28、32、36 | `l24_c1_reindex` | cache 来自 L20，重新选 IDs |
| C1 reuse | 21–23、25–27、29–31、33–35、37–39 | `l25_c1_reuse` | cache 来自 L20，IDs 来自最近的 full/reindex |

目录是层类型的实现模板，并非只能执行目录名中的那个层号。比如 L29 属于 C1 reuse：压缩 KV 来源是 L20，selected IDs 来源是 L28，本层仍产生自己的 Q 和 window。

代码依据：[layers/sources.py::layer_sources](https://github.com/zhusy54/wse-kernel-lib/blob/00a2738c79ae81e86aed4782f4f254f74319b4da/models/dsv41/layers/sources.py)。

**六类层并不是六份 FA 内核。它们在上游生成或复用数据的方式不同，整层 chained 路径最终接到同一份 `sparse_attn` compute/merge。**

## 2. FA 的 core 切分方法

这里的 core 切分是本项目的映射方案；数值精度以 CANN NPU 设备实现为标准。二者分别回答“谁计算哪些数据”和“按什么精度计算”。下文核号表示逻辑 block，实际物理 core 为 `owners[block]`；默认恒等映射时编号相同。每个 core 内含四个 PE（核内协作执行单元）。

**80核切分总图：每个节点是一核，整个外框包含80个有效 FA 核。** 每行对应一个 query，左、右分别为 head 0–31 和32–63两个五核组；组内按 rank 0–4 排列。图按计算分组排版，不是物理位置图。默认映射下节点数字即核号。橙色节点是组内 root（结果汇合核），在带压缩 KV 的路径读取 window；其他节点分别读取四个 cache 分片。仅 SWA 时，这五个节点都改为读取窗口分片，核映射不变。

![FA80核切分：8个query、两个head组、五个KV分片](FA80核切分.png)

图中分组依据：[FA_GROUPS定义](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/common/deployment.py:79)、[query与head绑定](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/operators/sparse_attn/layer.py:125)。Q在组内复制、KV按序列分片；每个head的512维在核间保持完整。组内统计与输出归约见第三章。

### 2.1 先切 query，再切 head，最后切 KV 序列

一个批次有8个 query，每个 query 有64个 head，每个 head 的维度为512。切分规则如下：

| 切分层级 | 如何切 | 一个任务负责什么 |
| --- | --- | --- |
| query | 8个 query 分开计算 | 一个 query 的64个 head |
| head | 每个 query 再分两组，每组32个 head | 同一 query 的 head 0–31 或32–63 |
| KV序列 | 每个32-head组由5核协作，分别读取不同 KV 位置 | 每核持有同一组 Q `[32,512]`，计算自己负责的 KV 分片 |
| 核内PE | 每核四PE，每PE负责8个真实 head | 每PE真实 Q `[8,512]`；计算面板补齐为 `[16,512]` |

因此共 **8 query × 2 head组 × 5核 = 80个 FA 核**，形成16个五核组。120核中其余40核不执行该阶段的有效 FA 计算。每组五核复制的是同一 query、同一半组的32个 head 的 Q；不同核读取不同 KV 分片。512维 head_dim 在核间保持完整，核内矩阵乘再沿此维度分块累加。

代码依据：[FA_GROUPS 定义](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/common/deployment.py:79)、[query/head组绑定](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/operators/sparse_attn/layer.py:125)。

### 2.2 五核分别取多大的 KV 分片

| 层路径 | 组内第0核 | 组内第1–4核 | 每核计算规模 |
| --- | --- | --- | --- |
| SWA，仅窗口 | 窗口位置的第1片 | 其余4片 | 128个有效位置均分为26/26/26/25/25条；短历史按有效位置屏蔽 |
| 带压缩KV | 最多128条窗口KV | 压缩KV分成4片，每核最多128条 | 窗口核与cache核分别解码自己的记录，均形成 `[128,512]` BF16面板，尾部补零并mask |

每核逻辑 QK 是 `[32,512] × [512,N] → [32,N]`，N为本核有效 KV 数，计算时KV轴补齐到128。两组 head 使用相同 KV 位置，但分别计算不同的32个 head，因此同一 query 的 KV 会被两组分别读取。窗口记录每条544 B，压缩记录每条320 B。

代码依据：[SWA窗口位置分片](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/operators/sparse_attn/layer.py:132)、[各核任务参数与调用](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/operators/sparse_attn/kernel.cpp:39)。

### 2.3 映射到哪些 core

源码中 `core_id(reticle,row,column)` 表示分区、行、列到核号的映射；设备有4个分区，每分区5行6列。每个 query 占一个分区的3列，其中前两列分别对应两个32-head组；每列5行构成一个五核组。[坐标与核号公式](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/common/deployment.py:58)

| query编号 | head 0–31的五核 | head 32–63的五核 |
| --- | --- | --- |
| 0 | 0、6、12、18、24 | 1、7、13、19、25 |
| 1 | 3、9、15、21、27 | 4、10、16、22、28 |
| 2 | 30、36、42、48、54 | 31、37、43、49、55 |
| 3 | 33、39、45、51、57 | 34、40、46、52、58 |
| 4 | 60、66、72、78、84 | 61、67、73、79、85 |
| 5 | 63、69、75、81、87 | 64、70、76、82、88 |
| 6 | 90、96、102、108、114 | 91、97、103、109、115 |
| 7 | 93、99、105、111、117 | 94、100、106、112、118 |

每列列表中的第一个核为组内 rank0，也称 root（组内结果汇合核）；例如 query0 的两个 root 为0、1。每个 root 输出本组32个 head 的 `[32,512]` BF16结果，16组共同组成 `[8,64,512]`。root 是组内角色，并非另加一批计算核。[组内合并与输出](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/operators/sparse_attn/kernel.cpp:115)

## 3. FA 内部流程与算子边界

2026-11-30本地实现更新：compute/merge已融合为单个execute_sparse_attn任务。下文固定GitHub链接仍指融合前基准；本地变更尚未发布。步骤1–6和8在同一入口内执行，步骤7改为核内同步及gather自带的五核组同步。

### 3.1 FA 内部做了哪些

**FA 内部可以概括为：每核计算自己负责的 KV 分片，五核共享 softmax 统计，最后 root 合并输出。**

本表按**整层 chained 路径**说明。shape默认指单核或单PE，表内另有标注；N表示本核有效cache条数或选取的窗口位置数，padding表示为矩阵布局补入的零行。各维依次为head行、KV位置或head_dim，具体含义随对应矩阵列明。来源栏区分“Transformer层来源”与“同一FA内部步骤”，避免把中间计算误当上一层输出。

| 步骤 | 做什么 | 数据类型（输入 → 输出） | shape（输入 → 输出） | 数据来源（上游算子/层） | 分工与操作 |
| --- | --- | --- | --- | --- | --- |
| 1. Q 补齐 | 调整本核Q布局 | BF16 → BF16 | 每核真实Q `[32,512]` → padded面板 `[64,512]`；每PE `[8,512]` → `[16,512]` | **当前Transformer层**的 window_qkv 产生 window_query；window_cache 重排、组内复制成 fa_query。[上游接口](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/operators/window_cache/deploy.py) | 每PE把八个真实head复制到自己16行的前八行；后八行保持初始化零值。核内同步后进入计算。[实现](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/operators/sparse_attn/kernel.cpp) |
| 2a. KV 解码：window 核 | 解码窗口记录 | FP8 → BF16；与 BF16 scale 相乘 → BF16 KV | 分页窗口池：每条 544 B，容量由页数和页大小决定；本核选N条 → 补齐面板 `[128,512]`；每条512个码字＋16个scale | **历史 KV 与本批新 KV 按时间顺序组成窗口**：对每个 query，读取此前最多127条 KV（可包含本批更早 token 的 KV），再加当前 token 的新 KV，共最多128条；本批更晚 token 不可见。新 KV 由本层 window_cache 写入。[上游接口](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/operators/window_cache/kernel.cpp) | 每32值共用一个scale。SWA五核分别选26/26/26/25/25个位置；hybrid rank0选128个位置；跳过无效槽。四PE按pe+4n交错解码；其余行填零，score后续mask。[解码实现](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/operators/sparse_attn/sparse_attn_multi.hpp) |
| 2b. KV 解码：cache 核 | 解码取回的压缩记录 | 解包 FP4 → BF16；与 BF16 scale 相乘 → BF16 KV | 本核 fa_records 有效 `[N,320 B]`，N≤128 → 补齐面板 `[128,512]`；每条256 B码字＋32个scale | **C2**：最近full层L2/L8/L14的pool；**C1**：L20的pool。本层 fetch_sparse_shard 按IDs取回 fa_records。[取回接口](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/operators/c1_retrieval/sparse_fetch.cpp) | hybrid rank1–4各读本核N=fa_lengths[1]条记录，每16值一个scale；四PE交错解码。不足128行填零并mask。K、V共用解码结果。[实现](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/operators/sparse_attn/sparse_attn_multi.hpp) |
| 3. QK | 单核内按tile计算分数 | Q/K为BF16；score累加为FP32 | Q `[64,512]` × Kᵀ `[512,128]` → score `[64,128]`；每PE `[16,128]` | **同一FA内部**步骤1的padded Q和步骤2的kv_block。[计算代码](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/operators/sparse_attn/sparse_attn_multi.hpp) | 核间已按KV seq分片。核内沿head_dim归约维分8轮，每轮Shared A `[64,64]`、Shared B `[128,64]`，累加到同一score；最后乘1/√512并加mask。 |
| 4. 统一最大值 | 取得同一head的全组最大值 | FP32 → FP32 | 每核真实head统计 `[32]` → 每核收齐 `[5,32]`；每PE求自己的8个真实head最大值 | **同一FA内部**步骤3的score，不是上游层输出。[TROWMAX / gather_stats](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/operators/sparse_attn/sparse_attn_multi.hpp) | 先对本核KV轴求max，再gather五份局部max，各核分别求全组m。不同head保留不同m。 |
| 5. 统一分母 | 合计全组指数和并加入sink | FP32 → FP32 | 每核局部指数和 `[32]` → 每核收齐 `[5,32]`；分母每真实head一个值 | **同一FA内部**score与步骤4的m；sink来自当前层部署传入的64-head参数，每组取32项。[sink绑定](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/operators/sparse_attn/layer.py) | gather的是每head的Σ本核KV exp(score−m)，不是score矩阵。D=五份局部和＋exp(sink−m)，sink只计一次。[分母实现](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/operators/sparse_attn/sparse_attn_multi.hpp) |
| 6. PV | 计算本核KV片的输出贡献 | 归一化概率FP32 → BF16；V为BF16；partial累加FP32 | 每PE P `[16,128]` × V tile `[128,64]` → `[16,64]`；8个输出tile组成每PE `[16,512]`、每核 `[64,512]` | **同一FA内部**步骤5归一化后的概率，以及步骤2的kv_block（作为V）。[TCVT / TMATMUL](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/operators/sparse_attn/sparse_attn_multi.hpp) | 先归一化、再将P舍入BF16、再做PV；各核只贡献自己KV片的加权和。 |
| 7. 组内衔接 | 等待本组partial写完 | 不转换；partial保持FP32 | 不改变partial shape | **同一FA内部**步骤6的partial_o。[融合入口](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/operators/sparse_attn/kernel.cpp) | 本核四PE执行block.sync；随后gather_rows自带lane.sync等待本五核组对应PE。compute与merge之间不再有Runtime全核barrier。 |
| 8. 合并输出 | 将五核贡献求和并交付 | FP32求和 → BF16 | 五核各 `[64,512]` padded partial → 组root `[32,512]`真实head结果；全16组逻辑输出 `[8,64,512]` | **同一FA内部**五核的partial_o；输出fa_result由当前层wo_input消费。[消费者](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/operators/wo_input/deploy.py) | 每轮gather四个真实head，共八轮；root四PE各处理一行，按五核rank顺序求和后转BF16。[merge实现](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/operators/sparse_attn/kernel.cpp) |

**精度校验基准（按用户确认）：以 CANN NPU 设备实现为准。** 下列 BF16 乘法指输入、输出均为 BF16，不推断硬件乘法器内部精度。CPU 测试参考的 FP32 相乘写法仅作辅助说明，不能代替设备行为作为最终精度依据。

- **window：FP8 → BF16；与 BF16 scale 相乘 → BF16 KV。** 设备函数 `_antiquant_vf_fp8_g32()` 实际先将 FP8 转 FP32，再通过位操作形成 BF16，最后执行 BF16 `vmul`；有限 FP8 值可精确表示为 BF16，中间 FP32 用于转换与寄存器拼排。[设备源码，第1702–1720行](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py#L1702-L1720)
- **cache：解包 FP4 → BF16；与 BF16 scale 相乘 → BF16 KV。** 设备函数 `_antiquant_vf_fp4_g16()` 使用 `vcast(..., bfloat16)` 后执行 `vmul`。[设备源码，第1747–1763行](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py#L1747-L1763)


数据类型栏统一以 CANN NPU 设备实现为精度标准；项目侧尚未完成的代码适配不在本表展开。窗口池接口为 `UINT8[pages,page_size,1,544]`，其中 `pages` 为物理页数、`page_size` 为每页记录数；544 是每条记录的字节数，不固定总容量为256。见 [CANN算子输入约束](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/mixed_quant_sparse_flash_mla/README.md#L22-L39)。

最关键的执行顺序：

```text
QK → 五核统一softmax分母 → P转BF16 → 各核PV → root求和
```

不是各核独立做完softmax后，再把结果简单平均。

设备代码现为一个导出入口execute_sparse_attn，内部复用两个私有计算函数：

- `compute_sparse_attn`：步骤1–6，内部调用 `sparse_attn_partial_matmul`。
- `merge_sparse_attn`：步骤8；步骤7由融合入口的block.sync及gather_rows内部lane.sync完成。

### 3.2 读这张表时记住三个边界

1. **PE和core的分工不同。** 一个core内四PE分head；五个core之间分KV位置。核内同步与五核统计交换不是同一个操作。
2. **输入已经由上游准备。** Q/KV生成、TopK选择和整层cache的页表fetch属于前置算子；FA内部负责解码和attention计算。
3. **输出是fa_result。** 它交给后继wo_input做重分布、逆RoPE和量化，再进入WO投影。

第六章进一步展开padding、Shared A/B尺寸、精度转换和五核实例；第五章说明KV格式和三种寻址mode。

源码：[入口与合并 kernel.cpp](https://github.com/zhusy54/wse-kernel-lib/blob/00a2738c79ae81e86aed4782f4f254f74319b4da/models/dsv41/operators/sparse_attn/kernel.cpp)、[计算模板 sparse_attn_multi.hpp](https://github.com/zhusy54/wse-kernel-lib/blob/00a2738c79ae81e86aed4782f4f254f74319b4da/models/dsv41/operators/sparse_attn/sparse_attn_multi.hpp)。

### 3.3 上下游算子边界

```text
整层 deploy：安排下面各算子的执行顺序
    │
    ├─ 其他算子：window_qkv / window_cache
    │             生成 Q，产生并更新窗口 KV
    │
    ├─ 其他算子：compressor / indexer / fetch
    │             生成压缩 KV、选择 IDs、按页表取回记录
    │
    ├─ 本 FA 算子：sparse_attn
    │             消费 Q/KV → QK → softmax → PV → 合并 fa_result
    │
    └─ 其他算子：wo_input / wo_projection
                  重排、逆 RoPE、量化 → WO 投影
```

FA 不生成 KV，不做 TopK，不决定历史页表，不执行 WO。它消费这些接口已经准备好的数据。

### 3.4 Host 部署和 Device 执行是两条链

Host 部署链在启动前执行，建立地址、初始化内容和静态 tasks：

```text
examples/dsv41/layers/<模板>/application.py
  → models/dsv41/layers/<模板>/deploy.py::deploy
    → 各算子的 deploy / bind_attention
      → sparse_attn/layer.py::bind_chained
        → Binding.task：注册 execute_sparse_attn（内部compute / merge）
```

Device 执行链在仿真启动后运行真实目标代码：

```text
Runtime 调度任务
  → execute_sparse_attn(ctx) → compute_sparse_attn(ctx)
    → sparse_attn_partial_matmul<BF,512>(...)
  → 本核block.sync；组内gather自带lane同步
  → merge_sparse_attn(ctx)（同一execute_sparse_attn调用内）
  → Runtime 阶段同步
  → WO 输入重分布及前处理任务
```

`sparse_attn/layer.py` 是应用侧 Host 适配文件，准确名称为单数 `layer.py`。它复用已有区域、分配工作区、配置通信组，并注册融合入口 kernel_id 134（移除135）；它本身不计算 attention。`kernel_id` 是导出入口编号，不是任务序列中的第 134/135 项。

源码：[layer.py](https://github.com/zhusy54/wse-kernel-lib/blob/00a2738c79ae81e86aed4782f4f254f74319b4da/models/dsv41/operators/sparse_attn/layer.py)、[kernel.cpp](https://github.com/zhusy54/wse-kernel-lib/blob/00a2738c79ae81e86aed4782f4f254f74319b4da/models/dsv41/operators/sparse_attn/kernel.cpp)、[Binding.task](https://github.com/zhusy54/wse-kernel-lib/blob/00a2738c79ae81e86aed4782f4f254f74319b4da/tools/binding.py)。

## 4. 按层类型看 API、数据来源和转换

### 4.0 核与存储的统一标记

以下“核号”先表示逻辑 block；物理核为 `owners[block]`。仅当 owners 恒等时，两者编号相同。区域地址用“本核 base + 区域 offset”表示；offset 由部署分配，不能脱离具体 scene 编造固定地址。

为使六类层可直接比较，定义以下核集合：

| 标记 | 成员与数量 | 在这条链路中的用途 |
| --- | --- | --- |
| Q64 | block 0–63，共64核 | 每核持有一个head的8个query，作为Q分发源；WO前处理也使用这组block，但数据含义是FA输出 |
| KV40 | block 0–39，共40核 | window KV投影与求和任务 |
| WIN32 | block 0–31，共32核 | 生成新窗口记录；每4核负责一个token，每核负责128维 |
| CACHE8 | block 0–7，共8核 | cache写入：每核负责每条512维记录中的64维 |
| FA80 | block编号模6为0、1、3、4，共80核 | 16个五核组；都有本地Q和window副本 |
| ROOT16 | 0、1、3、4、30、31、33、34、60、61、63、64、90、91、93、94 | 每组rank0；hybrid读window，最终写fa_result |
| CACHE64 | FA80去掉ROOT16，共64核 | hybrid的cache lane：各取至多128条记录 |
| ID8 | 默认0、3、30、33、60、63、90、93 | 每query一个selection源；若上游提供roots描述符，以描述符为准 |

每个query占两组五核。两个组处理不同32-head半组，但读取相同KV位置，因此同一份selected KV会在两个head组中分别取回。

**分配了区域不等于该核产生有效输出。** `Binding.local_buffer`常在全部120核预留同名区域；下文按实际写入和消费核说明，不把预留量误当计算核数。

**window与压缩cache的驻留方式不同：** window在80个FA核各有一份本地SRAM副本；压缩pool位于Bailu外部地址空间，不“属于某个计算核”。默认pool地址由`register_pool`设置为`0x800000000 + offset`，owner为`2^32-1`；容量是`pool_slots×320 B`，64 GiB只是映射窗口容量。

**跨层复用关系：** C2 reuse层沿用最近C2 full层的压缩KV和selected IDs；C1层沿用L20的压缩KV，reindex层重新生成IDs，reuse层沿用最近full/reindex层的IDs。每层仍计算自己的Q并更新自己的window KV。层号映射见第一章；来源规则见 [layer_sources](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/layers/sources.py)。

### 4.1 MLA prolog：先生成Q与本批window KV

![MLA prolog局部：Q与window KV两条支路](MLA-prolog局部.png)

MLA（Multi-head Latent Attention）prolog是注意力前处理：**输入归一化后的X，生成Q并更新window KV。**

配置：8个token、64个Q head、head_dim=512；X宽5120，低秩Q宽1280。

#### 4.1.1 Q支路：先看recipes代码，再逐步对应操作

核对`cann-recipes-infer`提交`b979628f`的`compute_win_cache()`，下面是Q支路原码摘录：

```python
qr = self.q_norm(self.wq_a(x))
q = self.wq_b(qr).unflatten(-1, (self.q_num_heads, self.head_dim))
q = self.apply_rope(q, attn_metadata)
```

`x`来自上游归一化；BF16低秩Q `qr`同时供QB和Indexer使用。表中shape为全量；张量并行时各rank处理分配到的head。[recipes计算代码](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/models/deepseek_v4_1/models/modeling_deepseek.py#L1059-L1085)、[投影模块与张量并行配置](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/models/deepseek_v4_1/models/modeling_deepseek.py#L966-L990)。

下表按`MxFp8LinearMethod`展开：Linear内部先量化，再矩阵乘。[量化与matmul原码](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/module/quantization/mxfp8.py#L152-L174)

| 顺序 | recipes操作 / 图中节点 | 操作 | 输入→输出shape | 输入→输出精度 | 权重 / 参数shape、dtype |
| --- | --- | --- | --- | --- | --- |
| Q1a | `npu_dynamic_mx_quant` / `quant_q_a` | 将X量化为MXFP8 | `[8,5120] → 数据[8,5120]＋scale[8,80,2]` | BF16→MXFP8（数据FP8 E4M3，scale E8M0） | - |
| Q1b | `npu_quant_matmul` / `q_a` | `qa = X @ Wqa.T` | `[8,5120] → [8,1280]` | MXFP8→BF16 | Wqa `[1280,5120]`，MXFP8（数据FP8 E4M3，scale E8M0） |
| Q2 | `self.q_norm` / `rms_norm` | `qr = qa / sqrt(mean(qa², axis=-1)+ε) × γq` | `[8,1280] → [8,1280]` | BF16→BF16 | gamma `[1280]`，BF16 |
| Q3a | `wq_b`内部量化 / `quant_q_b` | 将qr量化为MXFP8 | `[8,1280] → 数据[8,1280]＋scale[8,20,2]` | BF16→MXFP8（数据FP8 E4M3，scale E8M0） | - |
| Q3b | `wq_b`内部matmul / `q_b` | `q_proj = qr @ Wqb.T` | `[8,1280] → [8,32768]` | MXFP8→BF16 | Wqb `[32768,1280]`，MXFP8（数据FP8 E4M3，scale E8M0） |
| Q4 | `.unflatten` | 拆分head维 | `[8,32768] → [8,64,512]` | BF16→BF16 | - |
| Q5a | `apply_rope`：输入转换 | 取末64维，转FP32 | `[8,64,64] → [8,64,64]` | BF16→FP32 | - |
| Q5b | `apply_rope`：RoPE | `(a,b) → (a·cosθ−b·sinθ, a·sinθ+b·cosθ)`，32对 | `[8,64,64] → [8,64,64]` | FP32→FP32 | sin/cos各 `[8,64]`，FP32 |
| Q5c | `apply_rope`：输出转换 | 转BF16，写回Q末64维 | `[8,64,64] → Q[8,64,512]` | FP32→BF16 | - |

**量化与矩阵乘代码**

版本：`hicann/cann-recipes-infer`；文件 `module/quantization/mxfp8.py`，函数 `MxFp8LinearMethod.apply()`。[固定版本源码，第152–179行](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/module/quantization/mxfp8.py#L152-L179)

以下摘录`dynamic_scale=None`分支：输入scale在内部生成，权重scale保存在层内。

```python
# self.wq_a(x) 内部；dynamic_scale=None
# Q1a：输入量化，BF16 → MXFP8
x, x_scale = torch_npu.npu_dynamic_mx_quant(
    x, dst_type=torch.float8_e4m3fn
)

# Q1b：QA矩阵乘，qa = X @ Wqa.T，输出BF16
x = torch_npu.npu_quant_matmul(
    x, layer.weight, layer.weight_scale,
    pertoken_scale=x_scale,
    bias=layer.bias,
    output_dtype=torch.bfloat16,
    scale_dtype=torch_npu.float8_e8m0fnu,
    pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
    group_sizes=[1, 1, BLOCK_K])
```

#### 4.1.2 window KV支路：量化、投影、归一化、RoPE与写cache

版本与Q支路相同：cann-recipes-infer `b979628f`。以下按8个token、MXFP8 Linear后端展开。

**recipes调用代码**

```python
# K1a/K1b：wkv内部输入量化、KV投影；K2：RMSNorm；K3：插入KV head维
kv = self.kv_norm(self.wkv(x)).unsqueeze(1)

# K4a/K4b/K4c：转FP32 → 末64维RoPE → 转BF16
kv = self.apply_rope(kv, attn_metadata)

# K5/K6：记录量化、按slot写入window
self.update_win_kv(
    kv, attn_metadata["cache_slot_mapping"]["win_kv"], kv_cache.win_kv
)
```

[compute_win_cache，第1059–1085行](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/models/deepseek_v4_1/models/modeling_deepseek.py#L1059-L1085)。K4按recipes仓库自带mixed RoPE设备实现拆分，详见4.1.5。

| 顺序 | API / 图中节点 | 操作 | 输入→输出shape | 输入→输出精度 | 权重 / 参数shape、dtype |
| --- | --- | --- | --- | --- | --- |
| K1a | `npu_dynamic_mx_quant` / `quant_kv` | 将X量化为MXFP8 | `[8,5120] → 数据[8,5120]＋scale[8,80,2]` | BF16→MXFP8（数据FP8 E4M3，scale E8M0） | - |
| K1b | `npu_quant_matmul` / `kv_a` | `kv_proj = X @ Wkv.T` | `[8,5120] → [8,512]` | MXFP8→BF16 | Wkv `[512,5120]`，FP8 E4M3；scale `[512,80,2]`，E8M0 |
| K2 | `self.kv_norm` / `rms_norm` | `kv_norm = kv_proj / sqrt(mean(kv_proj²,axis=-1)+ε) × γkv` | `[8,512] → [8,512]` | BF16→BF16 | gamma `[512]`，BF16 |
| K3 | `.unsqueeze(1)` | 插入KV head维 | `[8,512] → [8,1,512]` | BF16→BF16 | - |
| K4a | `apply_rope`：输入转换 | 取末64维，转FP32 | `[8,1,64] → [8,1,64]` | BF16→FP32 | - |
| K4b | `apply_rope`：RoPE | `(a,b) → (a·cosθ−b·sinθ, a·sinθ+b·cosθ)`，32对 | `[8,1,64] → [8,1,64]` | FP32→FP32 | sin/cos各 `[8,64]`，FP32 |
| K4c | `apply_rope`：输出转换 | 转BF16，写回KV末64维 | `[8,1,64] → KV[8,1,512]` | FP32→BF16 | - |
| K5 | `kv_compress_epilog_v2`：量化 | 将KV编码为缓存记录 | `[8,1,512] → 数据[8,512]＋scale[8,16]` | BF16→FP8 E4M3＋BF16 scale | - |
| K6 | 同一epilog：store | 按`slot_mapping`写入window | `[8,544 B] → cache指定槽` | 不变 | - |

[RMSNorm参数与调用，第212–228行](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/models/deepseek_v4_1/models/modules/common_modules.py#L212-L228)。

**K1a/K1b：量化与矩阵乘代码**

文件`module/quantization/mxfp8.py`，函数`MxFp8LinearMethod.apply()`；本处`layer`对应`self.wkv`。[固定版本源码，第152–179行](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/module/quantization/mxfp8.py#L152-L179)

```python
# K1a：输入量化，BF16 → MXFP8；dynamic_scale=None分支
x, x_scale = torch_npu.npu_dynamic_mx_quant(
    x, dst_type=torch.float8_e4m3fn
)

# K1b：KV投影，kv_proj = X @ Wkv.T，输出BF16
x = torch_npu.npu_quant_matmul(
    x, layer.weight, layer.weight_scale,
    pertoken_scale=x_scale,
    bias=layer.bias,
    output_dtype=torch.bfloat16,
    scale_dtype=torch_npu.float8_e8m0fnu,
    pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
    group_sizes=[1, 1, BLOCK_K])
```

**K5/K6：缓存量化与写入代码**

文件`models/deepseek_v4_1/models/modeling_deepseek.py`，函数`update_win_kv()`。[固定版本源码，第1160–1169行](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/models/deepseek_v4_1/models/modeling_deepseek.py#L1160-L1169)

```python
def update_win_kv(self, kv, slot_mapping, cache):
    # K5：FP8＋BF16 scale；K6：同一算子按slot写入
    torch.ops.custom.kv_compress_epilog_v2(
        cache=cache.view(-1, cache.shape[-1]),
        x=kv.view(-1, self.head_dim),
        slot_mapping=slot_mapping.view(-1),
        quant_group_size=MXFP4_SCALE_GROUP_SIZE,
        quant_mode="mxfp8_bf16",
        round_scale=True,
    )
```

K5每32值生成一个BF16 scale，每条记录为`512 B码字＋16×2 B scale＝544 B`；K1a的E8M0 scale用于投影，K5的BF16 scale用于缓存。[recipes缓存格式与接口](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/ops/ascendc/docs/custom-npu_kv_compress_epilog_v2.md#L9-L40)

`slot_mapping[t]`指定本批token的写入槽；-1跳过更新。prolog写本批8条KV，SFA按query读取历史最多127条与当前token。普通prefill还写`full_kv_cache`，供较早query读取。[slot约束](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/ops/ascendc/docs/custom-npu_kv_compress_epilog_v2.md#L60-L72)、[prefill分支](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/models/deepseek_v4_1/models/modeling_deepseek.py#L1072-L1085)。原图window的FP4标注待确认，正文按recipes的FP8格式。

#### 4.1.3 对照切核图：通信为何出现，输出交给谁

上面的recipes代码给出数学操作和模块接口；图把它进一步拆成跨核任务。对应关系如下：

| 图中分工 | 为什么需要通信 | 在recipes操作中的位置 |
| --- | --- | --- |
| QA由80核切hidden归约维，每核权重 `[64,1280]` | 每核只有部分hidden的贡献，需把同一 `[8,1280]` 输出的partial求和 | `wq_a`内部实现图示化；不是recipes函数中另写一行allreduce |
| 低秩Q按80份 `[1,128]` 分布，QB按64个head分布 | QB需要完整1280维输入，需汇集token/latent分片；汇集不做元素相加 | `q_norm`到`wq_b`之间的切核数据交接 |
| KV由40核切hidden归约维，每核权重 `[128,512]` | 40份 `[8,512]` partial对应不同hidden区间，需求和 | `wkv`内部实现图示化 |
| KV后处理32核，每token四核各128维 | 四份码字与scale需组装为完整token记录，再按slot发布 | cache epilog在多核映射下的实现展开 |
| Q输出64个head核，SFA每query两组各32head | 把按head分布的 `[8,512]` 重排为按query/head组的 `[32,512]`，再复制到组内KV分片核 | prolog输出到SFA输入的边界通信 |

这些80/40/64/32核来自本节配图，不是CANN融合kernel固定采用的核数。allreduce表示对相同元素求和，allgather/allgatherv表示收集不同数据分片。具体工程映射见 [window_qkv部署](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/operators/window_qkv/deploy.py:77)、[window_cache部署](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/wse-kernel-lib/models/dsv41/operators/window_cache/deploy.py:1)。

prolog向外提供三类结果：**Q交SFA、BF16低秩Q `qr`交Indexer、量化新KV更新window池供SFA读取。** Indexer产生的是选择KV位置的索引Query/Key，不是主Attention的Q/KV；Compressor产生更长历史的压缩KV，和本节window编码是不同操作。图中Indexer的Hadamard变换不属于主Q/window KV支路。

#### 4.1.4 CANN融合设备实现：相同功能如何组合到kernel中

本节recipes代码仍是模块调用链；下面这份独立DSL样例在一个MIX kernel中结合Cube矩阵计算与Vector向量处理。它是对应功能的融合实现，不能由此认定上述recipes版本已经直接调用该kernel。

融合接口：`attn_prologue(x,wqa,wqb,wkv,...,cache_index,kv_cache)`，输入已量化的FP8 X和权重及其E8M0 scale，在一个MIX kernel中结合Cube矩阵计算和Vector前后处理。固定H=5120、R=1280、D=512、旋转维64；head数支持16/64，T为展平token数，不固定8。返回BF16 `q[T,N,512]`、BF16 `qr[T,1280]`、内部量化的scale编码，同时原地写`kv_cache[P,BS,1,544]`。[完整接口与约束](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/attn_prologue/README.md)

| 设备阶段 | 具体工作 | 数据交接与源码 |
| --- | --- | --- |
| A阶段：QA/KV投影 | Cube执行`X×Wqaᵀ`、`X×Wkvᵀ`；FP8 payload及scale进入矩阵单元，FP32累加；复用X片上数据 | L1复用模板的`_resident_a_project`沿K分块加载到L0A/L0B，`matmul(...,mx_mode=True)`，partial写workspace。[设备投影，第197–232行](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/attn_prologue/attn_prologue_kernel_l1_reuse.py#L197-L232) |
| A后处理：QR | Vector合并partial，沿1280维RMSNorm；公开写出BF16 QR，同时生成供QB的FP8 QR与E8M0 scale | **内部FP8量化使用FP32归一化值，不是重新读取BF16公开QR后量化。** [精度顺序，第165–187行](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/attn_prologue/attn_prologue_kernel_common.py#L165-L187) |
| A后处理：KV | Vector合并partial，沿512维RMSNorm，末64维做RoPE；非旋转组可先量化，旋转组完成RoPE再量化 | 每32值一个BF16 scale，512 B FP8码字＋32 B scale。[KV处理，第278–345行](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/attn_prologue/attn_prologue_kernel_common.py#L278-L345) |
| KV写cache | 根据每个token的`cache_index`定位物理slot，每条搬运544 B；不是把历史window读回后整体重建 | slot等价于`page×BS+in_page`，只更新本批指定记录。[写出，第638–657行](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/attn_prologue/attn_prologue_kernel_l1_reuse.py#L638-L657) |
| B阶段：QB与Q RoPE | Cube计算内部量化QR与Wqb的投影；Vector对每head末64维执行RoPE并输出BF16 Q | Q交后续SFA；不在prolog内执行QK、Softmax、PV。[B阶段，第314行起](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/attn_prologue/attn_prologue_kernel_l1_reuse.py#L314) |

分核不是直接照用图中的80/40/64核：静态tiling根据token数、head数及布局选择L1复用、分支流水、权重驻留或流式模板，再由`block_dim`启动。小token路径可沿K拆投影并由Vector合并workspace partial，大token路径采用token分块；它们不能简单等同于图中的显式跨核allreduce。[kernel选择与启动](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/attn_prologue/attn_prologue_kernel.py#L25-L51)、[tiling定义](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/attn_prologue/attn_prologue_tiling.py)。

本节按设备源码区分recipes模块调用与融合样例；未执行网络级精度或性能验证。尤其QR的FP32直接量化与BF16舍入后量化存在不同数值顺序，不能仅凭相同shape认为两条实现逐位一致。

#### 4.1.5 RoPE主流程：以cann-recipes DeepSeek-V4.1为准

本节以cann-recipes `b979628f`为主；Hugging Face官方DeepSeek-V4.1 Python代码用于解释公式，NVIDIA参考FlashMLA `bfba1fdf`。不使用独立CANNBot-DSL或其他算子仓库的kernel替代recipes实现。

**recipes调用。** Q完成QB投影、KV完成投影与RMSNorm后调用`apply_rope`：

```python
# compute_win_cache原码摘录
qr = self.q_norm(self.wq_a(x))
q = self.wq_b(qr).unflatten(-1, (self.q_num_heads, self.head_dim))
kv = self.kv_norm(self.wkv(x)).unsqueeze(1)
q = self.apply_rope(q, attn_metadata)
kv = self.apply_rope(kv, attn_metadata)
```

[调用位置，第1059–1070行](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/models/deepseek_v4_1/models/modeling_deepseek.py#L1059-L1070)。`apply_rope`原码：

```python
def apply_rope(self, x, attn_metadata, inverse=False):
    rope_key = "win" if self.attention_type == "win" else "comp"
    cos_sin = attn_metadata["cos_sin"]
    cos, sin = cos_sin[rope_key]
    if inverse:
        sin = cos_sin[f"{rope_key}_neg_sin"]
    torch.ops.cann_ops_transformer.inplace_partial_rotary_mul(
        x.unsqueeze(2), cos, sin,
        rotary_mode="interleave",
        partial_slice=self.partial_slice,
    )
    return x
```

[函数，第1045–1057行](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/models/deepseek_v4_1/models/modeling_deepseek.py#L1045-L1057)。

| 顺序 | recipes代码 | 操作 / 数据变化 |
| --- | --- | --- |
| 1 | `rope_key` | 按层类型选择win或comp位置表；不能把comp表等同于FP4量化模式 |
| 2 | `cos,sin=...` | 读取当前token对应的cos/sin；同一token的head共享系数 |
| 3 | `inverse` | prolog为False；Attention输出做逆RoPE时取负sin |
| 4 | `x.unsqueeze(2)` | 插入长度1的维度：Q `[8,64,512]→[8,64,1,512]`；KV `[8,1,512]→[8,1,1,512]`；dtype不变 |
| 5 | `partial_slice` | `[448,512]`，仅处理末64维，前448维保留 |
| 6 | `rotary_mode="interleave"` | 尾部相邻维度组成32对，各对执行旋转 |
| 7 | `inplace_partial_rotary_mul` | 原地更新输入，Q/KV输出仍为BF16、原shape；Q交SFA，KV继续量化写window |

切片由`[head_dim-rope_head_dim,head_dim]`产生。[切片定义](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/models/deepseek_v4_1/models/modeling_deepseek.py#L943-L944)。`unsqueeze`是视图操作，不代表一次显存搬运。算子内部的加载与计算见下方recipes仓库内设备源码。

**位置表。** recipes先根据token位置生成旋转系数。已核对的YaRN表生成代码使用`cos.repeat_interleave(2)`、`sin.repeat_interleave(2)`，即每对相邻维度共用一组系数；不是允许奇偶系数不同的模型定义。[成对重复，第458–469行](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/models/deepseek_v4_1/models/modules/common_modules.py#L458-L469)、[win/comp表选择与生成](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/models/deepseek_v4_1/models/modeling_deepseek.py#L2068-L2084)。

**recipes仓库内的设备实现。** 同一提交自带`ops/ascendc/src/inplace_partial_rotary_mul/`，下面展开BF16输入、FP32 sin/cos的mixed分支。模型调用使用`cann_ops_transformer`命名空间，仓库自定义扩展注册在`custom`；两者实际安装包的dispatch未核对，以下明确是recipes自带算子的设备代码，不再借用其他仓库。[仓库扩展入口](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/ops/ascendc/torch_ops_extension/custom_ops/csrc/inplace_partial_rotary_mul.cpp#L18-L36)、[BF16 mixed分支选择](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/ops/ascendc/src/inplace_partial_rotary_mul/op_kernel/inplace_partial_rotary_mul.cpp#L212-L223)。

```text
GM每head：[前448维][尾64维]
                       ↓ 只搬选定切片
UB：BF16尾部64维；另有FP32 cos/sin
                       ↓ 展开加载、Cast
FP32寄存器：x=[a0,b0,a1,b1,…]
                       ↓
result = x*cos + [-b0,a0,-b1,a1,…]*sin
                       ↓ Cast、打包存储
UB：BF16结果 → GM原来的尾64维位置
```

| 步骤 | 设备API | 作用 |
| --- | --- | --- |
| 1 | `DataCopyPad(inBuffer,xGm_[...],...)` | 按slice长度、源行距，将各head尾部从GM收集到UB |
| 2 | `EnQue/DeQue` | 搬运与计算流水交接UB槽 |
| 3 | `LoadOneTensorForDtypeT<bfloat16_t>` | UB BF16展开加载到寄存器，再`Cast<float,bfloat16_t>` |
| 4 | `DataCopy(cosReg,cosUb)`、sin同理 | FP32位置表加载到向量寄存器；这里不是GM DMA |
| 5 | `Mul(x,cos)` | 第一项，保持原交错排列 |
| 6 | `DeInterleave`、`Muls(-1)`、`Interleave` | 从`[a0,b0,…]`构造`[-b0,a0,…]`；仅寄存器重排与取负 |
| 7 | `Mul(rotated,sin)`、`Add` | 第二项并与第一项相加 |
| 8 | `StoreOneTensorForDtypeT<bfloat16_t>` | FP32转BF16，使用`DIST_PACK_B32`打包写UB |
| 9 | `DataCopyPad(yGm_[...],outBuffer,...)` | UB结果按原行距写回GM切片，前448维保持原值 |

[GM↔UB及计算调用，第132–168行](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/ops/ascendc/src/inplace_partial_rotary_mul/op_kernel/rotary_position_embedding_reg_ab_mixed.h#L132-L168)。

BF16加载分支原码：

```cpp
MicroAPI::RegTensor<bfloat16_t> xBf16;
DataCopy<bfloat16_t, MicroAPI::LoadDist::DIST_UNPACK_B16>(
    xBf16, ((__local_mem__ bfloat16_t *)(input) + offset));
Cast<float, bfloat16_t, castTraitB162B32>(dst, xBf16, preg);
```

`DataCopy`在此为UB→向量寄存器加载，`Cast`才是BF16→FP32转换。[辅助函数，第130–146行](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/ops/ascendc/src/inplace_partial_rotary_mul/op_kernel/inplace_partial_rotary_mul_common.h#L130-L146)。

计算核心原码摘录：

```cpp
Mul(vregFormerCos, vregFormerCos, vregFormerIn, pregTail);
MicroAPI::DeInterleave<float>(vregEven, vregOdd, vregFormerIn, vregLatterIn);
Muls(vregOdd, vregOdd, float(-1.0), pregTail);
MicroAPI::Interleave<float>(vregFormerIn, vregLatterIn, vregOdd, vregEven);
Mul(vregFormerSin, vregFormerSin, vregFormerIn, pregTail);
Add(vregFormerCos, vregFormerCos, vregFormerSin, pregTail);
ops::StoreOneTensorForDtypeT<TX>(currOutUb, vregFormerCos, pregTail, 0);
```

[完整mixed函数，第812–917行](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/ops/ascendc/src/inplace_partial_rotary_mul/op_kernel/apply_rotary_pos_emb_common.h#L812-L917)。DeInterleave/Interleave是双寄存器接口，64维时只消费有效尾块；不表示额外读取64维有效Q。一个pair的计算为`(a*c−b*s, b*c+a*s)`。

写UB前的BF16分支：

```cpp
MicroAPI::RegTensor<bfloat16_t> xBf16;
Cast<bfloat16_t, float, castTraitB322B16>(xBf16, src, preg);
DataCopy<bfloat16_t, MicroAPI::StoreDist::DIST_PACK_B32>(
    ((__local_mem__ bfloat16_t *)output + offset), xBf16, preg);
```

[存储辅助函数，第176–190行](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/ops/ascendc/src/inplace_partial_rotary_mul/op_kernel/inplace_partial_rotary_mul_common.h#L176-L190)。本段算子只做旋转和数据转换，不做投影、RMSNorm或KV量化。

**用Hugging Face Python展开公式。** 以下取自官方DeepSeek-V4.1-Flash提交`12b5c3a`；这是公式解释，不是recipes设备kernel：

```python
y = x
x = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
if inverse:
    freqs_cis = freqs_cis.conj()
if x.ndim == 3:
    freqs_cis = freqs_cis.view(1, x.size(1), x.size(-1))
else:
    freqs_cis = freqs_cis.view(1, x.size(1), 1, x.size(-1))
x = torch.view_as_real(x * freqs_cis).flatten(-2)
y.copy_(x)
```

[Python实现，第392–405行](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/12b5c3a462cdaf73dfced279a50adc7c2bb4a9c1/inference/model.py#L392-L405)。

| API | 作用 |
| --- | --- |
| `x.float()` | BF16输入转FP32 |
| `unflatten(...,(-1,2))` | 尾64维→32对，每对2个FP32 |
| `view_as_complex` | 将相邻对`(a,b)`解释为复数`a+ib`，不做乘法 |
| `freqs_cis.view(...)` | 调整位置表广播维度，让同token全部head共享32个系数 |
| `x*freqs_cis` | 复数乘法，执行RoPE |
| `conj()` | 逆旋转，sin变负 |
| `view_as_real(...).flatten(-2)` | 复数32项→实数64维，恢复交错顺序 |
| `y.copy_(x)` | 写回原BF16张量，发生FP32→BF16转换 |

每对公式为：

```text
a = x[448+2p]，b = x[449+2p]，p=0…31
(a+ib) × (cosθ+i sinθ)
  = (a cosθ−b sinθ) + i(a sinθ+b cosθ)

y[448+2p] = a cosθ−b sinθ
y[449+2p] = a sinθ+b cosθ
```

Q输入尾部 `[8,64,64]`，KV输入尾部 `[8,1,64]`；均只旋转32对。位置系数的生成、正向Q/KV旋转和输出逆旋转分别见[HF频率生成](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/12b5c3a462cdaf73dfced279a50adc7c2bb4a9c1/inference/model.py#L369-L389)、[HF主Attention调用](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/12b5c3a462cdaf73dfced279a50adc7c2bb4a9c1/inference/model.py#L764-L782)。

#### 4.1.6 NVIDIA参考：FlashMLA的Q RoPE

FlashMLA这条kernel融合Q RoPE与Attention；以下不是KV cache写入kernel。原码：

```cpp
float2 apply_rope(const float2 &x, const float &cur_cos, const float &cur_sin) {
    float2 a = {x.x, x.x};
    float2 b = {cur_cos, cur_sin};
    float2 c = {-x.y * cur_sin, +x.y * cur_cos};
    float2 y = ku::float2_fma(a, b, c);
    return y;
}
```

`x=(u,v)`是一对FP32值，返回`(u*cos−v*sin,u*sin+v*cos)`，与上述复数公式相同。[FlashMLA函数](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/kernel.cuh#L26-L33)。

| 阶段 | FlashMLA API | 操作 |
| --- | --- | --- |
| GM→寄存器 | `KU_LDG_256` | 读预排列BF16 Q到线程局部缓存；单次有效载荷256 bit=16个BF16 |
| 系数加载 | `__ldg` | 每个warp线程保存一个pair的cos/sin；位置表每行前32项cos、后32项sin |
| 输入转换 | `bf16x2_to_float2` | 两个相邻BF16→一对FP32 |
| 系数取用 | `__shfl_sync` | 从保存该pair系数的线程取cos/sin，不访问显存 |
| 旋转 | `apply_rope`、`float2_fma` | 两个乘积＋两路FP32融合乘加；FMA内嵌PTX为`fma.rn.f32x2` |
| 输出转换 | `__float2bfloat16_rn` | 旋转结果转BF16，更新线程局部Q缓存 |
| 交给Attention | `tmem_st_32dp32bNx` | 将Q写入Blackwell TMEM，由后续矩阵计算消费；此Q路径不经过SMEM |

[Q加载、系数与旋转代码](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/kernel.cuh#L553-L614)、[TMEM交接](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/kernel.cuh#L625-L635)、[FMA指令](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/3rdparty/kerutils/include/kerutils/device/cuda/sm100/intrinsics.cuh#L83-L92)。

| 对比 | cann-recipes主调用 | HF Python参考 | FlashMLA Q kernel |
| --- | --- | --- | --- |
| 输入/输出 | BF16→BF16 | BF16→FP32/complex64→BF16 | BF16→FP32→BF16 |
| 公式 | interleave RoPE，由算子执行 | 复数乘法 | `float2`乘法＋FMA |
| 旋转范围 | 末64维 | 调用时传末64维切片 | 最后64维tile |
| 系数 | 独立cos/sin，成对重复 | 每pair一个复数系数 | 每pair一个cos/sin |
| 设备数据流证据 | 仓库自带mixed源码：GM→UB→FP32寄存器→UB→GM；安装包dispatch待确认 | Python张量语义 | GM→寄存器→TMEM |

HF的FP32复数路径解释数值流程，但不证明CANN库kernel采用相同指令与舍入顺序。FlashMLA使用FMA，和分开乘加可能存在舍入差异。上文CANN内部细节依据recipes自带mixed源码；运行包与kernel对应关系尚未验证。

#### 4.1.7 两种RoPE组织方式：向量重排与float2成对计算

**CANN这条向量实现需要显式拆分、交错；NVIDIA这条实现直接持有相邻pair，不需要同样的重排。** 以下用两个pair说明，省略其余维度；a、b为输入，c、s为对应pair的cos、sin。

**CANN：按整排向量计算。**

```text
输入：               [a0, b0, a1, b1]
cos：                [c0, c0, c1, c1]
sin：                [s0, s0, s1, s1]

第一项 x*cos：       [a0*c0, b0*c0, a1*c1, b1*c1]

DeInterleave：       even=[a0,a1]，odd=[b0,b1]
Muls(-1)：           odd=[-b0,-b1]
Interleave(odd,even)：[-b0,a0,-b1,a1]
第二项 rotate(x)*sin：[-b0*s0,a0*s0,-b1*s1,a1*s1]

相加： [a0*c0-b0*s0, b0*c0+a0*s0,
        a1*c1-b1*s1, b1*c1+a1*s1]
```

拆分、交错发生在寄存器中，用于构造`rotate(x)`；不需要把数据写回UB再重排。[recipes设备代码](https://github.com/hicann/cann-recipes-infer/blob/b979628fef2a8e9c726ab3869d6ee1dee2df3e49/ops/ascendc/src/inplace_partial_rotary_mul/op_kernel/apply_rotary_pos_emb_common.h#L903-L912)

**NVIDIA：按相邻两个元素计算。**

```text
线程寄存器：float2 x=(a0,b0)
直接取 x.x=a0、x.y=b0
计算：(a0*c0-b0*s0, a0*s0+b0*c0)
结果：float2(y_even,y_odd)
```

输入与输出已保持pair顺序，因此无需CANN那样构造整排`[-b0,a0,-b1,a1,…]`。[FlashMLA pair计算](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/kernel.cuh#L26-L33)

**shuffle处理的是系数，不是上述输入重排。** warp各线程缓存一组cos/sin；处理pair p时，`__shfl_sync(...,p)`从第p个线程的寄存器取得系数，再与当前线程自己的`float2`计算。[系数取用](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/core_attn/kernel.cuh#L604-L614)

| 比较点 | CANN该实现 | NVIDIA该实现 |
| --- | --- | --- |
| 输入组织 | FP32向量，拆奇偶、取负、交错 | 相邻两值直接组成float2 |
| 系数获取 | UB加载cos/sin向量 | 线程寄存器缓存，再warp shuffle |
| 计算组织 | 向量乘法、加法 | pair乘法、FMA |
| 显式输入重排 | 需要 | 此路径不需要 |

因此不能将“CANN拆分”和“NVIDIA shuffle”看作互相替代。NVIDIA此路径省去了显式向量重排，但整体性能还取决于加载、转换、系数分发和流水，本文未做两平台性能实测。

### 窗口 KV 搬运实例：先拼记录，再更新窗口

以下核号都是逻辑block，物理核通过owners映射。这里搬的是本批新生成的8条KV记录；历史window已有的其他记录不会在此步骤重新从32个生产核搬一次。

**第一步：一个token由四个源核各生成四分之一的数据。**

一个token的KV共有512个元素。四个源核各负责128维，量化后每核输出一个136 B的win_shard：

```text
每个源核的输出：[128 B FP8码字][8 B scale]
```

每32个元素共用一个BF16 scale，因此128个元素对应4个scale，共8 B。以token0为例：

| 分片c | 源block | 负责的KV元素 | 本核win_shard内容 |
| --- | --- | --- | --- |
| 0 | 0 | 0–127 | 128 B码字 + 8 B scale |
| 1 | 1 | 128–255 | 128 B码字 + 8 B scale |
| 2 | 2 | 256–383 | 128 B码字 + 8 B scale |
| 3 | 3 | 384–511 | 128 B码字 + 8 B scale |

**第二步：在每个FA目的核，把四份分片拼成一条完整记录。**

完整记录要求“全部码字在前，全部scale在后”，不是把四个136 B分片直接首尾连接：

```text
正确的544 B记录：
[码字0 128 B][码字1 128 B][码字2 128 B][码字3 128 B]
[scale0 8 B][scale1 8 B][scale2 8 B][scale3 8 B]
```

因此每个源核分两次复制：

| 来源 | 码字复制到目的记录的字节位置 | scale复制到目的记录的字节位置 |
| --- | --- | --- |
| 分片0 | 0–127 | 512–519 |
| 分片1 | 128–255 | 520–527 |
| 分片2 | 256–383 | 528–535 |
| 分片3 | 384–511 | 536–543 |

这里c表示一个token内的分片编号0–3，不是FA目的核号。于是码字偏移为128×c，scale偏移为512+8×c。

**第三步：同样的方法处理8个token，并给80个FA核各复制一份。**

源block 0–3产生token0，4–7产生token1，依此类推，28–31产生token7。每个FA目的核的win_received是本批记录的收件区：

```text
win_received +    0：token0完整记录，544 B
win_received +  544：token1完整记录，544 B
win_received + 1088：token2完整记录，544 B
……
win_received + 3808：token7完整记录，544 B
合计4352 B
```

这份收件区在80个FA核各形成一份。也就是说，**每个FA核都收到相同的8条新记录，并不是把8条记录拆给80核。** 各核后续根据query和visible slots选择实际读取哪些窗口位置。

代码在`window_cache/deploy.py::deploy`中为每个目的核dst建立搬运清单：

```python
for src in range(32):
    t, chunk = divmod(src, 4)
    dest = buf["win_received"] + 544 * t
    transfers[dst].extend([
        (src, buf["win_shard"],
         dest + 128 * chunk, 128),
        (src, buf["win_shard"] + 128,
         dest + 512 + 8 * chunk, 8),
    ])
```

四元组含义为“源block、源核内偏移、目的核内偏移、复制字节数”。外层遍历16个FA_GROUPS，每组5个目的核。随后`gather_blocks(..., name="cache-handoff", kernel_id=120)`注册通信任务，设备执行实际搬运；Python并不在运行期直接拷贝中间tensor。

**第四步：把收件区中的记录写到本核历史窗口的正确槽位。**

win_received按本批token顺序存放，window则有256个历史槽。二者索引不同，`slots[t]`决定第t条新记录该更新哪个窗口槽。例如slots[0]=100时：

```text
本核win_received的第0条记录
    → 本核window的第100个槽
```

`window_cache/kernel.cpp::publish_cache_slots`在每个目的核上完成这一步。四PE各搬136 B：

| PE | 从完整记录中复制的字节 |
| --- | --- |
| PE0 | 0–135 |
| PE1 | 136–271 |
| PE2 | 272–407 |
| PE3 | 408–543 |

这里的136 B只是将544 B按四PE均分，**不再对应上游四个源核的128维分片**。记录已经拼好，各PE只复制字节。这一步是本核复制，没有跨核通信。

```text
源：32核的量化分片
  → cache-handoff：跨核取数、按格式拼接，给80个FA核各一份
  → 每个FA核的win_received：本批8条完整记录
  → publish_cache_slots：按slots[t]进行本核复制
  → 每个FA核的window：历史窗口完成本批更新
```

代码：[搬运清单 deploy.py](https://github.com/zhusy54/wse-kernel-lib/blob/00a2738c79ae81e86aed4782f4f254f74319b4da/models/dsv41/operators/window_cache/deploy.py)、[本核窗口更新 kernel.cpp](https://github.com/zhusy54/wse-kernel-lib/blob/00a2738c79ae81e86aed4782f4f254f74319b4da/models/dsv41/operators/window_cache/kernel.cpp)。

### 4.2 SWA：只使用窗口

入口：`models/dsv41/layers/l0_swa/deploy.py::deploy`，用于 L0/L1。

```text
本层窗口生产链
  → swa/deploy.py::bind_attention(chained=True)
  → sparse_attn/layer.py::bind_chained(slots=..., sparse=None)
  → compute / merge
  → wo_input / wo_projection
```

| 数据 | 进入 FA 时的状态 | 分工 |
| --- | --- | --- |
| Q | 每核 `[32,512]` BF16 | 同组五核复制相同 Q |
| window | 分页窗口池，每条记录 544 B | 当前 query 的 128 个可见位置切成 26/26/26/25/25 |
| sink | 每组 32 个 FP32 标量 | 每 PE 使用八个真实 head 的参数 |
| 输出 | root 上 `[32,512]` BF16 | 五核共同产生一份输出 |

没有压缩 pool、selected IDs 或 fetch。每核虽然只有 25/26 个有效 KV，计算仍补到 128 行并 mask 无效项。

源码：[SWA 接口](https://github.com/zhusy54/wse-kernel-lib/blob/00a2738c79ae81e86aed4782f4f254f74319b4da/models/dsv41/operators/swa/deploy.py)。

#### SWA：分核方案 A 到 B 的数据交接

> 本表按“源分核方案 A → 搬运规则/API → 目的分核方案 B”阅读。复制只改变布局；归约、量化和重选会改变数据，已单独标明。核号均为逻辑block，物理核仍取owners映射。

| 数据交接 | A：源核怎样分数据 | A → B：具体怎么复制或计算 | B：目的核得到什么 |
| --- | --- | --- | --- |
| 本层Q | 64核按head分片：源核h持有Q[:,h,:]，即[8,512] BF16 | 对query=t、head半组b，从源核32b+h取第t行1024 B，拼到目的核第h行；h=0..31。对该组五个目的核各执行同样的取数清单。window_cache.deploy → gather_blocks(cache-handoff)。 | 80核按query/head半组分组：每核[32,512]；组内五份相同，组间不同 |
| 新window KV | 32个编码核：源核4t+c产生token t的128维分片，每片128 B码字+8 B scale | 每个目的核从同一token的四个源核各取128 B码字和8 B scale，先把四份码字排在前512 B，再把四份scale排在后32 B，拼成完整544 B记录。80个FA核各收到全部8条新记录；随后按slots[t]从本核收件区复制到历史窗口槽。详见3.1后的“窗口 KV 搬运实例”。 | 80核各持相同新记录更新后的本层window副本；SWA五核各选25/26槽，hybrid仅组rank0选128槽 |
| 历史window | 本层历史输入initial.bin | Host在启动前把历史字节初始化到80个FA核；运行期新记录按上一行更新。本层历史状态，不是上一Transformer层输出广播。 | 80个完整窗口副本；每五核组只改变读取槽集合 |
| 局部解码 | 各FA核已具有自己要读的window位置或cache记录 | 不再跨核搬运。核内四PE解码各自槽，写同核kv_block；block.sync后用于QK/PV。 | 原FA核内[128,512] BF16面板；不是转交另一组核 |
| FA合并 | 80核各有不同KV片的partial；同组对应相同32个head | merge每轮从五核各收四个真实head，每份4×512×4 B；仅组rank0接收。root四PE分别对一个head求五份之和；共八轮，转BF16。exchange::gather_rows。 | 16个root各有一个query、一个head半组的[32,512]结果；其余64核没有最终结果副本 |
| FA → WO | 16个root按query/head半组存fa_result，每root[32,512] BF16 | 目的block h对t=0..7，从roots[2t+h//32]取第h%32行1024 B，写入本核第t行。wo_input.deploy → gather_blocks(fa-to-wo)。 | 64个WO核按head分片：每核拥有一个head的8个query，即[8,512]；不是广播完整FA输出 |


因此SWA的window不是“上一个Transformer层的KV cache”。它是本层自己的历史窗口状态，由本层当前token更新；L0和L1各自使用自己的Q/window。

### 4.3 C2 full：本层生成压缩 KV 和 IDs

入口：`models/dsv41/layers/l2_c2_full/deploy.py::deploy`，用于 L2/L8/L14。

除共有窗口链外，本层运行 C2 压缩与检索路径。压缩 latent 经 cache 写入路径编码为记录；检索给出 selected IDs。

```text
C2 compressor / cache写入 / 检索
  → c2_retrieval/attention.py::bind_attention
    → bind_fetch → fetch_sparse_shard
    → sparse_attn.layer.bind_chained(sparse=...)
```

进入 FA 时，rank0 读取本层 window；rank1–4 读取已取回的 `fa_records`。每个 cache lane 至多 128 条记录，四个 lane 合计至多 512 个 selected 位置。与 window 合起来最多 640 个 KV 位置。

#### C2 full：分核方案 A 到 B 的数据交接

> 本表按“源分核方案 A → 搬运规则/API → 目的分核方案 B”阅读。复制只改变布局；归约、量化和重选会改变数据，已单独标明。核号均为逻辑block，物理核仍取owners映射。

| 数据交接 | A：源核怎样分数据 | A → B：具体怎么复制或计算 | B：目的核得到什么 |
| --- | --- | --- | --- |
| 本层Q | 64核按head分片：源核h持有Q[:,h,:]，即[8,512] BF16 | 对query=t、head半组b，从源核32b+h取第t行1024 B，拼到目的核第h行；h=0..31。对该组五个目的核各执行同样的取数清单。window_cache.deploy → gather_blocks(cache-handoff)。 | 80核按query/head半组分组：每核[32,512]；组内五份相同，组间不同 |
| 新window KV | 32个编码核：源核4t+c产生token t的128维分片，每片128 B码字+8 B scale | 每个目的核从同一token的四个源核各取128 B码字和8 B scale，先把四份码字排在前512 B，再把四份scale排在后32 B，拼成完整544 B记录。80个FA核各收到全部8条新记录；随后按slots[t]从本核收件区复制到历史窗口槽。详见3.1后的“窗口 KV 搬运实例”。 | 80核各持相同新记录更新后的本层window副本；SWA五核各选25/26槽，hybrid仅组rank0选128槽 |
| 新压缩记录 | 8个写cache核：核c持每条latent的64维分片 | write_main_cache在每条目标记录中写本核32 B码字至偏移32c，8 B scale至偏移256+8c；八核写互不重叠的片，拼成一条320 B记录。 | 外部pool中的完整记录；不是8核互相广播，也不是每核存完整pool |
| 页表 | Host部署输入table；不是FA计算生成的tensor | bind_fetch用block_blob初始化相同页表到80个FA核；这是启动前装载，不是设备运行期80核allgather。 | 80核有完整表副本；64个cache lane用它转换所选logical ID |
| selected IDs | 每query一个源header，默认共8源；L20新前端以roots描述符为准 | 对query t，复制同一个2052 B header（count+512个ID槽）到其两个五核组的10个成员。bind_fetch → gather_blocks(selected-to-fa)。 | 80核有本query的完整header；64个cache lane分别只使用本lane的128-ID片 |
| 压缩KV取回 | 外部pool按物理槽存320 B记录；不按64个消费核预先均分 | cache lane r=1..4取selected[(r−1)×128+j]，查页表得slot，复制pool+320×slot的320 B到本核fa_records+320×j。fetch_sparse_shard；每PE处理j=pe+4n。 | 64个cache核各持最多128条局部记录；同query的两个head半组取相同KV，因此存在两份对应记录副本 |
| 局部解码 | 各FA核已具有自己要读的window位置或cache记录 | 不再跨核搬运。核内四PE解码各自槽，写同核kv_block；block.sync后用于QK/PV。 | 原FA核内[128,512] BF16面板；不是转交另一组核 |
| FA合并 | 80核各有不同KV片的partial；同组对应相同32个head | merge每轮从五核各收四个真实head，每份4×512×4 B；仅组rank0接收。root四PE分别对一个head求五份之和；共八轮，转BF16。exchange::gather_rows。 | 16个root各有一个query、一个head半组的[32,512]结果；其余64核没有最终结果副本 |
| FA → WO | 16个root按query/head半组存fa_result，每root[32,512] BF16 | 目的block h对t=0..7，从roots[2t+h//32]取第h%32行1024 B，写入本核第t行。wo_input.deploy → gather_blocks(fa-to-wo)。 | 64个WO核按head分片：每核拥有一个head的8个query，即[8,512]；不是广播完整FA输出 |


例如L2生成的pool/table/IDs可供L3–7使用；L8对应L9–13；L14对应L15–19。这里“后继使用64个cache核”指各后继层本次部署的CACHE64，不是保留生成时CACHE8上的八份完整cache。

### 4.4 C2 reuse：复用最近 full 层的压缩数据和 IDs

入口：`models/dsv41/layers/l3_c2_reuse/deploy.py::deploy`。

| 当前层 | 压缩 cache 来源 | selected IDs 来源 |
| --- | --- | --- |
| L3–7 | L2 | L2 |
| L9–13 | L8 | L8 |
| L15–19 | L14 | L14 |

调用 `c2_reuse_fa/deploy.py::bind_attention`，经 `bind_fetch` 后调用同一个 `bind_chained`。复用的是 cache/IDs，不是 FA 输出：当前层仍以自己的 Q、window 重新计算 QK、softmax、PV。

#### C2 reuse：分核方案 A 到 B 的数据交接

> 本表按“源分核方案 A → 搬运规则/API → 目的分核方案 B”阅读。复制只改变布局；归约、量化和重选会改变数据，已单独标明。核号均为逻辑block，物理核仍取owners映射。

| 数据交接 | A：源核怎样分数据 | A → B：具体怎么复制或计算 | B：目的核得到什么 |
| --- | --- | --- | --- |
| 本层Q | 64核按head分片：源核h持有Q[:,h,:]，即[8,512] BF16 | 对query=t、head半组b，从源核32b+h取第t行1024 B，拼到目的核第h行；h=0..31。对该组五个目的核各执行同样的取数清单。window_cache.deploy → gather_blocks(cache-handoff)。 | 80核按query/head半组分组：每核[32,512]；组内五份相同，组间不同 |
| 新window KV | 32个编码核：源核4t+c产生token t的128维分片，每片128 B码字+8 B scale | 每个目的核从同一token的四个源核各取128 B码字和8 B scale，先把四份码字排在前512 B，再把四份scale排在后32 B，拼成完整544 B记录。80个FA核各收到全部8条新记录；随后按slots[t]从本核收件区复制到历史窗口槽。详见3.1后的“窗口 KV 搬运实例”。 | 80核各持相同新记录更新后的本层window副本；SWA五核各选25/26槽，hybrid仅组rank0选128槽 |
| 跨层pool接入 | 来源full层已发布外部pool与table；C1固定L20，C2取最近full | 当前独立layer部署通过incoming接收前驱字节并register_pool初始化本次外部pool；不应画成前驱8核直接向本层64核发送。随后由本层fetch按ID取回。 | 本次运行外部pool；实际消费分片由selected IDs和页表决定 |
| 页表 | Host部署输入table；不是FA计算生成的tensor | bind_fetch用block_blob初始化相同页表到80个FA核；这是启动前装载，不是设备运行期80核allgather。 | 80核有完整表副本；64个cache lane用它转换所选logical ID |
| selected IDs | 每query一个源header，默认共8源；L20新前端以roots描述符为准 | 对query t，复制同一个2052 B header（count+512个ID槽）到其两个五核组的10个成员。bind_fetch → gather_blocks(selected-to-fa)。 | 80核有本query的完整header；64个cache lane分别只使用本lane的128-ID片 |
| 压缩KV取回 | 外部pool按物理槽存320 B记录；不按64个消费核预先均分 | cache lane r=1..4取selected[(r−1)×128+j]，查页表得slot，复制pool+320×slot的320 B到本核fa_records+320×j。fetch_sparse_shard；每PE处理j=pe+4n。 | 64个cache核各持最多128条局部记录；同query的两个head半组取相同KV，因此存在两份对应记录副本 |
| 局部解码 | 各FA核已具有自己要读的window位置或cache记录 | 不再跨核搬运。核内四PE解码各自槽，写同核kv_block；block.sync后用于QK/PV。 | 原FA核内[128,512] BF16面板；不是转交另一组核 |
| FA合并 | 80核各有不同KV片的partial；同组对应相同32个head | merge每轮从五核各收四个真实head，每份4×512×4 B；仅组rank0接收。root四PE分别对一个head求五份之和；共八轮，转BF16。exchange::gather_rows。 | 16个root各有一个query、一个head半组的[32,512]结果；其余64核没有最终结果副本 |
| FA → WO | 16个root按query/head半组存fa_result，每root[32,512] BF16 | 目的block h对t=0..7，从roots[2t+h//32]取第h%32行1024 B，写入本核第t行。wo_input.deploy → gather_blocks(fa-to-wo)。 | 64个WO核按head分片：每核拥有一个head的8个query，即[8,512]；不是广播完整FA输出 |


复用不等于免去fetch，也不等于复用前一层attention输出；每层Q不同，所以仍需重新算QK和PV。

### 4.5 C1 full：L20 建立后续 C1 层使用的 cache

入口：[l20_c1_full/deploy.py](https://github.com/zhusy54/wse-kernel-lib/blob/00a2738c79ae81e86aed4782f4f254f74319b4da/models/dsv41/layers/l20_c1_full/deploy.py)。

本层运行 C1 compressor。最新基准中的索引前端经过 `layers/li_frontend/l20.py::deploy`，不能仅按旧 `c1_retrieval` 扫描路径讲解。

```text
c1_compressor.deploy
  → layers/li_frontend/l20.py::deploy
    → 前端投影与检索，发布selection与candidates
    → c1_retrieval.index_cache.bind_cache
    → c1_retrieval.attention.deploy_sparse
      → bind_attention → bind_fetch
      → sparse_attn.layer.bind_chained
```

L20 发布压缩 pool、页表，以及 selection/候选等后继接口。后续 C1 reindex/reuse 使用这些前驱数据。FA 消费的仍是 `[32,512]` BF16 Q、544 B window 记录和320 B cache 记录。

源码：[L20 前端衔接](https://github.com/zhusy54/wse-kernel-lib/blob/00a2738c79ae81e86aed4782f4f254f74319b4da/models/dsv41/layers/li_frontend/l20.py)。

#### C1 full：分核方案 A 到 B 的数据交接

> 本表按“源分核方案 A → 搬运规则/API → 目的分核方案 B”阅读。复制只改变布局；归约、量化和重选会改变数据，已单独标明。核号均为逻辑block，物理核仍取owners映射。

| 数据交接 | A：源核怎样分数据 | A → B：具体怎么复制或计算 | B：目的核得到什么 |
| --- | --- | --- | --- |
| 本层Q | 64核按head分片：源核h持有Q[:,h,:]，即[8,512] BF16 | 对query=t、head半组b，从源核32b+h取第t行1024 B，拼到目的核第h行；h=0..31。对该组五个目的核各执行同样的取数清单。window_cache.deploy → gather_blocks(cache-handoff)。 | 80核按query/head半组分组：每核[32,512]；组内五份相同，组间不同 |
| 新window KV | 32个编码核：源核4t+c产生token t的128维分片，每片128 B码字+8 B scale | 每个目的核从同一token的四个源核各取128 B码字和8 B scale，先把四份码字排在前512 B，再把四份scale排在后32 B，拼成完整544 B记录。80个FA核各收到全部8条新记录；随后按slots[t]从本核收件区复制到历史窗口槽。详见3.1后的“窗口 KV 搬运实例”。 | 80核各持相同新记录更新后的本层window副本；SWA五核各选25/26槽，hybrid仅组rank0选128槽 |
| 新压缩记录 | 8个写cache核：核c持每条latent的64维分片 | write_main_cache在每条目标记录中写本核32 B码字至偏移32c，8 B scale至偏移256+8c；八核写互不重叠的片，拼成一条320 B记录。 | 外部pool中的完整记录；不是8核互相广播，也不是每核存完整pool |
| 页表 | Host部署输入table；不是FA计算生成的tensor | bind_fetch用block_blob初始化相同页表到80个FA核；这是启动前装载，不是设备运行期80核allgather。 | 80核有完整表副本；64个cache lane用它转换所选logical ID |
| selected IDs | 每query一个源header，默认共8源；L20新前端以roots描述符为准 | 对query t，复制同一个2052 B header（count+512个ID槽）到其两个五核组的10个成员。bind_fetch → gather_blocks(selected-to-fa)。 | 80核有本query的完整header；64个cache lane分别只使用本lane的128-ID片 |
| 压缩KV取回 | 外部pool按物理槽存320 B记录；不按64个消费核预先均分 | cache lane r=1..4取selected[(r−1)×128+j]，查页表得slot，复制pool+320×slot的320 B到本核fa_records+320×j。fetch_sparse_shard；每PE处理j=pe+4n。 | 64个cache核各持最多128条局部记录；同query的两个head半组取相同KV，因此存在两份对应记录副本 |
| 局部解码 | 各FA核已具有自己要读的window位置或cache记录 | 不再跨核搬运。核内四PE解码各自槽，写同核kv_block；block.sync后用于QK/PV。 | 原FA核内[128,512] BF16面板；不是转交另一组核 |
| FA合并 | 80核各有不同KV片的partial；同组对应相同32个head | merge每轮从五核各收四个真实head，每份4×512×4 B；仅组rank0接收。root四PE分别对一个head求五份之和；共八轮，转BF16。exchange::gather_rows。 | 16个root各有一个query、一个head半组的[32,512]结果；其余64核没有最终结果副本 |
| FA → WO | 16个root按query/head半组存fa_result，每root[32,512] BF16 | 目的block h对t=0..7，从roots[2t+h//32]取第h%32行1024 B，写入本核第t行。wo_input.deploy → gather_blocks(fa-to-wo)。 | 64个WO核按head分片：每核拥有一个head的8个query，即[8,512]；不是广播完整FA输出 |


L20新前端的selection实际owner由运行期部署描述符决定；本文核对的是接口，不给出未从具体scene验证的固定生产核列表。它与FA消费者核集合是两回事，FA侧仍是80核，其中64核消费cache记录。

### 4.6 C1 reindex：KV 不换，重新选择位置

入口：`models/dsv41/layers/l24_c1_reindex/deploy.py::deploy`，用于 L24/L28/L32/L36。

```text
继承L20 pool/table和前驱候选/combined K
  → c1_reindex_qw.deploy：本层Q/W投影
  → c1_reindex_fa.deploy：重选IDs
  → attention.bind_fetch：按新IDs取回
  → sparse_attn.layer.bind_chained
```

变化发生在 selection：pool 中的记录沿用，但选中位置可以不同。新的 IDs 决定本次哪些320 B记录进入 `fa_records`。

#### C1 reindex：分核方案 A 到 B 的数据交接

> 本表按“源分核方案 A → 搬运规则/API → 目的分核方案 B”阅读。复制只改变布局；归约、量化和重选会改变数据，已单独标明。核号均为逻辑block，物理核仍取owners映射。

| 数据交接 | A：源核怎样分数据 | A → B：具体怎么复制或计算 | B：目的核得到什么 |
| --- | --- | --- | --- |
| 本层Q | 64核按head分片：源核h持有Q[:,h,:]，即[8,512] BF16 | 对query=t、head半组b，从源核32b+h取第t行1024 B，拼到目的核第h行；h=0..31。对该组五个目的核各执行同样的取数清单。window_cache.deploy → gather_blocks(cache-handoff)。 | 80核按query/head半组分组：每核[32,512]；组内五份相同，组间不同 |
| 新window KV | 32个编码核：源核4t+c产生token t的128维分片，每片128 B码字+8 B scale | 每个目的核从同一token的四个源核各取128 B码字和8 B scale，先把四份码字排在前512 B，再把四份scale排在后32 B，拼成完整544 B记录。80个FA核各收到全部8条新记录；随后按slots[t]从本核收件区复制到历史窗口槽。详见3.1后的“窗口 KV 搬运实例”。 | 80核各持相同新记录更新后的本层window副本；SWA五核各选25/26槽，hybrid仅组rank0选128槽 |
| 跨层pool接入 | 来源full层已发布外部pool与table；C1固定L20，C2取最近full | 当前独立layer部署通过incoming接收前驱字节并register_pool初始化本次外部pool；不应画成前驱8核直接向本层64核发送。随后由本层fetch按ID取回。 | 本次运行外部pool；实际消费分片由selected IDs和页表决定 |
| 重选接口 | 前驱候选/combined K和本层投影Q/W | reindex消费候选、计算新的selected IDs；这是计算产生新数据，不是把旧IDs换核复制。scan任务的具体输入分片需结合scan_role；下行明确其输出到FA的搬运。 | 本层新selection源header，随后按selected-to-fa复制 |
| 页表 | Host部署输入table；不是FA计算生成的tensor | bind_fetch用block_blob初始化相同页表到80个FA核；这是启动前装载，不是设备运行期80核allgather。 | 80核有完整表副本；64个cache lane用它转换所选logical ID |
| selected IDs | 每query一个源header，默认共8源；L20新前端以roots描述符为准 | 对query t，复制同一个2052 B header（count+512个ID槽）到其两个五核组的10个成员。bind_fetch → gather_blocks(selected-to-fa)。 | 80核有本query的完整header；64个cache lane分别只使用本lane的128-ID片 |
| 压缩KV取回 | 外部pool按物理槽存320 B记录；不按64个消费核预先均分 | cache lane r=1..4取selected[(r−1)×128+j]，查页表得slot，复制pool+320×slot的320 B到本核fa_records+320×j。fetch_sparse_shard；每PE处理j=pe+4n。 | 64个cache核各持最多128条局部记录；同query的两个head半组取相同KV，因此存在两份对应记录副本 |
| 局部解码 | 各FA核已具有自己要读的window位置或cache记录 | 不再跨核搬运。核内四PE解码各自槽，写同核kv_block；block.sync后用于QK/PV。 | 原FA核内[128,512] BF16面板；不是转交另一组核 |
| FA合并 | 80核各有不同KV片的partial；同组对应相同32个head | merge每轮从五核各收四个真实head，每份4×512×4 B；仅组rank0接收。root四PE分别对一个head求五份之和；共八轮，转BF16。exchange::gather_rows。 | 16个root各有一个query、一个head半组的[32,512]结果；其余64核没有最终结果副本 |
| FA → WO | 16个root按query/head半组存fa_result，每root[32,512] BF16 | 目的block h对t=0..7，从roots[2t+h//32]取第h%32行1024 B，写入本核第t行。wo_input.deploy → gather_blocks(fa-to-wo)。 | 64个WO核按head分片：每核拥有一个head的8个query，即[8,512]；不是广播完整FA输出 |


“重新索引”改变的是读取哪些记录，不改变原L20压缩pool的生产者。即使KV内容相同，本层Q和选择结果改变，FA也会产生新输出。

### 4.7 C1 reuse：沿用 cache 和最近一次 selection

入口：`models/dsv41/layers/l25_c1_reuse/deploy.py::deploy`。

压缩 cache 均来自 L20；selection 分别来自最近的 L20/L24/L28/L32/L36。例如 L25 消费 L20 cache 和 L24 IDs。

```text
前驱pool/table/IDs
  → c1_reuse_fa.bind_attention → bind_fetch
  → sparse_attn.layer.bind_chained
  → 当前层Q × 所选KV，重新执行attention
```

以上六类 layer 源码统一位于：[models/dsv41/layers](https://github.com/zhusy54/wse-kernel-lib/tree/00a2738c79ae81e86aed4782f4f254f74319b4da/models/dsv41/layers)。

#### C1 reuse：分核方案 A 到 B 的数据交接

> 本表按“源分核方案 A → 搬运规则/API → 目的分核方案 B”阅读。复制只改变布局；归约、量化和重选会改变数据，已单独标明。核号均为逻辑block，物理核仍取owners映射。

| 数据交接 | A：源核怎样分数据 | A → B：具体怎么复制或计算 | B：目的核得到什么 |
| --- | --- | --- | --- |
| 本层Q | 64核按head分片：源核h持有Q[:,h,:]，即[8,512] BF16 | 对query=t、head半组b，从源核32b+h取第t行1024 B，拼到目的核第h行；h=0..31。对该组五个目的核各执行同样的取数清单。window_cache.deploy → gather_blocks(cache-handoff)。 | 80核按query/head半组分组：每核[32,512]；组内五份相同，组间不同 |
| 新window KV | 32个编码核：源核4t+c产生token t的128维分片，每片128 B码字+8 B scale | 每个目的核从同一token的四个源核各取128 B码字和8 B scale，先把四份码字排在前512 B，再把四份scale排在后32 B，拼成完整544 B记录。80个FA核各收到全部8条新记录；随后按slots[t]从本核收件区复制到历史窗口槽。详见3.1后的“窗口 KV 搬运实例”。 | 80核各持相同新记录更新后的本层window副本；SWA五核各选25/26槽，hybrid仅组rank0选128槽 |
| 跨层pool接入 | 来源full层已发布外部pool与table；C1固定L20，C2取最近full | 当前独立layer部署通过incoming接收前驱字节并register_pool初始化本次外部pool；不应画成前驱8核直接向本层64核发送。随后由本层fetch按ID取回。 | 本次运行外部pool；实际消费分片由selected IDs和页表决定 |
| 页表 | Host部署输入table；不是FA计算生成的tensor | bind_fetch用block_blob初始化相同页表到80个FA核；这是启动前装载，不是设备运行期80核allgather。 | 80核有完整表副本；64个cache lane用它转换所选logical ID |
| selected IDs | 每query一个源header，默认共8源；L20新前端以roots描述符为准 | 对query t，复制同一个2052 B header（count+512个ID槽）到其两个五核组的10个成员。bind_fetch → gather_blocks(selected-to-fa)。 | 80核有本query的完整header；64个cache lane分别只使用本lane的128-ID片 |
| 压缩KV取回 | 外部pool按物理槽存320 B记录；不按64个消费核预先均分 | cache lane r=1..4取selected[(r−1)×128+j]，查页表得slot，复制pool+320×slot的320 B到本核fa_records+320×j。fetch_sparse_shard；每PE处理j=pe+4n。 | 64个cache核各持最多128条局部记录；同query的两个head半组取相同KV，因此存在两份对应记录副本 |
| 局部解码 | 各FA核已具有自己要读的window位置或cache记录 | 不再跨核搬运。核内四PE解码各自槽，写同核kv_block；block.sync后用于QK/PV。 | 原FA核内[128,512] BF16面板；不是转交另一组核 |
| FA合并 | 80核各有不同KV片的partial；同组对应相同32个head | merge每轮从五核各收四个真实head，每份4×512×4 B；仅组rank0接收。root四PE分别对一个head求五份之和；共八轮，转BF16。exchange::gather_rows。 | 16个root各有一个query、一个head半组的[32,512]结果；其余64核没有最终结果副本 |
| FA → WO | 16个root按query/head半组存fa_result，每root[32,512] BF16 | 目的block h对t=0..7，从roots[2t+h//32]取第h%32行1024 B，写入本核第t行。wo_input.deploy → gather_blocks(fa-to-wo)。 | 64个WO核按head分片：每核拥有一个head的8个query，即[8,512]；不是广播完整FA输出 |


以L25为例：L20的8个写cache核不是L25的cache计算核。L20写外部pool；L25的64个cache lane从pool取局部记录；L25的16个root输出attention；L25的64个WO输入核再读取这些root输出。四种角色不能合并为一个“KV用了多少核”。

## 5. 压缩 KV 的寻址与格式

### 5.1 320 B 记录不是标准 MXFP4 格式

每条512维记录包含：

| 部分 | 存储 | 字节 |
| --- | --- | ---: |
| 码字 | E2M1 FP4，两元素打包一字节 | 256 |
| scale | 每16元素一个BF16 scale，共32个 | 64 |
| 合计 | 一条记录 | 320 |

这是真实4-bit压缩存储，不是保留FP32数组的伪量化；但它也不应直接叫标准MXFP4。FA先解码到BF16，再做矩阵乘，没有直接用FP4做QK/PV。

压缩记录来自compressor产生的latent，`write_main_cache`完成记录编码和写入。Indexer选位置，不生成KV内容。这里解码出的同一个512维向量同时作为K和V使用。

### 5.2 logical ID、physical slot、local slot 是三个不同下标

```text
logical_id
  → physical_slot = 128 × table[logical_id / 128] + logical_id % 128
  → 外部地址 = pool + physical_slot × 320
  → fetch后本地地址 = fa_records + j × 320
```

例如 logical ID=130，table[1]=7，物理槽就是898。如果该记录是本lane第三个选中项，fetch后位于`fa_records+2×320`。直接读`pool+130×320`会错，除非页表碰巧恒等。

`fa_records`按selected顺序紧凑存放；`fa_lengths[1]`记录有效条数。它保存的还是量化记录。

| mode | compute如何读 | 常见使用位置 |
| --- | --- | --- |
| 0 | window + positions[j]×544 | 窗口lane；SWA全部五核 |
| 1 | cache pool + physical_position[j]×320 | 独立算子直接读取外部pool |
| 2 | fa_records + j×320 | 整层cache lane，数据已fetch |

mode与full/reindex/reuse无对应关系。同一个C1 reuse层内，rank0可以是mode0，其余四核是mode2。

源码：[记录写入](https://github.com/zhusy54/wse-kernel-lib/blob/00a2738c79ae81e86aed4782f4f254f74319b4da/models/dsv41/operators/c1_retrieval/index_cache.cpp)、[记录取回](https://github.com/zhusy54/wse-kernel-lib/blob/00a2738c79ae81e86aed4782f4f254f74319b4da/models/dsv41/operators/c1_retrieval/sparse_fetch.cpp)。

### 5.3 NVIDIA 与昇腾：KV Cache 加载对照的范围

本节比较 **DeepSeek-V4.1 的两条公开设备实现**，不将某个算子的实现选择当成整个平台的固定能力：

- NVIDIA：FlashMLA，固定提交 [`bfba1fdf`](https://github.com/deepseek-ai/FlashMLA/tree/bfba1fdfafc28fd9eb9b8e91319033976339940c)，SM100（Blackwell）64-head decode 路径。
- 昇腾：CANNBot-DSL，固定提交 [`0420e790`](https://github.com/hicann/cannbot-dsl/tree/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d)，Ascend 950 的 `mixed_quant_sparse_flash_mla`。

**两边的共同逻辑：整条量化记录搬入片上，再按偏移分别读取码字与 scale，转换成 BF16 后相乘。** “拆开”主要是指针或视图及寄存器加载，不是先将整池重排为两个独立数组。window 的可见位置和压缩 KV 的选取结果均由上游提供；此处讨论如何读取这些记录，不包括产生新 KV 或执行 TopK。

### 5.4 显存存储格式与接口：存什么，谁给出待读位置

以下按一条512维KV记录说明，先看存储格式与量化分组，再看接口如何提供待读位置。

| 项目 | NVIDIA FlashMLA | 昇腾 DSL |
| --- | --- | --- |
| window一条记录 | 512 B FP8 E4M3码字＋16 B UE8M0 scale＝**528 B** | 512 B FP8 E4M3码字＋32 B BF16 scale＝**544 B** |
| 压缩KV一条记录 | 256 B FP4 E2M1码字＋32 B E4M3 scale＝**288 B** | 256 B FP4 E2M1码字＋64 B BF16 scale＝**320 B** |
| window量化组 | 每32维一个scale，共16个；每个1 B | 每32维一个scale，共16个；每个2 B |
| 压缩量化组 | 每16维一个scale，共32个；每个1 B | 每16维一个scale，共32个；每个2 B |
| 位置输入与转换责任 | 调用方提供已映射好的**物理KV位置**，内核据此生成搬运坐标 | 调用方提供**逻辑KV位置＋KV页表**，设备侧转换为物理地址 |
| window池与索引接口 | `k_cache`、`indices` | `ori_kv`、`ori_sparse_indices` |
| 压缩池与索引接口 | `extra_k_cache`、`extra_indices_in_kvcache` | `cmp_kv`、`cmp_sparse_indices` |
| 页表接口 | 本路径保留的`block_table`参数被忽略；页表映射在调用前完成 | `ori_block_table`、`cmp_block_table`分别用于两池 |

UE8M0是8位无符号指数缩放格式；E4M3是8位浮点格式。两池均按物理页组织，每条记录都是512维共享KV，码字在前、scale紧随其后。FP4偶数维位于字节低4位，奇数维位于高4位。NVIDIA压缩池也支持FP8格式，此处展示FP4组合。

出处：[NVIDIA接口与记录格式](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/flash_mla/flash_mla_interface.py#L77-L118)、[昇腾输入约束](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/mixed_quant_sparse_flash_mla/README.md#L22-L39)。这里的block table是软件KV页表，不是硬件虚拟内存页表。

设逻辑位置为i，每页P条，寻址关系为：

```text
NVIDIA调用方：physical_index = block_table[i // P] × P + i % P
NVIDIA内核：  由physical_index和实际池行距生成TMA搬运坐标

昇腾设备侧： physical_page = block_table[i // P]
             byte_offset = physical_page × page_stride + (i % P) × record_bytes
```

`page_stride`是相邻物理页起点的字节距离，可包含页间填充。页表转换放在算子外或内，首先是接口边界选择，不能据此断言另一平台不能做相同事情。[NVIDIA索引转换参考](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/tests/quant.py#L197-L232)、[昇腾设备地址计算](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py#L1987-L2002)。昇腾还提供地址预计算模式；固定版本默认`off`，本节成对读取例子对应主循环寻址路径。[模式定义](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py#L217-L218)

### 5.5 从显存搬入：TMA gather4 与成对 DMA 的区别

NVIDIA用TMA（异步张量搬运机制）gather4，一次提交四个行坐标，收集四条量化记录到共享内存；码字和scale一并读取。64-head decode每块处理64条KV，循环每次推进4条。它会为无效索引生成无效坐标及mask。[实际搬运循环](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L508-L535)、[坐标与有效性处理](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L560-L589)。

昇腾GM（全局显存）到UB（向量单元片上缓冲区）使用DMA。**“成对读取”是一对完整KV记录，不是码字与scale这一对。** 例如，window要取第3条和第10条，下面地址是本文定义的示例：

```text
A = pool_base + 3 × 544
B = pool_base + 10 × 544

GM：[A的544 B记录] ……不需要的中间记录…… [B的544 B记录]
           │                                     │
           └──────── 带源间距的两块搬运 ───────────┘
                                  ↓
UB：                  [来自A的完整记录]
                      [来自B的完整记录]
```

描述为块数2、每块544 B、源块间空隙`B−A−544`；中间记录不搬。设备代码先排序地址并检查间距，允许时通过一个多源`mem_copy`描述两块搬运。它不意味着只有一次底层显存事务。两条源记录必须属于同一底层池，不能理解为任意独立buffer的通用gather。[多源搬运语义和限制](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/docs/zh/api/data-movement/mem-copy.md#L65-L75)

以下为保留关键语义的代码摘录，地址变量简化为A、B：

```python
mem_copy(
    dst_two_rows,
    (
        kv_bytes[A:A + row_bytes].view(1, row_bytes),
        kv_bytes[B:B + row_bytes].view(1, row_bytes),
    ),
)
```

间距不满足条件、尾部重复地址或要求保持原索引顺序时，主循环路径退回逐行搬运。排序时整条记录一起移动，不会将码字与scale错配。尾部可能重复读取最后一个有效位置，再由计算mask排除补齐行。[主循环实现](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py#L1990-L2048)

**片上行距不等于显存记录长度。** NVIDIA FP8共享内存行距为576 B，含528 B有效记录及填充；FP4为288 B。昇腾原始UB槽统一使用544 B行距，压缩路径只读取其中320 B有效载荷。[NVIDIA片上布局](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/sm100/decode/sparse/head64/config.h#L48-L62)、[昇腾UB行组织](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py#L1933-L1953)。

### 5.6 搬入后怎样分别读码字与scale：设备代码

两平台都是按记录内偏移访问，下表使用左闭右开字节范围：

| 路径 | 码字范围 | scale范围 | 第d维使用的scale |
| --- | --- | --- | --- |
| NVIDIA window | `[0,512)` | `[512,528)` | `d//32`，UE8M0 |
| NVIDIA cache | `[0,256)` | `[256,288)` | `d//16`，E4M3 |
| 昇腾 window | `[0,512)` | `[512,544)` | `d//32`，BF16 |
| 昇腾 cache | `[0,256)` | `[256,320)` | `d//16`，BF16 |

**NVIDIA：同一共享内存槽，传入两个不同起点。** 原始缓冲`raw`与`raw + F::QUANT_BYTES`分别作为码字、scale起点；后者不是新分配的scale数组。

```cpp
// 原码摘录：window QUANT_BYTES=512，FP4 cache QUANT_BYTES=256
const uint8_t *raw = rs.buf_idx == 0 ? raw_0 : raw_1;
dequant->run(
    raw,
    raw + F::QUANT_BYTES,
    rs.buf_idx == 0 ? dst_0 : dst_1,
    []{}
);
```

[调用源码，第645–651行](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L645-L651)。进入`run()`后分别加载scale和码字，以下为原码摘录：

```cpp
alignas(16) uint8_t scales_row[SCALE_LOAD_BYTES];
copy_bytes<SCALE_LOAD_BYTES>(
    scales_row, scales + scale_offset + local_row_idx * scale_row_step);
const uint8_t *raw_row =
    raw + raw_offset + local_row_idx * NUM_GROUPS * RAW_TOKEN_SMEM_STRIDE;
RawWord cur_data = *(const RawWord*)raw_row;
```

`raw_offset`和`scale_offset`包含线程分工对应的偏移。源码让scale字节留在寄存器中，再取本线程负责的scale。[加载源码](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/sm100/dequant_utils.cuh#L75-L88)

window的核心乘法，摘自原生转换分支：

```cpp
return __hmul2(
    fp8x2_to_bf16x2(data),
    ue8m0_to_bf16x2(scale_e8m0)
);
```

`__hmul2`对两个BF16值成对相乘；scale转换函数形成`(scale,scale)`。数据是FP8→BF16，scale是UE8M0→BF16。[转换函数](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/sm100/helpers.h#L79-L94)。压缩路径是FP4→BF16，E4M3 scale→BF16，再执行`__hmul2`。[压缩反量化源码](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/sm100/dequant_utils.cuh#L90-L102)

**昇腾：同一UB字节槽，建立BF16视图读取尾部scale。** `from_tensor`在这里描述已有存储，不分配第二份scale缓冲，也不将整个码字区转换为BF16。以下为原码摘录：

```python
scale_view = from_tensor(
    kv_fp8,
    layout=make_layout((_TILE_ROWS, _ROW_BF16)),
    dtype=dtypes.bfloat16,
    data_format="nd",
)
scale_a = rr.vreinterpret_lanes(
    rr.vload_broadcast(
        scale_view,
        _SCALE_BF16_OFF + i * row_bf16,
        mode="elem2datablock",
    ),
    dtypes.bfloat16,
)
```

window的`_SCALE_BF16_OFF=256`，单位为BF16元素，即512 B。另一组scale也被加载，经`vinterleave`整理成四个向量，分别配合四个128维数据块。[视图与scale读取](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py#L1665-L1697)。码字仍从原始字节槽读取，以下摘录省略中间FP32转换与BF16拼排：

```python
unpacked = rr.vload_unpack(kv_fp8, s, unpack_mode="b8_to_b16")
fp8 = rr.vreinterpret_lanes(unpacked, dtypes.float8_e4m3fn)
# 原码在此将FP8经FP32转换并整理为packed_bits
raw = rr.vreinterpret_lanes(packed_bits, dtypes.bfloat16)
svec = scale_vectors[j]
packed = rr.vmul(raw, svec, mask=m16)
self._v0_store(out, i, dst_j, packed, m16)
```

这里`raw`是BF16数值向量，`svec`是广播和排列后的BF16 scale向量，两者在寄存器中相乘。[完整window解码](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py#L1698-L1720)。压缩路径的scale起点为128个BF16元素，即256 B；FP4直接转BF16后与scale相乘。[压缩解码](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py#L1723-L1763)

### 5.7 搬运、反量化、交给矩阵单元：差别在哪

```text
NVIDIA：
显存完整量化记录
  → TMA gather4（只搬字节）
  → 共享内存原始记录槽
  → 线程分别加载码字和scale到寄存器
  → 转BF16、广播scale、BF16乘法
  → 写共享内存中的BF16矩阵计算布局
  → 矩阵单元QK / PV复用

昇腾：
GM完整量化记录
  → GM→UB DMA（只搬字节）
  → UB原始记录槽
  → 向量单元分别加载码字和scale到寄存器
  → 转BF16、广播scale、BF16乘法
  → 写UB中的BF16 NZ分块布局
  → UB→L1搬运（保持已准备好的布局）
  → Cube矩阵单元QK / PV复用
```

NZ是矩阵计算用的分块布局。NVIDIA解码线程等待原始记录就绪后写独立的BF16共享内存区域；昇腾先在UB完成解码和布局组织，再直接送入L1，不把BF16中间块写回GM。[NVIDIA反量化调度与同步](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/sm100/decode/sparse/head64/kernel.cuh#L626-L654)、[昇腾反量化与UB→L1交接](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py#L2050-L2085)。

| 对比维度 | 差别与解释 |
| --- | --- |
| 接口边界 | 物理索引由调用方准备，或逻辑索引在设备查页表；这是软件边界选择 |
| 存储契约 | 两边scale格式不同，记录字节数不同，影响显存流量；不是同一字节格式 |
| IO组织 | TMA gather4使用4个行坐标；昇腾此路径以两条带间距DMA或逐行读取组织 |
| 片上交接 | NVIDIA在共享内存中衔接原始记录与BF16块；昇腾UB解码后通过UB→L1交给Cube |
| 算子分块 | 所核对NVIDIA路径64条/块，昇腾128条/块；不是芯片固定粒度 |
| 共同逻辑 | 先搬整条记录，再按偏移分别读码字与scale，在寄存器相乘；两边均非搬运时自动反量化 |

比较性能时，应分别核算地址生成、搬运提交、有效记录字节数、反量化、布局转换及同步等待，不能将这些因素统称为芯片带宽差异。本节为源码对照，未执行两平台性能或精度实测。

### 5.8 从共享内存/UB到寄存器：拆分地址、加载宽度与指令

本节补足前面“按偏移读取”的内部操作。**类型视图不负责搬数据；真正取数发生在共享内存load或UB向量load。** 后面的格式解释、码字转换、scale广播、乘法是不同操作。以下地址公式是根据所列源码推导的讲解公式，不是新增源码API。

#### 5.8.1 NVIDIA：8个线程分一条记录，每线程加载自己的码字

一个反量化warpgroup有128个线程。源码每8线程组成一个小组，共16组；每组负责一条记录的一轮64维，然后沿512维执行8轮。在64条KV块中，每组依次处理4条记录。这里lane指小组内线程编号`t=0…7`，不是一个256 B向量寄存器中的元素位置。

```cpp
// 原码的分工与每线程加载类型
static constexpr int GROUP_SIZE = 8;
static constexpr int NUM_GROUPS = 128 / GROUP_SIZE;
static constexpr int ELEMS_PER_STEP = GROUP_SIZE * 8; // 64维
using RawWord = std::conditional_t<F::IS_FP4, uint32_t, uint64_t>;
```

[分工与类型定义，第27–47行](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/sm100/dequant_utils.cuh#L27-L47)。令`row`为当前处理的KV行、`j=0…7`为64维分块轮次：

| 内容 | 共享内存地址，基于原始记录槽 | 每线程每轮实际码字载荷 |
| --- | --- | --- |
| FP8码字 | `raw_base + row×行距 + j×64 + t×8` | 8 B，包含8个FP8值 |
| FP4码字 | `raw_base + row×行距 + j×32 + t×4` | 4 B，包含8个FP4值 |
| window scale区 | `raw_base + row×576 + 512` | 源码每线程先取该记录的16 B scale，随后选需要的项 |
| FP4 cache scale区 | `raw_base + row×288 + 256` | 源码每线程先取该记录的32 B scale，随后选需要的项 |

这里描述的是源码的线程访问与载荷，不把多线程重复访问简单相加为显存流量；它们读的是已在共享内存的scale。共享内存bank广播、编译器优化与实际指令拆分需要结合生成代码判断。源码加载如下：

```cpp
// scales指针已等于raw_base + 512（window）或+256（FP4）
copy_bytes<SCALE_LOAD_BYTES>(
    scales_row, scales + scale_offset + local_row_idx * scale_row_step);

// raw_row包含线程分工偏移，uint64_t或uint32_t读取码字
RawWord cur_data = *(const RawWord*)raw_row;
// 下一轮沿该KV行推进64维对应的字节数
cur_data = *(const RawWord*)(raw_row + (local_col_idx + 1) * RAW_BYTES_PER_STEP);
```

[构造地址与行距，第55–68行](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/sm100/dequant_utils.cuh#L55-L68)、[load代码，第75–88行](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/sm100/dequant_utils.cuh#L75-L88)。

**这不是“先读512 B，再在某个线程里切成8份”。** 线程分别计算地址，直接从共享内存取本线程负责的8个值。源码注释称FP8加载为`LDS.64`、FP4为`LDS.32`，即NVIDIA机器指令中的共享内存加载宽度；这些标记来自源码说明，本次没有拿生成的SASS反汇编验证。[源码加载宽度说明](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/sm100/dequant_utils.cuh#L27-L31)

对应PTX（NVIDIA虚拟指令集）的表达形式可以写成下面的示意；它不是本次编译得到的PTX：

```ptx
ld.shared.b64 data, [raw_addr];  // FP8：一个线程8 B
ld.shared.b32 data, [raw_addr];  // FP4：一个线程4 B
```

PTX与最终SASS机器指令不是同一层；精确指令数、scale加载是否合并、是否出现spill，须对指定CUDA版本与编译参数的二进制核对。[官方PTX说明与load指令](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-ld)

**scale怎样与线程的8个值对应？**

- window一轮64维只需要2个scale：线程0–3取第一个，线程4–7取第二个。索引为`2j + (t>=4)`。
- FP4一轮64维需要4个scale：每两个线程共享一个。索引为`4j + t//2`。源码用`__byte_perm`从32位字中抽出该scale字节并复制，再转成`(scale,scale)`的BF16对。

```text
window一轮64维：
线程0 线程1 线程2 线程3 | 线程4 线程5 线程6 线程7
  各8值，共32值用s0    |   各8值，共32值用s1

FP4一轮64维：
线程0、1用s0 | 线程2、3用s1 | 线程4、5用s2 | 线程6、7用s3
```

[scale选择与乘法，第88–102行](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/sm100/dequant_utils.cuh#L88-L102)。因此码字与scale的关联由地址公式及索引建立，并非DMA替它们匹配。

#### 5.8.2 NVIDIA：源码中确实出现的转换、重排、乘法汇编

以下是源码的内嵌PTX指令名，区别于上面的load示意：

| 功能 | 源码中的PTX/内建函数 |
| --- | --- |
| 两个FP8转两个BF16 | `cvt.rn.bf16x2.e4m3x2`，原生转换分支 |
| 两个FP4转两个BF16 | `cvt.rn.bf16x2.e2m1x2`，原生转换分支 |
| UE8M0 scale转BF16 | `cvt.rn.bf16x2.ue8m0x2` |
| 拆出FP4所在字节 | `mov.b32 {b0,b1,b2,b3}, packed`，后接每字节两元素转换 |
| 取出并复制scale字节 | CUDA `__byte_perm`；源码以PRMT描述该选择 |
| BF16对相乘 | `__hmul2`；回退内嵌PTX中显式为`mul.rn.bf16x2` |
| 写反量化结果到共享内存 | `st.weak.shared::cta.b128` |

`rn`是舍入到最近值，`x2`表示一对元素。是否使用直接FP8/FP4→BF16指令受编译器版本条件控制：源码在CUDA≥13.2时启用原生分支，旧工具链走FP16→FP32→BF16的精确中转，不能只展示原生分支就认定所有构建都用同一指令。

[条件与FP8转换，第37–118行](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/sm100/helpers.h#L37-L118)、[FP4转换，第119行起](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/sm100/helpers.h#L119)、[共享内存写出](https://github.com/deepseek-ai/FlashMLA/blob/bfba1fdfafc28fd9eb9b8e91319033976339940c/csrc/cuda_kernels/sm100/dequant_utils.cuh#L104-L110)。

#### 5.8.3 昇腾window：UB加载时展开，再选择寄存器中的元素

昇腾这里使用256 B矢量寄存器，可容纳128个BF16或64个FP32；它与GPU“一个线程取8个值”的分工单位不同。[寄存器宽度说明](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/docs/zh/guide/vector-registers.md#L3-L25)

原始UB槽行距为544 B。令`i`为槽内token行、`j=0…3`为128维块号，码字读取地址是：

```text
UB地址 = raw_base + i×544 + j×128
读取128 B码字，得到128个FP8值
```

对应原码：

```python
s = i * row_fp8 + src_j  # row_fp8=544，src_j=j*128
unpacked = rr.vload_unpack(kv_fp8, s, unpack_mode="b8_to_b16")
fp8 = rr.vreinterpret_lanes(unpacked, dtypes.float8_e4m3fn)
even = rr.vcast(fp8, dtypes.float32, mask=m8, reg_layout=rr.RegLayout.ZERO)
odd = rr.vcast(fp8, dtypes.float32, mask=m8, reg_layout=rr.RegLayout.TWO)
```

`vload_unpack`真正从UB取数，并在每个字节后插一个零，填满256 B寄存器；`vreinterpret_lanes`只改变寄存器的类型解释，不再次访问UB，也不完成数值转换。

```text
UB原码字： x0 x1 x2 x3 … x127
加载后字节：x0 0 x1 0 x2 0 x3 0 … x127 0
字节索引： 0  1 2  3 4  5 6  7 …
ZERO选4k位置：x0,x2,…,x126 → 64个FP32
TWO 选4k+2 ：x1,x3,…,x127 → 64个FP32
```

之后`vshr`、`vbitwise_or`取两路FP32的有效高16位，交错拼为128个BF16。有限FP8值能被BF16精确表示，这一步是转换与寄存器排布；接下来才乘scale。[设备代码，第1698–1720行](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py#L1698-L1720)、[加载补零规则](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/docs/zh/api/compute/vector/load/vload-unpack.md#L5-L36)、[vcast位置选择](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/docs/zh/api/compute/vector/reg_convert/vcast.md#L10-L48)。

**scale并非只加载一个值就直接乘128维。** window每条记录有16个scale，源码用两次`vload_broadcast(...,elem2datablock)`分别读取前8个、后8个：

```text
scale_a源地址：raw_base + i×544 + 512，读8个BF16，共16 B
scale_b源地址：raw_base + i×544 + 528，读8个BF16，共16 B
```

`elem2datablock`把每个源元素重复填满32 B块，即每个BF16先重复16次。再通过`vinterleave`自交错，形成四个128元素scale向量：第j个对应scale 4j…4j+3，每个重复32次，正好匹配128个码字值。

```text
第j个128维块：
数据：[v0 … v31 | v32 … v63 | v64 … v95 | v96 … v127]
scale：[ s0 ×32 |  s1 ×32  |  s2 ×32  |  s3 ×32   ]
                  → rr.vmul逐元素相乘
```

[设备scale加载与interleave，第1677–1697行](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py#L1677-L1697)、[广播模式文档](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/docs/zh/api/compute/vector/load/vload-broadcast.md#L28-L37)。

#### 5.8.4 昇腾FP4：一次读64个字节，恢复128个值

压缩记录在UB中仍占544 B行距，但有效载荷320 B。第p个128维块的地址及加载为：

```python
# p=0…3，每块64个打包字节，包含128个FP4值
src_p = p * 64
u = rr.vload_unpack(kv_fp8, src_p + i * 544,
                    unpack_mode=rr.UnpackMode.UNPACK4)
f4 = rr.vreinterpret_lanes(u, dtypes.fp4x2_e2m1)
vals = rr.vcast(f4, dtypes.bfloat16, mask=fm,
               reg_layout=rr.RegLayout.ZERO)
```

以上简化了原码变量名，保留原码运算。`UNPACK4`在每个源字节后补3个零；它展开的是字节位置，**不是已经把FP4转换成浮点值**。随后的FP4 `vcast`识别每字节两个码字，输出128个BF16值。

scale从`raw_base+i×544+256+p×16`读取8个BF16；`elem2datablock`让每个重复16次，正好对应8组×16维，不需要window路径的额外自交错步骤。之后`vmul(vals,scales)`得到128个BF16 KV值。[完整原码，第1742–1763行](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py#L1742-L1763)

#### 5.8.5 昇腾是否有对应汇编：当前证据到哪一层

| 操作 | 已核实的源码API/能力 | 本文确认范围 |
| --- | --- | --- |
| UB码字加载并展开 | `rr.vload_unpack`，`B8_TO_B16` / `UNPACK4` | API明确UB读取量及补零布局 |
| UB scale读取并广播 | `rr.vload_broadcast(...,elem2datablock)` | 文档对应ASC能力`asc_loadalign_brc_elem2datablock`，一次读8个源元素 |
| 寄存器类型解释 | `rr.vreinterpret_lanes` | 不等于一次内存load或数值转换 |
| 数值转换 | `rr.vcast` | FP8→FP32或FP4→BF16及位置选择 |
| 寄存器排列 | `rr.vinterleave`、`rr.vshr`、`rr.vbitwise_or` | 广播向量整理和BF16位模式拼排 |
| 乘法 | `rr.vmul` | BF16输入、输出；不据此推断乘法器内部实现 |
| BF16布局写出 | `rr.vstore_strided` | 写UB中的NZ17块；后续搬到L1 |

这些是DSL设备操作及文档给出的ASC接口对应关系，**尚未取得该kernel编译后的昇腾机器码反汇编**，不能把API名直接称作机器指令名，也不能给出未经验证的最终指令条数。[广播API与ASC对应](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/docs/zh/api/compute/vector/load/vload-broadcast.md#L28-L37)、[设备写出](https://github.com/hicann/cannbot-dsl/blob/0420e790a6a3c7ea09e3447c3994d7f9f05cf28d/samples/attention/mixed_quant_sparse_flash_mla/mixed_quant_sparse_flash_mla.py#L1765-L1777)。

#### 5.8.6 从memory拆分到mul的直接比较

| 比较点 | NVIDIA该kernel | 昇腾该kernel |
| --- | --- | --- |
| 谁把memory中的记录拆开 | 线程计算raw/scale指针，分别load | 同一UB缓冲上建立视图，向量load用不同偏移 |
| 码字一次取多少 | 每线程8个值：FP8读8 B、FP4读4 B；8线程合算64维 | FP8读128 B得128值；FP4读64 B得128值 |
| 加载后排列 | 线程自己的32/64位字，随后做成对转换 | 256 B向量寄存器，加载时插零展开，随后选择与拼排 |
| scale匹配 | 每线程选与自己8个值对应的scale，生成BF16对 | 一次读8个scale，硬件广播到块；window另做interleave |
| 乘法组织 | 每线程4次BF16对相乘，合计8值 | 一次逻辑向量操作处理128个BF16值 |
| 共同点 | 原始码字与scale都从片上内存加载到寄存器，mul不直接读取显存 | 同左 |
| 汇编证据 | 源码内嵌PTX可直接核查；load的最终SASS未实测 | 有DSL/ASC接口及布局语义；最终机器码未实测 |

以上“每线程”与“每次向量操作”属于不同执行粒度，不能直接比较指令条数就判断速度；应结合线程协作、寄存器使用、共享内存bank冲突/UB加载吞吐与流水重叠来分析。

## 6. 用一个五核组讲清楚 FA 怎么算

以hybrid路径的query0、head0–31为例，默认identity owners：

```text
相同Q[32,512]复制到五核
       │
       ├─ core 0，rank0：window的128条记录 ── partial0 ─┐
       ├─ core 6，rank1：selected的第0..127条 ─ partial1 ┤
       ├─ core12，rank2：selected的第128..255条─partial2 ├─ root core0
       ├─ core18，rank3：selected的第256..383条─partial3 ┤  fa_result[32,512]
       └─ core24，rank4：selected的第384..511条─partial4 ┘
          五核先共享softmax统计，再各算PV，最后求和
```

**core沿KV位置切分；每core内四PE沿head分工。** 每PE八个真实head，补到16行用于矩阵布局。

一个query还有head32–63的另一组五核。总计`8 query×2 head组×5核=80核`，120核中另外40核在此FA阶段直接返回，但参加Runtime阶段同步。

### 6.1 Q 补齐：数据shape和分配容量要区分

| 对象 | shape | 含义 |
| --- | --- | --- |
| fa_query | `[32,512]` BF16 | 上游交来的真实head |
| 计算Q面板 | `[64,512]` BF16 | 4PE×16行，每PE8行真实+8行padding |
| 部署预留query | `[128,512]` BF16 | 当前Python代码实际分配的容量 |

PE p复制真实head `8p..8p+7`到面板行`16p..16p+7`。计算只使用前64行；未找到后64行参与计算的用途。多留一倍是部署中的显式表达式`4*HEADS_PER_GROUP*HEAD_DIM*2`决定的，不是Runtime分配，也不能解释成硬件必须如此。其历史原因尚未核实。

### 6.2 每一步实际做什么

| 步骤 | 四PE核内行为 | 五核之间的行为 | 结果 |
| --- | --- | --- | --- |
| KV解码 | PE p处理槽p,p+4,…；FP8/FP4 → BF16，与 BF16 scale 相乘 → BF16 KV | 各核处理不同KV分片 | 每核kv_block `[128,512]` BF16；核内sync |
| QK | Q沿D=512分8个K64块累加 | 此时没有交换QK矩阵 | 每PEscore `[16,128]` FP32 |
| 缩放与mask | 乘1/sqrt(512)，无效KV加−∞ | 无 | 有效score |
| 求全局max | 每真实head求本核最大值 | 第一次gather，每核获得五份max并求m | 五核使用同一m |
| 求全局分母 | 计算exp(score−m)并求本核行和 | 第二次gather，五份行和相加 | D=全组exp sum+exp(sink−m) |
| PV | P=BF16(exp(score−m)/D)，再P×V | 各算本核KV的输出贡献 | 每核partial_o `[64,512]` FP32 |
| 合并 | root四PE每轮各处理一个head | 每轮gather四个真实head，八轮完成 | root `[32,512]` BF16 |

Shared A `[64,64]`描述一次四PE协同加载的tile；每PE完整Q `[16,512]`描述该PE持有的全部行。前者的64行来自4×16行，64列是512维中的一段，二者不矛盾。

QK逻辑形状：`[64,512] × [512,128] → [64,128]`。PV每PE每个输出块：`[16,128] × [128,64] → [16,64]`，输出维度共8块。

当前源码还包含一次丢弃结果的Shared TMATMUL warm-up。这属于模型执行相关的实现细节，不计入attention数学公式。

### 6.3 sink与数值顺序

sink是每head一个输入参数，仅进入softmax分母，相当于一个值为零的虚拟选项：

```text
m = 所有有效KV的score最大值
D = Σ所有KV exp(score−m) + exp(sink−m)
P = BF16(exp(score−m) / D)
partial_r = P_r × V_r
O = BF16(Σ五核 partial_r)
```

真实KV的权重和可以小于1，允许输出衰减。全mask时以sink为指数原点，真实KV贡献为零。sink是模型attention语义，不是FlashAttention必须包含的固定步骤。

每核独立构造相同的D，并非把五份sink累加。特别注意：这里先全局归一化，再把P舍入BF16，再PV；不是各核局部softmax/PV之后才按比例重标定输出。

源码：[sparse_attn_multi.hpp](https://github.com/zhusy54/wse-kernel-lib/blob/00a2738c79ae81e86aed4782f4f254f74319b4da/models/dsv41/operators/sparse_attn/sparse_attn_multi.hpp)。

## 7. FA 输出怎么接到 WO

root是各五核通信组的rank0，不是全芯片只有一个core0。16个组各有root，每root写一个query的32个head。

直接消费者是其他算子`wo_input`：

```text
16个FA root：每root [32,512] BF16，按query/head-half放置
  → fa-to-wo显式gather
64个逻辑block：每block拥有一个head的8个query，[8,512] BF16
  → pack_wo_head：每PE处理2个query，逆RoPE并MX32量化
  → collect_wo_heads：每8个head组成一组并allgather
codes [8,4096]，scales [8,128]
  → wo_projection：执行WO投影
```

该布局转换由`wo_input.deploy`编排，Runtime不会自动重排tensor。对于query=t、head=h，来源为`roots[2*t+h//32]`，root内的head行为`h%32`。

block是逻辑任务身份，core是物理执行核：`core=owners[block]`。默认二者编号相同，重映射时可以不同。FA和WO对block承载的数据含义不同，靠明确的搬运接口转换。

源码：[wo_input/deploy.py](https://github.com/zhusy54/wse-kernel-lib/blob/00a2738c79ae81e86aed4782f4f254f74319b4da/models/dsv41/operators/wo_input/deploy.py)、[wo_input/kernel.cpp](https://github.com/zhusy54/wse-kernel-lib/blob/00a2738c79ae81e86aed4782f4f254f74319b4da/models/dsv41/operators/wo_input/kernel.cpp)。

## 8. Runtime 怎样保证任务顺序

应用负责准备regions、initializers、tasks和ELF导出；Runtime装载和绑定入口；Platform执行Core/PE指令并承载内存。设备入口统一为`void kernel(const SocKernelContext*)`，context携带参数指针和block/thread身份。

当前Runtime顺序可直接概括成：

```cpp
for (每个任务序列项) {
    for (归属本核的每个block) {
        dispatch();
        complete_task();
    }
    global_barrier(epoch);
}
```

| 同步种类 | API / 责任方 | 保障什么 |
| --- | --- | --- |
| 本block完成检查 | Runtime `complete_task` | worker已确认命令，参与PE已完成调用 |
| 阶段同步 | Runtime `global_barrier` | 所有核完成本任务序列项后，才进入下一项 |
| 核内同步 | 算子 `group.block.sync()` | 本核PE完成解码/写入后再共同读取 |
| 五核通信 | 算子 `exchange::gather_rows()` | 交换统计或partial数据 |

全核barrier发生在每个`launch_plan.tasks`序列项结束后，不是每个block后都做一次。各核发布arrived epoch并等待所有核到达；空闲核也参加。它不搬运tensor、不做softmax或归约。

当前功能模型访存同步完成并全局可见；不能将此扩大解释成真机弱内存/cache屏障已经验证。

本地源码：[scheduler.cpp](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/runtime/serial_spmd/device/scheduler/scheduler.cpp)、[scheduler_completion.cpp](/Users/blacktraker/Programming/gitproj/DV4/pto-wse-sim/runtime/serial_spmd/device/scheduler/scheduler_completion.cpp)。

## 9. 串讲收尾：实现边界与验证边界

讲清楚实现时，可以让听众沿三件事复述：

1. 当前层的Q/window是谁生成的，压缩cache/IDs来自哪一层。
2. 相同Q复制到五核，KV分五片；五核共享softmax统计，然后各算PV，root求和。
3. fa_result交给wo_input显式重分布，随后逆RoPE、量化并进入WO。

已有评论记录了短历史L25和synthetic运行通过，也明确保留另一组长历史L25 expert超差未关闭的问题。不能用代码链路讲通或synthetic通过替代全部正式数据精度签收；本文未重新运行这些测试。

验证来源：[PR指定评论](https://github.com/zhusy54/wse-kernel-lib/pull/16#issuecomment-7258561418)。
