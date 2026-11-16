---
title: Agent Lightning v1.0：Harnessed Agentic RL 的问题与设计
type: note
permalink: my-kb/人工智能/rl-for-llm/agentic-rl/agent-lightning-v1.0-harnessed-agentic-rl-的问题与设计
tags:
- Agentic-RL
- Agent-Lightning
- Harness
- verl
- Slime
- GRPO
created: 2026-11-14
source: 用户整理的 AGL.pdf；Agent Lightning 两代论文；框架官方仓库与本地源码
---

# Agent Lightning v1.0：Harnessed Agentic RL 的问题与设计

**Agent Lightning v1.0 的重点，是让已有 Agent 在原有 Harness 中执行，同时把真实模型调用转换成统计含义明确、token 对齐的 RL 训练数据。** 它既要解决外部 Agent 的接入、调度与观测，也要处理上下文重构、轨迹分段带来的训练正确性与效率问题。[R1]

本文以 v1.0 技术报告与已精读的本地实现为主。涉及其他框架的具体实现差异时区分“论文比较时的版本”和“框架整体定位”，不把某个版本的选择当作永久限制。

## 工作流、部件关系与数据流向

以下直接引用本人整理的图，不再逐步复述其工作流。图对应 AGL 基于 verl 的训练实现。

![[图片和附件/Agent Lightning v1.0/AGL-工作流与数据流.png]]

原始 PDF：[[图片和附件/Agent Lightning v1.0/AGL-工作流与数据流.pdf|AGL 工作流与数据流原图]]。

## 一、什么是 Harnessed Agentic RL

### 1. 定义：让部署时的 Harness 直接参与训练

Harness 是运行 Agent 的软件层，负责组织上下文、管理工具与环境交互、解析模型响应、控制循环，以及可能的上下文压缩和子 Agent 调度。LLM 是其中负责生成决策或响应的策略模型，不能与整个 Harness 等同。[R1, §1–2]

**Harnessed agentic RL 指：在部署时使用的 Agent Harness 中采集交互和反馈，并以这些实际交互来训练其中的模型；环境交互循环由 Harness 掌握，而不是迁入训练引擎重新实现。** 在这个范式里，训练主要更新 LLM 的参数，Harness 的程序逻辑并不因此自动变成可学习参数。[R1]

例如，现有 Agent 已经会压缩历史、调用计算器和启动子 Agent。训练时保留这些行为，由代理端点捕获模型调用，再将记录交给 RL 后端，能让模型学习适应该 Harness 的提示构造、工具协议和执行语义。[R1]

“沿用部署 Harness”不表示可以跳过接入工作：仍需配置模型端点、任务入口、奖励与环境依赖；关键是无需把整套交互循环搬进训练框架。[R1, §3；R3]

### 2. 和传统 Agentic RL 的关键区别

这里的“传统”沿用 v1.0 论文的对照口径：交互循环由训练引擎直接组织、历史近似按 token 追加的常见实现；不是说所有历史 Agentic RL 系统都只有这一种结构。[R1, §2]

| 维度             | 传统的训练引擎内交互                  | Harnessed Agentic RL          |
| -------------- | --------------------------- | ----------------------------- |
| 谁推进工具和环境交互     | 训练引擎内的 rollout / agent loop | 外部真实 Harness                  |
| 谁构造下一轮上下文      | 训练引擎直接维护                    | Harness 根据自己的规则构造             |
| 训练侧直接观察到什么     | 往往可直接掌握交互历史与 token 拼接       | 主要观察模型端点上的请求和响应，工具与内部状态还需额外观测 |
| 相邻轮次的 token 历史 | 常按已有历史追加新动作与观测              | 可能因模板、重分词、压缩和分支而不连续           |
| 一次完整任务与训练样本    | 线性情形下容易组织成一条训练序列            | 一次任务执行可能形成多个训练样本              |
| 接入已有复杂 Agent   | 通常要向训练侧接口适配交互逻辑             | 尽量保留 Harness，通过端点和记录协议接入      |

**本质差异是控制权和可观测边界，而不是“有工具 / 没工具”，也不是“单 Agent / 多 Agent”。** 两者都可以使用工具、包含多轮交互，也都能按 POMDP 建模；Harnessed 场景的潜在执行状态包含 Harness 状态与环境状态，模型只能看到 Harness 构造的当前 prompt。[R1, §2]

用符号概括：

$$
s_t=(s_t^{\mathrm{harness}},s_t^{\mathrm{env}}),\qquad
p_t=\operatorname{Tok}(\operatorname{Template}(\operatorname{Context}_H(s_t^{\mathrm{harness}}))).
$$

训练侧捕获的是每次调用实际使用的 $(p_t,a_t)$，其中 $a_t\sim\pi_\theta(\cdot\mid p_t)$；不能因为这些调用属于同一个 rollout，就假设它们必然拼成一条追加式 token 历史。[R1, 式 2–6]

## 二、Agent Lightning v1.0 与原版的区别与改进

### 1. 延续的主线：训练与 Agent 执行解耦

原版《Agent Lightning: Train ANY AI Agents with Reinforcement Learning》（2025）已经提出 **Training-Agent Disaggregation**：把 Agent 执行与训练拆开，通过统一数据接口收集调用、上下文和奖励，再交给训练侧优化。旧版已经具有独立执行、模型端点和可观测性设计，把“训练与 Agent 解耦”并非 v1.0 首次提出的概念。[R2, §3]

原版还提出 **LightningRL**：把一次 LLM 调用视为高层动作，将完整执行拆成 transition，再将 episode 的回报分配给调用、交由 token 级 RL 算法训练。其基础实现给同一 episode 的各动作分配相同最终回报，不代表已经实现了精细的因果信用分配。[R2, §3.3]

### 2. v1.0 的重点：把 Harness 带来的训练问题讲清楚、落实到实现

| 方面     | 原版论文的重点                                       | v1.0 的重点与改进                                                 |
| ------ | --------------------------------------------- | ----------------------------------------------------------- |
| 问题定位   | 任意 Agent 如何接入 RL；执行与训练解耦                      | 真实部署 Harness 参与训练后，轨迹构造与统计含义如何保持正确                          |
| 建模视角   | 统一调用 / transition 接口与 LightningRL             | 明确 Harness 状态、环境状态及模型观测边界，系统讨论 Harnessed Agentic RL         |
| 训练样本   | 强调按调用拆分 transition，复用单轮 RL 方法                 | 在忠实保留 token 的前提下尽量合并，合并失败则分段                                |
| 优势与损失  | 从 episode 回报向调用和 token 分配训练信号                 | 显式按 rollout 计算优势和归一化，避免分段数量悄悄改变统计权重                         |
| 系统组织   | Lightning Server / Client、Agent runtime 和轨迹采集 | 重构为 API Gateway、Rollout Controller、Customized Trainer，职责更集中 |
| 执行与调度  | Agent runtime 的并发执行与服务通信                      | 声明式 rollout、reconciliation、Kubernetes Job / 本地进程执行          |
| 效率与可靠性 | 打通通用训练与运行时能力                                  | 同机异步采集调度、请求重试处理、事件观测和训练样本去重                                 |
| 实验覆盖   | Text-to-SQL、RAG、数学工具使用                        | 搜索、通用指令任务、代码 Agent，进一步提供可复现训练流程                             |

依据：[R1, §2–5、附录 A]；[R2, §3–4]。这里比较的是两篇论文及对应架构主张，不把整个 v0.x 历史压缩成一个固定实现；部分能力可能已在中间版本演进。官方仓库也明确 v1.0 是一次完整重构，旧接口不能默认直接兼容新架构。[R3]

v1.0 的重要价值是将“能从 Agent 收集数据”推进到“清楚地定义数据进入优化器时应保留哪些不变量”。它仍然复用既有 RL 算法与训练后端，并不是重新发明一套替代 PPO / GRPO 的通用算法。[R1；R3]

## 三、与 verl、Slime 的区别与联系

### 1. 先区分框架层次

| 系统                   | 主要定位                                                                      | 与 AGL 的关系                                 |
| -------------------- | ------------------------------------------------------------------------- | ----------------------------------------- |
| Agent Lightning v1.0 | 连接真实 Harness 执行与 RL 训练，管理 rollout 生命周期、记录及样本适配                            | 本文讨论的 Agent 接入与训练适配系统                     |
| verl                 | 通用 LLM 强化学习训练框架，组织算法、分布式训练和推理组件                                           | AGL 当前 Customized Trainer 基于它实现，直接复用其训练能力 |
| verl Uni-Agent       | verl 生态中用于构建、运行、训练 Agent 的系统，包含外部 Harness 的代理式接入                          | 和 AGL 的部分目标重叠，是更贴近本问题的比较对象                |
| Slime                | 面向 LLM 后训练与 RL 扩展的框架，以 Megatron 训练和 SGLang rollout 等能力为基础，并支持自定义 Agent 采样 | 属于另一套训练与采样体系，部分 Harness 接入和统计设计与 AGL 可比较  |

依据：[R1, §3、§5、附录 A]；[R4–R6]。

因此，**“AGL 还是 verl”不是在同一层二选一：使用当前 AGL，通常已经在使用 verl。** AGL 里的 RolloutAdapter、优势计算与损失适配将外部 Agent 数据接入训练侧；真正的模型前向、反向传播、优化器和分布式 worker 仍依赖后端。[R1；R7]

Slime 与 AGL 也不能简单理解为“一个训练模型，一个只做调度”：两者都涉及采样与训练，只是组织边界、后端基础和接入方式不同。AGL 把真实 Harness 的接入与执行管理作为显著设计重点。**AGL 当前基于 verl，不意味着已经实现可直接切换的 Slime 后端。**[R3–R6]

### 2. 共享方向：代理式接入外部 Harness

AGL v1.0 论文指出，verl Uni-Agent、Slime 的相关版本等也采用了通过 LLM 端点连接外部 Harness 的方向。因此，“其他框架都必须重写 Agent loop”已经不是准确的概括。真正需要比较的是：模型调用如何记录、是否改变原始 prompt、怎样构造训练样本，以及怎样处理 rollout 的统计权重。[R1, §2、§5；R5–R6]

下面是 **AGL v1.0 论文所考察实现的历史对比**，不是对这些项目截至 2026-11-14 所有模式的统一断言。论文引用 Uni-Agent 与 Slime 仓库的访问日期为 2026-07-29，相关工作还具体提及 Slime v0.3.0。[R1]

| 设计问题           | AGL v1.0                           | 论文中的 verl Uni-Agent                | 论文中的 Slime                        |
| -------------- | ---------------------------------- | ---------------------------------- | --------------------------------- |
| token 历史不连续    | 不强行替换历史 token，仅在实际 token 精确前缀成立时合并 | 使用代理侧请求缓冲，对文本匹配的历史进行 token 复用 / 替换 | 不采用上述历史 token 替换                  |
| 组内优势统计单位       | rollout                            | rollout                            | sample                            |
| rollout 级损失归一化 | 明确采用并在训练适配中实现                      | 本表不概括其全部可选配置                       | 已实现 rollout-level token-mean 这一做法 |
| Agent 执行基础设施   | 标准 Kubernetes Job，也支持本地进程          | 论文举例涉及托管 sandbox                   | 论文举例涉及 E2B                        |

两点需要谨慎理解：

- **token 复用本身不一定错误。** 如果推理前就确定并真实使用了复用后的 token，训练再用相同 token，不存在“事后改写采样条件”的问题。论文警惕的是：响应实际在原 prompt 下采样，却在训练构造时将历史替换成另一个 prompt，造成条件错配。判断必须落到实际请求及具体实现。[R1, §2.1]
- **某个示例采用商业 sandbox，不等于框架只能使用它。** 自托管执行、sandbox 适配、优势和 loss 选项都随版本变化；需要选型时应回到当前源码和配置逐项验证。[R1；R5–R6]

AGL 也并非声称所有方案都是自己首创：v1.0 论文明确讨论并采用了 Slime 中已有的 rollout-level token-mean 归一化思想，体现的是对既有训练设计的组合与取舍。[R1, §2.3]

## 四、核心问题与对应解决方案

### 1. token 不连续：真实调用怎样转换成训练序列

**问题。** 文本历史看起来连续，不保证 token 历史连续。常见原因有三类：

1. **Chat template 非组合性**：重新渲染完整消息时，边界、换行或特殊标记可能变化。
2. **解码后重分词漂移**：相同文本重新编码不一定恢复模型原本采样的 token IDs。
3. **推理时输出变换**：工具调用和结构化输出处理可能解析、修复、规范化后重建文本，下一轮看到的内容已经变化。

此外，上下文摘要和子 Agent 分支还会主动改变历史结构。[R1, §2.1]

**方案：记录原始 token，按精确前缀尽力合并。** 设调用 $i$ 的实际输入为 $p_i$，实际生成是 $a_i$，只有满足

$$
p_imathbin{|}a_ipreceq p_{i+1}
$$

时，才将后续调用接入已有训练序列；否则关闭当前序列并开始新段。合并后，工具观测等上下文不贡献对应的 policy loss，模型生成 token 才通过 response mask 参与优化。[R1, §2.1、附录 A；R7]

**取舍。** 相比每次调用独立训练，能减少部分重复前缀计算；相比强行拼接，不改写真实采样条件；相比树结构训练，不要求复杂的分支 attention 与训练后端支持。代价是不能保证高合并率，仍可能重复计算上下文。**前缀不匹配本身不等于样本不可训练。**[R1]

TITO 与 token / logprob 对齐基础见 [[Agentic RL：Tokenizer 与 TITO 的核心原理]]。

### 2. 样本数变化：GRPO 的 baseline 应该按什么算

**问题。** 同一题的不同 rollout 可能分别拆成 3 条和 1 条训练样本。如果复制最终 reward 后按训练行统计 baseline，拆得更多的 rollout 就被重复计数。[R1, §2.2]

例如，同题有两个 rollout：

| rollout | 最终 reward | 分成的样本数 |
| ------- | --------- | ------ |
| A       | 1         | 3      |
| B       | 0         | 1      |

按 rollout 求平均是 $(1+0)/2=0.5$；按 sample 求平均却变成 $(1+1+1+0)/4=0.75$。只是训练序列的组织方式变了，整组的比较基准就跟着变了。[R1]

**方案：先按 rollout 计算，再广播到所属训练样本和 token。** 为同题的 rollout 保留组标识，为每次完整执行保留 rollout ID；按完整尝试的 reward 计算 baseline / advantage，再映射到训练行。GRPO 是否再做标准差归一化以配置为准。[R1；R7]

**边界。** 这解决了统计单位被分段数量干扰的问题；同一 rollout 内每个子步骤究竟应获得多少信用，仍可进一步研究。不能把它理解成已经解决复杂多 Agent 的精细信用分配。[R1]

### 3. 损失归一化：怎样避免多分段或长轨迹自动占更大权重

**问题。** rollout 的优势计算正确，不代表最终梯度权重也正确。对所有 sequence 均值再平均时，分段多的 rollout 通常占比更大；对整个 batch 所有 token 取均值时，长 rollout 的总权重更高。[R1, §2.3]

**方案：rollout-level token-mean。** 先在一个 rollout 内合并统计所有参与 policy loss 的 response token，再对 rollout 平均。论文目标可写为：

$$
L=\frac{1}{R}\sum_{\rho=1}^{R}\frac{\displaystyle\sum_{j=1}^{N_\rho}\sum_{t=1}^{L_{
\rho,j}}\ell_{\rho,j,t}}{\displaystyle\sum_{j=1}^{N_\rho}L_{\rho,j}}.
$$

其中 $R$ 为 rollout 数，$N_\rho$ 为该 rollout 的训练段数，$L_{\rho,j}$ 为该段参与损失的 response token 数；$\ell$ 表示相应 token 的策略损失。它使每个 rollout 的总归一化权重一致，减少样本拆分数量和响应长度对 rollout 总权重的影响。[R1, 式 16]

**注意它与 rollout-level advantage 是两个独立选择。** 前者决定损失怎样汇总，后者决定回报比较与优势估计的统计单位。本地默认配置分别启用 `algorithm.enable_rollout_level_advantage: true` 与 `policy_loss.loss_mode: per_rollout_mean`；具体分布式缩放、裁剪和有效 batch 要按实际代码核对，不能只凭公式宣称所有配置完全等价。[R7]

### 4. 动态训练 batch：物理训练行不能丢失统计身份

**问题。** 执行前知道题目数和 rollout 数，并不能提前知道训练行数、长度与 token 负载，而训练 GPU 及并行规模通常固定。把序列展平成 tensor batch 时，还可能丢失 rollout 和题组边界。[R1, §2.4]

**设计要求与实现对应。** 保留 `rollout_id` 与 prompt-group ID，将物理训练行与统计单位分开，再对接 verl 的 batch 组织、优势计算和 loss 归一化。论文还要求同一 rollout 的片段应进入同一次 optimizer update，以避免不同片段被放到不同更新版本下处理。[R1；R7]

这一节给出的是应保持的边界与调度约束，并不意味着动态 batch 的全部问题已经自动解决。具体运行仍需检查行裁剪、mini-batch 划分、padding、负载均衡以及保留了哪些 token。样本拆分数不能直接当作独立 RL 尝试数。[R1；R7]

### 5. 外部 Agent 的执行与故障：生命周期需要独立管理

**问题。** Agent 执行可以远离训练进程，持续多次 API 请求，并发生独立的进程失败、超时或网络错误。单次模型请求状态不足以表示一次完整任务的生命周期。[R1, §3]

**方案。** 以声明式 rollout 保存任务输入、配置、状态和事件；API Gateway 作为生命周期状态来源，Controller 通过 reconciliation 将记录与实际进程或 Kubernetes Job 对齐。Kubernetes 通过 watch 加周期 list 恢复遗漏，本地模式通过进程句柄轮询；网络恢复后重试状态同步。[R1, §3、附录 A]

这是尽力实现的最终一致性，而不是跨 Gateway、进程和 Kubernetes 的强事务。图中的状态记录、执行器和调用事件应按这个边界理解。[R1, 附录 A.2]

### 6. 长短 rollout 与有限 GPU：减少等最慢任务的浪费

**问题。** 完全同步训练要等整批最慢 rollout；把采样和更新永久分到独立 GPU 池，则需要更多资源，并增加两套队列的协调成本。[R1, §3.1]

**方案：collocated async。** 采样与更新分时复用同一 GPU 池。收集到足够完成数据后开始切换：Gateway 暂停放行新推理，等待在途请求结束，进行训练更新，再恢复推理。尚未完成的 Harness 执行可以跨阶段继续，外部 Agent 不需要自己处理阶段切换。[R1]

这里“异步”指不必等待整批完整 rollout 全部结束；不表示同一组 GPU 同时无限制地做推理和更新，也不表示自动消除了策略版本滞后。本地 `agentlightning.async_rollout.enabled` 默认仍为 `false`，框架具备能力与当前实验启用能力需要分开。[R1；R7]

### 7. 重试与静默失败：让训练数据可追踪

**问题。** 控制请求失败后重试可能重复创建任务；模型请求重试又可能产生不同响应。程序正常退出也不代表答案正确，只有聚合 reward 很难定位问题。[R1, §3.2、§3.4]

**方案。** rollout API 采用幂等设计；例如预先分配 ID，让重复创建返回既有对象。LLM 生成重试不应伪装成相同响应，训练样本构造时按规则对相同 prompt 的模型事件去重、保留最后一次。以 rollout ID 关联请求、reward、自定义事件和执行日志，支持逐条检查。[R1；R7]

去重是明确的数据选择规则，不代表重复调用从未执行；同 prompt 重复出现是否真属于重试，也需要结合具体 Harness 语义核对。观测机制能帮助发现 reward hacking、工具失败和异常行为，但不会替代正确的奖励设计或独立评测。[R1]

## 五、如何理解这套设计的价值与边界

AGL v1.0 将两类问题一起处理：

- **执行侧解耦**：让真实 Harness 独立运行，协调任务、进程 / Job、模型端点与事件。
- **训练侧保真**：保留真实 token 与采样条件；区分题目、rollout、模型调用和训练行；在优势与损失中维持 rollout 的统计含义。

其折中是清晰、轻量、可检查，同时接受部分前缀重复计算，并依赖训练后端处理分布式优化。它不是自动修复任意工具错误、自动解决信用分配或保证 RL 一定提升的方案；这些仍取决于数据、奖励、模型能力和实验设计。[R1；R7]

阅读其他框架时可以沿用四个问题：**谁拥有交互循环？训练记录是否忠实于实际采样？统计单位是什么？执行和训练资源怎样协调？** 这样比较 verl、Uni-Agent、Slime 时，就能对应到实际设计选择，而不是只比较组件名称。

## Observations

- [fact] Harnessed Agentic RL 的交互循环由部署 Harness 持有，训练侧主要通过模型端点观察实际调用。
- [fact] 原版 Agent Lightning 已提出训练与 Agent 执行解耦，v1.0 在此基础上重构系统并明确 Harness 带来的 token 与统计问题。
- [fact] 当前 AGL Customized Trainer 基于 verl；AGL、verl 及其 Uni-Agent 接入系统不处于完全相同的抽象层。
- [fact] v1.0 按实际 token 精确前缀尽力合并，失败则分段，不应通过事后改写 prompt 来制造连续历史。
- [insight] 一个 rollout 可形成多个训练行；训练行数变化不应自动改变它在组内优势和损失中的统计地位。
- [insight] rollout-level advantage 与 rollout-level loss normalization 解决不同问题，应分别核对配置和实现。
- [decision] 本笔记用个人整理图承载工作流，用论文和源码解释设计问题；框架版本差异必须注明比较范围。

## Relations

- relates_to [[Agentic RL：Tokenizer 与 TITO 的核心原理]]
- relates_to [[Hook 机制：从扩展点到 AGL Rollout 与 Agent 运行时控制]]

## 参考资料与核对范围

- **[R1] Agent Lightning v1.0: Towards Harnessed Agentic RL**，2026，arXiv:2608.17528。重点：§2.1–2.4 的 token、优势、loss 和 batch 问题；§3 的系统设计；§5 与附录 A。论文地址：`https://arxiv.org/abs/2608.17528`。已阅读全文对应的本地 PDF：`/Users/jiajieyin/Agentero/papers/LLM/LLM agent/2608.17528/2608.17528.pdf`。
- **[R2] Agent Lightning: Train ANY AI Agents with Reinforcement Learning**，2025，arXiv:2508.03680。重点：§3.1 统一数据接口、§3.3 LightningRL、§3.4 Training-Agent Disaggregation。论文地址：`https://arxiv.org/abs/2508.03680`；本地 PDF：`/Users/jiajieyin/Agentero/papers/LLM/LLM agent/2508.03680/2508.03680.pdf`。
- **[R3] Agent Lightning 官方仓库**：`https://github.com/microsoft/agent-lightning`。核对 v1.0 重构声明、三组件定位与旧版分支说明。
- **[R4] verl 官方仓库与文档**：`https://github.com/verl-project/verl`；`https://verl.readthedocs.io/en/latest/`。核对训练框架定位与后端能力。
- **[R5] Uni-Agent 官方仓库**：`https://github.com/verl-project/uni-agent`。核对 Agent 构建 / 运行 / 训练定位及代理式接入。
- **[R6] Slime 官方仓库**：`https://github.com/THUDM/slime`。核对后训练框架定位、Megatron / SGLang 基础和 Agent rollout 接入。
- **[R7] 已精读的 AGL 本地源码**：`/Users/jiajieyin/技术笔记/agent-lightning/`，2026-11-14 核对，HEAD：`d381995396274039f2bb1cbe5ff42ac8067f4e47`。重点文件为 `agentlightning/verl/rollout_adapter.py`、`rollout_level_advantage.py`、`per_rollout_loss.py`、`trainer.py`、`config.yaml`，以及 `server/routes/rollouts.py`、`server/routes/events.py`、`controller/local_reconciler.py`、`controller/k8s_reconciler.py`。
- **个人整理图**：2026-11-14 提供的 `AGL.pdf`，原件与清晰预览已放入本笔记目录下的 `图片和附件/Agent Lightning v1.0/`。

框架官网与仓库查阅日期：2026-11-14。第三区分框架整体定位与论文历史实现；具体算法选项、sandbox 适配和部署能力应以实际使用版本为准。