---
title: verl 源码精读：Rollout 数据与 GAE 优势估计
type: note
permalink: my-kb/人工智能/rl-for-llm/verl-源码精读-rollout-数据与-gae-优势估计
tags:
- verl
- PPO
- GAE
- GRPO
- RLforLLM
- 源码阅读
created: 2026-11-18
source: 与 Codex 的源码阅读讨论；verl 官方源码；模型技术报告
---
## 正文

本文记录从 rollout 数据进入训练，到 `compute_gae_advantage_return` 输出优势和 critic 目标的完整理解。理论前置是 [[GAE]]，比较对象是 [[GRPO]]。源码范围为本次讨论所读取的 verl `main` 分支；分支会变动，本文保留函数快照，不把当前行为当作所有版本的永久约定。[R1]

### 1. 先区分轨迹、训练行与 token

单轮任务通常是 prompt + response。多轮工具任务可表示为初始 prompt 加上 assistant 输出、工具 observation、下一轮 assistant 输出；此时 response 区域可以包含非模型生成内容。进入训练后，需要区分：

| 字段                    | 常见形状      | 用途                    |
| --------------------- | --------- | --------------------- |
| `prompts`             | `[B,P]`   | 初始上下文                 |
| `responses`           | `[B,T]`   | 后续轨迹 token            |
| `input_ids`           | `[B,P+T]` | 完整上下文                 |
| `attention_mask`      | `[B,P+T]` | 有效上下文与 padding 的区分    |
| `response_mask`       | `[B,T]`   | 哪些位置属于需要训练的模型动作       |
| `token_level_rewards` | `[B,T]`   | 送入优势估计器的奖励            |
| `values`              | `[B,T]`   | critic 对各动作之前状态的价值预测  |
| `advantages`          | `[B,T]`   | actor 的更新信号           |
| `returns`             | `[B,T]`   | GAE 路径下供 critic 学习的目标 |

`B` 是 batch 大小，`T` 是 padding 后的 response 宽度。工具返回可以进入注意力上下文，同时被 response mask 排除在策略 loss 之外。[R2]

不能把所有 Agent 轨迹都假定为一条可直接追加的 token 历史：外部 Harness 的上下文可能重构，一条 episode 也可能形成多条训练行。相关边界参见 [[Agent Lightning v1.0：Harnessed Agentic RL 的问题与设计]]。

### 2. 任务得分稀疏，不代表每个位置的 advantage 都为零

常见 outcome reward 先生成全零张量，再把回答得分放到最后一个有效 response token。该位置通常是 EOS，但源码按有效长度定位，不保证一定是 EOS。例如两条回答：

```text
response 1:       a   b  EOS PAD PAD
task score 1:     0   0   1   0   0
response 2:       c   d   e   f  EOS
task score 2:     0   0   0   0  0.5
```

这里 `token_level_scores` 是原始任务得分；`token_level_rewards` 是进入优势估计的奖励。如果配置了 reward 侧 KL 惩罚，二者可能不同：

$$r_{i,t}=score_{i,t}-\beta\,\widehat{KL}_{i,t}m_{i,t}.$$

若 KL 单独放在 actor loss 中，则不能据此认为 reward 张量包含 KL。存在过程奖励时，也不必只有终点非零。应先检查 reward 构造和配置，再判断其稀疏性。[R3–R4]

即使中间 $r_t=0$，仍可能有 $\delta_t=\gamma V_{t+1}-V_t\ne0$，且未来 residual 会通过 GAE 递推向前传播。即时奖励为零不意味着优势为零。

### 3. 从《GAE》的求和公式到逆序递推

沿用 [[GAE]] 的记号：$s_t$ 是生成当前 token 之前的上下文，$a_t$ 是当前 token，$V_t=V(s_t)$。一步 TD advantage 为

$$\delta_t=r_t+\gamma V_{t+1}-V_t.$$

GAE 将未来 TD residual 指数加权：

$$\hat A_t=\delta_t+\gamma\lambda\delta_{t+1}+(\gamma\lambda)^2\delta_{t+2}+\cdots.$$

把第一项以后的部分提取 $\gamma\lambda$：

$$\hat A_t=\delta_t+\gamma\lambda\underbrace{[\delta_{t+1}+\gamma\lambda\delta_{t+2}+\cdots]}_{\hat A_{t+1}}.$$

所以代码只需执行

$$\boxed{\hat A_t=\delta_t+\gamma\lambda\hat A_{t+1}}.$$

每次使用已经算好的下一位置结果，无需重复对整个后缀求和；因此从后往前遍历。[R5]

笔记里的 $(1-\lambda)\sum_k\lambda^{k-1}\hat A_t^{(k)}$ 是无限展开形式。有限 episode 使用多步优势混合时，末尾需要保留剩余权重，不能把有限和简单截断后仍套用同一归一化；源码的 residual 递推直接处理给定边界。

### 4. 实际函数快照

下面省略签名的类型标注及 docstring，保留执行主体。[R1]

```python
def compute_gae_advantage_return(
    token_level_rewards, values, response_mask, gamma, lam
):
    with torch.no_grad():
        nextvalues = 0
        lastgaelam = 0
        advantages_reversed = []
        gen_len = token_level_rewards.shape[-1]

        for t in reversed(range(gen_len)):
            delta = token_level_rewards[:, t] + gamma * nextvalues - values[:, t]
            lastgaelam_ = delta + gamma * lam * lastgaelam

            # skip values and TD-error on observation tokens
            nextvalues = values[:, t] * response_mask[:, t] + (1 - response_mask[:, t]) * nextvalues
            lastgaelam = lastgaelam_ * response_mask[:, t] + (1 - response_mask[:, t]) * lastgaelam

            advantages_reversed.append(lastgaelam)
        advantages = torch.stack(advantages_reversed[::-1], dim=1)

        returns = advantages + values
        advantages = verl_F.masked_whiten(advantages, response_mask)
    return advantages, returns
```

### 5. 逐行理解缓存和循环

| 语句 | 含义 |
|---|---|
| `torch.no_grad()` | 优势和 critic target 的构造不建立梯度图；后续 actor、critic 的训练各自反向传播 |
| `nextvalues = 0` | 初始化末端 $V_T=0$ |
| `lastgaelam = 0` | 初始化末端 $\hat A_T=0$ |
| `advantages_reversed = []` | 收集逆序结果 |
| `gen_len = ...shape[-1]` | 取 padding 后的 response 长度 $T$ |
| `reversed(range(gen_len))` | 按 $T-1,T-2,\ldots,0$ 执行 $T$ 次 |
| `[:, t]` | 一次处理 batch 中所有样本的第 $t$ 列，不是一次只处理一条 rollout |
| `delta = ...` | 当前 TD residual；先使用下一位置缓存，再更新缓存 |
| `lastgaelam_ = ...` | 当前 GAE 候选值；右侧 `lastgaelam` 是未来有效动作开始的 GAE |
| 两行 mask 更新 | 接受有效动作的候选值；无效位置保留已有缓存 |
| `append(lastgaelam)` | 保存本轮缓存 |
| `[::-1]` 与 `stack(..., dim=1)` | 恢复时间正序，并把 $T$ 个 `[B]` 堆成 `[B,T]` |

如果两条回答实际长度分别为 3 和 5、统一补齐为 5，循环执行 5 次。padding 和 observation 位置也会被遍历，但不进入有效递推状态。循环内部没有调用模型；所有 `values` 在进入函数前已经得到。

边界 $V_T=0$ 适用于以终止方式处理的序列；若是非终止截断，是否需要额外 bootstrap 必须检查上游构造，不能默认它天然等价于真实 episode 结束。

### 6. mask 为什么是“跳过”，而不只是“清零”

令本轮候选值为 $C_t=\delta_t+\gamma\lambda\hat A_{next}$。两行 mask 更新等价于：

$$V_{next}\leftarrow\begin{cases}V_t,&m_t=1\\V_{next},&m_t=0\end{cases},\qquad
\hat A_{next}\leftarrow\begin{cases}C_t,&m_t=1\\\hat A_{next},&m_t=0.\end{cases}$$

例如正序是：

```text
模型 token A → 工具 observation → 模型 token B
mask: 1              0                  1
```

逆序经过 B 后缓存其 value 和 GAE；经过 observation 不改缓存；到 A 时直接使用 B 的缓存。于是：

$$\delta_A=r_A+\gamma V_B-V_A,\qquad \hat A_A=\delta_A+\gamma\lambda\hat A_B.$$

环境信息仍在模型上下文中，但 observation token 不被当作额外的模型动作步，也不额外消耗 $\gamma\lambda$ 折扣。

三个检查点：

- 无效列仍可能保存非零的缓存值。函数没有保证输出在这些列为零，loss 必须继续使用 mask。
- $m_t=0$ 时算出的 delta 候选会被丢弃；若上游把应保留的终局奖励放在这样的列上，该递推会忽略它，应先修正奖励归属。
- 普通 GRPO 通常直接求整行 reward 之和再乘 mask；不能假定它和 GAE 对无效列上的 reward 有相同行为。

### 7. 手算一个完整例子

假设三个位置都有效：

$$r=[0,0,1],\quad V=[0.2,0.3,0.5],\quad\gamma=1,\quad\lambda=0.5.$$

由于 $V_3=0$，有 $\delta=[0.1,0.2,0.5]$。逆序计算：

| $t$ | $\delta_t$ | 本轮之前的 `lastgaelam` | 当前原始 GAE |
|---|---:|---:|---:|
| 2 | 0.5 | 0 | $0.5$ |
| 1 | 0.2 | 0.5 | $0.2+0.5\times0.5=0.45$ |
| 0 | 0.1 | 0.45 | $0.1+0.5\times0.45=0.325$ |

恢复正序后 $\hat A^{raw}=[0.325,0.45,0.5]$。也可以用求和式核验：

$$\hat A_0=0.1+0.5\times0.2+0.5^2\times0.5=0.325.$$

### 8. `returns` 与最终 `advantages` 为什么不同

先保存 critic 目标：

$$\hat R_t^\lambda=\hat A_t^{raw}+V_t.$$

再对原始 GAE 做 masked whitening，把有效 token 的统计量用于 actor 优势的标准化，大致为：

$$\hat A_t^{actor}=\frac{\hat A_t^{raw}-\mu_{valid}}{\sqrt{\sigma^2_{valid}+\epsilon}}.$$

这里的统计范围是传入 batch 的有效 token；不是每条回答独立标准化。`masked_whiten` 的 mask 用于统计量计算，不保证最终无效列清零。[R6]

| 返回张量 | 实际含义 |
|---|---|
| `advantages` | 标准化后的 GAE，供 actor 使用 |
| `returns` | 标准化前 GAE 加 value，供 critic 学习 |

因此，最终返回后通常不能再写 `returns == advantages + values`。上面的例子在 whitening 前得到：

$$\hat R^\lambda=[0.525,0.75,1].$$

它不是该例实际的 Monte Carlo 回报 $[1,1,1]$，因为 $\lambda=0.5$ 仍然包含 bootstrap。

在终止边界 $V_T=0$ 且 $\lambda=1$ 时，TD residual 望远镜消去中间 value，得到 $\hat A_t=G_t-V_t$，所以 `returns` 恰好等于 $G_t$。特别地，$\gamma=\lambda=1$ 且只有终局奖励时，各 token 的 $G_t$ 相同，但因 $V_t$ 不同，原始优势仍可不同。

### 9. GAE 是否比 GRPO 贵很多

只看优势张量的处理，两者都包含 $O(BT)$ 量级的操作。GAE 沿时间递推，GRPO 的归约与广播更易并行，因此常数、kernel 调度和实际耗时可能不同；这里只是复杂度分析，不是实测。

PPO + GAE 的主要额外成本通常是 critic 的前向、反向，以及参数、梯度、优化器状态，而不是这个循环本身。一个完整 batch 的 value 通常按并行序列计算，不是在循环里每个 token 都跑一次完整 critic。

| 维度 | PPO + GAE | 常见 GRPO |
|---|---|---|
| baseline | 学习得到的 $V(s_t)$ | 同题回答的组均值 |
| token 间优势 | 通常随位置变化 | 同一回答广播同一个组相对值 |
| critic | 通常需要 | 不需要 |
| 同题多采样 | GAE 本身不要求 | 需要有意义的组比较 |
| 总成本的关键因素 | critic 规模、更新、采样成本 | 组大小、采样长度、学习效率 |

不能仅根据循环次数断言端到端慢几倍。GRPO 省去 critic 是明确的设计动机，但同题多次 rollout 也有成本。[R7]

### 10. GAE 没有被淘汰：公开报告中的例子

以下是截至 2026-11-18 已核对的公开披露，不代表所有模型都采用 GAE，也不代表所列模型的每个训练阶段使用同一配置。

| 模型或训练流程 | 报告明确披露的内容 | 与本文的联系 |
|---|---|---|
| Step 3.5 Flash，2026 | §5.2.3 使用 critic，沿用 ORZ 的 $\gamma=\lambda=1$ 配置；附录也给出 $\hat A_t=\hat R-V_\phi(s_t)$ | 对应 GAE 的 Monte Carlo 减 value 特例；不意味着使用中间 $\lambda<1$ |
| GLM-5.2 的 Agent RL，SAO，2026 | SAO 报告声明部署到该模型的 Agent RL，推导 skip-observation token-level GAE | 长程工具交互中，跳过 observation、沿 action-to-action 递推 |
| Seed1.5-Thinking，2025 | §4.2 使用 Decoupled-GAE、Length-adaptive GAE；示例参数 $\lambda_{value}=1$、$\lambda_{policy}=0.95$ | actor 和 critic 的 $\lambda$ 可以分开；并非必须像本文函数一样由一份原始 GAE 同时派生两种目标 |

上述是报告采用或部署的事实陈述，不把报告中的性能结论当作本次独立复现实验。[R8–R10]

### 11. 阅读检查顺序与下一步

分析一批真实数据时依次核对：奖励落在哪个 token、KL 是否进入 reward、mask 标记了哪些动作、value 是否与动作前状态对齐、哪些位置被当作终止边界、whitening 前后的张量，以及 actor loss 是否继续应用 mask。

当前已完成 GAE 精读。下一步阅读 `compute_grpo_outcome_advantage`，对照“按 token 递推”与“先按 rollout 求总分，再按题目分组、向 token 广播”。之后再看 vectorized GRPO、RLOO、ReMax、REINFORCE++ 和 token baseline 等变体；不要把未逐行核对的方法清单当作已完成精读。

## Observations

- [fact] GAE 使用逆序递推 $\hat A_t=\delta_t+\gamma\lambda\hat A_{t+1}$，是 TD residual 求和式的等价计算。
- [fact] `shape[-1]` 是 batch 的 response 宽度，包含 padding；每轮通过 `[:, t]` 同时计算全部样本。
- [insight] reward 稀疏不代表优势稀疏；value 差与未来 residual 都会进入优势。
- [fact] observation mask 在递推中保留缓存，而不是把递推状态清零。
- [insight] `returns` 在 whitening 前构造，最终 `advantages` 与 `returns` 不再满足简单相加关系。
- [insight] critic 通常是 PPO + GAE 的主要额外成本，GAE 函数自身没有模型前向。
- [fact] 公开报告中仍存在 GAE 和其变体；不能因 GRPO 流行而认为 GAE 已被淘汰。

## Relations

- extends [[GAE]]
- depends_on [[PPO]]
- contrasts_with [[GRPO]]
- relates_to [[RLOO]]
- relates_to [[Agent Lightning v1.0：Harnessed Agentic RL 的问题与设计]]

## 参考资料与核对范围

- [R1] verl `core_algos.py`，`compute_gae_advantage_return` 与 `compute_grpo_outcome_advantage`：https://github.com/verl-project/verl/blob/main/verl/trainer/ppo/core_algos.py 。函数主体已在本文留存；未锁定 commit。
- [R2] verl `experimental/agent_loop/agent_loop.py`：https://github.com/verl-project/verl/blob/main/verl/experimental/agent_loop/agent_loop.py 。
- [R3] verl `workers/reward_manager/naive.py`：https://github.com/verl-project/verl/blob/main/verl/workers/reward_manager/naive.py 。
- [R4] verl `trainer/ppo/ray_trainer.py`，奖励构造与优势估计入口：https://github.com/verl-project/verl/blob/main/verl/trainer/ppo/ray_trainer.py 。不同版本可能迁移辅助函数，应以实际 checkout 为准。
- [R5] Schulman et al., High-Dimensional Continuous Control Using Generalized Advantage Estimation：https://arxiv.org/abs/1506.02438 。
- [R6] verl `utils/torch_functional.py`，`masked_whiten`：https://github.com/verl-project/verl/blob/main/verl/utils/torch_functional.py 。
- [R7] DeepSeekMath，GRPO 的 value-model 成本动机：https://arxiv.org/abs/2402.03300 。
- [R8] Step 3.5 Flash 技术报告，§5.2.3 及附录：https://arxiv.org/html/2602.10604v1 。
- [R9] Single-Rollout Asynchronous Optimization（SAO），GLM-5.2 Agent RL 与 skip-observation GAE：https://arxiv.org/html/2607.07508v1 。
- [R10] Seed1.5-Thinking 技术报告，§4.2：https://arxiv.org/html/2504.13914v3 。