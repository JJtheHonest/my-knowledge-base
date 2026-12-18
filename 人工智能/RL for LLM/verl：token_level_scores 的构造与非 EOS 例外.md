---
title: verl：token_level_scores 的构造与非 EOS 例外
type: note
permalink: my-kb/人工智能/rl-for-llm/verltoken-level-scores-的构造与非-eos-例外
tags:
- verl
- RLforLLM
- Reward
created: 2026-12-08
source: 与 Codex 的源码讨论
---

# verl：token_level_scores 的构造与非 EOS 例外

## 正文

`token_level_scores` 是与 response 对齐的原始得分张量，形状为 `[B, T]`：每行对应一条 rollout，`T` 是补齐后的 response 宽度。**token 级描述的是得分的存储位置；评分器可以只对整条回答打一次分。**

- **常见的终局打分**：`NaiveRewardManager` 先建全零张量，再把整条回答的标量 `score` 写到 `valid_response_length - 1`。这里按有效长度定位，并不搜索 EOS。若回答到达生成上限且未产生 EOS，分数仍写到最后一个有效 token；若总分为 0，整行就是 0。
- **过程打分**：自定义管道可以通过预计算的 `rm_scores` 提供与 response 对齐的张量，在多个位置放分数。仅在默认 `compute_score` 的返回字典里增加评分字段，不会自动生成过程奖励；默认管理器只把 `score` 写入张量。
- **KL 惩罚**：若 KL 加在 reward 侧，中间位置的 `token_level_rewards` 可能非零，而原始 `token_level_scores` 仍只有末尾一项。这两个字段要分开检查。

| 情况 | Response（按列对齐） | `token_level_scores` |
|---|---|---|
| 终局分为 1，有 EOS | `[a, b, EOS, PAD]` | `[0, 0, 1, 0]` |
| 终局分为 1，截断前没有 EOS | `[a, b, c, d]` | `[0, 0, 0, 1]` |
| 自定义步骤分 + 终局分 | `[a, 步骤末尾, c, EOS]` | `[0, 0.2, 0, 1]` |

源码：[NaiveRewardManager](https://github.com/verl-project/verl/blob/main/verl/workers/reward_manager/naive.py)、[reward manager 接口](https://github.com/verl-project/verl/blob/main/verl/workers/reward_manager/abstract.py)、[训练入口](https://github.com/verl-project/verl/blob/main/verl/trainer/ppo/ray_trainer.py)。

## Observations

- [insight] “只有 EOS 可能非零”仅适用于终局标量打分且最后一个有效 token 是 EOS 的情况，并非张量格式的约束。

## Relations

- extends [[verl 源码精读：Rollout 数据与 GAE 优势估计]]