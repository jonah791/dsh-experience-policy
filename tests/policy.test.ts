/**
 * 经验策略 · 决策层单测
 *
 * 覆盖语义文档 §7 的 A1–A5。运行：node --test tests/*.test.ts
 * 夹具纪律：每个判据都必须有**区分力**——喂相似与不相似两种样本，断言结果相反（§5.9）。
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { tokenize, getNgrams, similarity, rank } from '../src/policy.ts'
import type { Experience } from '../src/policy.ts'

// ---------------------------------------------------------------- D1 中文分词

test('tokenize: 中文逐字拆出，英文保留整词', () => {
  assert.deepEqual(tokenize('深度学习'), ['深', '度', '学', '习'])
  assert.deepEqual(tokenize('Hello World'), ['hello', 'world'])
  // 中英混排
  assert.deepEqual(tokenize('GPU 显存'), ['gpu', '显', '存'])
})

test('tokenize: 纯标点被丢弃，空串返回空数组', () => {
  assert.deepEqual(tokenize('--- ///'), [])
  assert.deepEqual(tokenize(''), [])
})

test('getNgrams: n=2 对中文产生二字组', () => {
  const t = tokenize('深度学习')
  assert.deepEqual(getNgrams(t, 2), ['深 度', '度 学', '学 习'])
  // token 数不足 n 时退化为原列表
  assert.deepEqual(getNgrams(['a'], 3), ['a'])
})

// ------------------------------------------------- A4 相似度有区分力（含尸体样本）

test('similarity: 相似状态命中阈值，不相似状态被拦下', () => {
  const q = '深度学习 论文'
  const similar = '深度学习 综述'
  const corpse = 'kubernetes 集群 部署'

  const simGood = similarity(q, similar, 1)
  const simBad = similarity(q, corpse, 1)

  assert.ok(simGood >= 0.27, `相似样本应过阈值，实得 ${simGood}`)
  assert.equal(simBad, 0, `不相似样本应为 0，实得 ${simBad}`)
  // 区分力断言：两者必须不同（恒为空的输出不是证据）
  assert.notEqual(simGood, simBad)
})

// ---------------------------------------------------------------- A2 空手纪律

test('rank: 空记忆 ⇒ used=0 且排序等于输入顺序（I6 尸体样本）', () => {
  const candidates = [
    { action: 'duckduckgo', base_score: 0.9 },
    { action: 'parallel', base_score: 0.3 },
  ]
  const r = rank('随便什么查询', candidates, [], { threshold: 0.27 })

  assert.equal(r.used, 0)
  assert.equal(r.ranked.length, 2)
  // 原序保持，分数不被改动
  assert.equal(r.ranked[0]?.action, 'duckduckgo')
  assert.equal(r.ranked[0]?.final_score, 0.9)
  assert.equal(r.ranked[0]?.advantage, 0)
})

test('rank: 记忆存在但全不相似 ⇒ 同样空手', () => {
  const exps: Experience[] = [{ state: 'kubernetes 集群 部署', action: 'duckduckgo', reward: 1 }]
  const r = rank('深度学习 论文', [{ action: 'duckduckgo', base_score: 0.5 }], exps, { threshold: 0.27 })
  assert.equal(r.used, 0)
  assert.equal(r.ranked[0]?.final_score, 0.5)
})

// ------------------------------------------------------- A3 支持度为 0 的动作

test('rank: 记忆里没出现过的动作 advantage 恒为 0（I5）', () => {
  const exps: Experience[] = [
    { state: '深度学习 论文', action: 'duckduckgo', reward: 1 },
    { state: '深度学习 综述', action: 'duckduckgo', reward: 1 },
  ]
  const r = rank(
    '深度学习 教程',
    [
      { action: 'duckduckgo', base_score: 0.5 },
      { action: 'never_seen', base_score: 0.5 },
    ],
    exps,
  )

  assert.ok(r.used > 0, '应有相似经验被检索到')
  const unseen = r.ranked.find((x) => x.action === 'never_seen')
  assert.equal(unseen?.advantage, 0)
  assert.equal(unseen?.normalized_advantage, 0)
  assert.equal(unseen?.support, 0)
  assert.equal(unseen?.final_score, 0.5, '无支持度者分数不该被动过')
})

// ------------------------------------------- A5 归一化范围（含全负 advantage 边界）

test('rank: 归一化落在 [-1,1]，且全负 advantage 也成立', () => {
  const q = '深度学习 论文'

  // 混合正负：duckduckgo 好、parallel 差
  const mixed: Experience[] = [
    { state: '深度学习 论文', action: 'duckduckgo', reward: 1 },
    { state: '深度学习 综述', action: 'duckduckgo', reward: 1 },
    { state: '深度学习 教程', action: 'parallel', reward: -1 },
  ]
  const r1 = rank(q, [{ action: 'duckduckgo', base_score: 0 }, { action: 'parallel', base_score: 0 }], mixed)
  for (const item of r1.ranked) {
    assert.ok(
      item.normalized_advantage >= -1 && item.normalized_advantage <= 1,
      `归一化越界: ${item.action}=${item.normalized_advantage}`,
    )
  }
  assert.ok((r1.ranked[0]?.advantage ?? 0) > 0, '最好的动作应有正 advantage')

  // 全负边界：所有动作都低于基准是不可能的，故构造「一个动作均值为 0、基准为 0」的退化情形
  const degenerate: Experience[] = [
    { state: '深度学习 论文', action: 'a', reward: 0 },
    { state: '深度学习 综述', action: 'a', reward: 0 },
  ]
  const r2 = rank(q, [{ action: 'a', base_score: 0.7 }], degenerate)
  assert.equal(r2.ranked[0]?.normalized_advantage, 0, '退化情形归一化应为 0 而非 NaN')
  assert.equal(r2.ranked[0]?.final_score, 0.7)
})

// -------------------------------------------------- 核心行为：好动作被提升

test('rank: 历史回报高的动作被提升到首位（核心命题）', () => {
  // 同类查询（深度学习）历史上 duckduckgo 一直好、parallel 一直差
  const exps: Experience[] = [
    { state: '深度学习 论文', action: 'duckduckgo', reward: 1 },
    { state: '深度学习 综述', action: 'duckduckgo', reward: 1 },
    { state: '深度学习 教程', action: 'duckduckgo', reward: 1 },
    { state: '深度学习 论文', action: 'parallel', reward: 0 },
    { state: '深度学习 综述', action: 'parallel', reward: 0 },
  ]

  // 候选给出时 parallel 的 base_score 更高（模拟「模型偏好」）
  const r = rank(
    '深度学习 实践',
    [
      { action: 'parallel', base_score: 0.9 },
      { action: 'duckduckgo', base_score: 0.4 },
    ],
    exps,
    { weight: 1.0 },
  )

  assert.ok(r.used > 0)
  assert.equal(r.ranked[0]?.action, 'duckduckgo', '经验应把 duckduckgo 顶上去')
  assert.ok((r.ranked[0]?.final_score ?? 0) > (r.ranked[1]?.final_score ?? 0))
})

test('rank: weight=0 时退化为原排序（证明 advantage 是唯一作用源）', () => {
  const exps: Experience[] = [
    { state: '深度学习 论文', action: 'duckduckgo', reward: 1 },
    { state: '深度学习 综述', action: 'duckduckgo', reward: 1 },
  ]
  const candidates = [
    { action: 'parallel', base_score: 0.9 },
    { action: 'duckduckgo', base_score: 0.4 },
  ]
  const r = rank('深度学习 实践', candidates, exps, { weight: 0 })
  assert.equal(r.ranked[0]?.action, 'parallel', 'weight=0 应保持 base_score 排序')
})

// ------------------------------------------------- I4 补候选（默认关）

test('rank: 默认不创造候选；显式开启才从记忆补入', () => {
  const exps: Experience[] = [
    { state: '深度学习 论文', action: 'searxng', reward: 1 },
    { state: '深度学习 综述', action: 'searxng', reward: 1 },
  ]
  const candidates = [{ action: 'duckduckgo', base_score: 0.5 }]

  const off = rank('深度学习 教程', candidates, exps)
  assert.equal(off.candidate_pool, 1, '默认不该补候选')

  const on = rank('深度学习 教程', candidates, exps, { include_memory_candidates: true })
  assert.equal(on.candidate_pool, 2, '开启后应补入记忆里的 searxng')
  assert.ok(on.ranked.some((x) => x.action === 'searxng'))
})

// ---------------------------------------------------------------- A1 纯函数性

test('rank: 同输入两次调用逐字段相同（I2 纯函数）', () => {
  const exps: Experience[] = [
    { state: '深度学习 论文', action: 'a', reward: 1 },
    { state: '深度学习 综述', action: 'b', reward: 0 },
    { state: '深度学习 教程', action: 'a', reward: 1 },
  ]
  const candidates = [
    { action: 'a', base_score: 0.2 },
    { action: 'b', base_score: 0.8 },
  ]
  const r1 = rank('深度学习 实践', candidates, exps)
  const r2 = rank('深度学习 实践', candidates, exps)
  assert.deepEqual(r1, r2)
})

test('rank: 不修改传入的 candidates 与 experiences（无副作用）', () => {
  const candidates = [
    { action: 'a', base_score: 0.2 },
    { action: 'b', base_score: 0.8 },
  ]
  const snapshot = JSON.stringify(candidates)
  const exps: Experience[] = [{ state: '深度学习 论文', action: 'a', reward: 1 }]
  const expsSnapshot = JSON.stringify(exps)

  rank('深度学习 实践', candidates, exps)

  assert.equal(JSON.stringify(candidates), snapshot)
  assert.equal(JSON.stringify(exps), expsSnapshot)
})
