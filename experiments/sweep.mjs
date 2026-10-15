/**
 * 决定性实验：机制失效的边界在哪
 *
 * 运行：node experiments/sweep.mjs
 *
 * 背景：run.mjs 的第一轮显示 14/14 全部空手（Jaccard 42 个非对角项无一 >= 0.27）。
 * 本脚本回答两个问题：
 *   Q-A 是阈值定高了吗？—— 扫描 threshold，看 used 与选对率如何随阈值变化
 *   Q-B 是「词面相似」这个表示本身不够吗？—— 用类别标签替换原始查询文本（**模拟
 *       上游 LLM 抽象层的上界**），看机制能否复活
 *
 * ⚠ 诚实声明：Q-B 的类别标签由我**人工给定**（cls 字段），不是自动学到的。
 *   它衡量的是「若有完美状态抽象，机制的上限」，**不能**当作「机制可行」的证据。
 */
import fs from 'node:fs'
import { rank } from '../src/policy.ts'

const rows = fs
  .readFileSync(new URL('./data.jsonl', import.meta.url), 'utf8')
  .trim()
  .split('\n')
  .filter(Boolean)
  .map((l) => JSON.parse(l))

const byQuery = new Map()
for (const r of rows) {
  if (!byQuery.has(r.q)) byQuery.set(r.q, { cls: r.cls, ch: {} })
  byQuery.get(r.q).ch[r.channel] = r.quality
}
const queries = [...byQuery.keys()]
const CHANNELS = [...new Set(rows.map((r) => r.channel))].sort()
const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0)
const globalMean = {}
for (const ch of CHANNELS) globalMean[ch] = mean(rows.filter((r) => r.channel === ch).map((r) => r.quality))
const bestOf = (chMap) => Math.max(...CHANNELS.map((c) => chMap[c] ?? -1))

/** 留一法评估；stateOf 决定用什么当「状态」 */
function evaluate(label, stateOf, threshold, baseOf = () => 0) {
  let hit = 0
  let usedSum = 0
  let usedNonZero = 0
  const picks = []
  for (const heldOut of queries) {
    const target = byQuery.get(heldOut).ch
    const best = bestOf(target)
    const memory = []
    for (const q of queries) {
      if (q === heldOut) continue
      const ch = byQuery.get(q).ch
      for (const c of CHANNELS) memory.push({ state: stateOf(q), action: c, reward: ch[c] })
    }
    const candidates = CHANNELS.map((c) => ({ action: c, base_score: baseOf(c) }))
    const r = rank(stateOf(heldOut), candidates, memory, { threshold })
    usedSum += r.used
    if (r.used > 0) usedNonZero++
    const top = r.ranked[0].action
    if (target[top] === best) hit++
    picks.push(top)
  }
  return { label, hit, n: queries.length, usedSum, usedNonZero, picks }
}

const pct = (a, b) => `${((a / b) * 100).toFixed(1)}%`

console.log('=== Q-A 阈值扫描（state = 原始查询文本，base_score = 0）===')
console.log('threshold   used>0   选对率   每次平均命中经验数')
for (const thr of [0.0, 0.02, 0.05, 0.08, 0.12, 0.17, 0.27]) {
  const r = evaluate(`thr=${thr}`, (q) => q, thr)
  console.log(
    `${String(thr).padEnd(11)} ${String(r.usedNonZero + '/' + queries.length).padEnd(9)} ${pct(r.hit, r.n).padEnd(8)} ${(r.usedSum / r.n).toFixed(2)}`,
  )
}

console.log('\n=== Q-B 状态抽象（把查询替换为类别标签，模拟上游 LLM 抽象层）===')
const asClass = (q) => (byQuery.get(q).cls || '').replace(/-/g, ' ')
console.log('类别标签形式：', queries.map((q) => `「${asClass(q)}」`).join(' '))
for (const thr of [0.0, 0.1, 0.27, 0.5]) {
  const r = evaluate(`cls thr=${thr}`, asClass, thr)
  console.log(
    `${String(thr).padEnd(11)} ${String(r.usedNonZero + '/' + queries.length).padEnd(9)} ${pct(r.hit, r.n).padEnd(8)} ${(r.usedSum / r.n).toFixed(2)}   picks=${r.picks.join(',')}`,
  )
}

console.log('\n=== 参照 ===')
console.log('S-ddg 静态规则（技能 search-channel-selection 的现行规则）  71.4%  (5/7)')
console.log('S-oracle 上界（每查询都选到最优）                          100.0% (7/7)')
console.log('S-random 理论期望                                          33.3%')

console.log('\n=== 类别标签两两相似度（看抽象是否真让检索有区分力）===')
{
  const { similarity } = await import('../src/policy.ts')
  const cls = queries.map(asClass)
  for (let i = 0; i < queries.length; i++) {
    for (let j = i + 1; j < queries.length; j++) {
      const s = similarity(cls[i], cls[j], 1)
      if (s > 0) console.log(`  ${cls[i].padEnd(22)} vs ${cls[j].padEnd(22)} = ${s.toFixed(3)}`)
    }
  }
}
