/**
 * 多目标敏感性分析：把「时延」纳入回报后，机制会不会变得有用？
 *
 * 运行：node experiments/multiobjective.mjs
 *
 * 动机（RESULTS.md 已知弱点第 5 条）：
 *   机制假设 reward 是**标量**，而真实偏好常是**多目标**（质量 vs 速度）。
 *   若引入时延后「不同查询的最优通道出现分歧」，就说明存在**交互效应**
 *   —— 那正是本机制发挥作用的前提（见语义文档 §6 边界）。
 *
 * ⚠ 诚实声明：「时延该占多大权重」是**价值判断**，不是数据能定的。
 *   故本脚本**不给出单一结论**，只做 λ 扫描（敏感性分析），呈现结论如何随权重变化。
 *   任何「某个 λ 下的最优」都不等于「应该用那个 λ」。
 */
import fs from 'node:fs'

const rows = fs
  .readFileSync(new URL('./data.jsonl', import.meta.url), 'utf8')
  .trim()
  .split('\n')
  .filter(Boolean)
  .map((l) => JSON.parse(l))

const CHANNELS = [...new Set(rows.map((r) => r.channel))].sort()

// 基建失败点（count=0）的 ms 是超时值，不是真实时延 ⇒ 排除
const valid = rows.filter((r) => r.count > 0)
const maxMs = Math.max(...valid.map((r) => r.ms))
const minMs = Math.min(...valid.map((r) => r.ms))

console.log('=== 数据 ===')
console.log(`全部 ${rows.length} 点 · 有效（count>0）${valid.length} 点 · 排除基建失败 ${rows.length - valid.length} 点`)
console.log(`时延范围 ${minMs}–${maxMs} ms`)
console.log()

// 按查询聚合
const byQuery = new Map()
for (const r of valid) {
  if (!byQuery.has(r.q)) byQuery.set(r.q, {})
  byQuery.get(r.q)[r.channel] = { quality: r.quality, ms: r.ms }
}
const queries = [...byQuery.keys()]

/** 复合回报：quality − λ × (ms/maxMs)。λ=0 即纯质量。 */
const score = (cell, lam) => cell.quality - lam * (cell.ms / maxMs)

function argmaxCombo(chMap, lam) {
  let best = null
  let bestScore = -Infinity
  for (const c of CHANNELS) {
    const cell = chMap[c]
    if (!cell) continue
    const s = score(cell, lam)
    if (s > bestScore) {
      bestScore = s
      best = c
    }
  }
  return best
}

const argmaxQuality = (chMap) => argmaxCombo(chMap, 0)

console.log('=== λ 扫描：复合回报的 argmax 通道 ===')
console.log('λ'.padEnd(8) + '与纯质量选择的分歧数  ' + '各通道被选中次数')
for (const lam of [0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]) {
  const counts = Object.fromEntries(CHANNELS.map((c) => [c, 0]))
  let divergence = 0
  for (const q of queries) {
    const top = argmaxCombo(byQuery.get(q), lam)
    counts[top]++
    if (top !== argmaxQuality(byQuery.get(q))) divergence++
  }
  console.log(
    String(lam).padEnd(8) +
      `${divergence}/${queries.length}（${((divergence / queries.length) * 100).toFixed(0)}%）`.padEnd(24) +
      CHANNELS.map((c) => `${c}=${counts[c]}`).join('  '),
  )
}

console.log()
console.log('=== 关键问题：出现分歧的那些查询，分歧在哪 ===')
for (const lam of [1.0, 3.0, 5.0]) {
  const lines = []
  for (const q of queries) {
    const ch = byQuery.get(q)
    const a = argmaxQuality(ch)
    const b = argmaxCombo(ch, lam)
    if (a !== b) {
      const fmt = (c) => `${c}(q${ch[c].quality},${ch[c].ms}ms)`
      lines.push(`    ${q.slice(0, 28).padEnd(30)} ${fmt(a)} → ${fmt(b)}`)
    }
  }
  console.log(`  λ=${lam}：${lines.length} 个查询改变选择`)
  if (lines.length) console.log(lines.join('\n'))
}

console.log()
console.log('=== 各通道的时延画像（有效点）===')
for (const c of CHANNELS) {
  const pts = valid.filter((r) => r.channel === c)
  const ms = pts.map((r) => r.ms).sort((a, b) => a - b)
  const mean = (ms.reduce((a, b) => a + b, 0) / ms.length).toFixed(0)
  console.log(`  ${c.padEnd(11)} n=${String(pts.length).padEnd(3)} 均值 ${mean}ms  中位 ${ms[Math.floor(ms.length / 2)]}ms  区间 ${ms[0]}–${ms[ms.length - 1]}ms`)
}
