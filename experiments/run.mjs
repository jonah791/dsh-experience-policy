/**
 * 对照实验：静态规则 vs 记忆重排（JitRL 机制）
 *
 * 运行：node experiments/run.mjs
 *
 * 设计（见 experiments/README.md）：
 *   - 数据：7 查询 × 3 通道 = 21 点（experiments/data.jsonl）
 *   - 切分：**leave-one-query-out**（n 小，留一法比固定切分更省样本）
 *   - 对每个留出的查询：用其余 6 个查询当记忆，跑 rank()，取 top1 通道
 *   - 指标：**选对率**（选中的通道在该查询上是否取得最高质量分）
 *
 * 基线：
 *   S-ddg / S-parallel / S-searxng  固定单通道（技能 search-channel-selection 的静态规则）
 *   S-global                        全局均值最高通道（**作弊基线**：它看过测试数据）
 *   S-oracle                        每个查询都选到最优（上界）
 *   M-base0                         rank，base_score 全 0（纯记忆驱动）
 *   M-prior                         rank，base_score = 各通道全局均值（记忆作增量）
 */
import fs from 'node:fs'
import { rank } from '../src/policy.ts'

const rows = fs
  .readFileSync(new URL('./data.jsonl', import.meta.url), 'utf8')
  .trim()
  .split('\n')
  .filter(Boolean)
  .map((l) => JSON.parse(l))

// 冷启/网络失败（quality=0 且 count=0）不是通道质量问题，标注出来
const isInfraFailure = (r) => r.count === 0

// 聚合：query -> { cls, ch: { channel: quality } }
const byQuery = new Map()
for (const r of rows) {
  if (!byQuery.has(r.q)) byQuery.set(r.q, { cls: r.cls, ch: {} })
  byQuery.get(r.q).ch[r.channel] = r.quality
}
const queries = [...byQuery.keys()]
const CHANNELS = [...new Set(rows.map((r) => r.channel))].sort()

const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0)

// 各通道全局均值（用作 prior 基线）
const globalMean = {}
for (const ch of CHANNELS) {
  globalMean[ch] = mean(rows.filter((r) => r.channel === ch).map((r) => r.quality))
}

const bestOf = (chMap) => Math.max(...CHANNELS.map((c) => chMap[c] ?? -1))
const argmaxOf = (chMap) =>
  CHANNELS.reduce((best, c) => ((chMap[c] ?? -1) > (chMap[best] ?? -1) ? c : best), CHANNELS[0])

console.log('=== 数据概览 ===')
console.log(`查询 ${queries.length} 个 · 通道 ${CHANNELS.join(' / ')}`)
console.log('各通道全局均值：', CHANNELS.map((c) => `${c}=${globalMean[c].toFixed(2)}`).join('  '))
console.log('基建失败点（count=0，非通道质量）：', rows.filter(isInfraFailure).length, '条')
console.log()

// ---------------------------------------------------------------- 相似度矩阵
console.log('=== Jaccard 相似度矩阵（ngram=1，阈值 0.27）===')
{
  const { similarity } = await import('../src/policy.ts')
  const names = queries.map((q) => q.slice(0, 18).padEnd(18))
  process.stdout.write(''.padEnd(20))
  for (const n of names) process.stdout.write(n.slice(0, 8).padEnd(9))
  console.log()
  let above = 0
  let total = 0
  for (const a of queries) {
    process.stdout.write(a.slice(0, 18).padEnd(20))
    for (const b of queries) {
      const s = similarity(a, b, 1)
      if (a !== b) {
        total++
        if (s >= 0.27) above++
      }
      process.stdout.write((a === b ? '—' : s.toFixed(3)).padEnd(9))
    }
    console.log()
  }
  console.log(`\n非对角项 ${total} 个，其中 >= 0.27 的：${above} 个（${((above / total) * 100).toFixed(1)}%）`)
  console.log('⇒ 若该比例极低，说明状态集异质，记忆检索将大面积空手（used=0）\n')
}

// ---------------------------------------------------------------- 留一法评估
const results = {}
const bump = (k, hit) => {
  results[k] ??= { hit: 0, n: 0 }
  results[k].n++
  if (hit) results[k].hit++
}

let usedZero = 0
const pickedByRank = []

for (const heldOut of queries) {
  const target = byQuery.get(heldOut).ch
  const best = bestOf(target)

  // 记忆 = 其余查询的全部经验
  const memory = []
  for (const q of queries) {
    if (q === heldOut) continue
    const ch = byQuery.get(q).ch
    for (const c of CHANNELS) memory.push({ state: q, action: c, reward: ch[c] })
  }

  // --- 静态基线
  bump('S-ddg', target['duckduckgo'] === best)
  bump('S-parallel', target['parallel'] === best)
  bump('S-searxng', target['searxng'] === best)
  bump('S-global', target[argmaxOf(globalMean)] === best)
  bump('S-oracle', true)

  // --- 记忆重排
  for (const [mode, baseOf] of [
    ['M-base0', () => 0],
    ['M-prior', (c) => globalMean[c]],
  ]) {
    const candidates = CHANNELS.map((c) => ({ action: c, base_score: baseOf(c) }))
    const r = rank(heldOut, candidates, memory, { threshold: 0.27, ngram: 1 })
    if (r.used === 0) usedZero++
    const top = r.ranked[0].action
    pickedByRank.push({ q: heldOut, top, best: bestOf(target), used: r.used })
    bump(mode, target[top] === best)
  }
  bump('M-random', false) // 占位：随机期望在下方单独算
}

console.log('=== 留一法结果（选对率：选中的通道是否取得该查询最高质量分）===')
for (const [k, v] of Object.entries(results)) {
  if (k === 'M-random') continue
  console.log(`${k.padEnd(12)} ${(v.hit / v.n * 100).toFixed(1)}%  (${v.hit}/${v.n})`)
}
const nCh = CHANNELS.length
console.log(`${'M-random*'.padEnd(12)} ${((1 / nCh) * 100).toFixed(1)}%  (理论期望 1/${nCh}，同分时取巧忽略)`)
console.log()
console.log(`记忆检索空手次数（used=0）：${usedZero} / ${queries.length * 2}`)
console.log()
console.log('=== 每个留出查询的 rank 选择 ===')
for (const p of pickedByRank) {
  console.log(`${p.q.slice(0, 30).padEnd(32)} top=${String(p.top).padEnd(11)} used=${String(p.used).padEnd(3)} 实际最优=${p.best}`)
}
