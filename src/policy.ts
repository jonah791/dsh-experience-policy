/**
 * 经验策略 · 纯决策层
 *
 * JitRL (arXiv:2601.18510) 算子的本地直译。本文件**零 IO、零副作用、无随机**——
 * 同输入必得同输出（语义文档 I2）。
 *
 * 与上游的三处**有意偏离**（每条都记在此处，便于回溯）：
 *   D1 tokenize 增加 CJK 处理。上游用空白切分（英文场景），对中文完全失效；
 *      本实现把 CJK 字符逐字拆出，使 ngram=2 得到二字组。
 *   D2 不实现 UCB 探索加成（上游 `overall_avg + alpha/count`）——该设计**无理论保证**
 *      （见技能 `paper-code-audit` 判据 3），且引入随机性，违反 I2。
 *   D3 不重算 baseline。上游在补入新动作后会重算 overall_avg（`update_scores` L326-328）；
 *      本实现用「相似子集内全部经验的均值」一次算定，语义更干净。
 */

export interface Experience {
  state: string
  action: string
  reward: number
}

export interface Candidate {
  action: string
  base_score: number
}

export interface RankedCandidate {
  action: string
  base_score: number
  advantage: number
  normalized_advantage: number
  final_score: number
  support: number
}

export interface RankOptions {
  /** n-gram 阶数。上游用 1（任务相似度）与 4（状态相似度），默认 1 */
  ngram?: number
  /** 相似经验取前 k 条。上游 `retrieval_top_k` 默认 10 */
  top_k?: number
  /** 相似度阈值。上游 `task_similarity_threshold` 默认 0.27（**长文本**，短查询须重标定，见 Q1） */
  threshold?: number
  /** advantage 施加权重。上游 `episode_weight` 1.0–1.5（本实现默认固定 1.0，见 Q2） */
  weight?: number
  /** 是否把记忆里出现过、但不在候选集中的动作补进来（上游那一手，默认关，见 I4） */
  include_memory_candidates?: boolean
}

export interface RankResult {
  /** 实际参与打分的相似经验条数。0 表示空手——调用者应视为「无先验」 */
  used: number
  threshold: number
  /** 参与排序的候选总数（含从记忆补入的） */
  candidate_pool: number
  ranked: RankedCandidate[]
}

const CJK_RE = /[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff]/
const WORD_RE = /[\p{L}\p{N}]/u

/** 判断是否为 CJK（汉字/日文假名）字符——这类文本没有词间空格，须逐字处理 */
function isCJK(ch: string): boolean {
  return CJK_RE.test(ch)
}

/**
 * 切词（D1：中英混合）。
 * 英文/数字按空白切并转小写；CJK 逐字拆出，使 ngram=2 时得到二字组。
 * 纯标点 token 被丢弃（与上游 `isalpha() or isalnum()` 语义一致）。
 */
export function tokenize(text: string): string[] {
  if (!text) return []
  const out: string[] = []
  for (const raw of text.toLowerCase().split(/\s+/)) {
    if (!raw) continue
    let buf = ''
    for (const ch of raw) {
      if (isCJK(ch)) {
        if (buf) {
          out.push(buf)
          buf = ''
        }
        out.push(ch)
      } else {
        buf += ch
      }
    }
    if (buf) out.push(buf)
  }
  return out.filter((t) => WORD_RE.test(t))
}

/** 由 token 序列构造 n-gram；token 数不足 n 时退化为原 token 列表（同上游 `_get_ngrams`） */
export function getNgrams(tokens: string[], n: number): string[] {
  if (n <= 1) return tokens
  if (tokens.length < n) return tokens
  const out: string[] = []
  for (let i = 0; i + n <= tokens.length; i++) {
    out.push(tokens.slice(i, i + n).join(' '))
  }
  return out
}

function countMap(items: string[]): Map<string, number> {
  const m = new Map<string, number>()
  for (const it of items) m.set(it, (m.get(it) ?? 0) + 1)
  return m
}

/**
 * 多重集 Jaccard：交集取 min(count)、并集取 max(count)（同上游 `_jaccard` 的 Counter 语义，
 * 比集合版保留了词频信息）。
 */
export function jaccardTokens(aTokens: string[], bTokens: string[], ngram = 1): number {
  if (aTokens.length === 0 || bTokens.length === 0) return 0
  const a = countMap(getNgrams(aTokens, ngram))
  const b = countMap(getNgrams(bTokens, ngram))
  const keys = new Set<string>([...a.keys(), ...b.keys()])
  let inter = 0
  let union = 0
  for (const k of keys) {
    const x = a.get(k) ?? 0
    const y = b.get(k) ?? 0
    inter += Math.min(x, y)
    union += Math.max(x, y)
  }
  return union > 0 ? inter / union : 0
}

/** 文本级便捷入口 */
export function similarity(aText: string, bText: string, ngram = 1): number {
  return jaccardTokens(tokenize(aText), tokenize(bText), ngram)
}

function mean(xs: number[]): number {
  if (xs.length === 0) return 0
  let s = 0
  for (const x of xs) s += x
  return s / xs.length
}

/**
 * 核心算子：给候选动作重排序。
 *
 * 步骤（顺序固定，与语义文档 §2.1 一致）：
 *   1 检索  当前状态与历史经验做 Jaccard 相似度匹配，取 >= threshold 的前 top_k 条
 *   2 估计  advantage(a) = 动作 a 在相似子集内的平均回报 − 相似子集全局基准
 *   3 重排  final = base_score + weight × normalize(advantage)
 *
 * 空手纪律（I6）：相似子集为空 ⇒ 返回 used:0 且排序等于输入顺序，**不编造分数**。
 */
export function rank(
  state: string,
  candidates: Candidate[],
  experiences: Experience[],
  opts: RankOptions = {},
): RankResult {
  const ngram = opts.ngram ?? 1
  const topK = opts.top_k ?? 10
  const threshold = opts.threshold ?? 0.27
  const weight = opts.weight ?? 1.0
  const includeMemory = opts.include_memory_candidates ?? false

  const stateTokens = tokenize(state)

  const scored = experiences
    .map((e) => ({ e, sim: jaccardTokens(stateTokens, tokenize(e.state), ngram) }))
    .filter((x) => x.sim >= threshold)
    .sort((x, y) => y.sim - x.sim)
    .slice(0, topK)

  // I6：无相似经验 = 无先验。原样返回，不编造
  if (scored.length === 0) {
    return {
      used: 0,
      threshold,
      candidate_pool: candidates.length,
      ranked: candidates.map((c) => ({
        action: c.action,
        base_score: c.base_score,
        advantage: 0,
        normalized_advantage: 0,
        final_score: c.base_score,
        support: 0,
      })),
    }
  }

  // I4：默认不创造候选；开启时把记忆里「均回报为正且不在候选集」的动作以 base_score=0 补入
  const pool: Candidate[] = candidates.map((c) => ({ ...c }))
  if (includeMemory) {
    const known = new Set(pool.map((c) => c.action))
    const byActionAll = new Map<string, number[]>()
    for (const { e } of scored) {
      const arr = byActionAll.get(e.action) ?? []
      arr.push(e.reward)
      byActionAll.set(e.action, arr)
    }
    for (const [action, rewards] of byActionAll) {
      if (!known.has(action) && mean(rewards) > 0) {
        pool.push({ action, base_score: 0 })
      }
    }
  }

  // 按动作聚合相似经验的回报
  const byAction = new Map<string, number[]>()
  for (const { e } of scored) {
    const arr = byAction.get(e.action) ?? []
    arr.push(e.reward)
    byAction.set(e.action, arr)
  }

  // 基准 = 相似子集内**全部**经验的平均回报（同上游 overall_avg_reward 口径，见 D3）
  const baseline = mean(scored.map((x) => x.e.reward))

  // I5：该动作在相似子集里没出现过 ⇒ advantage 恒为 0，退回 base_score
  const advantages = new Map<string, number>()
  for (const c of pool) {
    const rewards = byAction.get(c.action)
    if (!rewards || rewards.length === 0) {
      advantages.set(c.action, 0)
      continue
    }
    advantages.set(c.action, mean(rewards) - baseline)
  }

  // 归一化到 [-1, 1]：正负两侧**各自**除以本侧最大绝对值（对称归一化）
  // 偏离上游 D4：上游只用「最大正值」作分母，混合正负时负 advantage 会越界
  // （实测夹具：duckduckgo=+0.667 → 1.0，parallel=-1.333 → -2.0，跌破下界）。
  // 上游仅在「全负」分支才用负值分母，说明作者本意是对称的——本实现补上。
  const vals = [...advantages.values()]
  const positives = vals.filter((v) => v > 0)
  const negatives = vals.filter((v) => v < 0)
  const posDenom = positives.length > 0 ? Math.max(...positives) : 0
  const negDenom = negatives.length > 0 ? Math.abs(Math.min(...negatives)) : 0

  const ranked: RankedCandidate[] = pool.map((c) => {
    const advantage = advantages.get(c.action) ?? 0
    const norm =
      advantage > 0
        ? posDenom > 0
          ? advantage / posDenom
          : 0
        : advantage < 0
          ? negDenom > 0
            ? advantage / negDenom
            : 0
          : 0
    return {
      action: c.action,
      base_score: c.base_score,
      advantage,
      normalized_advantage: norm,
      final_score: c.base_score + weight * norm,
      support: (byAction.get(c.action) ?? []).length,
    }
  })

  // 稳定排序：final_score 降序，同分时 support 高者优先，再同则保持输入顺序
  ranked.sort((a, b) => {
    if (b.final_score !== a.final_score) return b.final_score - a.final_score
    return b.support - a.support
  })

  return { used: scored.length, threshold, candidate_pool: pool.length, ranked }
}
