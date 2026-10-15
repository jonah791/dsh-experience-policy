/** dsh-experience-policy：经验策略：把「状态→动作→回报」的历史经验转成对当前候选动作的数值加权（JitRL 式 test-time policy optimization 的本地实现，零梯度） */
import type { Context } from "@deepseek-ai/cordis"
import z from "@deepseek-ai/schemastery"
export const name = "agent-experience-policy"
export const inject = [] as const
export interface Config { enabled: boolean }
export const Config = z.object({ enabled: z.boolean().default(true) })
export function apply(ctx: Context, config: Config): void {
  // TODO: 在此实现插件逻辑
  //
  // ⚠ 2026-10-06：删除原骨架的 `ctx.on("ready", ...)` —— **cordis 4 没有 `ready` 事件**
  //   （技能 `dsh-plugin-pitfalls` 已载「cordis4无ready」），原骨架用了它 ⇒ 生成即报
  //   `TS2345: '"ready"' is not assignable to parameter of type 'keyof Events'`。
  //   空 apply 本身能通过类型检查，故此处留空待实现。
  //
  // 当前状态（2026-10-06）：该机制的**同构场景验证已完成且为证伪** —— JitRL 式经验重排在
  //   我的「搜索通道选择」场景不带来增益（n=11 时选对率与基线持平）⇒ **工具层实现待重评**，
  //   勿急于接线。结论见 `experiments/RESULTS.md`。
  void ctx
  void config
}
