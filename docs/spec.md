# 极简最终方案：零成功破冰与零 LLM 归因验证的按需技能学习

> **文档状态**：定稿待执行（面向 ACL 投稿，采用**两阶段逐步迭代策略**；未获启动指令前不改动远程代码或运行在线实验）。  
> **迭代策略**：先在 **Stage 1** 重点验证 **核心创新点 1（无正例全败破冰 + 前缀重放证伪）**，原验证与部署模块先降级为极简基础底座（Eq. 1–6，不过度包装）；待 Stage 1 证实创新点 1 确实有效后，再进入 **Stage 2** 叠加 **机会成本净效用 $U(s)$（Eq. 7）**，并与「多跑几步（`Vanilla-IB`）」及「无 $U(s)$ 的 Stage 1 旧版」做双向对照，证实真有增益才保留。  
> **阅读保证**：全文只有 **6 条基础公式 + 1 条 Stage 2 增量公式、4 个核心超参**，**顶部不设大符号表**——每个符号均在首次出现处及公式正下方就地写明「从哪来 / 怎么算 / 怎么用」，无需往上翻。  
> **模型配置**：底座执行模型与默认假设生成器均采用 **DeepSeek V4.1**（通过用户自有反代接入；记录网关实际返回的精确模型版本标识；本文不写任何 Key 或 URL）。执行期**关闭 Thinking**，仅在离线提假设时**开启 Thinking**（全部推理 Token 计入训练总账）。

---

## 1. 一句话定位与直击的三个真问题

**一句话概括**：在**无初始技能、无规划/检查/裁判大模型**的前提下，允许模型直接从**失败反例**提出可证伪的极简短补丁（打破全败悬崖），再用**零 LLM 执行日志归因的反事实对照**同时验真“原题破冰”与“跨题盲测”（斩断胜利侧虚假记功），最后以**测试期零额外模块开销**的单步按需注入打赢等预算无记忆基线。

它只打三个现有 2026 方法全部没同时解决的真问题：

1. **零成功悬崖（Zero-Success Cliff）**：底座在某类难题上 `0%` 全败（如 ALFWorld `pick_heat 0/8`）时，只从成功轨迹归纳的方法根本学不到任何东西。
2. **胜利侧虚假记功（Victory-Side False Credit）**：只看终局奖励 `0 → 1` 就给补丁记功极其危险——我们在 ALFWorld Pool-2 的 52 对盲测中实测到 **`4/4 = 100%` 的 `0 → 1` 胜场根本没有执行补丁建议的动作**。
3. **预算倒挂（Budget Inversion）**：重型记忆/诊断 Harness 会把 Token 推到“直接给底座多几步（`Vanilla-IB`，EMNLP 2026）”之上——我们在 AppWorld-168 实测 `Recuris` 耗费 `36,641,538` Token（`no_memory` 的 `1.73×`），成功率反而从 `72.62%`（`122/168`）跌到 `55.36%`（`93/168`，`-17.26pp`）。

```mermaid
flowchart TD
    subgraph TRAIN["训练期：单一连续任务流 (q_1, q_2, ...，可用环境官方奖励 R)"]
        A["训练题 q_r 到达 (开头算 1 次嵌入 e(q_r))"] --> B["选至多 1 条同邻域 FIFO 待验技能 s_watch<br/>底座 pi (非思考) 只带正式库 L_ver 跑出基线 tau^empty"]
        B --> C{"跑途中 s_watch 是否命中<br/>触发条件 c_s (且未与正式技能同一步碰撞)?"}
        C -->|"是 (不看奖励盲锁!)"| D["ReplayAndBranch: 程序重放前 t_trig-1 步<br/>(0 前序 LLM), 仅第 t_trig 步注入 g_s 跑后缀 tau^+s"]
        D --> E["零 LLM 日志归因: Eq.(1) 判 W_s / L_s<br/>按 Eq.(3) 早停淘汰或满 n=4 转正"]
        E --> F["移出 L_pend (立即解除反压锁)"]
        C -->|"否"| G{"步骤 3.3: Eq.(4)<br/>本局失败 且 邻域无 pending?"}
        F --> G
        G -->|"是"| H["DeepSeek V4.1 (Thinking) 直接生成<br/>h=(e_h, trigger_py, match_py, guidance)"]
        H --> I["原失败题 ReplayAndBranch 证伪 (最多重试 R_max=3 次)<br/>W_h=1 才准入待验库 L_pend"]
        G -->|"否"| J["进入下一道训练题 q_{r+1}"]
        I --> J
    end

    subgraph TEST["测试期：冻结正式库 L_ver，完全只读 (Agent 不可见奖励 R)"]
        T1["新测试题 q 到达 (算 1 次 e(q))"] --> T2["每步 t: Eq.(5) 纯 Python 查 L_ver 活跃触发集 A_t<br/>(0 规划/检查/裁判 LLM)"]
        T2 --> T3["Eq.(6) A_t 为空则弃权 empty (0 额外 Token)<br/>否则选唯一最高分 s_t^* 仅本步注入一次"]
    end
```

**图内缩写速查**：`q_r` = 第 `r` 道训练题；`e(q_r)` = 题面离线 CPU 嵌入；`s_watch` = 本题唯一监听的 FIFO 待验技能；`pi` = 底座策略（DeepSeek V4.1 非思考）；`L_ver` = 已转正正式库；`L_pend` = 待跨题考核库；`tau^empty / tau^+s` = 无/有目标技能的对照轨迹；`ReplayAndBranch` = 前缀程序强制重放 + 分叉步注入续跑；`c_s / g_s` = 触发条件 / 动作建议；`W_s / L_s` = 执行日志认证的胜场 / 负场；`h` = 新提出的候选假设；`R_max=3` = 原题证伪未过时最多重提次数；`A_t` = 第 `t` 步可触发技能集；`s_t^*` = 当步唯一注入技能（或 `empty` 弃权）。

---

## 2. 一条技能具体长什么样（零手写规则模板，大模型直接生成）

### 2.1 极简三元组表示

**不人工编写任何触发模板表，也不定义绑定特定基准的物体占位符**。每条技能直接由假设生成器（DeepSeek V4.1 Thinking）针对失败轨迹一次性生成，表示为极简三元组：

$$s = (\mathbf{e}_s,\ c_s,\ g_s)$$

- $\mathbf{e}_s$（384 维单位向量）：**从哪来** = 发现该错误的原失败任务指令经本地离线 CPU 模型（`paraphrase-multilingual-MiniLM-L12-v2`，零 LLM Token）编码；**怎么算** = L2 归一化向量；**怎么用** = 划定同类任务邻域（余弦相似度 $\ge \tau = 0.80$）。
- $c_s$（1 行受限安全 Python 布尔函数 `trigger(task, history) -> bool`）：**从哪来** = **直接由大模型生成**，只读取跨基准统一的轨迹日志字段 `(op, args, ok, obs)`（动作/工具名、参数、是否报错、观察文本）；**怎么算** = 输入当前任务与截至第 $t-1$ 步的可见历史 $h_{t-1}$，在只读 AST 白名单沙盒内求值（禁 `import`、循环、文件/网络 IO，耗时 `< 0.1ms`，**0 LLM Token**）；**怎么用** = 精准决定哪一步把提示唤醒给模型看，完全不绑定任何基准。
- $g_s$（自然语言短建议 `guidance` + 1 行安全动作核验 `match(action) -> bool`）：**从哪来** = **直接由大模型生成**；**怎么算** = `guidance` 限 $\le 50$ tokens，直接写明语义前提与修正动作，由底座模型自己结合当前观察填入真实参数/实体名（零正则替换）；`match(action)` 为 1 行同款只读 AST 沙盒布尔表达式，供零 LLM 日志归因核验 $A_s$ 与 $F_s$；**怎么用** = 触发当步把 `guidance` 临时注入 Prompt 一次，结束后用 `match` 自动查日志。

> **2 条极简安全守门（0 LLM 调用，通用全部基准）**：① `trigger` 与 `match` 必须通过 AST 只读白名单且在原轨迹上无运行异常；② **防作弊非空泛检查**：`match(action)` 必须对原基线轨迹出错/分叉步的旧动作返回 `False`（杜绝模型偷懒写 `return True` 骗过 $A_s = 1$）。

### 2.2 跨基准真实样例（同一套结构，零基准硬编码）

| 基准 | `trigger(task, history)`（即 $c_s$） | `guidance` + `match(action)`（即 $g_s$） |
|---|---|---|
| **ALFWorld**（具身文本） | `history and history[-1].op == "take" and "heat" in task.lower()` | `guidance`: 拿取目标后先用微波炉加热，再放到目标位置。<br/>`match`: `action.op == "heat"` |
| **AppWorld**（多应用 API） | `history and history[-1].op == "gmail.search_messages" and len(history[-1].obs) > 500` | `guidance`: 返回结果可能已满单页，请递增 `page_index` 继续翻页拉全。<br/>`match`: `action.op == "gmail.search_messages" and "page_index" in action.args` |

---

## 3. 训练期完整时间线（单一连续流，无断层）

训练时只维护 **2 个技能池**：
- **正式库 $\mathcal{L}_{\text{ver}}$**：已通过考核的技能（可以在训练主跑和测试期使用）；
- **待验库 $\mathcal{L}_{\text{pend}}$**：刚在原失败题上破冰成功、正在等跨题盲测考核的候选技能（**不进主跑，只做考核**）。

当第 $r$ 道训练题 $q_r$ 到达时，系统按顺序严格走完 **3.1 → 3.2 → 3.3** 三步：

### 3.1 主跑、「按步触发 FIFO 盲锁」与前缀强制重放（`ReplayAndBranch`）

> **Stage 1 v2 修订说明（`stage1_v2_trigger_first`，保留 `stage1_v1_tau_gated` 作消融）**：在 24 题 `v1` 预实验（`Qwen3-Embedding-4B`）中，原开题固定单候选 FIFO 策略使 `s_006` 独占 `8/11` 次盯防却 `0` 触发。`v2` 仅做两项最小改动：① **Trigger-first 盲锁与部署**：待验验证和正式部署均取消 embedding 硬门槛，每步动作执行前扫描可见历史，首个命中且无正式技能碰撞的步骤按 FIFO 锁定唯一候选（锁定后不可变更，每题至多 1 次跨题分叉，正式部署仍按 `(wins 降序, sim 降序, id 升序)` 排序）；② **Proposer 泛化约束与预算**：保持 `reasoning_effort=medium`，`max_tokens` 提至 `16384`，要求 `trigger_py` 优先依赖可复用 API/状态/错误类型，`guidance`/`match_py` 禁止硬编码实例值。合成反压（`τ=0.80`）、`n=4, k=2, R_max=3` 及归因准入规则全部不变。

1. **每题仅算 1 次嵌入，按步扫描待验库盲锁唯一目标（$O(1)$ 反事实上限）**：题目 $q_r$ 到达时仅在开头算 1 次 $\mathbf{e}(q_r)$（供合成反压与排序使用）。主跑过程中每步动作执行前基于 $h_{t-1}$ 按 FIFO 扫描 $\mathcal{L}_{\text{pend}}$（`v1` 消融仅盯开题余弦 $\ge \tau$ 的最早 1 条），首个存在命中且无正式技能注入的步骤即锁定最早命中的唯一候选 $s_{\text{watch}}$ 与 $t_{\text{trig}}$；**锁定后绝不换人，每题额外反事实上限严格 $\le 1$ 条**。
3. **前缀程序强制重放（`ReplayAndBranch`，0 次前序 LLM 调用）**：基线轨跑完后，不从第 0 步重新调大模型重跑，而是：
   - 重置环境至 $q_r$ 初态，**由程序直接顺序重放基线前 $t_{\text{trig}}-1$ 步的动作 $a_1, \dots, a_{t_{\text{trig}}-1}$**（**0 次前序 LLM Token**，并核对观察哈希确认前缀 100% 一致；对带 LLM 模拟顾客的环境如 τ²-bench，则重放前 $t_{\text{trig}}-1$ 步确定性工具调用并直接复用已录对话前缀）；
   - **到第 $t_{\text{trig}}$ 步时，把 $g_s$ 的自然语言提示临时塞进 Prompt 一次**，由底座模型 $\pi$ 自己读完后生成第 $t_{\text{trig}}$ 步动作并续跑完后缀，得到实验轨迹 $\tau^{+s}$。

**三类技能组合规则（不留死角）**：

| 组合情形 | 处理规则 | 原因 |
|---|---|---|
| **`待验 + 待验`** | **严格禁止同题组合**（每题最多只盯 1 条 `s_watch`） | 防止两条未验证技能混在同一局造成因果混淆 |
| **`正式 + 待验`** | **允许跨步共存；同一步碰撞时正式技能优先（该步不盲锁）** | 两条臂共享同一冻结 $\mathcal{L}_{\text{ver}}$，恰好检验新候选 $s$ 相对现有正式库的**边际净增益与兼容性**（与旧技能冲突掉分立刻被 $L_s=1$ 拦截） |
| **`正式 + 正式`** | **同一步禁止组合（Eq. 6 取 Top-1）；不同步自然接力** | 避免同一步上下文互压；因注入仅维持单步，不同步可自然接力且后入库者已在先入库者背景下通过零伤害验证 |

### 3.2 基础验证底座：零 LLM 双侧执行日志归因与唯一准入规则（Stage 1 降级为基础实现）

不调用任何 Judge 大模型，直接比较配对轨迹 $(\tau^{\emptyset}, \tau^{+s})$ 的官方奖励和执行日志，算出单对认证胜场 $W_s$ 与认证负场 $L_s$：

$$W_s = \mathbb{I}\big[\,R(\tau^{+s}) > R(\tau^{\emptyset}) \;\land\; A_s \;\land\; D_s \;\land\; \neg F_s\,\big], \qquad L_s = \mathbb{I}\big[\,R(\tau^{+s}) < R(\tau^{\emptyset}) \;\land\; \tau^{+s} \neq \tau^{\emptyset}\,\big] \tag{1}$$

**符号就地说明（Eq. 1）**：
- $\mathbb{I}[\cdot]$（指示函数）：**从哪来** = 数学标准记号；**怎么算** = 括号内条件全真为 `1`，否则为 `0`；**怎么用** = 把定性条件变成可累加的 `0/1` 计数。
- $\tau^{\emptyset},\ \tau^{+s}$（两条配对轨迹）：**从哪来** = 步骤 3.1 经 `ReplayAndBranch` 跑出；**怎么算** = 共享完全相同的前 $t_{\text{trig}}-1$ 步前缀，仅在第 $t_{\text{trig}}$ 步分别不注入 / 注入 $g_s$ 后由 $\pi$ 续跑完后缀；**怎么用** = 读终局奖励并比对动作分叉。
- $R(\tau^{+s}),\ R(\tau^{\emptyset}) \in [0, 1]$（环境官方终局奖励）：**从哪来** = 固定版本 Benchmark 评分器；**怎么算** = 轨迹结束时由环境给出（如 ALFWorld 为 `0` 或 `1`）；**怎么用** = 判断注入 $s$ 后结果变好还是变坏。
- $A_s \in \{0, 1\}$（真执行标志）：**从哪来** = $\tau^{+s}$ 日志；**怎么算** = 触发步 $t_{\text{trig}}$ 之后是否确实出现过满足 `match(action) == True` 且环境无报错（`ok=1`）的动作；**怎么用** = 挡掉“压根没照做却碰巧赢了”的假功劳。
- $D_s \in \{0, 1\}$（首分叉归因标志）：**从哪来** = 两条轨迹动作序列比对；**怎么算** = $\tau^{+s}$ 与 $\tau^{\emptyset}$ 首次走出不同动作的那一步，是否**正好就是**满足 `match(action)` 的那一步（或紧接其前 1 步的合法准备动作）；**怎么用** = 挡掉“前面不知为何乱走岔了、后来顺便做了一下 $g_s$”的归因歧义。
- $F_s \in \{0, 1\}$（失败兜底标志）：**从哪来** = $\tau^{+s}$ 日志；**怎么算** = 第一次满足 `match(action)` 的动作是否被环境判错失败（`ok=0`）；**怎么用** = 只要照做失败了，哪怕 Actor 后来自己绕路赢了，也标 $F_s=1$（$\neg F_s = 0$），拒绝把 Actor 兜底记成技能的功劳。
- $W_s,\ L_s \in \{0, 1\}$（本对认证胜/负）：**从哪来** = 本式输出；**怎么算** = $W_s=1$ 必须赢且三条件全过，$L_s=1$ 只要变差且轨迹确实分叉了就算有害干扰；**怎么用** = 分别送入 Eq. (3) 决定准入/淘汰，并配合 Eq. (2) 统计虚假记功率。

**本对归因结果真值表（全部 6 种情况）与真实 ALFWorld 案例**：

| 情况 | 奖励变化 | 执行日志事实 | $W_s / L_s$ | 处置 / 真实案例 |
|---|---|---|:---:|---|
| 1. 故障或前缀漂移 | 任意 | 网关报错或 $t<t_{\text{trig}}$ 前缀不一致 | 不计 | 丢弃重来，不污账本 |
| 2. **真因果胜场** | $R^{+s} > R^{\emptyset}$ | $A_s=1,\ D_s=1,\ F_s=0$ | **`1 / 0`** | 有效胜场 `+1` |
| 3. **虚假记功（未执行）** | $R^{+s} > R^{\emptyset}$ | $A_s = 0$（从未照做） | **`0 / 0`** | **拦截！** 案例：ALFWorld `p_016`（建议 `go to ottoman 1`，浴室无此物，模型改走 `cart 1` 赢了） |
| 4. **歧义 / 失败兜底** | $R^{+s} > R^{\emptyset}$ | $D_s = 0$ 或 $F_s = 1$ | **`0 / 0`** | **拦截！** 不把蒙对或兜底记功 |
| 5. **有害干扰** | $R^{+s} < R^{\emptyset}$ | $\tau^{+s} \neq \tau^{\emptyset}$（注入带偏） | **`0 / 1`** | **早停淘汰！** 案例：ALFWorld `p_001`（照做 `go to drawer 2` 报 `Nothing happens.`，破坏原成功局） |
| 6. 平局 / 同轨 | $R^{+s} = R^{\emptyset}$ 或同轨 | 无实质结果差异 | **`0 / 0`** | 不走“省 Token 旁路”，记平局 |

为了在论文里直接定量证明现有 Outcome-only 门控有多严重，用同一批配对日志顺手报告诊断指标**虚假记功率（False Credit Rate）**：

$$\operatorname{FCR} = \frac{\sum \mathbb{I}\big[\,R(\tau^{+s}) > R(\tau^{\emptyset}) \;\land\; W_s = 0\,\big]}{\sum \mathbb{I}\big[\,R(\tau^{+s}) > R(\tau^{\emptyset})\,\big]} \tag{2}$$

**符号就地说明（Eq. 2）**：
- $\sum$（跨所有有效配对求和）：**从哪来** = 整轮实验所有无故障、前缀一致的配对；**怎么算** = 分子数“只看终局奖励算赢（$R^{+s} > R^{\emptyset}$）、但按 Eq. (1) 根本没过执行归因（$W_s=0$）”的对数，分母数“只看终局奖励算赢”的总对数（分母为 0 记 `N/A`）；**怎么用** = 纯诊断指标，不参与准入决策。在之前 ALFWorld 52 对实验中，`FCR = 4/4 = 100%`。

跨 $n$ 对盲测任务的**唯一准入规则**（出现第 1 个 $L_s = 1$ 立刻**早停淘汰**，不浪费剩余配对，也不搞边界改写死循环）：

$$\operatorname{Admit}(s) = \mathbb{I}\!\left[\,\sum_{i=1}^{n} W_s^{(i)} \ge k \;\land\; \sum_{i=1}^{n} L_s^{(i)} = 0\,\right] \tag{3}$$

**符号就地说明（Eq. 3）**：
- $W_s^{(i)},\ L_s^{(i)} \in \{0, 1\}$：**从哪来** = 候选 $s$ 第 $i$ 道盲锁任务经 Eq. (1) 算出的认证胜/负；**怎么算** = 逐对累加；**怎么用** = 判断是否转正。
- $n$（**核心超参，默认 `4`**）：**从哪来** = 工程准入样本量；**怎么算** = 固定盲锁 4 道会触发 $s$ 的训练题；**怎么用** = 攒满 4 对有效评估才允许转正（若途中出现 $L_s^{(i)}=1$ 直接提前判负终止）。
- $k$（**核心超参，默认 `2`**）：**从哪来** = 防随机噪声误放行；**怎么算** = 至少 2 对真因果胜场且 0 负场；**怎么用** = 若按对称噪声示例 $P(W)=P(L)=0.1, P(T)=0.8$ 估算，`n=3, k=1` 假放行率高达 `21.7%`，收紧到 `n=4, k=2` 后降为 **`4.17%`**（*注：此为示例模型，最终论文结论仍须靠独立留出测试集验证*）。
- $\operatorname{Admit}(s) \in \{0, 1\}$：**怎么用** = 为 `1` 移入正式库 $\mathcal{L}_{\text{ver}}$（记下它的累计净胜场 $\sum W_s^{(i)}$ 供测试期排序）；为 `0` 移入归档淘汰永不召回。**无论转正还是淘汰，都立刻把 $s$ 从待验库 $\mathcal{L}_{\text{pend}}$ 移出，解除该邻域的反压锁！**

### 3.3 核心创新点 1：无正例全败破冰（反压门 + 原题前缀重放证伪）

解决你指出的核心死结：**绝不等“先有成功轨迹才准提取”，而是专门在失败题（哪怕 `0%` 全败！）上提出可被环境证伪的极简假设。**

第 $r$ 道训练题在步骤 3.1 跑完基线 $\tau^{\emptyset}$（及步骤 3.2 可能刚解除某个反压锁）后，用一条公式决定要不要调用假设生成器：

$$\operatorname{Synthesize}(q_r) = \mathbb{I}\Big[\,R(\tau^{\emptyset}) < \theta_{\text{win}}\,\Big] \;\cdot\; \mathbb{I}\Big[\,\nexists\, s \in \mathcal{L}_{\text{pend}}:\ \cos\!\big(\mathbf{e}(q_r),\ \mathbf{e}_s\big) \ge \tau\,\Big] \tag{4}$$

**符号就地说明（Eq. 4）**：
- $\operatorname{Synthesize}(q_r) \in \{0, 1\}$：**从哪来** = 本式输出；**怎么算** = 两个条件相乘，必须同时为 `1` 才调用一次假设生成器；**怎么用** = 控制什么时候允许从失败题破冰提假设。
- $R(\tau^{\emptyset}) < \theta_{\text{win}}$（基线失败判定）：**从哪来** = 步骤 3.1 的基线奖励与环境成功标准线 $\theta_{\text{win}}$（二值环境如 ALFWorld/AppWorld/τ²-bench 直接取 `1.0`，不是待调超参）；**怎么算** = 底座这局没做对即为 `1`；**怎么用** = **专攻模型不会做的题（含 `0%` 全败题）**，本来就会做的简单题天然不浪费 Token。
- $\mathbf{e}(q_r),\ \mathbf{e}_s$（384 维单位向量）：**从哪来** = 本地 CPU MiniLM 对当前题指令 $q_r$ 和待验技能 $s$ 原题指令的编码；**怎么算** = 内积余弦相似度 $\cos(\mathbf{e}(q_r), \mathbf{e}_s)$；**怎么用** = 判断 $q_r$ 是否和待验技能 $s$ 属于同一类任务。
- $\tau$（**核心超参，默认 `0.80`**）：**从哪来** = 多语言 MiniLM 相似度经验值；**怎么算** = 余弦 $\ge \tau$ 视为同邻域；**怎么用** = 实施**验证反压**（$\nexists$ 表示“不存在”）：只要同邻域已经有 1 条技能还在 $\mathcal{L}_{\text{pend}}$ 接受 4 题盲测，就暂时锁住不重复提新草稿；一旦该技能在步骤 3.2 转正或淘汰解锁，若当题基线本身失败则在当题 3.3 当场重提，否则自然顺延到该邻域下一道基线失败题触发。

当 $\operatorname{Synthesize}(q_r) = 1$ 时，执行**极简原题反例证伪**（复用步骤 3.1 同一个 `ReplayAndBranch`，**不叠加额外门限分支**）：

1. **直接生成极简假设**：把失败轨迹 $\tau^{\emptyset}$ 交给假设生成器（默认 **DeepSeek V4.1 Thinking**，允许返回 `abstain` 拒签），让它针对失败反例直接输出 1 条假设 $h = (\mathbf{e}(q_r), c_h, g_h)$（过 §2.1 的 AST 沙盒与防作弊检查，且 `guidance` $\le 50$ tokens）。
2. **在原失败题 $q_r$ 上前缀重放证伪**：先在 $\tau^{\emptyset}$ 上 0 毫秒跑 `c_h` 找首次触发步 $t_{\text{trig}}$（若压根未触发则 0 次 rollout 直接判 $W_h=0$）；触发后调用 **`ReplayAndBranch`**（程序强制重放前 $t_{\text{trig}}-1$ 步、0 前序 Token，仅第 $t_{\text{trig}}$ 步注入 $g_h$ 续跑），套用 **Eq. (1)** 判 $W_h$：
   - **若 $W_h = 1$**（不仅把原反例 `0 → 1` 救活了，而且日志证实真照做 $g_h$、无报错无兜底）$\implies$ 写入待验库 $\mathcal{L}_{\text{pend}}$，挂上反压锁，等待后续同类训练题通过 3.1–3.2 接受 $n=4$ 道盲测；
   - **若 $W_h = 0$** $\implies$ 直接把刚才失败的尝试轨迹交回生成器，最多重提 **$R_{\max} = 3$** 次（**核心超参，默认 `3`**）；若耗尽重试后仍为 $W_h = 0$，直接丢弃，不入 $\mathcal{L}_{\text{pend}}$。

---

## 4. 测试期部署：Stage 1 基础底座与 Stage 2 机会成本增量模块

### 4.1 Stage 1 基础部署底座：零辅助 LLM 的单步按需触发与显式弃权

训练结束后，**丢掉待验库 $\mathcal{L}_{\text{pend}}$，永久锁死正式库 $\mathcal{L}_{\text{ver}}$**。测试期完全只读（Agent 读不到官方奖励 $R$，不改任何库），**辅助模块开销 $T_{\text{module}} \equiv 0$**（零规划 LLM、零检查 LLM、零裁判 LLM）。

在每道未见测试题 $q$ 开头算 1 次嵌入 $\mathbf{e}(q)$，之后每步 $t$ 用不到 1 毫秒纯 Python 算出本步可触发集合：

$$\mathcal{A}_t = \big\{\,s = (\mathbf{e}_s, c_s, g_s) \in \mathcal{L}_{\text{ver}} \;\big|\; c_s(h_{t-1}) = 1 \;\land\; s \text{ 在本局尚未触发过}\,\big\} \tag{5}$$

> *注：在 `stage1_v2_trigger_first` 中已取消部署侧 $\cos(\mathbf{e}(q), \mathbf{e}_s) \ge \tau$ 硬门槛，嵌入相似度仅作为 Eq. (6) 的排序键；原 `stage1_v1_tau_gated` 保留为消融选项。*

**符号就地说明（Eq. 5）**：
- $\mathcal{A}_t$：**从哪来** = 本式筛选结果；**怎么算** = 扫一遍已转正正式库 $\mathcal{L}_{\text{ver}}$，只保留同时过三关的技能——① 属于同类任务（余弦 $\ge \tau=0.80$）；② 大模型生成的安全 Python 触发条件成立（$c_s(h_{t-1})=1$）；③ **本局还没触发过**（每条技能每局至多触发 1 次，天然防死循环，无需额外冷却超参）；**怎么用** = 送入 Eq. (6) 决定本步注不注入。
- $\mathbf{e}(q),\ \mathbf{e}_s,\ c_s,\ h_{t-1},\ \tau$：同 §2.1 与 Eq. (4)——分别为测试题与技能原题的本地 CPU 嵌入、安全 Python 触发函数、第 $t$ 步前可见历史、以及共享邻域阈值 `0.80`。

随后按下面唯一规则选出本步注入项：

$$s_t^* = \begin{cases}
\emptyset, & \mathcal{A}_t = \emptyset, \\
\arg\max_{s \in \mathcal{A}_t}\ \text{score}(s, q), & \mathcal{A}_t \neq \emptyset,
\end{cases} \tag{6}$$

**符号就地说明（Eq. 6）**：
- $s_t^*$：**从哪来** = 本式输出；**怎么算** = 当活跃集 $\mathcal{A}_t$ 为空时选显式弃权 $\emptyset$（什么都不加进 Prompt，与 `No Memory` 逐字符相同，**0 额外 Token**）；非空时挑得分最高的那 1 条；**怎么用** = 若非空，**只在第 $t$ 步当次 Prompt 末尾临时附上 $g_s$（$\le 50$ tokens）**，第 $t+1$ 步就撤掉，绝不污染后续历史，也不像 Step-0 常驻注入那样每步重复烧钱（如 20 步局常驻 2 条 50-token 技能每局白花 `2,000` Token，而单步瞬时注入触发 1 次只花 `≤50` Token，未触发局为 `0`）。
- $\text{score}(s, q)$（确定性排序键，零新超参）：**怎么算** = Stage 1 基础版取三元组 `（训练期认证胜场数, cos(e(q), e_s), 字典序最小 ID）`，Stage 2 替换为下节的机会成本净效用 $U(s)$ 作第一键；**怎么用** = 完全消除技能库存储顺序对结果的影响。

### 4.2 Stage 2 增量模块：机会成本净效用 $U(s)$ 与预算弃权（待 Stage 1 跑出效果后再叠加验证）

> **迭代原则**：Stage 1 **暂不启用本节**，先单独验证核心创新点 1 是否有效；若 Stage 1 有效，再启用本节并**同时对比 `Vanilla-IB`（多跑几步）与 Stage 1 基础版（无 $U(s)$）**，实测 $U(s)$ 确有净增益才正式纳入。

借鉴微观经济学的**机会成本（Opportunity Cost）**思想，正面回答 EMNLP 2026 的问题——*“把 Token 花在一条技能上，值不值得替代把同样 Token 给底座多跑几步？”* 利用 Stage 1 已经跑完的训练轨迹与盲测配对（**0 额外 rollout、0 新超参**），定义技能 $s$ 的机会成本净效用：

$$U(s) = \widehat{\Delta R}(s) - \lambda_{\text{base}} \cdot \max\!\big(0,\ \widehat{\Delta T}(s)\big) \tag{7}$$

**符号就地说明（Eq. 7）**：
- $\widehat{\Delta R}(s)$（平均因果净增益）：**从哪来** = 步骤 3.2 已完成的 $n$ 对盲测日志；**怎么算** = $\frac{1}{n}\sum_{i=1}^n (W_s^{(i)} - L_s^{(i)})$；**怎么用** = 衡量每触发一次 $s$ 带来的平均成功率提升。
- $\widehat{\Delta T}(s)$（平均净 Token 变化）：**从哪来** = 同一批 $n$ 对盲测的 Actor 原始 Token 记录；**怎么算** = $\frac{1}{n}\sum_{i=1}^n \big(T_{\text{actor}}(\tau^{+s}_i) - T_{\text{actor}}(\tau^{\emptyset}_i)\big)$（好技能避免兜圈时甚至 $< 0$，此时 $\max(0,\cdot)=0$ 不罚分）；**怎么用** = 衡量技能额外消耗了多少推理预算。
- $\lambda_{\text{base}}$（底座机会成本率，零调参）：**从哪来** = 底座在训练主跑上的自然步数—成功率曲线（对应 `Vanilla-IB` 局部斜率）；**怎么算** = 底座每多花 1 单位 Token（多跑几步）平均换来的成功率增量 $\frac{\Delta \text{SR}_{\text{base}}}{\Delta T_{\text{base}}}$；**怎么用** = 把 $\widehat{\Delta T}(s)$ 折算成“如果把这些 Token 让底座多跑几步本来能拿到的成功率”。
- $U(s)$（机会成本净效用）：**怎么用** = Stage 2 中做三件轻量替换——① **准入加严**：在 Eq. (3) 基础上额外要求 $U(s) > 0$（跑赢 `Vanilla-IB` 汇率才入库）；② **触发排序**：Eq. (6) 第一排序键由胜场数换为 $U(s)$；③ **剩余步数弃权**：在 Eq. (5) 中若当前剩余步数 $H_{\max} - t$ 小于该技能在盲测胜场中实测的平均后缀步数 $\bar{L}_{\text{suf}}(s)$，直接显式弃权 $\emptyset$，防止残局强行触发导致超时掉分。

**双账本成本透明约定（对齐 EMNLP 2026）**：
- **部署期单题总成本** $T_{\text{deploy}} = T_{\text{actor}} + T_{\text{module}}$：这里 $T_{\text{actor}}$ 是底座所有 `prompt + completion` 原始 Token（不扣 Cache 折扣），$T_{\text{module}} \equiv 0$。
- **训练期总成本** $T_{\text{train}}$：完整计入所有主跑、**全部 Thinking 推理 Token**、原题证伪重试以及所有盲测反事实配对的原始 Token，绝不隐瞒离线采集开销。

---

## 5. 端到端极简伪代码（与 §3–§4 逐行对应）

```text
# ================== Phase A: 训练期 (单一连续流，可用官方奖励 R) ==================
Init: L_ver = [], L_pend = [], T_train = 0

for each task q_r in Train_Stream:
    e_q = EmbedCPU(q_r)                                                  # 每题只在开头算 1 次嵌入
    s_watch = FirstFIFO([s for s in L_pend if cos(e_q, s.e) >= tau])     # 最多盯 1 条 FIFO 待验技能

    # 3.1 只带正式库 L_ver 主跑，途中顺便监听 s_watch (不看奖励盲锁，同一步正式优先)
    tau_0, R_0, t_trig, tok_0 = RunMainAndWatch(q_r, e_q, L_ver, s_watch)
    T_train += tok_0

    if s_watch is not None and t_trig is not None:                       # 3.1 前缀强制重放 (0 前序 LLM)
        tau_1, R_1, ok_rep, tok_1 = ReplayAndBranch(q_r, tau_0, L_ver, s_watch, t_trig)
        T_train += tok_1
        if ok_rep and not infra_err(tau_0, tau_1):                       # 3.2 零 LLM 双侧执行归因
            W_s, L_s = LogAttribute(tau_0, tau_1, R_0, R_1, s_watch, t_trig) # Eq. (1): 判 A_s, D_s, ¬F_s
            s_watch.wins += W_s; s_watch.losses += L_s; s_watch.pairs += 1
            if s_watch.losses >= 1 or s_watch.pairs == n:                # Eq. (3): 1负早停 / 满 n=4 结算
                L_pend.remove(s_watch)                                   # 无论结果立刻解除反压锁
                if s_watch.losses == 0 and s_watch.wins >= k:            # k=2 且 0 负场 -> 转正
                    L_ver.append(s_watch)

    # 3.3 Eq. (4): 本局失败 且 邻域无 pending -> 反例驱动合成 (无需成功正例!)
    if R_0 < theta_win and not any(cos(e_q, s.e) >= tau for s in L_pend):
        prev_fail = None
        for attempt in range(1 + R_max):                                 # 极简 R_max=3，无多余门限
            h, tok_p = ProposeSkill(q_r, tau_0, prev_fail)               # DeepSeek V4.1 Thinking 直接生成
            T_train += tok_p
            if h is None or not PassSandboxAndAntiCheat(h, tau_0): break # 拒签 / AST 违规 / 空泛 match
            t_h = FirstTriggerStepCPU(h, tau_0)                          # 0 ms 在原轨迹找触发步
            if t_h is None:
                prev_fail = "untriggered"; continue                      # 未触发: 0 次 rollout
            tau_h, R_h, ok_rep, tok_h = ReplayAndBranch(q_r, tau_0, L_ver, h, t_h)
            T_train += tok_h
            if ok_rep and LogAttribute(tau_0, tau_h, R_0, R_h, h, t_h)[0] == 1: # W_h == 1 破冰成功
                L_pend.append(h); break                                  # 入待验库并挂反压锁
            prev_fail = tau_h                                            # 失败则交回重试 (至多 R_max=3 次)

# ================== Phase B: 测试期 (冻结 L_ver，T_module == 0) ==================
for each task q in Test_Set:
    e_q = EmbedCPU(q); h_hist = [env.reset(q)]; used = set()             # 每题只在开头算 1 次嵌入
    for t in range(1, H_max + 1):
        A_t = [s for s in L_ver                                          # Eq. (5): 纯 Python 筛活跃集
               if cos(e_q, s.e) >= tau and s.c(q, h_hist) and s not in used]
        if not A_t:
            s_star = None                                                # Eq. (6): 显式弃权 (0 额外 Token)
        else:
            s_star = max(A_t, key=lambda s: (s.wins, cos(e_q, s.e), -lex(s.id)))
            used.add(s_star)
        a_t = ActorStep(pi, h_hist, inject_once=s_star)                  # 仅本步注入一次，下步撤掉
        o_t, ok_t, done = env.step(a_t)
        h_hist.append((a_t, ok_t, o_t))
        if done: break
    ReportOfficialScore(q, env.official_reward())                        # Agent 全程不可见奖励 R
```

---

## 6. 创新性防撞车核对表（明确划清边界）

| 2026 最强近亲论文 | 它已做了什么（我们明确**不**抢的） | 它没做的（我们的真正空白点） |
|---|---|---|
| **Recuris** (`arXiv:2608.24876`) | 四元组工作记忆 Harness + Meta-Agent 定位 + Outcome 留出验证门控 | ① 依赖重型运行时开销（AppWorld 实测 `1.73×` Token, `-17.26pp`）；② 验证门控只看终局分，**无法拦截胜利侧 `False Credit`** |
| **SkillPlumber** (`arXiv:2611.25429`) | 对已有技能文档 $S_0$ 用 LLM 标 `follow / not-follow / not covered` 多轮修订 | ① 需要初始技能文档；② **首次通过即停（只查败不查胜）**；③ 额外修订 Token 约 2/3 烧在 LLM 覆盖率裁判上 |
| **Forth-and-Back** (`arXiv:2612.12383`) | 成功轨迹诱导技能 + 失败轨迹 LLM 逐步回溯改技能 | ① Forth 仍**只能从成功轨迹学**（解不了 `0%` 全败悬崖）；② **无同初态反事实配对验真** |
| **SkillRevise** (`arXiv:2606.01139`) | 依据执行轨迹修订 LLM 初拟技能，首次通过即停 | 同上：无 `0%` 全败破冰、无胜利侧反事实归因、无零辅助部署 |
| **AMD** (`arXiv:2608.07169`) | 强 Teacher 蒸馏分层记忆给 4B–8B 小模型 | 我们默认用**同模型 Thinking 提假设**（完全避开强 Teacher 蒸馏叙事），并把强模型设为执行鸿沟对比轴 |

---

## 7. 实验协议与止损门（DeepSeek V4.1 反代）

### 7.1 四项核心超参（全文仅此 4 个，零隐藏魔法数）

| 参数 | 默认值 | 作用 |
|---|---:|---|
| $\tau$ | `0.80` | 同类任务余弦邻域阈值（同时管反压范围、盲锁匹配与测试期初筛） |
| $R_{\max}$ | `3` | 原失败题证伪未过时，最多交回失败轨迹重提次数（无额外分支门限） |
| $n$ | `4` | 待验技能事前盲锁定的独立训练配对任务数 |
| $k$ | `2` | 转正所需的最小真因果认证胜场数（且零认证负场） |

### 7.2 底座与 Proposer 冒烟策略（先诊断，再赌主线）

- **底座执行器**：`DeepSeek V4.1`（关闭 Thinking），接用户反代；开启连续 3 次 0-token/402/5xx 熔断保护；
- **开跑前必做的 2 步低成本检查**：
  1. **确定性单测（0 Token）**：验证 AST 只读白名单沙盒、`match` 防作弊非空泛检验、`ReplayAndBranch` 确定性前缀重放、`Eq. (1)` 全部 6 行真值表。
  2. **`0%` 全败悬崖冒烟**：先测 `DeepSeek V4.1`（非思考）在候选基准上的基线失败分布，挑出全败题测试 **`DeepSeek V4.1 Thinking` Proposer**——若能破冰 `W_h=1`，锁定**单模型 Thinking** 为主线（最抗审稿）；若单模型 Thinking 触及能力天花板，如实记录该发现，并切换为**更强外部 Proposer** 做对照（代码零改动），重点凸显执行归因验证器如何过滤强弱执行鸿沟。

### 7.3 分阶段对照实验矩阵（先验 Stage 1，再叠 Stage 2 做双向对比）

#### Stage 1（核心创新点 1 + 基础底座验证）

| 组别 | 设置说明 | 核心检验目标 |
|---|---|---|
| **Arm 1: `No Memory`** | 纯底座 `DeepSeek V4.1`（非思考），标准步数上限 | 下界参考 |
| **Arm 2: `Vanilla-IB`（多跑几步）** | 无技能库，提高步数上限使平均 $T_{\text{deploy}} \ge$ 我方（EMNLP 2026） | **必须正面击败的等预算公平基线** |
| **Arm 3: `Outcome-only`** | 同提取/部署，但 `Eq. (1)` 只看 $R^{+s} > R^{\emptyset}$ 不查 $A_s, D_s, \neg F_s$ | 单独度量消除胜利侧虚假记功（`FCR`）的净增益 |
| **Arm 4: `Ours-Stage1`（基础版）** | 核心创新点 1 + 基础归因/部署底座（Eq. 1–6，**不含 $U(s)$**，$T_{\text{module}} \equiv 0$） | **先验证核心创新点 1 能否破冰并跑赢基线** |

#### Stage 2（待 Stage 1 有效后，叠加机会成本 $U(s)$ 做双向验证）

| 组别 | 设置说明 | 核心检验目标 |
|---|---|---|
| **Arm 5: `Ours-Stage2`（+$U(s)$ 版）** | 在 `Ours-Stage1` 基础上启用 §4.2 的 `Eq. (7)`（$U(s) > 0$ 准入、按 $U(s)$ 排序、剩余步数弃权） | **严格双向对照**：① 对比 **`Vanilla-IB`（多跑几步）** 检验等 Token 胜负；② 对比 **`Ours-Stage1`（老版基础准入/排序，无 $U(s)$）** 检验 $U(s)$ 到底有没有真实净增益 |

- **关键消融**：① 去源题证伪与反压（验证创新点 1 反压与原题证伪作用）；② 去胜利侧执行归因（即 `Arm 3: Outcome-only`）；③ Step-0 常驻注入（对比单步瞬时触发）；④ `Ours-Stage2` vs `Ours-Stage1`（单独检验 $U(s)$ 净价值）。

### 7.4 事前锁定的 Go / No-Go 止损线

1. **Stage 1 放行门**：只有 `Ours-Stage1` 在独立测试集上证明核心创新点 1 确实能破开失败悬崖并产生有效技能，才进入 Stage 2 叠加 $U(s)$；
2. **Stage 2 双向验收门**：若 `Ours-Stage2` 相对 `Ours-Stage1` 没有带来更高成功率或更低部署 Token，直接判定 $U(s)$ 无效并舍弃，不强行保留；
3. **等预算硬红线**：若最终方案在独立留出测试集上未能在**相同或更低 $T_{\text{deploy}}$** 下战胜 `Vanilla-IB`（多跑几步），如实报告负结果，不堆新模块掩盖；
4. 若 `Outcome-only` 与我方选出完全相同的正式库 $\mathcal{L}_{\text{ver}}$，不把相同分数包装成归因优势；若某基准底座已接近满分（无足够失败样本），直接切换至真正有失败空间的基准。

---

## 8. Stage 1 v3 修订说明（`stage1_v3`：方案 A 正式判分，方案 B 仅离线只读对照）

为保留 `v1`/`v2` 代码路径、提示词、断点与历史结果完全不变，`stage1_v3` 作为独立版本新增实现（**不实现** PrepChain、依赖图、准备链窗口、领域规则库、休眠规则或新的正式判分超参）：

1. **基准无关的有序动作事实（`ActionAttempt`）**：
   - 区分决策步与步内有序动作尝试：`(step, event_index, op, target, params, ok, rejected)`，严格 7 字段白名单并在入盘/跨进程前脱敏（先正则脱敏再截断，敏感键置 `<REDACTED>`，长文本置 `<TEXT_REDACTED>`）。
   - 区分 `actions=None`（证据缺失）与 `actions=()`（该步确无已执行动作）；未执行的生成文本不得计为动作或分叉。
   - AppWorld 适配器在去重和整步汇总前捕获逐次调用（保留重复、失败与拒绝），可选提供 `scenario_id` 与 `reward_upper_bound=1.0`；缺失时核心代码分别记 `unknown` / `unknown_upper_bound`。
2. **受限 `match_py` 视图与通用提示词**：
   - `v3` `match_py` 仅暴露 `action.op`、`action.target`、`action.params`，静态与运行期均隔离 `ok`、`obs`、`args`、`code`、`apis`、`status`、`reward`、`success`、`rejected`。
   - `PROPOSER_SYSTEM_PROMPT_V3` 不预设应用名、API、HTTP、Python 动作源码或任务 ID 格式；重试时复用单次调用传回脱敏后的上一假设、动作差异与证伪原因，不增加调用轮次。
3. **方案 A（唯一正式归因规则，原题与跨题共用）**：
   - 按规范化 `(op, target, params)` 及步内 `event_index` 顺序查找 `t_div (>= t_trig)`，不要求 `t_div == t_trig`。
   - `A_s` = 至少一次匹配尝试成功（`ok and not rejected`）；`F_s` = 首次匹配尝试失败（同一步先失败再成功为 `A_s=1, F_s=1`，不得记胜）。
   - `common = valid AND evidence_complete AND reward_improved AND A_s AND NOT F_s AND (t_div, t_do 存在) AND NOT baseline_matched_div`
   - `W_A = common AND (gap == 0 OR (gap == 1 AND div_ok))`（其中 `gap = t_do - t_div`，`div_ok` 为注入臂首分叉步执行成功）
   - `L = valid AND (t_div 存在) AND reward_degraded`
   - 缺证据时 `W_A=0` 并单列 `unknown_missing_evidence`；可确认的伤害独立计 `L=1`。
   - 用环境 `success` 判是否解决与成功翻转，用 `reward` 判改善与退化，两者分开报告。
4. **独立只读方案 B 脚本（`scripts/eval_scheme_b_offline.py`）**：
   - 训练引擎不计算方案 B。独立脚本仅使用标准库只读解析 `pair_audit.jsonl`（或旧版 `events.jsonl` + `state.json`），且拒绝将输出写入 `--run-dir` 内。
   - 唯一变化是取消延迟上限：`W_B = common AND (gap == 0 OR (gap > 0 AND div_ok))`。旧日志缺失必要字段时标记 `unknown`，不推测、不追认历史案例（如 `s_047`）。
5. **最小审计日志与严格断点校验**：
   - 每对原题/跨题分叉以白名单脱敏格式写入 `pair_audit.jsonl`（不含原始代码、观察、凭据或 PII，也不含内部临时判等标识或裸代码哈希）。
   - 续跑严格校验 `config`、`resume_meta`（`llm_config` / `embed_config`）以及 `completed_task_ids_ordered` 有序任务前缀。
   - 摘要单列 `abstain`、`retry`、`tie` 成本、每条候选成本、`reward_improvements`、`success_flips`、`certified_success_flips`、`uncertified_improvements`、`confirmed_harms`、`cross_task_unknown_pairs`、`cross_task_invalid_pairs`、`infra_retry_tokens` 与 `credit_rejection_rate_fcr`（按规则拒绝记功的比例）。
6. **工程正确性加固（预检修复）**：
   - **判等与公开脱敏分离**：`ActionAttempt` 与 `appworld_worker.py` 在有损脱敏前使用仅驻留内存的临时 HMAC 密钥计算 `_eq_token`（同题 `reset`/`replay_prefix` 共享、换题即轮换擦除），永不写入日志、断点、技能、模型输入或 `match_py` 视图；纯 Python 非调用动作先经 `tokenize` 去除无意义空白与注释，保留字面量与结构差异，且不再输出 `exec_sig` 裸哈希；`obs_hash` 对完整未截断输出计算。已含脱敏占位符且无内部摘要的记录明确标 `unknown`。
   - **受限求值异常可控**：`eval_match_v3_safe` 捕获预期的缺键/越界/类型/值/除零异常并返回 `(None, 脱敏原因)`，不崩溃且不掩盖已独立确认的分叉受损 `L=1`。
   - **严格动作字段校验**：`ActionAttempt.from_dict` 强制要求显式 `step`、`event_index`、`op`、`ok`、`rejected`（布尔类型），拒收 `ok=True` 且 `rejected=True` 的矛盾记录；归因严格校验步号与步内 `event_index` 顺序。
   - **离线方案 B 严格核验**：`eval_scheme_b_offline.py` 严禁给 `F_s` 等缺失字段补默认值，校验 `pair_id` 唯一性、字段类型、时间点与 `gap` 一致性，重算 `W_A`/`W_B` 并校验 `W_A ⊆ W_B`、B 新增均为 `gap > 1` 且 `div_ok=True`、`audit_consistency_mismatches == 0`。
   - **配对有效性、计数与崩溃恢复**：`replay_and_branch` 核验前缀长度、哈希数、逐步哈希一致、未提前结束及目标技能实际注入；无法判定且无独立伤害证据的配对保留审计与成本，但不计平局、不占 `n=4` 名额、不进入 FCR 分母；无效/无法判定的原题分叉不得充当证伪反馈。`v3` 按 `pair_audit.jsonl` -> `events.jsonl` -> 原子 `state.json`（含字节与行数水位线）顺序 `fsync` 提交，启动时自动备份并清理未提交尾部，校验 `events` 任务序列与 `pair_id` 唯一性；主轨 `infra_error` 不标记完成、不污染生命周期，记录 `infra_retry_tokens` 并保留原位续跑。
