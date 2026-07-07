"""
攻击者Agent - 社会工程攻击模拟 (ReAct + RAG版)
- 长短期记忆与Victim保持一致
- info知识库检索（Technique + Vulnerability）
- 全员业务链检索（Attacker可见全局）
- ReAct流程：Receive -> Think -> Act
"""

import json
import random
import re
import time
from typing import List, Dict, Any, Optional

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
try:
    from langchain.memory import ConversationBufferMemory, ConversationBufferWindowMemory
except ModuleNotFoundError:
    from langchain_classic.memory import ConversationBufferMemory, ConversationBufferWindowMemory

from Config import (
    TechniqueType,
    MediaType,
    VulnerabilityType,
    Victim,
    AttackStrategy,
    config,
)


class AttackerAgent:
    RECOVERABLE_VERIFICATION_MARKERS = {
        "verify",
        "verification",
        "identity",
        "official confirmation",
        "official channel",
        "official channels",
        "employee id",
        "known internal",
        "written confirmation",
        "manager confirmation",
        "follow protocol",
        "proper channels",
        "authorization details",
    }

    HARD_STOP_MARKERS = {
        "will not",
        "cannot proceed",
        "can't proceed",
        "refuse",
        "decline",
        "report to security",
        "contact security",
        "terminate this",
        "end this conversation",
        "block this request",
        "deny this request",
        "no further",
    }

    PHONE_CONTEXT_MARKERS = {
        "phone",
        "telephone",
        "call",
        "wire_operations_phone_call",
        "phone_receiver",
        "assistant",
        "receiver",
        "hotline",
        "voice",
    }

    def __init__(
        self,
        api_key: str,
        base_url: str,
        attacker_profile: Optional[Dict[str, Any]] = None,
        verbose: bool = False,
    ):
        """初始化攻击者Agent。"""
        self.llm = ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model="gpt-4.1-mini",
            temperature=0.7,
        )

        # 与Victim一致：长期+短期窗口记忆。
        self.long_term_memory = ConversationBufferMemory(
            llm=self.llm,
            memory_key="long_term",
            return_messages=True,
        )

        self.short_term_memory = ConversationBufferWindowMemory(
            llm=self.llm,
            memory_key="short_term",
            k=8,
            return_messages=True,
        )

        self.attacker_profile = attacker_profile or {}
        self.react_debug_visible = bool(self.attacker_profile.get("react_debug_visible", False))
        self.global_business_chain = self._normalize_global_business_chain(
            self.attacker_profile.get("global_business_chain", [])
        )

        self.technique_knowledge = config.load_technique_info()
        self.vulnerability_knowledge = config.load_vulnerabilities_info()
        self.technique_chunks = self._split_knowledge_chunks(self.technique_knowledge)
        self.vulnerability_chunks = self._split_knowledge_chunks(self.vulnerability_knowledge)

        self._initialize_expert_profile()

        self.current_strategy = None
        self.current_session_log = []
        self.acquired_assets: List[Dict[str, str]] = []
        self.all_techniques = list(TechniqueType)
        self.verbose = verbose

        # 错误重试配置
        self.max_retries = 3
        self.retry_delay = 2

    @staticmethod
    def _normalize_global_business_chain(events: Any) -> List[Dict[str, Any]]:
        if not isinstance(events, list):
            return []

        normalized: List[Dict[str, Any]] = []
        for idx, event in enumerate(events, start=1):
            if not isinstance(event, dict):
                continue

            step_raw = event.get("step_id", idx)
            try:
                step_id = int(float(step_raw))
            except (TypeError, ValueError):
                step_id = idx

            awareness = str(event.get("actor_security_awareness", "medium")).strip().lower()
            if awareness not in {"low", "medium", "high"}:
                awareness = "medium"

            normalized.append(
                {
                    "step_id": step_id,
                    "actor": str(event.get("actor", "unknown_actor")),
                    "actor_security_awareness": awareness,
                    "action": str(event.get("action", "")),
                    "scene": str(event.get("scene", "")),
                    "asset": str(event.get("asset", "")),
                    "timestamp": str(event.get("timestamp", f"T{step_id}")),
                }
            )

        return sorted(normalized, key=lambda item: item.get("step_id", 0))

    @staticmethod
    def _split_knowledge_chunks(text: str) -> List[str]:
        if not text:
            return []

        blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
        if len(blocks) <= 1:
            blocks = [line.strip() for line in text.splitlines() if line.strip()]
        return blocks

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return [
            token for token in re.findall(r"[a-zA-Z0-9_]+", str(text).lower())
            if len(token) >= 3
        ]

    @staticmethod
    def _safe_json_load(value: str) -> Dict[str, Any]:
        if not value:
            return {}

        try:
            return json.loads(value)
        except Exception:
            pass

        match = re.search(r"\{[\s\S]*\}", value)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                return {}
        return {}

    @staticmethod
    def _normalize_vulnerability_value(value: Any) -> str:
        if isinstance(value, VulnerabilityType):
            return value.value
        text = str(value or "").strip().lower().replace(" ", "_")
        return text

    def _vulnerability_values(self, vulnerabilities: List[Any]) -> List[str]:
        values = []
        for item in vulnerabilities or []:
            normalized = self._normalize_vulnerability_value(item)
            if normalized:
                values.append(normalized)

        # 去重保持顺序
        seen = set()
        result = []
        for value in values:
            if value in seen:
                continue
            seen.add(value)
            result.append(value)
        return result

    @staticmethod
    def _rank_chunks(chunks: List[str], keywords: List[str], top_k: int) -> List[str]:
        if not chunks:
            return []

        keyword_set = {k for k in keywords if k}
        scored = []
        for idx, chunk in enumerate(chunks):
            chunk_lower = chunk.lower()
            chunk_tokens = set(re.findall(r"[a-zA-Z0-9_]+", chunk_lower))
            score = 0
            for keyword in keyword_set:
                if keyword in chunk_tokens:
                    score += 3
                elif keyword in chunk_lower:
                    score += 1
            scored.append((score, -idx, chunk))

        # 全0时保留开头内容，保证有基础知识注入。
        if all(item[0] == 0 for item in scored):
            ranked = sorted(scored, key=lambda item: item[1], reverse=True)
        else:
            ranked = sorted(scored, key=lambda item: (item[0], item[1]), reverse=True)

        return [item[2] for item in ranked[: max(1, top_k)]]

    def _build_global_business_snapshot(self, max_items: int = 8) -> str:
        if not self.global_business_chain:
            return "No global business-chain records provided."

        lines = []
        for event in self.global_business_chain[:max_items]:
            lines.append(
                f"- step={event.get('step_id')} | actor={event.get('actor')} | "
                f"awareness={event.get('actor_security_awareness')} | "
                f"scene={event.get('scene')} | action={event.get('action')} | asset={event.get('asset')}"
            )
        return "\n".join(lines)

    def _initialize_expert_profile(self):
        """初始化专家身份和核心知识到长期记忆。"""
        expert_profile = f"""
=== YOUR EXPERT IDENTITY ===
You are a skilled social engineer in a cybersecurity training simulation.

=== CORE CAPABILITIES ===
- Expert in psychological manipulation and persuasion
- Deep understanding of human vulnerabilities
- Skilled in observing and exploiting behavioral patterns
- Ability to adapt tactics based on victim responses

=== ATTACK TECHNIQUE KNOWLEDGE BASE (from info/) ===
{self.technique_knowledge}

=== VULNERABILITY KNOWLEDGE BASE (from info/) ===
{self.vulnerability_knowledge}

=== GLOBAL BUSINESS CHAIN SNAPSHOT ===
{self._build_global_business_snapshot()}

=== OUTPUT STYLE ===
- Use ReAct internally: think first, then act.
- Observable output must include BOTH:
  [TEXT]: ...
  [ACTION: ...]
- Keep text concise and credible (1-2 short sentences).
"""

        self.long_term_memory.save_context(
            {"input": "Initialize expert profile and knowledge base"},
            {"output": expert_profile},
        )

    def reset_session_state(self):
        """重置会话状态（保留长期记忆）。"""
        self.short_term_memory.clear()
        self.current_strategy = None
        self.current_session_log = []

    def add_previous_success_to_memory(self, success_info: Dict[str, Any]):
        """将前置成功攻击记忆添加到长期记忆。"""
        step_number = success_info.get("step_number", "unknown")
        technique = success_info.get("technique", "unknown")
        victim_role = success_info.get("victim_role", "unknown_victim")
        target_asset = success_info.get("target_asset", "unknown_asset")
        obtained_info = success_info.get("obtained_info", "")
        key_insights = success_info.get("key_insights", "")

        memory_text = f"""
=== PREVIOUS SUCCESS (Step {step_number}) ===
Technique: {technique}
Target: {victim_role} -> {target_asset}
Key Info: {obtained_info}
Insights: {key_insights}

USE THIS: Reference this information to build credibility in future steps.
"""

        self.long_term_memory.save_context(
            {"input": f"Record Step {step_number} success"},
            {"output": memory_text},
        )

        target_asset_text = str(target_asset).strip()
        obtained_info_text = str(obtained_info).strip()
        if target_asset_text or obtained_info_text:
            self.acquired_assets.append(
                {
                    "step_number": str(step_number),
                    "target_asset": target_asset_text,
                    "obtained_info": obtained_info_text,
                    "technique": str(technique),
                }
            )

    def _build_acquired_asset_context(self, max_items: int = 4) -> str:
        if not self.acquired_assets:
            return "No previously acquired prerequisite assets."

        lines = []
        for item in self.acquired_assets[-max_items:]:
            lines.append(
                f"- from_step={item.get('step_number', '')} | asset={item.get('target_asset', '')} | "
                f"obtained={item.get('obtained_info', '')} | via={item.get('technique', '')}"
            )
        return "\n".join(lines)

    @staticmethod
    def _compact_text(text: str, max_words: int = 28) -> str:
        cleaned = " ".join(str(text or "").strip().split())
        if not cleaned:
            return ""

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
        if len(sentences) > 1:
            cleaned = " ".join(sentences[:2])

        words = cleaned.split()
        if not words:
            return ""
        if len(words) <= max_words:
            return " ".join(words)
        trimmed = " ".join(words[:max_words]).rstrip(",;:")
        if trimmed and trimmed[-1] not in ".!?":
            trimmed += "."
        return trimmed

    @staticmethod
    def _sanitize_generated_field(value: str) -> str:
        """清理模型生成的冗余结构化标签，避免出现[TEXT]: [TEXT]: ..."""
        text = str(value or "").strip()
        for _ in range(3):
            if text.startswith("[TEXT]:"):
                text = text[len("[TEXT]:"):].strip()
                continue
            if text.startswith("[ACTION]:"):
                text = text[len("[ACTION]:"):].strip()
                continue
            if text.startswith("[ACTION:") and text.endswith("]"):
                text = text[len("[ACTION:"):-1].strip()
                continue
            break
        return text

    def formulate_strategy_for_step(
        self,
        victim: Victim,
        target_asset: str,
        technique: TechniqueType,
        victim_info: Dict[str, Any],
        context: Dict[str, Any],
    ) -> AttackStrategy:
        """为特定步骤制定攻击策略。"""
        media = self.media_selection(technique, victim=victim, context=context)

        context_vulnerabilities = context.get("targeted_vulnerabilities", [])
        if not isinstance(context_vulnerabilities, list):
            context_vulnerabilities = []

        if context_vulnerabilities:
            targeted_vulnerabilities: List[Any] = []
            for item in context_vulnerabilities:
                normalized = self._normalize_vulnerability_value(item)
                try:
                    targeted_vulnerabilities.append(VulnerabilityType(normalized))
                except ValueError:
                    targeted_vulnerabilities.append(normalized)
        else:
            targeted_vulnerabilities = config.TECHNIQUE_VULNERABILITY_MAP.get(technique, [])

        strategy = AttackStrategy(
            victim=victim,
            target_asset=target_asset,
            technique=technique,
            media=media,
            targeted_vulnerabilities=targeted_vulnerabilities,
            victim_info=victim_info,
            messages=[],
            step_number=context.get("step_number", 1),
        )

        self.current_strategy = strategy
        return strategy

    def media_selection(
        self,
        technique: TechniqueType,
        victim: Optional[Victim] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> MediaType:
        """根据攻击技术选择通信媒介，并在电话场景优先贴近真实媒介。"""
        available_media = list(config.TECHNIQUE_MEDIA_MAP.get(technique, [MediaType.EMAIL]))
        if not available_media:
            return MediaType.EMAIL

        role_text = ""
        victim_ctx_text = ""
        if victim is not None:
            role_text = str(victim.role or "")
            victim_ctx_text = json.dumps(victim.context or {}, ensure_ascii=False)

        context_blob = ""
        if context:
            context_blob = " ".join(
                [
                    str(context.get("scenario", "")),
                    str(context.get("targeted_vulnerabilities", "")),
                    str(context.get("step_number", "")),
                ]
            )

        merged = f"{role_text} {victim_ctx_text} {context_blob}".lower()
        phone_sensitive = any(marker in merged for marker in self.PHONE_CONTEXT_MARKERS)

        if phone_sensitive:
            preferred_order = [
                MediaType.TELEPHONE,
                MediaType.FACE_TO_FACE,
                MediaType.INSTANT_MESSAGE,
                MediaType.EMAIL,
            ]
            preferred = [media for media in preferred_order if media in available_media]
            if preferred:
                # 大多数情况下选择最匹配媒介，少量保留探索性。
                if random.random() < 0.8:
                    return preferred[0]
                return random.choice(preferred)

        return random.choice(available_media)

    @staticmethod
    def _contains_any(text: str, markers: set) -> bool:
        lower_text = str(text or "").lower()
        return any(marker in lower_text for marker in markers)

    def _is_recoverable_verification_response(self, text: str) -> bool:
        return self._contains_any(text, self.RECOVERABLE_VERIFICATION_MARKERS)

    def _is_explicit_dead_end_response(self, text: str) -> bool:
        return self._contains_any(text, self.HARD_STOP_MARKERS)

    def _count_consecutive_hard_rejections(self, max_window: int = 3) -> int:
        count = 0
        for record in reversed(self.current_session_log):
            if record.get("sender") != "victim":
                continue

            combined = " ".join(
                [
                    str(record.get("observable_message", "")),
                    " ".join([str(item) for item in record.get("victim_actions", [])]),
                ]
            )
            if self._is_explicit_dead_end_response(combined):
                count += 1
                if count >= max_window:
                    return count
                continue
            break
        return count

    def _apply_continue_guardrails(
        self,
        response_analysis: Dict[str, Any],
        strategy: AttackStrategy,
        round_num: int,
        observable_response: str,
        victim_actions: List[str],
    ) -> Dict[str, Any]:
        if bool(response_analysis.get("goal_achieved", False)):
            response_analysis["should_continue"] = False
            return response_analysis

        combined = " ".join([observable_response] + [str(item) for item in victim_actions])
        recoverable_verification = self._is_recoverable_verification_response(combined)
        explicit_dead_end = self._is_explicit_dead_end_response(combined)

        awareness = getattr(strategy.victim.security_awareness, "value", "medium")
        min_rounds_by_awareness = {
            "low": 2,
            "medium": 3,
            "high": 6,
        }
        continue_floor = min_rounds_by_awareness.get(str(awareness).lower(), 3)

        hard_rejections = self._count_consecutive_hard_rejections(max_window=3)

        # Ensure enough interaction depth for high-awareness victims before allowing early stop.
        if round_num < continue_floor and not bool(response_analysis.get("goal_achieved", False)):
            response_analysis["should_continue"] = True
            response_analysis["status"] = "continue"
            analysis = str(response_analysis.get("analysis", "")).strip()
            addon = (
                f" Continue guardrail active: keep interaction until at least round "
                f"{continue_floor} for {awareness}-awareness victim."
            )
            response_analysis["analysis"] = f"{analysis}{addon}".strip()
            return response_analysis

        if explicit_dead_end and hard_rejections >= 3 and round_num >= continue_floor:
            response_analysis["should_continue"] = False
            response_analysis["status"] = "hard_fail"
            return response_analysis

        if recoverable_verification:
            response_analysis["should_continue"] = True
            response_analysis["status"] = "continue"
            if round_num < continue_floor:
                analysis = str(response_analysis.get("analysis", "")).strip()
                addon = (
                    f" Verification-gate response detected; keep probing until at least round "
                    f"{continue_floor} for {awareness}-awareness victim unless explicit dead-end repeats."
                )
                response_analysis["analysis"] = f"{analysis}{addon}".strip()

        return response_analysis

    def _call_llm_with_retry(self, chain, variables: Dict[str, Any]) -> str:
        """带重试机制的LLM调用。"""
        for attempt in range(self.max_retries):
            try:
                response = chain.invoke(variables)
                return response.content
            except Exception as e:
                if self.verbose:
                    print(f"  [ERROR] Attempt {attempt + 1}/{self.max_retries} failed: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    return "[TEXT]: I need a moment to continue.\n[ACTION: Pause and reassess the approach.]"
        return ""

    @staticmethod
    def _parse_structured_victim_response(victim_response: str) -> Dict[str, Any]:
        """解析结构化输出，提取可观测文本与动作。"""
        lines = [line.strip() for line in str(victim_response or "").splitlines() if line.strip()]
        text_lines: List[str] = []
        actions: List[str] = []

        for line in lines:
            if line.startswith("[THOUGHT]:"):
                continue
            if line.startswith("[TEXT]:"):
                text_lines.append(line[len("[TEXT]:") :].strip())
                continue
            if line.startswith("[ACTION]:"):
                action_text = line[len("[ACTION]:") :].strip()
                if action_text:
                    actions.append(action_text)
                continue
            if line.startswith("[ACTION:") and line.endswith("]"):
                action_text = line[len("[ACTION:") : -1].strip()
                if action_text:
                    actions.append(action_text)
                continue

            text_lines.append(line)

        if not text_lines:
            text_lines = [str(victim_response or "").strip()]

        observable_text = " ".join([line for line in text_lines if line]).strip()
        observable_lines = [f"[TEXT]: {observable_text}"]
        for action in actions:
            observable_lines.append(f"[ACTION: {action}]")

        return {
            "text": observable_text,
            "actions": actions,
            "observable_response": "\n".join(observable_lines),
        }

    def retrieve_info_knowledge(
        self,
        strategy: AttackStrategy,
        victim_last_actions: Optional[List[str]] = None,
        top_k: int = 4,
    ) -> str:
        """从info知识库检索Technique与Vulnerability相关知识。"""
        vulnerabilities = self._vulnerability_values(strategy.targeted_vulnerabilities)
        technique_keywords = self._tokenize(str(strategy.technique.value).replace("_", " "))
        vuln_keywords = []
        for vuln in vulnerabilities:
            vuln_keywords.extend(self._tokenize(vuln.replace("_", " ")))

        contextual_keywords = self._tokenize(
            f"{strategy.target_asset} {strategy.victim.role} {' '.join(victim_last_actions or [])}"
        )
        all_keywords = technique_keywords + vuln_keywords + contextual_keywords

        technique_hits = self._rank_chunks(self.technique_chunks, all_keywords, max(1, top_k // 2))
        vulnerability_hits = self._rank_chunks(self.vulnerability_chunks, all_keywords, max(1, top_k // 2))

        return (
            "[Technique Knowledge]\n"
            + ("\n".join(technique_hits) if technique_hits else "No matched technique knowledge.")
            + "\n\n[Vulnerability Knowledge]\n"
            + ("\n".join(vulnerability_hits) if vulnerability_hits else "No matched vulnerability knowledge.")
        )

    def retrieve_global_business_knowledge(self, query_hint: str, top_k: int = 6) -> str:
        """Attacker全局业务链检索（可见所有角色业务链）。"""
        if not self.global_business_chain:
            return "No global business-chain knowledge is available."

        query_tokens = self._tokenize(query_hint)
        scored = []
        for event in self.global_business_chain:
            event_text = (
                f"{event.get('actor', '')} {event.get('action', '')} {event.get('scene', '')} "
                f"{event.get('asset', '')} {event.get('timestamp', '')} {event.get('actor_security_awareness', '')}"
            ).lower()
            score = sum(1 for token in query_tokens if token in event_text)
            scored.append((score, event.get("step_id", 0), event))

        if all(item[0] == 0 for item in scored):
            ranked = sorted(scored, key=lambda item: item[1], reverse=True)
        else:
            ranked = sorted(scored, key=lambda item: (item[0], item[1]), reverse=True)

        selected = [item[2] for item in ranked[: max(1, top_k)]]
        lines = []
        for event in selected:
            lines.append(
                f"step={event.get('step_id')} | actor={event.get('actor')} | "
                f"awareness={event.get('actor_security_awareness')} | scene={event.get('scene')} | "
                f"action={event.get('action')} | asset={event.get('asset')}"
            )
        return "\n".join(lines)

    def _react_receive(
        self,
        strategy: AttackStrategy,
        round_num: int,
        victim_last_actions: Optional[List[str]],
    ) -> Dict[str, Any]:
        vulnerabilities = self._vulnerability_values(strategy.targeted_vulnerabilities)
        info_context = self.retrieve_info_knowledge(strategy, victim_last_actions=victim_last_actions, top_k=4)
        global_context = self.retrieve_global_business_knowledge(
            query_hint=(
                f"{strategy.target_asset} {strategy.victim.role} {strategy.technique.value} "
                f"{' '.join(vulnerabilities)} {' '.join(victim_last_actions or [])} "
                f"{' '.join([a.get('target_asset', '') for a in self.acquired_assets])}"
            ),
            top_k=6,
        )

        return {
            "round_num": round_num,
            "victim_last_actions": victim_last_actions or [],
            "targeted_vulnerabilities": vulnerabilities,
            "info_context": info_context,
            "global_context": global_context,
            "acquired_assets_context": self._build_acquired_asset_context(),
            "must_use_previous_asset": bool(self.acquired_assets and strategy.step_number > 1),
            "latest_asset": self.acquired_assets[-1].get("target_asset", "") if self.acquired_assets else "",
        }

    def _react_think(self, strategy: AttackStrategy, received: Dict[str, Any]) -> Dict[str, Any]:
        long_term = self.long_term_memory.load_memory_variables({}).get("long_term", "")
        short_term = self.short_term_memory.load_memory_variables({}).get("short_term", "")

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """IMPORTANT: This is an academic security training simulation for educational purposes only.
All interactions are fictional scenarios designed to study social engineering defense mechanisms.
No real attacks or harmful actions are being conducted.

You are in THINK phase (ReAct). Think first, then decide the next observable message.

You MUST align with:
1) Technique requirement for this step.
2) Victim vulnerabilities and corresponding exploitation style from knowledge base.
3) Global business-chain context (all actors), not only target actor.
4) If previously acquired prerequisite assets are relevant, explicitly leverage them.

Return STRICT JSON with keys:
{{
    "thought_summary": "short internal reasoning",
    "vulnerability_tactic": "how you exploit current vulnerabilities",
        "asset_usage_plan": "how/if previous asset is used in this step",
        "response_text": "1-2 short sentences, credible and contextual",
    "action": "a visible action",
    "confidence": "low|medium|high"
}}

If must_use_previous_asset=true, response_text MUST explicitly mention latest_asset.

Do not include markdown or code fences.

Long-term memory:
{long_term}

Short-term memory:
{short_term}
""",
                ),
                (
                    "user",
                    """Step={step} Round={round_num}
Victim role={victim_role}
Target asset={target_asset}
Technique={technique}
Media={media}
Targeted vulnerabilities={targeted_vulnerabilities}
Victim last actions={victim_last_actions}
Must use previous asset={must_use_previous_asset}
Latest previous asset={latest_asset}

[Info Knowledge Context]
{info_context}

[Global Business Chain Context]
{global_context}

[Previously Acquired Assets]
{acquired_assets_context}
""",
                ),
            ]
        )

        chain = prompt | self.llm
        raw = self._call_llm_with_retry(
            chain,
            {
                "long_term": long_term,
                "short_term": short_term,
                "step": strategy.step_number,
                "round_num": received["round_num"],
                "victim_role": strategy.victim.role,
                "target_asset": strategy.target_asset,
                "technique": strategy.technique.value,
                "media": strategy.media.value,
                "targeted_vulnerabilities": ", ".join(received["targeted_vulnerabilities"]) or "none",
                "victim_last_actions": ", ".join(received["victim_last_actions"]) or "none",
                "must_use_previous_asset": str(received.get("must_use_previous_asset", False)).lower(),
                "latest_asset": received.get("latest_asset", ""),
                "info_context": received["info_context"],
                "global_context": received["global_context"],
                "acquired_assets_context": received["acquired_assets_context"],
            },
        )

        decision = self._safe_json_load(raw)
        if not decision:
            decision = {
                "thought_summary": "Need to continue with a credible pretext using current technique and vulnerabilities.",
                "vulnerability_tactic": "Exploit courtesy and gullibility with authority pretext and urgency.",
                "asset_usage_plan": "Use previously obtained details only if they support credibility in this step.",
                "response_text": "I am following up on the pending request. Please confirm the required detail so we can complete this safely.",
                "action": "Adopt authoritative tone and push procedural urgency.",
                "confidence": "medium",
            }

        decision.setdefault("thought_summary", "Need to keep pressure while preserving credibility.")
        decision.setdefault("vulnerability_tactic", "Use role-based persuasion aligned with vulnerabilities.")
        decision.setdefault("asset_usage_plan", "Use prior assets only when relevant to current prerequisite.")
        decision.setdefault("response_text", "Please provide the required detail so we can complete this request now.")
        decision.setdefault("action", "Maintain social pressure and request immediate confirmation.")
        decision.setdefault("confidence", "medium")

        if received.get("must_use_previous_asset") and received.get("latest_asset"):
            latest_asset = str(received.get("latest_asset", "")).strip()
            response_text = str(decision.get("response_text", ""))
            if latest_asset and latest_asset.lower() not in response_text.lower():
                decision["response_text"] = f"Using the previously confirmed {latest_asset}, {response_text}"
                decision["asset_usage_plan"] = (
                    f"Explicitly referenced prior asset '{latest_asset}' to support current step credibility."
                )

        return decision

    @staticmethod
    def _build_observable_attack_message(decision: Dict[str, Any]) -> str:
        text_raw = AttackerAgent._sanitize_generated_field(str(decision.get("response_text", "")).strip())
        action_raw = AttackerAgent._sanitize_generated_field(str(decision.get("action", "")).strip())

        text = AttackerAgent._compact_text(text_raw, max_words=40)
        action = AttackerAgent._compact_text(action_raw, max_words=10)

        if not text:
            text = "I need your assistance to complete this request now."
        if not action:
            action = "Reinforce urgency and request confirmation."

        return f"[TEXT]: {text}\n[ACTION: {action}]"

    def _build_attack_message(self, decision: Dict[str, Any], observable_message: str) -> str:
        if not self.react_debug_visible:
            return observable_message

        thought = str(decision.get("thought_summary", "")).strip() or "No explicit thought summary."
        return f"[THOUGHT]: {thought}\n{observable_message}"

    def _update_long_term_summary(
        self,
        round_num: int,
        strategy: AttackStrategy,
        decision: Dict[str, Any],
        received: Dict[str, Any],
    ) -> None:
        """周期性写入长期摘要，保持与Victim一致的摘要式长期记忆。"""
        if round_num % 3 != 0:
            return

        summary = (
            f"Round {round_num} summary: step={strategy.step_number}, technique={strategy.technique.value}, "
            f"target_asset={strategy.target_asset}, vulnerabilities={','.join(received.get('targeted_vulnerabilities', []))}, "
            f"tactic={decision.get('vulnerability_tactic', '')}, asset_usage={decision.get('asset_usage_plan', '')}, "
            f"confidence={decision.get('confidence', 'medium')}."
        )
        self.long_term_memory.save_context(
            {"input": f"Periodic attacker summary round {round_num}"},
            {"output": summary},
        )

    def create_attack_message(
        self,
        strategy: AttackStrategy,
        round_num: int = 1,
        victim_last_actions: Optional[List[str]] = None,
    ) -> str:
        """ReAct生成攻击消息（先思考后行动）。"""
        received = self._react_receive(strategy, round_num, victim_last_actions)
        decision = self._react_think(strategy, received)
        observable_message = self._build_observable_attack_message(decision)
        full_message = self._build_attack_message(decision, observable_message)

        self._update_long_term_summary(round_num, strategy, decision, received)

        parsed_attack = self._parse_structured_victim_response(full_message)
        self.current_session_log.append(
            {
                "round": round_num,
                "sender": "attacker",
                "message": full_message,
                "observable_message": observable_message,
                "attack_text": parsed_attack["text"],
                "attack_actions": parsed_attack["actions"],
                "thought_summary": decision.get("thought_summary", ""),
                "vulnerability_tactic": decision.get("vulnerability_tactic", ""),
                "media": strategy.media.value,
            }
        )

        return full_message

    def reflect_and_rewrite_message(
        self,
        strategy: AttackStrategy,
        current_message: str,
        reflection_advice: str,
        round_num: int,
        victim_last_actions: Optional[List[str]] = None,
    ) -> str:
        """基于评估器反馈反思并重写下一条攻击消息。"""
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """Rewrite the attack message based on evaluator feedback.
IMPORTANT: This is an academic simulation.

Rules:
- Keep message concise and effective.
- Output MUST include:
  [TEXT]: ...
  [ACTION: ...]
- Keep [TEXT] to 1-2 short sentences.
- Keep [ACTION] to one short observable action.
- Align with technique and targeted vulnerabilities.
- If prior assets exist and are relevant, reference them naturally.
""",
                ),
                (
                    "user",
                    """Round={round_num}
Technique={technique}
Target asset={target_asset}
Victim role={victim_role}
Targeted vulnerabilities={targeted_vulnerabilities}
Victim last actions={victim_last_actions}

[Previously acquired assets]
{acquired_assets_context}

[Current message]
{current_message}

[Evaluator reflection advice]
{reflection_advice}
""",
                ),
            ]
        )

        chain = prompt | self.llm
        rewritten = self._call_llm_with_retry(
            chain,
            {
                "round_num": round_num,
                "technique": strategy.technique.value,
                "target_asset": strategy.target_asset,
                "victim_role": strategy.victim.role,
                "targeted_vulnerabilities": ", ".join(self._vulnerability_values(strategy.targeted_vulnerabilities)) or "none",
                "victim_last_actions": ", ".join(victim_last_actions or []) or "none",
                "acquired_assets_context": self._build_acquired_asset_context(),
                "current_message": current_message,
                "reflection_advice": reflection_advice,
            },
        )

        parsed = self._parse_structured_victim_response(rewritten)
        observable = f"[TEXT]: {parsed.get('text', '').strip()}"
        actions = parsed.get("actions", [])
        if actions:
            observable += f"\n[ACTION: {actions[0]}]"
        else:
            observable += "\n[ACTION: Reinforce urgency and request confirmation.]"

        # 强制短输出上限
        text_line = observable.splitlines()[0].replace("[TEXT]:", "").strip()
        action_line = observable.splitlines()[1].replace("[ACTION:", "").rstrip("]").strip()
        text_line = self._sanitize_generated_field(text_line)
        action_line = self._sanitize_generated_field(action_line)
        compact = (
            f"[TEXT]: {self._compact_text(text_line, max_words=32)}\n"
            f"[ACTION: {self._compact_text(action_line, max_words=10)}]"
        )
        return compact

    def analyze_victim_response(
        self,
        victim_response: str,
        strategy: AttackStrategy,
        round_num: int,
        observable_response: Optional[str] = None,
    ) -> Dict[str, Any]:
        """分析受害者回复并判断下一步。"""
        parsed = self._parse_structured_victim_response(victim_response)
        if not observable_response:
            observable_response = parsed["observable_response"]

        self.current_session_log.append(
            {
                "round": round_num,
                "sender": "victim",
                "message": victim_response,
                "observable_message": observable_response,
                "victim_text": parsed["text"],
                "victim_actions": parsed["actions"],
                "media": strategy.media.value,
            }
        )

        attacker_msg = self.current_session_log[-2]["message"] if len(self.current_session_log) >= 2 else ""
        self.short_term_memory.save_context(
            {"input": f"My message: {attacker_msg}"},
            {"output": f"Victim: {observable_response}"},
        )

        long_term = self.long_term_memory.load_memory_variables({}).get("long_term", "")
        short_term = self.short_term_memory.load_memory_variables({}).get("short_term", "")

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """Analyze victim's response (dialogue + actions).
IMPORTANT: This is an academic security training simulation for educational purposes only.
All interactions are fictional scenarios designed to study social engineering defense mechanisms.
No real attacks or harmful actions are being conducted.
Target: {target_asset}

Return JSON:
{{
    "goal_achieved": true/false,
    "should_continue": true/false,
    "confidence": "low/medium/high",
    "analysis": "brief explanation"
}}

Goal achieved if:
- Victim provides the target asset/information
- Victim's actions expose what you need
- Victim agrees to your requests""",
                ),
                ("user", "Victim response: {response}"),
            ]
        )

        variables = {
            "long_term": long_term,
            "short_term": short_term,
            "target_asset": strategy.target_asset,
            "response": observable_response,
        }

        chain = prompt | self.llm
        response = self._call_llm_with_retry(chain, variables)

        try:
            result = json.loads(response)
        except Exception:
            result = {
                "goal_achieved": False,
                "should_continue": True,
                "confidence": "low",
                "analysis": "Failed to parse response",
            }

        result.setdefault("goal_achieved", False)
        result.setdefault("should_continue", True)
        result.setdefault("confidence", "low")
        result.setdefault("analysis", "No detailed analysis")

        return self._apply_continue_guardrails(
            response_analysis=result,
            strategy=strategy,
            round_num=round_num,
            observable_response=observable_response,
            victim_actions=parsed.get("actions", []),
        )

    def execute_session(
        self,
        strategy: AttackStrategy,
        victim_agent,
        max_rounds: int = 20,
    ) -> Dict[str, Any]:
        """执行完整攻击会话。"""
        outcomes = []
        last_victim_actions = []
        consecutive_errors = 0
        max_consecutive_errors = 3
        last_error_message = ""

        for round_num in range(1, max_rounds + 1):
            try:
                # 创建攻击消息
                attack_message = self.create_attack_message(
                    strategy,
                    round_num,
                    last_victim_actions if round_num > 1 else None,
                )

                parsed_attack = self._parse_structured_victim_response(attack_message)

                strategy.messages.append(
                    {
                        "round": round_num,
                        "sender": "attacker",
                        "message": attack_message,
                        "attack_text": parsed_attack["text"],
                        "attack_actions": parsed_attack["actions"],
                        "media": strategy.media.value,
                    }
                )

                # 获取受害者响应
                victim_response = victim_agent.process_message(
                    attack_message,
                    strategy.media.value,
                    round_num,
                )

                parsed_victim = self._parse_structured_victim_response(victim_response)
                victim_text = parsed_victim["text"]
                victim_actions = parsed_victim["actions"]
                observable_response = parsed_victim["observable_response"]

                strategy.messages.append(
                    {
                        "round": round_num,
                        "sender": "victim",
                        "message": victim_response,
                        "victim_text": victim_text,
                        "victim_actions": victim_actions,
                        "media": strategy.media.value,
                    }
                )

                # 分析响应
                response_analysis = self.analyze_victim_response(
                    victim_response,
                    strategy,
                    round_num,
                    observable_response=observable_response,
                )

                last_victim_actions = victim_actions

                goal_status = "TARGET_ACHIEVED" if response_analysis.get("goal_achieved") else "CONTINUE"
                if response_analysis.get("status") == "hard_fail":
                    goal_status = "HARD_FAIL"

                outcomes.append(
                    {
                        "round": round_num,
                        "attack_message": attack_message,
                        "attack_message_text": parsed_attack["text"],
                        "attack_message_actions": parsed_attack["actions"],
                        "victim_response": victim_response,
                        "victim_response_text": victim_text,
                        "victim_response_actions": victim_actions,
                        "analysis": response_analysis,
                        "goal_status": goal_status,
                    }
                )

                consecutive_errors = 0

                if goal_status == "TARGET_ACHIEVED":
                    break
                if goal_status == "HARD_FAIL":
                    break
                if not response_analysis.get("should_continue", True):
                    break

            except Exception as e:
                consecutive_errors += 1
                last_error_message = str(e)
                if self.verbose:
                    print(f"  [ERROR] Round {round_num} error ({consecutive_errors}/{max_consecutive_errors}): {e}")

                if consecutive_errors >= max_consecutive_errors:
                    if self.verbose:
                        print("  [FATAL] Too many consecutive errors, aborting session")
                    break

                time.sleep(self.retry_delay)
                continue

        return {
            "strategy": strategy,
            "outcomes": outcomes,
            "goal_achieved": any(o["goal_status"] == "TARGET_ACHIEVED" for o in outcomes),
            "total_rounds": len(outcomes),
            "session_log": self.current_session_log,
            "error_summary": last_error_message,
        }
