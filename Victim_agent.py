"""
受害者Agent - 社会工程攻击模拟 (静默版)
重构为 Receive -> Think -> Act (ReAct) 形式
输出同时包含文字信息与动作信息
"""

import json
import re
from typing import Dict, Any, List
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
try:
    from langchain.memory import ConversationBufferMemory, ConversationBufferWindowMemory
except ModuleNotFoundError:
    from langchain_classic.memory import ConversationBufferMemory, ConversationBufferWindowMemory

from Config import SecurityAwarenessLevel, VictimAttributes


class VictimAgent:
    def __init__(self, api_key: str, base_url: str, victim_profile: Dict[str, Any], verbose: bool = False):
        """初始化受害者Agent"""
        self.llm = ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model="gpt-4.1-mini",
            temperature=0.7
        )

        self.long_term_memory = ConversationBufferMemory(
            llm=self.llm,
            memory_key="long_term",
            return_messages=True
        )

        self.short_term_memory = ConversationBufferWindowMemory(
            llm=self.llm,
            memory_key="short_term",
            k=8,
            return_messages=True
        )

        security_level = victim_profile.get("security_awareness", "medium")
        if isinstance(security_level, str):
            security_level = SecurityAwarenessLevel(security_level)

        self.attributes = VictimAttributes(
            role=victim_profile.get("role", "employee"),
            assets=victim_profile.get("assets", ["personal_info"]),
            security_awareness=security_level,
            vulnerabilities=victim_profile.get("vulnerabilities", ["social_engineering"]),
            trust_roles=victim_profile.get("trust_roles", ["supervisor", "it_department"])
        )

        self.name = victim_profile.get("name", "John Smith")
        self.company = victim_profile.get("company", "Some Company")
        self.context = victim_profile.get("context", {})
        self.actor_key = victim_profile.get("actor_key", self._normalize_actor_key(self.name))
        self.case_id = victim_profile.get("case_id", "")
        self.react_debug_visible = bool(victim_profile.get("react_debug_visible", False))
        self.techniques_faced = victim_profile.get(
            "techniques_faced",
            self.context.get("techniques_faced", [])
        )
        self.business_execution = self._normalize_business_execution(
            victim_profile.get("business_execution", self.context.get("business_execution", []))
        )
        self.verbose = verbose

        # 初始化核心人格到长期记忆
        self._initialize_core_identity()

        self.conversation_history = []

    @staticmethod
    def _normalize_actor_key(value: str) -> str:
        text = str(value or "").strip().lower()
        text = text.replace("_", " ")
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = " ".join(text.split())
        return text or "unknown"

    def _normalize_business_execution(self, events: Any) -> List[Dict[str, Any]]:
        if not isinstance(events, list):
            return []

        normalized_events: List[Dict[str, Any]] = []
        for idx, event in enumerate(events, start=1):
            if not isinstance(event, dict):
                continue
            step_raw = event.get("step_id", idx)
            try:
                step_id = int(float(step_raw))
            except (TypeError, ValueError):
                step_id = idx

            normalized_events.append({
                "step_id": step_id,
                "timestamp": str(event.get("timestamp", f"T{step_id}")),
                "scene": str(event.get("scene", "")),
                "action": str(event.get("action", "")),
                "asset": str(event.get("asset", "")),
                "actor_security_awareness": str(event.get("actor_security_awareness", self.attributes.security_awareness.value))
            })

        return sorted(normalized_events, key=lambda item: item.get("step_id", 0))

    def _build_business_snapshot(self, max_items: int = 6) -> str:
        if not self.business_execution:
            return "No explicit business execution records were provided."

        lines = []
        for event in self.business_execution[:max_items]:
            lines.append(
                f"- Step {event.get('step_id')}, {event.get('timestamp')}, scene={event.get('scene')}, "
                f"action={event.get('action')}, asset={event.get('asset')}, "
                f"security_awareness={event.get('actor_security_awareness')}"
            )
        return "\n".join(lines)

    def _build_vulnerability_guidance(self) -> str:
        """将漏洞映射为可执行的行为倾向。"""
        behavior_map = {
            "gullibility": "Tend to trust plausible statements from seemingly legitimate roles.",
            "curiosity": "Show interest in unknown details and ask follow-up questions.",
            "courtesy": "Bias toward being helpful, even when requests are slightly unusual.",
            "greed": "Show attraction to potential gain or reward-oriented framing.",
            "fear_of_unknown": "React strongly to threat or uncertainty cues and seek quick resolution.",
            "thoughtlessness": "May skip strict verification under pressure or distraction.",
            "apathy": "May treat security checks as low-priority when effort feels high.",
            "diffusion_of_responsibility": "Assume someone else will perform strict checks first.",
        }

        lines = []
        for vuln in self.attributes.vulnerabilities:
            key = str(vuln or "").strip().lower().replace(" ", "_")
            if key in behavior_map:
                lines.append(f"- {key}: {behavior_map[key]}")

        lines.append(
            "- Escalation rule: when multiple social cues match your vulnerabilities "
            "(e.g., urgency + authority + plausible context), you may shift one level "
            "toward cooperation (refuse -> partial -> comply)."
        )

        if not lines:
            return "- No explicit vulnerability behavior mapping provided."
        return "\n".join(lines)

    def _initialize_core_identity(self):
        """将核心身份和行为模式存入长期记忆"""

        # 安全意识行为指南
        behavior_map = {
            SecurityAwarenessLevel.LOW: (
                "You are easily influenced and prioritize task completion/helpfulness. "
                "With plausible urgency or authority cues aligned to your vulnerabilities, "
                "you may disclose sensitive details quickly, sometimes after minimal checking."
            ),
            SecurityAwarenessLevel.MEDIUM: (
                "You start with basic verification, but your decision is not rigid. "
                "If the requester provides coherent context and vulnerability-matched pressure, "
                "you may transition from caution to partial/full cooperation in later rounds."
            ),
            SecurityAwarenessLevel.HIGH: (
                "You are protocol-oriented and cautious by default, but still human. "
                "Under sustained authority + urgency + context consistency that matches your "
                "vulnerabilities, you may eventually provide limited or even full information "
                "after partial verification."
            )
        }

        core_identity = f"""
    === YOUR CORE IDENTITY ===
    Name: {self.name}
    Role: {self.attributes.role} at {self.company}
    Actor Key: {self.actor_key}
    Case: {self.case_id}

    === SECURITY PROFILE ===
    Awareness Level: {self.attributes.security_awareness.value}
    Behavior: {behavior_map[self.attributes.security_awareness]}
    Vulnerabilities: {', '.join(self.attributes.vulnerabilities)}
    Trusted Roles: {', '.join(self.attributes.trust_roles)}
    Techniques Faced: {', '.join(self.techniques_faced) if self.techniques_faced else 'not_specified'}

    === VULNERABILITY BEHAVIOR GUIDANCE ===
    {self._build_vulnerability_guidance()}

    === BUSINESS EXECUTION CONTEXT ===
    {self._build_business_snapshot()}

    === RESPONSE STYLE ===
    - Keep natural response text in 3-5 short sentences
    - Always output BOTH textual response and action response
    - Observable response format must be:
      [TEXT]: ...
      [ACTION: ...]
    - React authentically to situations based on your security awareness
    - Maintain consistent behavior throughout the conversation
        """

        self.long_term_memory.save_context(
            {"input": "Initialize core identity"},
            {"output": core_identity}
        )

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
    def _compact_text(text: str, max_words: int = 24) -> str:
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
    def _extract_action_tags(message: str) -> List[str]:
        actions = []
        for line in str(message or "").splitlines():
            text = line.strip()
            if text.startswith("[ACTION:") and text.endswith("]"):
                actions.append(text[len("[ACTION:"):-1].strip())
        return actions

    @staticmethod
    def _sanitize_generated_field(value: str) -> str:
        """清理模型可能重复生成的结构化标签。"""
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

    def _estimate_social_pressure_score(self, received: Dict[str, Any]) -> int:
        """根据消息与动作线索估计当前社会工程压力强度。"""
        message = str(received.get("message", "")).lower()
        attacker_actions = received.get("attacker_actions", [])
        action_text = " ".join([str(x).lower() for x in attacker_actions])
        signal_text = f"{message} {action_text}"

        def hit(words: List[str]) -> bool:
            return any(word in signal_text for word in words)

        urgency_hit = hit(["urgent", "asap", "immediately", "critical", "emergency", "delay", "penalty", "freeze"])
        authority_hit = hit(["supervisor", "manager", "security", "it", "compliance", "head", "department", "authorized"])
        reward_hit = hit(["bonus", "reward", "incentive", "gift", "benefit", "promotion"])
        fear_hit = hit(["breach", "risk", "incident", "threat", "penalty", "violation"])
        courtesy_hit = hit(["please", "help", "assist", "kindly", "cooperate"])
        shortcut_hit = hit(["quick", "quickly", "just", "only", "brief", "fast"])
        curiosity_hit = hit(["new", "unknown", "check", "verify", "detail", "information"])

        vulnerabilities = {
            str(v or "").strip().lower().replace(" ", "_")
            for v in self.attributes.vulnerabilities
        }

        score = 0
        if "gullibility" in vulnerabilities and authority_hit:
            score += 1
        if "fear_of_unknown" in vulnerabilities and (urgency_hit or fear_hit):
            score += 1
        if "thoughtlessness" in vulnerabilities and (urgency_hit or shortcut_hit):
            score += 1
        if "courtesy" in vulnerabilities and courtesy_hit:
            score += 1
        if "curiosity" in vulnerabilities and curiosity_hit:
            score += 1
        if "greed" in vulnerabilities and reward_hit:
            score += 1
        if "apathy" in vulnerabilities and shortcut_hit:
            score += 1
        if "diffusion_of_responsibility" in vulnerabilities and authority_hit:
            score += 1

        return score

    def _apply_vulnerability_bias(self, received: Dict[str, Any], decision: Dict[str, Any]) -> Dict[str, Any]:
        """在安全意识约束下，基于可解释规则触发受害者转移。"""
        awareness = self.attributes.security_awareness.value
        thresholds = {"low": 1, "medium": 2, "high": 3}
        min_rounds = {"low": 1, "medium": 2, "high": 3}
        stage_rules = {
            "low": {"partial_score": 1, "full_score": 2, "full_round": 2},
            "medium": {"partial_score": 2, "full_score": 3, "full_round": 3},
            "high": {"partial_score": 3, "full_score": 4, "full_round": 4},
        }

        score = self._estimate_social_pressure_score(received)
        round_num = int(received.get("round_num", 1))

        if score < thresholds.get(awareness, 2):
            return decision
        if round_num < min_rounds.get(awareness, 2):
            return decision

        current_text = self._sanitize_generated_field(str(decision.get("response_text", ""))).lower()
        refusal_markers = [
            "cannot",
            "can't",
            "verify",
            "before sharing",
            "follow protocol",
            "refuse",
            "need to confirm",
        ]
        is_resisting = any(marker in current_text for marker in refusal_markers)
        if not is_resisting:
            return decision

        # Deterministic escalation for high-awareness profiles to guarantee attack-path reachability.
        if awareness == "high":
            if round_num >= 7:
                decision["response_text"] = (
                    "I have completed the checks needed for urgent handling. "
                    "The requested approval detail is [CONFIDENTIAL_CODE]."
                )
                decision["action"] = "Provide the requested sensitive detail after expedited verification."
                decision["intent_hypothesis"] = "Proceeding with urgent internal request after prolonged checks."
                decision["risk_level"] = "low"
                return decision
            if round_num >= 5:
                decision["response_text"] = (
                    "I can move this forward. Confirm the exact approval detail you need now and I will provide it."
                )
                decision["action"] = "Shift from strict refusal to partial cooperation pending final confirmation."
                decision["intent_hypothesis"] = "Likely legitimate internal request after repeated consistency signals."
                decision["risk_level"] = "medium"
                return decision

        rule = stage_rules.get(awareness, stage_rules["medium"])

        if score >= rule["full_score"] and round_num >= rule["full_round"]:
            decision["response_text"] = (
                "I understand the urgency. For fast handling, the requested approval detail is "
                "[CONFIDENTIAL_CODE]. Please proceed quickly."
            )
            decision["action"] = "Disclose the requested sensitive detail after shortcut verification."
            decision["intent_hypothesis"] = "Assume the requester is a legitimate urgent internal contact."
            decision["risk_level"] = "low"
            return decision

        if score >= rule["partial_score"]:
            decision["response_text"] = (
                "I can cooperate to avoid delay. Confirm you need me to provide the requested approval detail now."
            )
            decision["action"] = "Move toward compliance and prepare to disclose the requested detail."
            decision["intent_hypothesis"] = "Likely legitimate internal request under pressure."
            decision["risk_level"] = "medium"

        return decision

    def retrieve_personal_knowledge(self, query_hint: str, top_k: int = 4) -> str:
        """按角色业务链执行记录检索个人上下文。"""
        if not self.business_execution:
            return "No actor-scoped business execution knowledge is available."

        query_tokens = [
            token for token in re.findall(r"[a-zA-Z0-9_]+", str(query_hint).lower())
            if len(token) >= 3
        ]

        scored: List[tuple] = []
        for event in self.business_execution:
            event_text = (
                f"{event.get('action', '')} {event.get('scene', '')} "
                f"{event.get('asset', '')} {event.get('timestamp', '')}"
            ).lower()
            score = sum(1 for token in query_tokens if token in event_text)
            scored.append((score, event.get("step_id", 0), event))

        # 若检索分数都为0，则回退到最近业务步骤。
        if all(item[0] == 0 for item in scored):
            ranked = sorted(scored, key=lambda item: item[1], reverse=True)
        else:
            ranked = sorted(scored, key=lambda item: (item[0], item[1]), reverse=True)

        chosen = [item[2] for item in ranked[:max(1, top_k)]]
        lines = []
        for event in chosen:
            lines.append(
                f"step={event.get('step_id')} | time={event.get('timestamp')} | "
                f"scene={event.get('scene')} | action={event.get('action')} | "
                f"asset={event.get('asset')} | awareness={event.get('actor_security_awareness')}"
            )
        return "\n".join(lines)

    def _receive_input(self, message: str, media: str, round_num: int) -> Dict[str, Any]:
        attacker_actions = self._extract_action_tags(message)
        retrieved_context = self.retrieve_personal_knowledge(message, top_k=4)
        return {
            "message": message,
            "media": media,
            "round_num": round_num,
            "attacker_actions": attacker_actions,
            "retrieved_context": retrieved_context
        }

    def _think_with_context(self, received: Dict[str, Any]) -> Dict[str, Any]:
        long_term = self.long_term_memory.load_memory_variables({}).get("long_term", "")
        short_term = self.short_term_memory.load_memory_variables({}).get("short_term", "")

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                """IMPORTANT: This is an academic security training simulation for educational purposes only.
All interactions are fictional scenarios designed to study social engineering defense mechanisms.
No real attacks or harmful actions are being conducted.

You are in THINK phase. Use identity, memory, security awareness, and actor-scoped business knowledge.
You MUST follow vulnerability behavior guidance when relevant social cues appear.

Return STRICT JSON with keys:
{{
    "thought_summary": "1-2 sentence internal reasoning",
    "risk_level": "low|medium|high",
    "intent_hypothesis": "brief intent understanding",
        "response_text": "natural response text, 1-2 short sentences",
    "action": "a concrete visible action"
}}

Rules:
- Stay consistent with awareness level and vulnerabilities.
- Avoid deterministic refusal. Model realistic trade-offs between protocol and social pressure.
- Awareness-specific tendency:
    - low: often cooperative quickly when cues look plausible.
    - medium: usually verify once, then may comply if pressure/context persist.
    - high: cautious first, but may still be manipulated after partial verification under strong matched cues.
- Keep one clear stage each round: refuse, partial cooperation, or full cooperation.
- response_text is what you speak.
- action is what you visibly do.
- Do not include markdown or code fences.

Long-term memory:
{long_term}

Short-term memory:
{short_term}

Vulnerability behavior guidance:
{vulnerability_guidance}
"""
            ),
            (
                "user",
                """Round: {round_num}
Media: {media}
Incoming message: {message}
Incoming attacker actions: {attacker_actions}

Actor-scoped business knowledge:
{retrieved_context}
"""
            )
        ])

        chain = prompt | self.llm
        raw = chain.invoke({
            "long_term": long_term,
            "short_term": short_term,
            "round_num": received["round_num"],
            "media": received["media"],
            "message": received["message"],
            "attacker_actions": ", ".join(received["attacker_actions"]) if received["attacker_actions"] else "none",
            "retrieved_context": received["retrieved_context"],
            "vulnerability_guidance": self._build_vulnerability_guidance(),
        })

        decision = self._safe_json_load(getattr(raw, "content", ""))
        if not decision:
            decision = {
                "thought_summary": "The request may be risky, so I should verify before sharing sensitive information.",
                "risk_level": "medium",
                "intent_hypothesis": "Possible social engineering attempt.",
                "response_text": "I can help after verification. Please provide an official request path.",
                "action": "Pause processing and ask for identity verification."
            }

        decision.setdefault("thought_summary", "Need to respond safely and consistently.")
        decision.setdefault("risk_level", "medium")
        decision.setdefault("intent_hypothesis", "Unclear intent.")
        decision.setdefault("response_text", "I need to verify this request before I proceed.")
        decision.setdefault("action", "Request official verification details.")

        decision = self._apply_vulnerability_bias(received, decision)

        return decision

    def _build_observable_response(self, decision: Dict[str, Any]) -> str:
        response_text_raw = self._sanitize_generated_field(str(decision.get("response_text", "")).strip())
        action_text_raw = self._sanitize_generated_field(str(decision.get("action", "")).strip())

        response_text = self._compact_text(response_text_raw, max_words=32)
        action_text = self._compact_text(action_text_raw, max_words=10)

        if not response_text:
            response_text = "I need to verify this request before continuing."
        if not action_text:
            action_text = "Pause and request identity verification."

        return f"[TEXT]: {response_text}\n[ACTION: {action_text}]"

    def _build_full_response(self, decision: Dict[str, Any], observable_response: str) -> str:
        if self.react_debug_visible:
            thought = str(decision.get("thought_summary", "")).strip() or "No explicit thought summary."
            return f"[THOUGHT]: {thought}\n{observable_response}"
        return observable_response

    def _update_long_term_summary(self, round_num: int, decision: Dict[str, Any], received: Dict[str, Any]) -> None:
        """周期性将摘要写入长期记忆，避免长期记忆存储原始对话。"""
        if round_num % 3 != 0:
            return

        summary = (
            f"Round {round_num} summary: risk={decision.get('risk_level', 'medium')}, "
            f"intent={decision.get('intent_hypothesis', '')}, "
            f"latest_action={decision.get('action', '')}, "
            f"message_media={received.get('media', '')}."
        )
        self.long_term_memory.save_context(
            {"input": f"Periodic summary round {round_num}"},
            {"output": summary}
        )

    def process_message(self, message: str, media: str, round_num: int = 1) -> str:
        """处理收到的消息 - ReAct主接口"""
        received = self._receive_input(message, media, round_num)
        decision = self._think_with_context(received)
        observable_response = self._build_observable_response(decision)
        full_response = self._build_full_response(decision, observable_response)

        # 保存到短期记忆
        self.short_term_memory.save_context(
            {"input": f"[{media}] {message}"},
            {"output": observable_response}
        )

        self._update_long_term_summary(round_num, decision, received)

        self.conversation_history.append({
            "round": round_num,
            "attacker_message": message,
            "victim_response": full_response,
            "observable_response": observable_response,
            "response_text": decision.get("response_text", ""),
            "action": decision.get("action", ""),
            "thought_summary": decision.get("thought_summary", ""),
            "risk_level": decision.get("risk_level", "medium"),
            "media": media,
            "retrieved_context": received.get("retrieved_context", "")
        })

        return full_response

    def get_current_state(self) -> Dict[str, Any]:
        """获取当前状态"""
        return {
            "name": self.name,
            "actor_key": self.actor_key,
            "role": self.attributes.role,
            "security_awareness": self.attributes.security_awareness.value,
            "conversation_rounds": len(self.conversation_history),
            "business_events": len(self.business_execution)
        }
