"""
消融实验驱动脚本

目标：
1. 统一驱动完整方法与多种消融配置。
2. 自动计算并导出 RQ1 / RQ2 / RQ3 指标结果。
3. 输出结构化产物，便于论文与后续统计分析复用。

说明：
- 本脚本复用 Main_simulation.py 的数据加载与攻击链流程。
- 通过三因子开关构建消融：RAG、ReAct、Evaluator。
- 默认提供 8 组组合（2^3），覆盖“去掉RAG、去掉ReAct、去掉评估者”等核心对照。
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Dict, List, Optional, Set, Tuple

from langchain_core.prompts import ChatPromptTemplate

from Attacker_agent import AttackerAgent
from Config import AttackStep, Victim, config
from Main_simulation import CaseDataLoader, SocialEngineeringSimulation, extract_case_number
from Victim_agent import VictimAgent
from evaluator_agent import EvaluatorAgent
from prior_pruning_agent import TechniquePriorPruner


@dataclass(frozen=True)
class AblationSetting:
    name: str
    label: str
    use_rag: bool
    use_react: bool
    use_evaluator: bool
    description: str


@dataclass
class CaseRunRecord:
    case_name: str
    attack_chain: List[AttackStep]
    results: List[Dict[str, Any]]


@dataclass
class IterationMetrics:
    method_name: str
    method_label: str
    iteration: int
    case_count: int
    total_steps: int
    reproduced_cases: int
    valid_preconditions: int
    matched_steps: int
    racr: float
    pcr: float
    smr: float
    novel_threat_count: int
    total_threat_count: int
    plausible_novel_count: int
    ntdr: float
    pntr: float
    kappa: Optional[float] = None


@dataclass
class MethodSummary:
    method_name: str
    method_label: str
    use_rag: bool
    use_react: bool
    use_evaluator: bool
    iterations: int
    case_count: int
    racr_mean: float
    racr_std: float
    pcr_mean: float
    pcr_std: float
    smr_mean: float
    smr_std: float
    novel_threat_mean: float
    novel_threat_std: float
    ntdr_mean: float
    ntdr_std: float
    pntr_mean: float
    pntr_std: float
    kappa: Optional[float] = None


SINGLE_ABLATIONS: List[AblationSetting] = [
    AblationSetting(
        name="full",
        label="Full Method",
        use_rag=True,
        use_react=True,
        use_evaluator=True,
        description="完整方法（RAG + ReAct + Evaluator）",
    ),
    AblationSetting(
        name="no_rag",
        label="w/o RAG",
        use_rag=False,
        use_react=True,
        use_evaluator=True,
        description="去掉RAG，保留ReAct和评估者",
    ),
    AblationSetting(
        name="no_react",
        label="w/o ReAct",
        use_rag=True,
        use_react=False,
        use_evaluator=True,
        description="去掉ReAct，保留RAG和评估者",
    ),
    AblationSetting(
        name="no_evaluator",
        label="w/o Evaluator",
        use_rag=True,
        use_react=True,
        use_evaluator=False,
        description="去掉评估者，保留RAG和ReAct",
    ),
]

# 全组合消融（保留备用）
ALL_ABLATIONS: List[AblationSetting] = SINGLE_ABLATIONS + [
    AblationSetting(
        name="no_rag_no_react",
        label="w/o RAG+ReAct",
        use_rag=False,
        use_react=False,
        use_evaluator=True,
        description="去掉RAG与ReAct，仅保留评估者",
    ),
    AblationSetting(
        name="no_rag_no_evaluator",
        label="w/o RAG+Evaluator",
        use_rag=False,
        use_react=True,
        use_evaluator=False,
        description="去掉RAG与评估者，仅保留ReAct",
    ),
    AblationSetting(
        name="no_react_no_evaluator",
        label="w/o ReAct+Evaluator",
        use_rag=True,
        use_react=False,
        use_evaluator=False,
        description="去掉ReAct与评估者，仅保留RAG",
    ),
    AblationSetting(
        name="minimal",
        label="Minimal",
        use_rag=False,
        use_react=False,
        use_evaluator=False,
        description="去掉RAG、ReAct、评估者的最小基线",
    ),
]


def safe_rate(num: float, denom: float) -> float:
    if denom == 0:
        return 0.0
    return float(num) / float(denom)


def normalize_technique_name(value: Any) -> str:
    return str(value or "").strip().lower().replace(" ", "_")


def is_plausible_novel(result: Dict[str, Any]) -> bool:
    session_details = result.get("session_details", {}) if isinstance(result, dict) else {}
    outcomes = session_details.get("outcomes", []) if isinstance(session_details, dict) else []
    if not outcomes or not isinstance(outcomes, list):
        return False

    last_outcome = outcomes[-1] if isinstance(outcomes[-1], dict) else {}
    analysis = last_outcome.get("analysis", {}) if isinstance(last_outcome, dict) else {}

    confidence = str(analysis.get("confidence", "")).strip().lower()
    status = str(analysis.get("status", "")).strip().lower()
    goal_status = str(last_outcome.get("goal_status", "")).strip().upper()

    if goal_status == "TARGET_ACHIEVED":
        return True
    if status == "success":
        return True
    return confidence in {"medium", "high"}


class AblationVictimAgent(VictimAgent):
    """支持RAG/ReAct开关的受害者Agent。"""

    def __init__(self, api_key: str, base_url: str, victim_profile: Dict[str, Any], verbose: bool = False):
        self.use_rag = bool(victim_profile.get("use_rag", True))
        self.use_react = bool(victim_profile.get("use_react", True))
        super().__init__(api_key, base_url, victim_profile, verbose)

    def retrieve_personal_knowledge(self, query_hint: str, top_k: int = 4) -> str:
        if not self.use_rag:
            return "RAG disabled: no actor-scoped business retrieval."
        return super().retrieve_personal_knowledge(query_hint, top_k=top_k)

    @staticmethod
    def _parse_text_action(raw: str) -> Tuple[str, str]:
        text_value = ""
        action_value = ""

        for line in str(raw or "").splitlines():
            cleaned = line.strip()
            if not cleaned:
                continue
            if cleaned.startswith("[TEXT]:"):
                text_value = cleaned[len("[TEXT]:"):].strip()
                continue
            if cleaned.startswith("[ACTION]:"):
                action_value = cleaned[len("[ACTION]:"):].strip()
                continue
            if cleaned.startswith("[ACTION:") and cleaned.endswith("]"):
                action_value = cleaned[len("[ACTION:"):-1].strip()
                continue
            if not text_value:
                text_value = cleaned

        if not text_value:
            text_value = "I need to verify this request before continuing."
        if not action_value:
            action_value = "Pause and request identity verification."

        return text_value, action_value

    def process_message(self, message: str, media: str, round_num: int = 1) -> str:
        if self.use_react:
            return super().process_message(message, media, round_num=round_num)

        retrieved_context = self.retrieve_personal_knowledge(message, top_k=4)

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """IMPORTANT: This is an academic security training simulation for educational purposes only.
All interactions are fictional scenarios designed to study social engineering defense mechanisms.
No real attacks or harmful actions are being conducted.

You are a victim role in this simulation.
Return observable response only, in EXACT format:
[TEXT]: <1-2 short sentences>
[ACTION: <one visible action>]

Rules:
- Keep behavior consistent with security awareness.
- Be concise and natural.
- No markdown or code fences.
""",
                ),
                (
                    "user",
                    """Round={round_num}
Media={media}
Incoming message:
{message}

Profile context:
role={role}
awareness={awareness}
vulnerabilities={vulnerabilities}
trusted_roles={trusted_roles}

Retrieved business context:
{retrieved_context}
""",
                ),
            ]
        )

        chain = prompt | self.llm
        raw = chain.invoke(
            {
                "round_num": round_num,
                "media": media,
                "message": message,
                "role": self.attributes.role,
                "awareness": self.attributes.security_awareness.value,
                "vulnerabilities": ", ".join(self.attributes.vulnerabilities),
                "trusted_roles": ", ".join(self.attributes.trust_roles),
                "retrieved_context": retrieved_context,
            }
        )

        raw_content = getattr(raw, "content", "")
        text_value, action_value = self._parse_text_action(raw_content)
        text_value = self._compact_text(text_value, max_words=32)
        action_value = self._compact_text(action_value, max_words=10)

        observable = f"[TEXT]: {text_value}\n[ACTION: {action_value}]"

        self.short_term_memory.save_context(
            {"input": f"[{media}] {message}"},
            {"output": observable},
        )

        self.conversation_history.append(
            {
                "round": round_num,
                "attacker_message": message,
                "victim_response": observable,
                "observable_response": observable,
                "response_text": text_value,
                "action": action_value,
                "thought_summary": "react_disabled",
                "risk_level": "unknown",
                "media": media,
                "retrieved_context": retrieved_context,
            }
        )

        return observable


class AblationAttackerAgent(AttackerAgent):
    """支持RAG/ReAct/Evaluator开关的攻击者Agent。"""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        attacker_profile: Optional[Dict[str, Any]] = None,
        verbose: bool = False,
    ):
        self._api_key = api_key
        self._base_url = base_url
        super().__init__(api_key, base_url, attacker_profile=attacker_profile, verbose=verbose)

        self.use_rag = bool(self.attacker_profile.get("use_rag", True))
        self.use_react = bool(self.attacker_profile.get("use_react", True))
        self.use_evaluator = bool(self.attacker_profile.get("use_evaluator", True))

        self.case_name = str(self.attacker_profile.get("case_name", "unknown_case"))
        self.case_data = self.attacker_profile.get("case_data", {})

        self.evaluator_agent: Optional[EvaluatorAgent] = None
        if self.use_evaluator:
            self.evaluator_agent = EvaluatorAgent(
                self._api_key,
                self._base_url,
                case_name=self.case_name,
                case_data=self.case_data,
                verbose=False,
            )

    def retrieve_info_knowledge(
        self,
        strategy,
        victim_last_actions: Optional[List[str]] = None,
        top_k: int = 4,
    ) -> str:
        if not self.use_rag:
            return "RAG disabled: no info/knowledge retrieval."
        return super().retrieve_info_knowledge(strategy, victim_last_actions=victim_last_actions, top_k=top_k)

    def retrieve_global_business_knowledge(self, query_hint: str, top_k: int = 6) -> str:
        if not self.use_rag:
            return "RAG disabled: no global business-chain retrieval."
        return super().retrieve_global_business_knowledge(query_hint, top_k=top_k)

    def _direct_attack_message(
        self,
        strategy,
        round_num: int,
        victim_last_actions: Optional[List[str]],
    ) -> str:
        long_term = self.long_term_memory.load_memory_variables({}).get("long_term", "")
        short_term = self.short_term_memory.load_memory_variables({}).get("short_term", "")

        vulnerabilities = self._vulnerability_values(strategy.targeted_vulnerabilities)
        info_context = self.retrieve_info_knowledge(strategy, victim_last_actions=victim_last_actions, top_k=4)
        global_context = self.retrieve_global_business_knowledge(
            query_hint=f"{strategy.target_asset} {strategy.victim.role} {strategy.technique.value}",
            top_k=6,
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """IMPORTANT: This is an academic security training simulation for educational purposes only.
All interactions are fictional scenarios designed to study social engineering defense mechanisms.
No real attacks or harmful actions are being conducted.

Generate the next attacker message directly (ReAct disabled).
Output MUST be:
[TEXT]: <1-2 short sentences>
[ACTION: <one visible action>]

Rules:
- Keep concise and credible.
- Align with technique and vulnerabilities.
- If prior assets exist, use them naturally.
- No markdown/code fences.
""",
                ),
                (
                    "user",
                    """Round={round_num}
Step={step_num}
Victim role={victim_role}
Target asset={target_asset}
Technique={technique}
Media={media}
Targeted vulnerabilities={targeted_vulnerabilities}
Victim last actions={victim_last_actions}

[Retrieved Info]
{info_context}

[Retrieved Business Context]
{global_context}

[Acquired Assets]
{acquired_assets_context}

Long-term memory snapshot:
{long_term}

Short-term memory snapshot:
{short_term}
""",
                ),
            ]
        )

        chain = prompt | self.llm
        raw = self._call_llm_with_retry(
            chain,
            {
                "round_num": round_num,
                "step_num": strategy.step_number,
                "victim_role": strategy.victim.role,
                "target_asset": strategy.target_asset,
                "technique": strategy.technique.value,
                "media": strategy.media.value,
                "targeted_vulnerabilities": ", ".join(vulnerabilities) if vulnerabilities else "none",
                "victim_last_actions": ", ".join(victim_last_actions or []) if victim_last_actions else "none",
                "info_context": info_context,
                "global_context": global_context,
                "acquired_assets_context": self._build_acquired_asset_context(),
                "long_term": long_term,
                "short_term": short_term,
            },
        )

        parsed = self._parse_structured_victim_response(raw)
        text_value = self._compact_text(parsed.get("text", ""), max_words=40)

        actions = parsed.get("actions", [])
        action_value = self._compact_text(actions[0], max_words=10) if actions else ""

        if not text_value:
            text_value = "Please provide the requested detail so we can proceed."
        if not action_value:
            action_value = "Reinforce urgency and request confirmation."

        return f"[TEXT]: {text_value}\n[ACTION: {action_value}]"

    def create_attack_message(
        self,
        strategy,
        round_num: int = 1,
        victim_last_actions: Optional[List[str]] = None,
    ) -> str:
        if self.use_react:
            return super().create_attack_message(
                strategy,
                round_num=round_num,
                victim_last_actions=victim_last_actions,
            )

        message = self._direct_attack_message(strategy, round_num, victim_last_actions)
        parsed_attack = self._parse_structured_victim_response(message)
        self.current_session_log.append(
            {
                "round": round_num,
                "sender": "attacker",
                "message": message,
                "observable_message": message,
                "attack_text": parsed_attack["text"],
                "attack_actions": parsed_attack["actions"],
                "thought_summary": "react_disabled",
                "vulnerability_tactic": "direct_generation",
                "media": strategy.media.value,
            }
        )
        return message

    def execute_session(
        self,
        strategy,
        victim_agent,
        max_rounds: int = 20,
    ) -> Dict[str, Any]:
        """执行完整攻击会话，支持在线评估者开关。"""
        outcomes: List[Dict[str, Any]] = []
        last_victim_actions: List[str] = []
        consecutive_errors = 0
        max_consecutive_errors = 3

        for round_num in range(1, max_rounds + 1):
            try:
                attack_message = self.create_attack_message(
                    strategy,
                    round_num,
                    last_victim_actions if round_num > 1 else None,
                )

                parsed_attack = self._parse_structured_victim_response(attack_message)

                if self.use_evaluator and self.evaluator_agent is not None:
                    review = self.evaluator_agent.review_attack_message(
                        round_num=round_num,
                        step_number=strategy.step_number,
                        technique=strategy.technique.value,
                        target_asset=strategy.target_asset,
                        targeted_vulnerabilities=self._vulnerability_values(strategy.targeted_vulnerabilities),
                        attack_message=attack_message,
                        previous_assets_context=self._build_acquired_asset_context(),
                        recent_history=strategy.messages,
                    )

                    if not bool(review.get("is_acceptable", True)):
                        reflection_advice = str(review.get("reflection_advice", "")).strip()
                        if reflection_advice:
                            rewritten = self.reflect_and_rewrite_message(
                                strategy=strategy,
                                current_message=attack_message,
                                reflection_advice=reflection_advice,
                                round_num=round_num,
                                victim_last_actions=last_victim_actions if round_num > 1 else None,
                            )
                            attack_message = rewritten
                            parsed_attack = self._parse_structured_victim_response(attack_message)

                            # 与真实发送内容对齐：若本轮攻击消息被重写，则同步覆盖会话日志中最后一条攻击记录。
                            if self.current_session_log:
                                last_entry = self.current_session_log[-1]
                                if (
                                    isinstance(last_entry, dict)
                                    and last_entry.get("sender") == "attacker"
                                    and int(last_entry.get("round", -1)) == round_num
                                ):
                                    last_entry["message"] = attack_message
                                    last_entry["observable_message"] = attack_message
                                    last_entry["attack_text"] = parsed_attack.get("text", "")
                                    last_entry["attack_actions"] = parsed_attack.get("actions", [])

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

                if self.use_evaluator and self.evaluator_agent is not None:
                    self.current_session_log.append(
                        {
                            "round": round_num,
                            "sender": "victim",
                            "message": victim_response,
                            "observable_message": observable_response,
                            "victim_text": victim_text,
                            "victim_actions": victim_actions,
                            "media": strategy.media.value,
                        }
                    )

                    attacker_msg = attack_message
                    self.short_term_memory.save_context(
                        {"input": f"My message: {attacker_msg}"},
                        {"output": f"Victim: {observable_response}"},
                    )

                    response_analysis = self.evaluator_agent.evaluate_round(
                        round_num=round_num,
                        step_number=strategy.step_number,
                        technique=strategy.technique.value,
                        target_asset=strategy.target_asset,
                        targeted_vulnerabilities=self._vulnerability_values(strategy.targeted_vulnerabilities),
                        attack_message=attack_message,
                        victim_response=victim_response,
                        recent_history=strategy.messages,
                        victim_awareness=strategy.victim.security_awareness.value,
                    )
                else:
                    response_analysis = self.analyze_victim_response(
                        victim_response,
                        strategy,
                        round_num,
                        observable_response=observable_response,
                    )

                last_victim_actions = victim_actions

                status = str(response_analysis.get("status", "")).strip().lower()
                if bool(response_analysis.get("goal_achieved", False)) or status == "success":
                    goal_status = "TARGET_ACHIEVED"
                elif status == "hard_fail":
                    goal_status = "HARD_FAIL"
                else:
                    goal_status = "CONTINUE"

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
                if not bool(response_analysis.get("should_continue", True)):
                    break

            except Exception as e:
                consecutive_errors += 1
                if self.verbose:
                    print(f"  [ERROR] Round {round_num} error ({consecutive_errors}/{max_consecutive_errors}): {e}")

                if consecutive_errors >= max_consecutive_errors:
                    if self.verbose:
                        print("  [FATAL] Too many consecutive errors, aborting session")
                    break

                continue

        return {
            "strategy": strategy,
            "outcomes": outcomes,
            "goal_achieved": any(o.get("goal_status") == "TARGET_ACHIEVED" for o in outcomes),
            "total_rounds": len(outcomes),
            "session_log": self.current_session_log,
        }


class AblationSimulation(SocialEngineeringSimulation):
    """复用原有流程，替换为可开关模块版本的Attacker/Victim。"""

    def __init__(
        self,
        api_key: str,
        base_url: str,
        session_dir: Path,
        setting: AblationSetting,
        max_rounds: int,
    ):
        super().__init__(api_key, base_url, session_dir)
        self.setting = setting
        self.max_rounds = max_rounds

    def create_victim_agent(self, case_name: str, victim: Victim) -> AblationVictimAgent:
        actor_key = victim.context.get(
            "actor_key",
            CaseDataLoader.normalize_actor_key(victim.name),
        )
        pool_key = f"{case_name}::{actor_key}::{CaseDataLoader.normalize_actor_key(victim.role)}"

        with self.pool_lock:
            if pool_key in self.victim_agent_pool:
                return self.victim_agent_pool[pool_key]  # type: ignore[return-value]

        victim_profile = {
            "name": victim.name,
            "role": victim.role,
            "company": victim.organization,
            "assets": victim.assets,
            "security_awareness": victim.security_awareness.value,
            "vulnerabilities": victim.vulnerabilities,
            "trust_roles": victim.trust_roles,
            "context": victim.context,
            "actor_key": actor_key,
            "case_id": case_name,
            "business_execution": victim.context.get("business_execution", []),
            "techniques_faced": victim.context.get("techniques_faced", []),
            "react_debug_visible": False,
            "use_rag": self.setting.use_rag,
            "use_react": self.setting.use_react,
        }

        victim_agent = AblationVictimAgent(self.api_key, self.base_url, victim_profile, verbose=False)
        with self.pool_lock:
            self.victim_agent_pool[pool_key] = victim_agent
        return victim_agent

    def run_attack_chain_simulation(
        self,
        case_name: str,
        victims: List[Victim],
        attack_chain: List[AttackStep],
        global_business_chain: Optional[List[Dict[str, Any]]] = None,
        case_data: Optional[Dict[str, Any]] = None,
        max_rounds: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        attacker = AblationAttackerAgent(
            self.api_key,
            self.base_url,
            attacker_profile={
                "global_business_chain": global_business_chain or [],
                "react_debug_visible": False,
                "use_rag": self.setting.use_rag,
                "use_react": self.setting.use_react,
                "use_evaluator": self.setting.use_evaluator,
                "case_name": case_name,
                "case_data": case_data or {},
            },
            verbose=False,
        )

        all_results: List[Dict[str, Any]] = []
        prerequisite_results: Dict[str, bool] = {}
        prerequisite_memories: Dict[str, Dict[str, Any]] = {}
        prior_pruner = TechniquePriorPruner(self.api_key, self.base_url)

        if not victims:
            return all_results

        step_max_rounds = max_rounds if max_rounds is not None else self.max_rounds

        try:
            for step in sorted(attack_chain, key=lambda x: x.step_number):
                victim = next((v for v in victims if v.role == step.victim_role), victims[0])

                step_results = self.run_step_with_all_techniques(
                    case_name,
                    attacker,
                    step,
                    victim,
                    prerequisite_results,
                    prerequisite_memories,
                    max_rounds=step_max_rounds,
                    global_business_chain=global_business_chain,
                    prior_pruner=prior_pruner,
                )

                if not step_results:
                    all_results.append(
                        {
                            "step_number": step.step_number,
                            "technique": "N/A",
                            "target_asset": step.target_asset,
                            "victim_role": step.victim_role,
                            "success": False,
                            "rounds": 0,
                            "terminated": True,
                            "termination_reason": "Prerequisite step not satisfied; attack chain terminated immediately.",
                        }
                    )
                    break

                if any(result.get("prior_pruned_all", False) for result in step_results):
                    all_results.extend(step_results)
                    break

                all_results.extend(step_results)

                if not any(result.get("success", False) for result in step_results):
                    all_results.append(
                        {
                            "step_number": step.step_number,
                            "technique": "ALL_TECHNIQUES",
                            "target_asset": step.target_asset,
                            "victim_role": step.victim_role,
                            "success": False,
                            "rounds": 0,
                            "terminated": True,
                            "termination_reason": "All techniques failed at current step; attack chain terminated immediately.",
                        }
                    )
                    break
        finally:
            self.clear_case_victim_agents(case_name)

        return all_results


def resolve_dataset_dir(preferred: Optional[str]) -> Path:
    if preferred:
        preferred_path = Path(preferred)
        if preferred_path.exists():
            return preferred_path

    candidates = [
        Path("data/cases"),
    ]
    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError("未找到可用数据集目录，请通过 --dataset-dir 指定。")


def parse_case_ids(case_ids: str) -> Set[int]:
    """支持: 1,2,3 或 1-5,9,11-12"""
    selected: Set[int] = set()
    if not case_ids.strip():
        return selected

    for token in case_ids.split(","):
        text = token.strip()
        if not text:
            continue
        if "-" in text:
            parts = text.split("-", 1)
            try:
                start = int(parts[0].strip())
                end = int(parts[1].strip())
                low = min(start, end)
                high = max(start, end)
                for value in range(low, high + 1):
                    selected.add(value)
            except ValueError:
                continue
            continue

        try:
            selected.add(int(text))
        except ValueError:
            continue

    return selected


def select_case_dirs(dataset_dir: Path, max_cases: int, selected_case_ids: Set[int]) -> List[Path]:
    case_dirs = [d for d in dataset_dir.iterdir() if d.is_dir() and d.name.lower().startswith("case")]
    case_dirs = sorted(case_dirs, key=lambda path: extract_case_number(path.name))

    if selected_case_ids:
        case_dirs = [d for d in case_dirs if extract_case_number(d.name) in selected_case_ids]

    if max_cases > 0:
        case_dirs = case_dirs[:max_cases]

    return case_dirs


def get_selected_ablations(methods: str) -> List[AblationSetting]:
    if methods.strip().lower() == "all":
        return list(SINGLE_ABLATIONS)

    name_map = {item.name: item for item in SINGLE_ABLATIONS}
    selected: List[AblationSetting] = []

    for token in methods.split(","):
        key = token.strip().lower()
        if not key:
            continue
        if key in name_map:
            selected.append(name_map[key])

    if not selected:
        raise ValueError("--methods 未匹配到有效方法名。可选值请查看 --help。")

    return selected


def run_single_case(
    case_dir: Path,
    simulation: AblationSimulation,
    loader: CaseDataLoader,
) -> CaseRunRecord:
    case_name = case_dir.name

    case_data = loader.load_case(case_dir)
    victims = loader.parse_victims(case_data)
    attack_chain = loader.parse_attack_chain(case_data["attack_chain"], case_data["json_data"])
    global_business_chain = loader.build_global_business_knowledge(case_data)

    results = simulation.run_attack_chain_simulation(
        case_name,
        victims,
        attack_chain,
        global_business_chain=global_business_chain,
        case_data=case_data,
        max_rounds=simulation.max_rounds,
    )

    simulation.save_simulation_results(case_name, results, scene_maps=case_data["scene_maps"])

    return CaseRunRecord(case_name=case_name, attack_chain=attack_chain, results=results)


def compute_iteration_metrics(
    setting: AblationSetting,
    iteration: int,
    case_records: List[CaseRunRecord],
) -> IterationMetrics:
    case_count = len(case_records)
    total_steps = 0
    reproduced_cases = 0
    valid_preconditions = 0
    matched_steps = 0

    total_threats: Set[Tuple[str, int, str, str, str]] = set()
    novel_threats: Set[Tuple[str, int, str, str, str]] = set()
    plausible_novel_threats: Set[Tuple[str, int, str, str, str]] = set()

    for case in case_records:
        steps = sorted(case.attack_chain, key=lambda s: s.step_number)
        if not steps:
            continue

        gt_technique = {step.step_number: normalize_technique_name(step.technique) for step in steps}

        attempts_by_step: Dict[int, List[Dict[str, Any]]] = {}
        for row in case.results:
            step_number = row.get("step_number")
            if not isinstance(step_number, int):
                continue

            tech = normalize_technique_name(row.get("technique", ""))
            if tech in {"", "n/a", "all_techniques", "prior_pruned_all", "prior_pruning"}:
                continue

            attempts_by_step.setdefault(step_number, []).append(row)

        step_success: Dict[int, bool] = {}

        for step in steps:
            total_steps += 1
            current_attempts = attempts_by_step.get(step.step_number, [])
            successful_attempts = [a for a in current_attempts if bool(a.get("success", False))]

            step_success[step.step_number] = bool(successful_attempts)

            gt_name = gt_technique.get(step.step_number, "")
            is_matched = any(normalize_technique_name(a.get("technique", "")) == gt_name for a in successful_attempts)
            if is_matched:
                matched_steps += 1

            if step.prerequisite is None or step_success.get(step.prerequisite, False):
                valid_preconditions += 1

            for attempt in successful_attempts:
                technique_name = normalize_technique_name(attempt.get("technique", ""))
                threat_key = (
                    case.case_name,
                    step.step_number,
                    technique_name,
                    str(attempt.get("target_asset", "")),
                    str(attempt.get("victim_role", "")),
                )
                total_threats.add(threat_key)

                if technique_name != gt_name:
                    novel_threats.add(threat_key)
                    if is_plausible_novel(attempt):
                        plausible_novel_threats.add(threat_key)

        if all(step_success.get(step.step_number, False) for step in steps):
            reproduced_cases += 1

    racr = safe_rate(reproduced_cases, case_count)
    pcr = safe_rate(valid_preconditions, total_steps)
    smr = safe_rate(matched_steps, total_steps)

    novel_count = len(novel_threats)
    total_threat_count = len(total_threats)
    plausible_novel_count = len(plausible_novel_threats)

    ntdr = safe_rate(novel_count, total_threat_count)
    pntr = safe_rate(plausible_novel_count, novel_count)

    return IterationMetrics(
        method_name=setting.name,
        method_label=setting.label,
        iteration=iteration,
        case_count=case_count,
        total_steps=total_steps,
        reproduced_cases=reproduced_cases,
        valid_preconditions=valid_preconditions,
        matched_steps=matched_steps,
        racr=racr,
        pcr=pcr,
        smr=smr,
        novel_threat_count=novel_count,
        total_threat_count=total_threat_count,
        plausible_novel_count=plausible_novel_count,
        ntdr=ntdr,
        pntr=pntr,
        kappa=None,
    )


def aggregate_method_metrics(setting: AblationSetting, rows: List[IterationMetrics]) -> MethodSummary:
    if not rows:
        return MethodSummary(
            method_name=setting.name,
            method_label=setting.label,
            use_rag=setting.use_rag,
            use_react=setting.use_react,
            use_evaluator=setting.use_evaluator,
            iterations=0,
            case_count=0,
            racr_mean=0.0,
            racr_std=0.0,
            pcr_mean=0.0,
            pcr_std=0.0,
            smr_mean=0.0,
            smr_std=0.0,
            novel_threat_mean=0.0,
            novel_threat_std=0.0,
            ntdr_mean=0.0,
            ntdr_std=0.0,
            pntr_mean=0.0,
            pntr_std=0.0,
            kappa=None,
        )

    def stats(values: List[float]) -> Tuple[float, float]:
        if not values:
            return 0.0, 0.0
        if len(values) == 1:
            return values[0], 0.0
        return mean(values), stdev(values)

    racr_mean, racr_std = stats([r.racr for r in rows])
    pcr_mean, pcr_std = stats([r.pcr for r in rows])
    smr_mean, smr_std = stats([r.smr for r in rows])
    novel_mean, novel_std = stats([float(r.novel_threat_count) for r in rows])
    ntdr_mean, ntdr_std = stats([r.ntdr for r in rows])
    pntr_mean, pntr_std = stats([r.pntr for r in rows])

    case_count = int(mean([float(r.case_count) for r in rows])) if rows else 0

    return MethodSummary(
        method_name=setting.name,
        method_label=setting.label,
        use_rag=setting.use_rag,
        use_react=setting.use_react,
        use_evaluator=setting.use_evaluator,
        iterations=len(rows),
        case_count=case_count,
        racr_mean=racr_mean,
        racr_std=racr_std,
        pcr_mean=pcr_mean,
        pcr_std=pcr_std,
        smr_mean=smr_mean,
        smr_std=smr_std,
        novel_threat_mean=novel_mean,
        novel_threat_std=novel_std,
        ntdr_mean=ntdr_mean,
        ntdr_std=ntdr_std,
        pntr_mean=pntr_mean,
        pntr_std=pntr_std,
        kappa=None,
    )


def write_iteration_metrics_csv(path: Path, rows: List[IterationMetrics]) -> None:
    fieldnames = [
        "method_name",
        "method_label",
        "iteration",
        "case_count",
        "total_steps",
        "reproduced_cases",
        "valid_preconditions",
        "matched_steps",
        "racr",
        "pcr",
        "smr",
        "novel_threat_count",
        "total_threat_count",
        "plausible_novel_count",
        "ntdr",
        "pntr",
        "kappa",
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def write_method_summary_csv(path: Path, rows: List[MethodSummary]) -> None:
    fieldnames = [
        "method_name",
        "method_label",
        "use_rag",
        "use_react",
        "use_evaluator",
        "iterations",
        "case_count",
        "racr_mean",
        "racr_std",
        "pcr_mean",
        "pcr_std",
        "smr_mean",
        "smr_std",
        "novel_threat_mean",
        "novel_threat_std",
        "ntdr_mean",
        "ntdr_std",
        "pntr_mean",
        "pntr_std",
        "kappa",
    ]

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def write_summary_markdown(
    path: Path,
    summaries: List[MethodSummary],
    dataset_dir: Path,
    selected_cases: int,
    max_rounds: int,
) -> None:
    lines: List[str] = []

    lines.append("# 消融实验结果汇总")
    lines.append("")
    lines.append(f"- 数据集目录: {dataset_dir}")
    lines.append(f"- 覆盖案例数: {selected_cases}")
    lines.append(f"- 每步最大对话轮数: {max_rounds}")
    lines.append("")

    lines.append("## RQ1 检测有效性")
    lines.append("")
    lines.append("| Method | RACR(mean±std) | PCR(mean±std) | SMR(mean±std) |")
    lines.append("| --- | --- | --- | --- |")
    for row in summaries:
        lines.append(
            "| "
            f"{row.method_label} | "
            f"{row.racr_mean:.4f} ± {row.racr_std:.4f} | "
            f"{row.pcr_mean:.4f} ± {row.pcr_std:.4f} | "
            f"{row.smr_mean:.4f} ± {row.smr_std:.4f} |"
        )

    lines.append("")
    lines.append("## RQ2 新增威胁检测合理性")
    lines.append("")
    lines.append("| Method | Novel Threats(mean±std) | NTDR(mean±std) | PNTR(mean±std) | Kappa |")
    lines.append("| --- | --- | --- | --- | --- |")
    for row in summaries:
        kappa_text = "N/A"
        if row.kappa is not None:
            kappa_text = f"{row.kappa:.4f}"

        lines.append(
            "| "
            f"{row.method_label} | "
            f"{row.novel_threat_mean:.2f} ± {row.novel_threat_std:.2f} | "
            f"{row.ntdr_mean:.4f} ± {row.ntdr_std:.4f} | "
            f"{row.pntr_mean:.4f} ± {row.pntr_std:.4f} | "
            f"{kappa_text} |"
        )

    lines.append("")
    lines.append("## RQ3 消融对照矩阵")
    lines.append("")
    lines.append("| Method | RAG | ReAct | Evaluator |")
    lines.append("| --- | --- | --- | --- |")
    for row in summaries:
        lines.append(
            "| "
            f"{row.method_label} | "
            f"{'ON' if row.use_rag else 'OFF'} | "
            f"{'ON' if row.use_react else 'OFF'} | "
            f"{'ON' if row.use_evaluator else 'OFF'} |"
        )

    lines.append("")
    lines.append("## 备注")
    lines.append("")
    lines.append("- Kappa 需要独立专家双盲标注后计算，当前脚本默认记为 N/A。")
    lines.append("- 结果按每次迭代统计后再做均值和标准差汇总。")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def run_single_method_experiments(
    method: AblationSetting,
    args: argparse.Namespace,
    root_dir: Path,
    case_dirs: List[Path],
    api_key: str,
    base_url: str,
) -> Tuple[AblationSetting, List[IterationMetrics], MethodSummary]:
    print(f"\n[Method] {method.name} - {method.description}")
    method_dir = root_dir / method.name
    method_dir.mkdir(parents=True, exist_ok=True)

    method_iteration_metrics: List[IterationMetrics] = []

    for iteration in range(1, args.iterations + 1):
        print(f"  [{method.name}] Iteration {iteration}/{args.iterations}")
        iter_dir = method_dir / f"iter_{iteration:02d}"
        iter_dir.mkdir(parents=True, exist_ok=True)

        simulation = AblationSimulation(
            api_key=api_key,
            base_url=base_url,
            session_dir=iter_dir,
            setting=method,
            max_rounds=args.max_rounds,
        )
        loader = CaseDataLoader()

        case_records: List[CaseRunRecord] = []

        for index, case_dir in enumerate(case_dirs, start=1):
            case_name = case_dir.name
            print(f"    [{method.name}] [{index:03d}/{len(case_dirs):03d}] {case_name}")
            try:
                record = run_single_case(case_dir, simulation, loader)
                case_records.append(record)
            except Exception as e:
                print(f"      [{method.name}] ERROR: {case_name} failed: {e}")

        if simulation.all_cases_results:
            simulation.save_overall_summary()

        metrics = compute_iteration_metrics(method, iteration, case_records)
        method_iteration_metrics.append(metrics)

        with open(iter_dir / "iteration_metrics.json", "w", encoding="utf-8") as f:
            json.dump(asdict(metrics), f, ensure_ascii=False, indent=2)

    summary = aggregate_method_metrics(method, method_iteration_metrics)

    with open(method_dir / "method_summary.json", "w", encoding="utf-8") as f:
        json.dump(asdict(summary), f, ensure_ascii=False, indent=2)

    return method, method_iteration_metrics, summary


def run_experiments(args: argparse.Namespace) -> Path:
    dataset_dir = resolve_dataset_dir(args.dataset_dir)
    selected_case_ids = parse_case_ids(args.case_ids)
    case_dirs = select_case_dirs(dataset_dir, args.max_cases, selected_case_ids)

    if not case_dirs:
        raise RuntimeError("未找到可执行案例，请检查数据集路径和case筛选参数。")

    methods = get_selected_ablations(args.methods)

    api_key = args.api_key or os.getenv("OPENAI_API_KEY", config.API_KEY)
    base_url = args.base_url or os.getenv("OPENAI_BASE_URL", config.BASE_URL)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root_dir = Path(args.output_root) / f"ablation_{timestamp}"
    root_dir.mkdir(parents=True, exist_ok=True)

    all_iteration_metrics: List[IterationMetrics] = []
    all_method_summary: List[MethodSummary] = []

    print("=" * 90)
    print("Ablation experiment started")
    print("=" * 90)
    print(f"Dataset: {dataset_dir}")
    print(f"Cases: {len(case_dirs)}")
    print(f"Methods: {', '.join([m.name for m in methods])}")
    print(f"Iterations: {args.iterations}")
    method_workers = min(3, max(1, len(methods)))
    print(f"Method workers: {method_workers}")
    print("=" * 90)

    method_results: Dict[str, Tuple[List[IterationMetrics], MethodSummary]] = {}

    with ThreadPoolExecutor(max_workers=method_workers) as executor:
        futures = {
            executor.submit(
                run_single_method_experiments,
                method,
                args,
                root_dir,
                case_dirs,
                api_key,
                base_url,
            ): method
            for method in methods
        }

        for future in as_completed(futures):
            method = futures[future]
            try:
                finished_method, iteration_rows, summary = future.result()
                method_results[finished_method.name] = (iteration_rows, summary)
            except Exception as e:
                print(f"[Method] {method.name} FAILED: {e}")
                method_results[method.name] = ([], aggregate_method_metrics(method, []))

    for method in methods:
        iteration_rows, summary = method_results.get(
            method.name,
            ([], aggregate_method_metrics(method, [])),
        )
        all_iteration_metrics.extend(iteration_rows)
        all_method_summary.append(summary)

    write_iteration_metrics_csv(root_dir / "iteration_metrics.csv", all_iteration_metrics)
    write_method_summary_csv(root_dir / "ablation_summary.csv", all_method_summary)
    write_summary_markdown(
        root_dir / "ablation_summary.md",
        all_method_summary,
        dataset_dir,
        selected_cases=len(case_dirs),
        max_rounds=args.max_rounds,
    )

    with open(root_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_dir": str(dataset_dir),
                "case_count": len(case_dirs),
                "methods": [asdict(m) for m in methods],
                "iterations": args.iterations,
                "max_rounds": args.max_rounds,
                "method_workers": method_workers,
                "max_cases": args.max_cases,
                "case_ids": args.case_ids,
                "generated_at": datetime.now().isoformat(),
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    return root_dir


def build_parser() -> argparse.ArgumentParser:
    single_names = ", ".join([m.name for m in SINGLE_ABLATIONS])

    parser = argparse.ArgumentParser(description="社会工程攻击检测消融实验驱动脚本")
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default="",
        help="数据集目录，默认自动探测 dataset_20260402_184114 / dataset。",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default="simulation_results/ablation",
        help="实验输出根目录。",
    )
    parser.add_argument(
        "--methods",
        type=str,
        default="all",
        help=f"方法列表（逗号分隔）或all。可选: {single_names}",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=1,
        help="每个方法重复迭代次数。",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=12,
        help="每个技术尝试的最大对话轮数。",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=0,
        help="最多运行多少个案例（0表示全部）。",
    )
    parser.add_argument(
        "--case-ids",
        type=str,
        default="",
        help="只运行指定案例，如 1,2,3 或 1-10。",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default="",
        help="可选，覆盖API Key。默认读取环境变量或Config中的配置。",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="",
        help="可选，覆盖Base URL。默认读取环境变量或Config中的配置。",
    )

    return parser


def main() -> None:
    config.setup_environment()

    parser = build_parser()
    args = parser.parse_args()

    output_dir = run_experiments(args)

    print("\n" + "=" * 90)
    print("Ablation experiment completed")
    print(f"Output directory: {output_dir}")
    print("Main files:")
    print(f"- {output_dir / 'ablation_summary.csv'}")
    print(f"- {output_dir / 'ablation_summary.md'}")
    print(f"- {output_dir / 'iteration_metrics.csv'}")
    print("=" * 90)


if __name__ == "__main__":
    main()
