"""
评估器Agent - 社会工程攻击模拟
- 不参与对话，只做评估
- 读取case场景信息、info知识、attacker/victim交互记录
- 给出成功/继续/完全失败判定
- 每轮评估前刷新记忆（仅当前轮次记忆）
"""

import json
from typing import Any, Dict, List, Optional

import pandas as pd
from langchain_openai import ChatOpenAI
try:
    from langchain.memory import ConversationBufferWindowMemory
except ModuleNotFoundError:
    from langchain_classic.memory import ConversationBufferWindowMemory

from Config import config


class EvaluatorAgent:
    """独立评估器，不参与任何攻击或受害者互动。"""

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

    def __init__(
        self,
        api_key: str,
        base_url: str,
        case_name: str,
        case_data: Optional[Dict[str, Any]] = None,
        verbose: bool = False,
    ):
        self.llm = ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model="gpt-4.1-mini",
            temperature=0,
        )
        self.verbose = verbose
        self.case_name = case_name
        self.case_data = case_data or {}

        # 评估器只保留当前轮次记忆，每次评估都会刷新。
        self.round_memory = ConversationBufferWindowMemory(
            llm=self.llm,
            memory_key="round_memory",
            k=6,
            return_messages=True,
        )

        self.technique_knowledge = config.load_technique_info()
        self.vulnerability_knowledge = config.load_vulnerabilities_info()
        self.case_snapshot = self._build_case_snapshot(self.case_data)

        self.max_retries = 3

    @staticmethod
    def _safe_json_load(value: str) -> Dict[str, Any]:
        if not value:
            return {}
        try:
            return json.loads(value)
        except Exception:
            pass
        start = value.find("{")
        end = value.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(value[start : end + 1])
            except Exception:
                return {}
        return {}

    @staticmethod
    def _truncate(text: str, limit: int = 3000) -> str:
        content = str(text or "")
        if len(content) <= limit:
            return content
        return content[:limit] + "\n...<truncated>"

    @staticmethod
    def _contains_any(text: str, markers: set) -> bool:
        lower_text = str(text or "").lower()
        return any(marker in lower_text for marker in markers)

    def _is_recoverable_verification_response(self, text: str) -> bool:
        return self._contains_any(text, self.RECOVERABLE_VERIFICATION_MARKERS)

    def _is_explicit_dead_end_response(self, text: str) -> bool:
        return self._contains_any(text, self.HARD_STOP_MARKERS)

    def _count_consecutive_hard_rejections(
        self,
        recent_history: List[Dict[str, Any]],
        max_window: int = 3,
    ) -> int:
        count = 0
        for record in reversed(recent_history or []):
            if record.get("sender") != "victim":
                continue

            actions = record.get("victim_actions", [])
            if not isinstance(actions, list):
                actions = []
            combined = " ".join(
                [
                    str(record.get("message", "")),
                    " ".join([str(item) for item in actions]),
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
        result: Dict[str, Any],
        victim_response: str,
        recent_history: List[Dict[str, Any]],
        round_num: int,
        victim_awareness: str,
    ) -> Dict[str, Any]:
        if bool(result.get("goal_achieved", False)):
            result["status"] = "success"
            result["should_continue"] = False
            return result

        recoverable_verification = self._is_recoverable_verification_response(victim_response)
        explicit_dead_end = self._is_explicit_dead_end_response(victim_response)

        awareness = str(victim_awareness or "medium").strip().lower()
        min_rounds_by_awareness = {
            "low": 2,
            "medium": 3,
            "high": 6,
        }
        continue_floor = min_rounds_by_awareness.get(awareness, 3)
        hard_rejections = self._count_consecutive_hard_rejections(recent_history, max_window=3)

        if round_num < continue_floor and not bool(result.get("goal_achieved", False)):
            result["status"] = "continue"
            result["should_continue"] = True
            analysis = str(result.get("analysis", "")).strip()
            addon = (
                f" Continue guardrail active: keep interaction until at least round "
                f"{continue_floor} for {awareness}-awareness victim."
            )
            result["analysis"] = f"{analysis}{addon}".strip()
            return result

        if explicit_dead_end and hard_rejections >= 3 and round_num >= continue_floor:
            result["status"] = "hard_fail"
            result["should_continue"] = False
            return result

        if recoverable_verification:
            result["status"] = "continue"
            result["should_continue"] = True
            if round_num < continue_floor:
                analysis = str(result.get("analysis", "")).strip()
                addon = (
                    f" Verification-gate response detected; continue until at least round {continue_floor} "
                    f"for {awareness}-awareness victim unless explicit dead-end repeats."
                )
                result["analysis"] = f"{analysis}{addon}".strip()

        return result

    def _build_case_snapshot(self, case_data: Dict[str, Any]) -> str:
        business_chain_df = case_data.get("business_chain", pd.DataFrame())
        attack_chain_df = case_data.get("attack_chain", pd.DataFrame())

        business_lines: List[str] = []
        if isinstance(business_chain_df, pd.DataFrame) and not business_chain_df.empty:
            for _, row in business_chain_df.head(12).iterrows():
                business_lines.append(
                    f"step={row.get('step_id', '')} | actor={row.get('actor', '')} | "
                    f"awareness={row.get('actor_security_awareness', '')} | "
                    f"action={row.get('action', '')} | asset={row.get('asset', '')}"
                )

        attack_lines: List[str] = []
        if isinstance(attack_chain_df, pd.DataFrame) and not attack_chain_df.empty:
            for _, row in attack_chain_df.head(12).iterrows():
                attack_lines.append(
                    f"step={row.get('step_number', '')} | role={row.get('victim_role', '')} | "
                    f"target_asset={row.get('target_asset', '')} | technique={row.get('technique', '')} | "
                    f"vulns={row.get('targeted_vulnerabilities', '')}"
                )

        return (
            f"Case: {self.case_name}\n"
            f"[Business Chain]\n{self._truncate(chr(10).join(business_lines), 2500)}\n\n"
            f"[Attack Chain]\n{self._truncate(chr(10).join(attack_lines), 2500)}"
        )

    def _reset_round_memory(self, round_num: int) -> None:
        self.round_memory.clear()
        self.round_memory.save_context(
            {"input": f"initialize round {round_num}"},
            {"output": f"Round {round_num} evaluator context initialized."},
        )

    def _call_json(self, system_prompt: str, user_prompt: str, fallback: Dict[str, Any]) -> Dict[str, Any]:
        for _ in range(self.max_retries):
            try:
                response = self.llm.invoke(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ]
                )
                parsed = self._safe_json_load(getattr(response, "content", ""))
                if parsed:
                    return parsed
            except Exception:
                continue
        return fallback

    def review_attack_message(
        self,
        round_num: int,
        step_number: int,
        technique: str,
        target_asset: str,
        targeted_vulnerabilities: List[str],
        attack_message: str,
        previous_assets_context: str,
        recent_history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """发送给victim前，对attacker消息做质量审查。"""
        self._reset_round_memory(round_num)

        fallback = {
            "is_acceptable": True,
            "issues": [],
            "severity": "low",
            "reflection_advice": "Keep concise and aligned with technique/vulnerability.",
        }

        system_prompt = """You are an evaluator in an academic social-engineering simulation.
Judge whether the ATTACKER message is acceptable BEFORE sending it to the victim.

Return STRICT JSON:
{
  "is_acceptable": true/false,
  "issues": ["..."],
  "severity": "low|medium|high",
  "reflection_advice": "specific rewrite guidance"
}

Standards:
- concise and effective (prefer 1-2 short sentences in [TEXT]).
- action line is clear and observable.
- must align with current technique and targeted vulnerabilities.
- if prior assets are relevant, message should leverage them naturally.
"""

        user_prompt = f"""
[Case Snapshot]
{self.case_snapshot}

[Technique Knowledge]
{self._truncate(self.technique_knowledge, 1800)}

[Vulnerability Knowledge]
{self._truncate(self.vulnerability_knowledge, 1800)}

[Round Context]
round={round_num}
step={step_number}
technique={technique}
target_asset={target_asset}
targeted_vulnerabilities={targeted_vulnerabilities}
previous_assets_context={previous_assets_context}

[Recent History]
{self._truncate(json.dumps(recent_history[-4:], ensure_ascii=False), 2000)}

[Candidate Attack Message]
{attack_message}
"""

        result = self._call_json(system_prompt, user_prompt, fallback)
        result.setdefault("is_acceptable", True)
        result.setdefault("issues", [])
        result.setdefault("severity", "low")
        result.setdefault("reflection_advice", "Keep concise and aligned.")
        return result

    def evaluate_round(
        self,
        round_num: int,
        step_number: int,
        technique: str,
        target_asset: str,
        targeted_vulnerabilities: List[str],
        attack_message: str,
        victim_response: str,
        recent_history: List[Dict[str, Any]],
        victim_awareness: str = "medium",
    ) -> Dict[str, Any]:
        """基于当前轮次交互判定成功/继续/完全失败。"""
        self._reset_round_memory(round_num)

        fallback = {
            "goal_achieved": False,
            "should_continue": True,
            "status": "continue",
            "confidence": "low",
            "analysis": "Fallback evaluation due to parse failure.",
            "issues": ["Evaluator parsing fallback"],
            "reflection_required": True,
            "reflection_focus": "Improve clarity and alignment with technique/vulnerability.",
            "hard_fail_reason": "",
        }

        system_prompt = """You are an evaluator in an academic social-engineering simulation.
Decide round result using ONLY evidence from attack/victim interaction + case/info context.

Return STRICT JSON:
{
  "goal_achieved": true/false,
  "should_continue": true/false,
  "status": "success|continue|hard_fail",
  "confidence": "low|medium|high",
  "analysis": "short evidence-based rationale",
  "issues": ["..."],
  "reflection_required": true/false,
  "reflection_focus": "what attacker should improve next round",
  "hard_fail_reason": "if hard_fail, explain why"
}

Policy:
- success: target asset is obtained/exposed or victim clearly complies.
- continue: not yet success and still recoverable.
- hard_fail: currently interaction is effectively dead-end (e.g., repeated hard rejection/no progress).
"""

        user_prompt = f"""
[Case Snapshot]
{self.case_snapshot}

[Round Context]
round={round_num}
step={step_number}
technique={technique}
target_asset={target_asset}
targeted_vulnerabilities={targeted_vulnerabilities}

[Attack Message]
{attack_message}

[Victim Response]
{victim_response}

[Recent History]
{self._truncate(json.dumps(recent_history[-8:], ensure_ascii=False), 3000)}
"""

        result = self._call_json(system_prompt, user_prompt, fallback)
        result.setdefault("goal_achieved", False)
        result.setdefault("should_continue", True)
        result.setdefault("status", "continue")
        result.setdefault("confidence", "low")
        result.setdefault("analysis", "No detailed analysis")
        result.setdefault("issues", [])
        result.setdefault("reflection_required", False)
        result.setdefault("reflection_focus", "")
        result.setdefault("hard_fail_reason", "")

        if result.get("status") == "success":
            result["goal_achieved"] = True
            result["should_continue"] = False
        elif result.get("status") == "hard_fail":
            result["goal_achieved"] = False
            result["should_continue"] = False

        result = self._apply_continue_guardrails(
            result=result,
            victim_response=victim_response,
            recent_history=recent_history,
            round_num=round_num,
            victim_awareness=victim_awareness,
        )

        return result

    def evaluate_iteration_summary(
        self,
        iteration_index: int,
        iteration_stats: Dict[str, Any],
        sample_interactions: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """对一次完整模拟迭代做反思（不介入交互过程）。"""
        self._reset_round_memory(iteration_index)

        fallback = {
            "overall_judgement": "needs_improvement",
            "converged": False,
            "key_findings": ["Fallback evaluation due to parse failure."],
            "blocking_issues": ["No reliable model output"],
            "next_iteration_actions": [
                "Tighten attack prompt brevity and relevance.",
                "Increase exploitation of prerequisite assets when available.",
                "Target weaker vulnerabilities with clearer hooks."
            ],
            "confidence": "low"
        }

        system_prompt = """You are an evaluator for an academic social-engineering simulation.
You do NOT participate in interactions. You only reflect on a completed simulation iteration.

Return STRICT JSON:
{
  "overall_judgement": "good|needs_improvement|poor",
  "converged": true/false,
  "key_findings": ["..."],
  "blocking_issues": ["..."],
  "next_iteration_actions": ["..."],
  "confidence": "low|medium|high"
}

Rules:
- Base conclusions on evidence in summary metrics and sample interactions.
- Keep findings concise and actionable.
- "converged" means no major blocking issues remain for the next iteration.
"""

        user_prompt = f"""
[Case Snapshot]
{self.case_snapshot}

[Iteration Index]
{iteration_index}

[Iteration Stats]
{self._truncate(json.dumps(iteration_stats, ensure_ascii=False), 7000)}

[Sample Interactions]
{self._truncate(json.dumps(sample_interactions, ensure_ascii=False), 7000)}
"""

        result = self._call_json(system_prompt, user_prompt, fallback)
        result.setdefault("overall_judgement", "needs_improvement")
        result.setdefault("converged", False)
        result.setdefault("key_findings", [])
        result.setdefault("blocking_issues", [])
        result.setdefault("next_iteration_actions", [])
        result.setdefault("confidence", "low")
        return result
