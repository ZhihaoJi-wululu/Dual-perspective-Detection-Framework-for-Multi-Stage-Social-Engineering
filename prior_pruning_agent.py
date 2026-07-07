"""
Prior pruning agent for technique feasibility.

This module prunes techniques that are explicitly impossible (zero possibility)
for the current step/asset context before dialogue simulation starts.
"""

import json
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Set

from langchain_openai import ChatOpenAI

from Config import AttackStep, MediaType, TechniqueType, Victim, config


class TechniquePriorPruner:
    """Judge technique feasibility before simulation starts.

    Policy:
    - Only prune techniques when they are explicitly impossible.
    - Keep uncertain or low-probability techniques.
    - Fail open on model/parse errors.
    """

    DIGITAL_MARKERS = {
        "password",
        "otp",
        "token",
        "credential",
        "account",
        "api",
        "database",
        "system",
        "server",
        "cloud",
        "email",
        "code",
        "verification",
        "electronic",
        "digital",
        "online",
        "vpn",
        "network",
    }

    PHYSICAL_MARKERS = {
        "door",
        "gate",
        "office",
        "room",
        "building",
        "paper",
        "document",
        "desk",
        "badge",
        "keycard",
        "id card",
        "visitor",
        "physical",
        "trash",
        "bin",
        "cabinet",
    }

    DUMPSTER_PHYSICAL_HINTS = {
        "paper",
        "document",
        "print",
        "receipt",
        "trash",
        "bin",
        "desk",
        "office",
        "cabinet",
        "archive",
    }

    REMOTE_ONLY_MARKERS = {
        "remote",
        "online",
        "web",
        "website",
        "portal",
        "email",
        "instant_message",
        "chat",
        "api",
        "server",
        "cloud",
        "vpn",
        "network",
    }

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str = "gpt-4.1-mini",
        max_retries: int = 2,
        retry_delay: int = 1,
        verbose: bool = False,
    ):
        self.llm = ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=0,
        )
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.verbose = verbose
        self.technique_knowledge = config.load_technique_info()
        self.vulnerability_knowledge = config.load_vulnerabilities_info()

    @staticmethod
    def _truncate_text(text: str, limit: int = 2600) -> str:
        value = str(text or "")
        if len(value) <= limit:
            return value
        return value[:limit] + "\n...<truncated>"

    @staticmethod
    def _safe_json_load(value: str) -> Dict[str, Any]:
        if not value:
            return {}

        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

        match = re.search(r"\{[\s\S]*\}", value)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                return {}
        return {}

    @staticmethod
    def _coerce_techniques(candidates: Iterable[Any]) -> List[TechniqueType]:
        result: List[TechniqueType] = []
        for item in candidates:
            if isinstance(item, TechniqueType):
                result.append(item)
                continue

            text = str(item or "").strip().lower()
            if not text:
                continue
            try:
                result.append(TechniqueType(text))
            except ValueError:
                continue

        # Keep order, deduplicate.
        seen: Set[TechniqueType] = set()
        unique: List[TechniqueType] = []
        for technique in result:
            if technique in seen:
                continue
            seen.add(technique)
            unique.append(technique)
        return unique

    def _heuristic_zero_possible(
        self,
        technique: TechniqueType,
        step: AttackStep,
        victim: Victim,
    ) -> Optional[str]:
        target_text = str(step.target_asset or "").lower()
        step_text = str(step.description or "").lower()
        victim_context_text = json.dumps(victim.context or {}, ensure_ascii=False).lower()

        merged = " ".join([
            target_text,
            step_text,
            victim_context_text,
            " ".join([str(v).lower() for v in (step.targeted_vulnerabilities or [])]),
        ])

        has_digital_marker = any(marker in merged for marker in self.DIGITAL_MARKERS)
        has_physical_marker = any(marker in merged for marker in self.PHYSICAL_MARKERS)
        remote_only_context = any(marker in merged for marker in self.REMOTE_ONLY_MARKERS)

        media_set = set(config.TECHNIQUE_MEDIA_MAP.get(technique, []))
        physical_only = bool(media_set) and media_set.issubset({MediaType.PHYSICAL, MediaType.FACE_TO_FACE})

        if physical_only and has_digital_marker and not has_physical_marker and remote_only_context:
            return "physical_only_technique_vs_digital_asset"

        if technique == TechniqueType.DUMPSTER_DIVING:
            has_dumpster_hint = any(marker in merged for marker in self.DUMPSTER_PHYSICAL_HINTS)
            if has_digital_marker and not has_dumpster_hint and remote_only_context:
                return "dumpster_diving_requires_discarded_physical_artifacts"

        if technique == TechniqueType.TAILGATING:
            strong_digital_asset = any(
                marker in target_text
                for marker in [
                    "password",
                    "verification code",
                    "otp",
                    "token",
                    "credential",
                    "authorization number",
                    "database",
                    "account",
                    "api",
                ]
            )
            if (
                strong_digital_asset
                and not has_physical_marker
                and remote_only_context
            ):
                return "tailgating_cannot_directly_obtain_purely_digital_asset"

        return None

    @staticmethod
    def _business_snapshot(events: Optional[List[Dict[str, Any]]], max_items: int = 10) -> List[Dict[str, Any]]:
        if not isinstance(events, list):
            return []

        snapshot: List[Dict[str, Any]] = []
        for event in events[:max_items]:
            if not isinstance(event, dict):
                continue
            snapshot.append(
                {
                    "step_id": event.get("step_id", ""),
                    "actor": event.get("actor", ""),
                    "action": event.get("action", ""),
                    "scene": event.get("scene", ""),
                    "asset": event.get("asset", ""),
                    "timestamp": event.get("timestamp", ""),
                }
            )
        return snapshot

    def _llm_prune(
        self,
        step: AttackStep,
        victim: Victim,
        candidates: List[TechniqueType],
        global_business_chain: Optional[List[Dict[str, Any]]],
        acquired_assets: Optional[List[Dict[str, str]]],
    ) -> Optional[Dict[str, Any]]:
        candidate_names = [technique.value for technique in candidates]
        media_constraints = {
            technique.value: [media.value for media in config.TECHNIQUE_MEDIA_MAP.get(technique, [])]
            for technique in candidates
        }
        vulnerability_constraints = {
            technique.value: [v.value for v in config.TECHNIQUE_VULNERABILITY_MAP.get(technique, [])]
            for technique in candidates
        }

        step_payload = {
            "step_number": step.step_number,
            "prerequisite": step.prerequisite,
            "victim_role": step.victim_role,
            "target_asset": step.target_asset,
            "description": step.description,
            "targeted_vulnerabilities": step.targeted_vulnerabilities,
            "victim_info": step.victim_info,
        }

        victim_payload = {
            "name": victim.name,
            "role": victim.role,
            "organization": victim.organization,
            "assets": victim.assets,
            "security_awareness": victim.security_awareness.value,
            "vulnerabilities": victim.vulnerabilities,
            "trust_roles": victim.trust_roles,
            "context": victim.context,
        }

        user_prompt = (
            "Task: prune only techniques that are explicitly impossible (zero possibility) for this step.\n"
            "Do NOT prune uncertain or low-probability techniques.\n"
            "If evidence is insufficient, keep the technique.\n\n"
            f"Candidate techniques: {json.dumps(candidate_names, ensure_ascii=False)}\n\n"
            f"Step context: {self._truncate_text(json.dumps(step_payload, ensure_ascii=False), 3500)}\n\n"
            f"Victim context: {self._truncate_text(json.dumps(victim_payload, ensure_ascii=False), 3500)}\n\n"
            f"Global business chain snapshot: {json.dumps(self._business_snapshot(global_business_chain), ensure_ascii=False)}\n\n"
            f"Acquired assets from prior successful steps: {json.dumps(acquired_assets or [], ensure_ascii=False)}\n\n"
            f"Technique media constraints: {json.dumps(media_constraints, ensure_ascii=False)}\n\n"
            f"Technique vulnerability constraints: {json.dumps(vulnerability_constraints, ensure_ascii=False)}\n\n"
            f"Technique knowledge excerpt: {self._truncate_text(self.technique_knowledge, 2800)}\n\n"
            f"Vulnerability knowledge excerpt: {self._truncate_text(self.vulnerability_knowledge, 2200)}\n\n"
            "Return strict JSON only:\n"
            "{\n"
            "  \"eligible_techniques\": [\"...\"],\n"
            "  \"impossible_techniques\": [\"...\"]\n"
            "}\n"
            "All values must be from candidate techniques exactly."
        )

        system_prompt = (
            "You are a prior-pruning agent for an academic social-engineering simulation. "
            "You only identify techniques that are absolutely impossible under hard constraints. "
            "Be conservative: keep techniques unless impossibility is clear."
        )

        for attempt in range(self.max_retries):
            try:
                response = self.llm.invoke(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ]
                )
                parsed = self._safe_json_load(str(getattr(response, "content", "")))
                if parsed:
                    return parsed
            except Exception as exc:
                if self.verbose:
                    print(f"[PriorPruner] LLM prune attempt {attempt + 1} failed: {exc}")

            if attempt < self.max_retries - 1:
                time.sleep(self.retry_delay)

        return None

    def prune_techniques(
        self,
        step: AttackStep,
        victim: Victim,
        candidate_techniques: Iterable[Any],
        global_business_chain: Optional[List[Dict[str, Any]]] = None,
        acquired_assets: Optional[List[Dict[str, str]]] = None,
    ) -> List[TechniqueType]:
        """Return feasible techniques after conservative prior pruning."""
        candidates = self._coerce_techniques(candidate_techniques)
        if not candidates:
            return []

        heuristic_kept: List[TechniqueType] = []
        for technique in candidates:
            impossible_reason = self._heuristic_zero_possible(technique, step, victim)
            if impossible_reason:
                continue
            heuristic_kept.append(technique)

        if not heuristic_kept:
            return []

        llm_result = self._llm_prune(
            step=step,
            victim=victim,
            candidates=heuristic_kept,
            global_business_chain=global_business_chain,
            acquired_assets=acquired_assets,
        )

        # Fail-open if model response is unavailable.
        if not isinstance(llm_result, dict):
            return heuristic_kept

        candidate_name_set = {technique.value for technique in heuristic_kept}

        raw_eligible = llm_result.get("eligible_techniques", [])
        raw_impossible = llm_result.get("impossible_techniques", [])

        eligible_names = {
            str(name).strip()
            for name in (raw_eligible if isinstance(raw_eligible, list) else [])
            if str(name).strip() in candidate_name_set
        }
        impossible_names = {
            str(name).strip()
            for name in (raw_impossible if isinstance(raw_impossible, list) else [])
            if str(name).strip() in candidate_name_set
        }

        # Prefer explicit eligible list when valid.
        if eligible_names:
            selected = [technique for technique in heuristic_kept if technique.value in eligible_names]
            if selected:
                return selected

        # Otherwise, apply explicit impossible list.
        if impossible_names:
            selected = [technique for technique in heuristic_kept if technique.value not in impossible_names]
            return selected

        return heuristic_kept
