import openai
import json
import pandas as pd
from typing import Dict, List, Any, Optional
from functools import partial
from pathlib import Path
from Config import SimulationConfig, TechniqueType, VulnerabilityType, SecurityAwarenessLevel, config
from scene_map import case_scene_maps, relative_map_paths
import time
from datetime import datetime
import hashlib
import traceback
import copy
import re


class SocialEngineeringExtractor:
    """社会工程学攻击案例信息提取工具"""

    WORKFLOW_VERSION = "1.0.0"
    WORKFLOW_MODEL = "gpt-5.4-nano"
    ENABLE_VICTIM_PROFILE = False
    SUMMARY_ENSEMBLE_RUNS = 5
    WORKFLOW_EVENT_FIELDS = [
        "event_id",
        "actor_id",
        "actor",
        "actor_security_awareness",
        "action",
        "scene",
        "asset",
        "timestamp",
        "nextstamp"
    ]

    def __init__(self, api_key: str, base_url: str, max_retries: int = 3):
        """
        初始化提取器

        Args:
            api_key: OpenAI API密钥
            base_url: API基础URL
            max_retries: 最大重试次数
        """
        self.client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url
        )
        self.max_retries = max_retries

        # 从Config加载有效的技术和漏洞类型
        self.valid_techniques = [t.value for t in TechniqueType]
        self.valid_vulnerabilities = [v.value for v in VulnerabilityType]
        self.valid_awareness_levels = [level.value for level in SecurityAwarenessLevel]

    def extract_info(self, case_text: str) -> Optional[Dict[str, Any]]:
        """
        从案例文本中提取社会工程学攻击信息（带重试机制）

        Args:
            case_text: 案例文本

        Returns:
            包含提取信息的字典，失败返回None
        """
        for attempt in range(1, self.max_retries + 1):
            try:
                print(f"Extraction attempt {attempt}/{self.max_retries}...")
                result = self._extract_info_once(case_text)

                if result and self._validate_extraction(result):
                    print(f"Extraction successful on attempt {attempt}")
                    return result
                else:
                    print(f"Extraction validation failed on attempt {attempt}")

            except Exception as e:
                print(f"Extraction error on attempt {attempt}: {str(e)}")

            # 如果不是最后一次尝试，等待后重试
            if attempt < self.max_retries:
                wait_time = 2 ** attempt  # 指数退避
                print(f"Waiting {wait_time} seconds before retry...")
                time.sleep(wait_time)

        print(f"Extraction failed after {self.max_retries} attempts")
        return None

    def _validate_extraction(self, result: Dict[str, Any]) -> bool:
        """
        验证提取结果的有效性

        Args:
            result: 提取结果

        Returns:
            是否有效
        """
        try:
            # 仅业务链为必需字段
            if not result.get("attack_chain"):
                print("Validation failed: Missing required field 'attack_chain'")
                return False

            # 检查attack_chain中的必需字段
            for step in result["attack_chain"]:
                if not all(key in step for key in ["step_number", "victim_role", "target_asset", "technique"]):
                    print("Validation failed: Missing required fields in attack_chain")
                    return False

            # 人物画像提取可开关，默认关闭
            if self.ENABLE_VICTIM_PROFILE and result.get("victims"):
                for victim in result["victims"]:
                    if not all(key in victim for key in ["role", "assets"]):
                        print("Validation failed: Missing required fields in victims")
                        return False

            return True

        except Exception as e:
            print(f"Validation error: {str(e)}")
            return False

    def _extract_info_once(self, case_text: str) -> Optional[Dict[str, Any]]:
        """
        单次提取信息（内部方法）

        Args:
            case_text: 案例文本

        Returns:
            包含提取信息的字典
        """
        # 将有效的技术和漏洞类型转换为字符串用于prompt
        techniques_list = "\n".join([f"- {t}" for t in self.valid_techniques])
        vulnerabilities_list = "\n".join([f"- {v}" for v in self.valid_vulnerabilities])
        awareness_levels = ", ".join(self.valid_awareness_levels)

        if self.ENABLE_VICTIM_PROFILE:
            prompt = f"""
Please analyze the following social engineering attack case and extract attack chain and victim profile information.

Return strict JSON with top-level keys: attack_chain and victims.

Each attack_chain item must include:
- step_number
- victim_role
- target_asset
- technique
- targeted_vulnerabilities
- victim_info
- prerequisite_step_ids
- description

Each victims item should include role-aligned profile details.

Available attack techniques:
{techniques_list}

Available vulnerabilities:
{vulnerabilities_list}

Available awareness levels:
{awareness_levels}

All field names and values must be in English.

Case text:
{case_text}
"""
            system_prompt = "You are a professional cybersecurity analyst. Extract both attack chain and victim profiles with role consistency."
        else:
            prompt = f"""
Please analyze the following social engineering attack case and extract business chain only.

Return strict JSON with top-level key attack_chain.
Do not include detailed victim profile output. If needed, keep victims as an empty list.

Each attack_chain item must include:
- step_number
- victim_role
- target_asset
- technique
- targeted_vulnerabilities
- victim_info
- prerequisite_step_ids
- description

Available attack techniques:
{techniques_list}

Available vulnerabilities:
{vulnerabilities_list}

All field names and values must be in English.

Case text:
{case_text}
"""
            system_prompt = "You are a professional cybersecurity analyst. Extract business chain only and avoid victim profiling."

        result = self._call_json_stage(
            stage_name="extractor",
            system_prompt=system_prompt,
            user_prompt=prompt,
            temperature=0
        )
        if result is not None and "victims" not in result:
            result["victims"] = []
        return result

    def _call_json_stage(
        self,
        stage_name: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0
    ) -> Optional[Dict[str, Any]]:
        """统一接口调用封装：所有阶段都通过该方法调用同一API接口。"""
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.WORKFLOW_MODEL,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=temperature,
                    response_format={"type": "json_object"}
                )

                content = response.choices[0].message.content if response and response.choices else "{}"
                return json.loads(content)
            except Exception as e:
                print(f"[{stage_name}] attempt {attempt}/{self.max_retries} failed: {e}")
                if attempt < self.max_retries:
                    wait_time = 2 ** attempt
                    time.sleep(wait_time)

        return None

    @staticmethod
    def _build_case_hash(case_text: str) -> str:
        return hashlib.sha256(case_text.encode("utf-8")).hexdigest()

    def _build_manifest_base(self, case_id: str, case_text: str) -> Dict[str, Any]:
        return {
            "case_id": case_id,
            "generated_at": datetime.now().isoformat(),
            "pipeline_version": self.WORKFLOW_VERSION,
            "model": self.WORKFLOW_MODEL,
            "api_base": SimulationConfig.BASE_URL,
            "source_text_hash": self._build_case_hash(case_text),
            "workflow_status": "running",
            "stages": {},
            "files": {}
        }

    def _record_stage_result(
        self,
        manifest: Dict[str, Any],
        stage_name: str,
        status: str,
        duration_seconds: float,
        file_path: Optional[Path] = None,
        error: Optional[str] = None
    ):
        stage_obj = {
            "status": status,
            "duration_seconds": round(duration_seconds, 3)
        }
        if file_path is not None:
            stage_obj["file"] = str(file_path)
            manifest["files"][stage_name] = str(file_path)
        if error:
            stage_obj["error"] = error
        manifest["stages"][stage_name] = stage_obj

    def _save_manifest(self, manifest: Dict[str, Any], case_dir: Path) -> Path:
        manifest_path = case_dir / "workflow_manifest.json"
        self.save_to_json(manifest, str(manifest_path))
        return manifest_path

    def _run_rewriter_global(self, case_text: str) -> Optional[Dict[str, Any]]:
        prompt = f"""
Rewrite the following case into a clear chronological event timeline.

Requirements:
- Keep event order strictly chronological.
- Describe each event using: timestamp, actor, action, scene, asset.
- If explicit time is missing, assign logical timestamps T1, T2, T3...
- All output strings and field values must be in English.
- Return strict JSON only.

JSON format:
{{
  "events": [
    {{
      "event_index": 1,
      "raw_text_span": "...",
      "rewritten_event": "...",
      "actor": "...",
      "action": "...",
      "scene": "...",
      "asset": "...",
      "timestamp": "...",
      "confidence": "high/medium/low"
    }}
  ],
  "timeline_notes": "..."
}}

Case text:
{case_text}
"""
        return self._call_json_stage(
            stage_name="rewriter_global",
            system_prompt="You are a timeline rewriter for security business scenarios. Output valid JSON only. All output text must be English.",
            user_prompt=prompt,
            temperature=0
        )

    def _run_rewriter_by_step(self, case_text: str, extracted_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        attack_chain = extracted_data.get("attack_chain", [])
        prompt = f"""
Rewrite the case timeline by attack_chain step.

Requirements:
- For each step_number in attack_chain, produce an event list in chronological order.
- Each event should include: raw_text_span, rewritten_event, actor, action, scene, asset, timestamp.
- Use explicit time if available, otherwise use logical time labels like T1, T2.
- All output strings and field values must be in English.
- Return strict JSON only.

JSON format:
{{
  "steps": [
    {{
      "step_number": 1,
      "events": [
        {{
          "raw_text_span": "...",
          "rewritten_event": "...",
          "actor": "...",
          "action": "...",
          "scene": "...",
          "asset": "...",
          "timestamp": "..."
        }}
      ]
    }}
  ]
}}

Attack chain:
{json.dumps(attack_chain, ensure_ascii=False, indent=2)}

Case text:
{case_text}
"""
        return self._call_json_stage(
            stage_name="rewriter_by_step",
            system_prompt="You are a step-wise chronological rewriter. Output valid JSON only. All output text must be English.",
            user_prompt=prompt,
            temperature=0
        )

    def _run_parser(
        self,
        case_id: str,
        rewriter_global: Dict[str, Any],
        rewriter_by_step: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        awareness_levels = ", ".join(self.valid_awareness_levels)
        prompt = f"""
Based on Rewrite Data, convert events into a normalized event JSON list.

Mandatory fields per event:
- event_id
- actor_id
- actor
- actor_security_awareness
- action
- scene
- asset
- timestamp
- nextstamp

Rules:
- event_id uses incremental IDs.
- actor_id should be stable for same actor.
- actor_security_awareness must be one of: {awareness_levels}.
- nextstamp points to the next event timestamp, and the last event nextstamp is null.
- Keep event order chronological.
- All output strings and field values must be in English.

Return strict JSON only.

JSON format:
{{
  "events": [
    {{
      "event_id": "",
      "actor_id": "",
      "actor": "",
            "actor_security_awareness": "",
      "action": "",
      "scene": "",
      "asset": "",
      "timestamp": "",
      "nextstamp": null
    }}
  ]
}}

Case id: {case_id}

Rewriter global:
{json.dumps(rewriter_global, ensure_ascii=False, indent=2)}

Rewriter by step:
{json.dumps(rewriter_by_step, ensure_ascii=False, indent=2)}
"""
        parsed = self._call_json_stage(
            stage_name="parser",
            system_prompt="You are an information parser that produces strict event JSON. All output text must be English.",
            user_prompt=prompt,
            temperature=0
        )
        if not parsed:
            return None
        return self._post_process_parser_events(case_id, parsed)

    def _normalize_awareness_level(self, value: Any) -> str:
        awareness = str(value).strip().lower() if value is not None else ""
        if awareness in self.valid_awareness_levels:
            return awareness
        return SecurityAwarenessLevel.MEDIUM.value

    def _post_process_parser_events(self, case_id: str, parsed_obj: Dict[str, Any]) -> Dict[str, Any]:
        events = parsed_obj.get("events", [])
        if not isinstance(events, list):
            events = []

        actor_map: Dict[str, str] = {}
        actor_counter = 1
        normalized_events = []

        for idx, event in enumerate(events, start=1):
            event = event if isinstance(event, dict) else {}

            actor = str(event.get("actor", "unknown")).strip() or "unknown"
            if actor not in actor_map:
                actor_map[actor] = f"{case_id}-A{actor_counter:03d}"
                actor_counter += 1

            timestamp = str(event.get("timestamp", "")).strip() or f"T{idx}"
            actor_security_awareness = self._normalize_awareness_level(event.get("actor_security_awareness"))

            normalized_event = {
                "event_id": str(event.get("event_id", "")).strip() or f"{case_id}-E{idx:04d}",
                "actor_id": str(event.get("actor_id", "")).strip() or actor_map[actor],
                "actor": actor,
                "actor_security_awareness": actor_security_awareness,
                "action": str(event.get("action", "unknown")).strip() or "unknown",
                "scene": str(event.get("scene", "unknown")).strip() or "unknown",
                "asset": str(event.get("asset", "not_mentioned")).strip() or "not_mentioned",
                "timestamp": timestamp,
                "nextstamp": None
            }
            normalized_events.append(normalized_event)

        for i in range(len(normalized_events) - 1):
            normalized_events[i]["nextstamp"] = normalized_events[i + 1]["timestamp"]

        return {"events": normalized_events}

    def _run_identifier(self, parser_events: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        prompt = f"""
Normalize actor, scene, and action terms in the event list.

Normalization examples:
- actor: "陌生人", "该访客", "可疑人员" -> "temporary_subject"
- scene: "信息楼", "信息楼宇", "楼宇B3" -> "information_building"
- action: "进入", "通过", "穿过门禁" -> "access_entry"

Rules:
- Keep original fields unchanged.
- Add fields: normalized_actor, normalized_scene, normalized_action, normalization_reason.
- Canonicalize actor identity across all events: if multiple labels refer to the same real person, use one identical canonical `normalized_actor` string.
- Do not create role-suffixed actor variants for the same person. Put temporary role/state details in `normalization_reason`, not in `normalized_actor`.
- Example: "Stanley Riffkin (impersonator)" and "Stanley Riffkin (impersonating Mike Hansen)" must both map to "Stanley Riffkin".
- Keep `actor_security_awareness` unchanged unless clearly unsupported; if changed, map only to low/medium/high.
- All output strings and field values must be in English.
- Return strict JSON only.

JSON format:
{{
  "events": [
    {{
      "event_id": "",
      "actor_id": "",
      "actor": "",
            "actor_security_awareness": "",
      "action": "",
      "scene": "",
      "asset": "",
      "timestamp": "",
      "nextstamp": null,
      "normalized_actor": "",
      "normalized_scene": "",
      "normalized_action": "",
      "normalization_reason": ""
    }}
  ],
  "mapping_report": {{
    "actor_mapping": [],
    "scene_mapping": [],
    "action_mapping": []
  }}
}}

Parser events:
{json.dumps(parser_events, ensure_ascii=False, indent=2)}
"""
        return self._call_json_stage(
            stage_name="identifier",
            system_prompt="You are a normalization engine for actors, scenes, and actions. Output valid JSON only. All output text must be English.",
            user_prompt=prompt,
            temperature=0
        )

    def _run_summarizer_once(self, identifier_obj: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        prompt = f"""
Create the final business chain summary from normalized events.

Requirements:
- Keep timeline chronological by timestamp.
- Summarize with clear business chain logic.
- Return both structured summary and readable text.
- Include a `steps` array in final output.
- Each step must have a unique numeric `step_id`.
- Each step must have `prerequisite_step_ids` as an array of numbers only.
- A step can have multiple prerequisite steps.
- Keep each step coarse-grained and business-meaningful (merge overly fine micro-events).
- Use a single canonical name per real actor throughout `steps`, `timeline`, and `key_actors`.
- Do not split one actor into multiple parenthesized variants (for example, "Name (impersonator)", "Name (impersonating X)").
- If role/state context is needed, write it in `action`; keep `actor` as the canonical person name.
- Each step must include `actor_security_awareness` in low/medium/high.
- `key_actors` must be deduplicated canonical names only.
- All output strings and field values must be in English.
- Return strict JSON only.

JSON format:
{{
  "chain_overview": "",
  "key_actors": [],
  "key_assets": [],
  "critical_actions": [],
    "steps": [
        {{
            "step_id": 1,
            "prerequisite_step_ids": [],
            "actor": "",
            "actor_security_awareness": "",
            "action": "",
            "scene": "",
            "asset": "",
            "timestamp": ""
        }}
    ],
  "timeline": [
    {{
      "timestamp": "",
      "actor": "",
            "actor_security_awareness": "",
      "action": "",
      "scene": "",
      "asset": ""
    }}
  ],
  "business_chain_text": ""
}}

Identifier output:
{json.dumps(identifier_obj, ensure_ascii=False, indent=2)}
"""
        return self._call_json_stage(
            stage_name="summarizer",
            system_prompt="You are a business chain summarizer for security scenarios. Output valid JSON only. All output text must be English.",
            user_prompt=prompt,
            temperature=0
        )

    def _run_summarizer_adjudicator(
        self,
        identifier_obj: Dict[str, Any],
        candidates: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        prompt = f"""
You are the final adjudicator for business-chain annotation.

Task:
- Review 5 candidate annotations.
- Determine the most reliable and stable final result.
- Ensure `steps` has numeric unique `step_id` and numeric-array `prerequisite_step_ids`.
- Keep steps coarse-grained and business-meaningful.
- Enforce canonical actor identity globally: one real actor must appear as one canonical name only.
- Merge actor variants that differ only by parenthesized role/state suffixes into one canonical actor name.
- Keep role/state details in `action`, not in `actor`.
- Ensure each step includes `actor_security_awareness` in low/medium/high.
- Ensure `key_actors` contains only deduplicated canonical names.
- Canonical example: "Stanley Riffkin (impersonator)" and "Stanley Riffkin (impersonating Mike Hansen)" must be merged as "Stanley Riffkin".
- Return strict JSON only.

JSON format:
{{
  "chain_overview": "",
  "key_actors": [],
  "key_assets": [],
  "critical_actions": [],
  "steps": [
    {{
      "step_id": 1,
      "prerequisite_step_ids": [],
      "actor": "",
            "actor_security_awareness": "",
      "action": "",
      "scene": "",
      "asset": "",
      "timestamp": ""
    }}
  ],
  "timeline": [
    {{
      "timestamp": "",
      "actor": "",
            "actor_security_awareness": "",
      "action": "",
      "scene": "",
      "asset": ""
    }}
  ],
  "business_chain_text": "",
  "decision_reason": ""
}}

Identifier output:
{json.dumps(identifier_obj, ensure_ascii=False, indent=2)}

Candidate annotations:
{json.dumps(candidates, ensure_ascii=False, indent=2)}
"""
        return self._call_json_stage(
            stage_name="summarizer_adjudicator",
            system_prompt="You are an adjudication engine for multi-run annotation consensus. Output valid JSON only. All output text must be English.",
            user_prompt=prompt,
            temperature=0
        )

    def _run_summarizer(self, identifier_obj: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """执行5次标注，再调用一次接口进行最终裁决采信。"""
        candidates: List[Dict[str, Any]] = []

        for _ in range(self.SUMMARY_ENSEMBLE_RUNS):
            candidate = self._run_summarizer_once(identifier_obj)
            if isinstance(candidate, dict):
                candidates.append(self._normalize_summarizer_steps(candidate))

        if not candidates:
            return None

        adjudicated = self._run_summarizer_adjudicator(identifier_obj, candidates)
        if isinstance(adjudicated, dict):
            adjudicated["ensemble_metadata"] = {
                "runs": self.SUMMARY_ENSEMBLE_RUNS,
                "valid_candidates": len(candidates)
            }
            return adjudicated

        fallback = copy.deepcopy(candidates[0])
        fallback["ensemble_metadata"] = {
            "runs": self.SUMMARY_ENSEMBLE_RUNS,
            "valid_candidates": len(candidates),
            "fallback": True
        }
        return fallback

    @staticmethod
    def _safe_int(value: Any) -> Optional[int]:
        try:
            if isinstance(value, bool):
                return None
            return int(str(value).strip())
        except Exception:
            return None

    def _normalize_summarizer_steps(
        self,
        summarizer_obj: Dict[str, Any]
    ) -> Dict[str, Any]:
        """标准化最终步骤ID与前置关系：step_id唯一数字，prerequisite_step_ids为数字数组。"""
        steps = summarizer_obj.get("steps", [])
        timeline = summarizer_obj.get("timeline", [])

        if not isinstance(steps, list) or not steps:
            steps = []
            if isinstance(timeline, list):
                for idx, item in enumerate(timeline, start=1):
                    row = item if isinstance(item, dict) else {}
                    steps.append({
                        "step_id": idx,
                        "prerequisite_step_ids": [] if idx == 1 else [idx - 1],
                        "actor": row.get("actor", ""),
                        "actor_security_awareness": row.get("actor_security_awareness", SecurityAwarenessLevel.MEDIUM.value),
                        "action": row.get("action", ""),
                        "scene": row.get("scene", ""),
                        "asset": row.get("asset", ""),
                        "timestamp": row.get("timestamp", "")
                    })

        normalized_steps = []
        for idx, step in enumerate(steps, start=1):
            step = step if isinstance(step, dict) else {}

            step_id = self._safe_int(step.get("step_id"))
            if step_id is None:
                step_id = idx

            prereq_ids_raw = step.get("prerequisite_step_ids", [])
            if not isinstance(prereq_ids_raw, list):
                prereq_ids_raw = [prereq_ids_raw]

            prereq_ids: List[int] = []
            for p in prereq_ids_raw:
                p_int = self._safe_int(p)
                if p_int is not None and p_int not in prereq_ids:
                    prereq_ids.append(p_int)

            normalized_steps.append({
                "step_id": step_id,
                "prerequisite_step_ids": prereq_ids,
                "actor": step.get("actor", ""),
                "actor_security_awareness": self._normalize_awareness_level(step.get("actor_security_awareness")),
                "action": step.get("action", ""),
                "scene": step.get("scene", ""),
                "asset": step.get("asset", ""),
                "timestamp": step.get("timestamp", "")
            })

        # 强制唯一数字step_id：最终重排为1..N，并按旧ID做前置映射
        old_to_new: Dict[int, int] = {}
        for i, s in enumerate(normalized_steps, start=1):
            old_to_new[s["step_id"]] = i

        for i, s in enumerate(normalized_steps, start=1):
            s["step_id"] = i
            mapped = []
            for old in s.get("prerequisite_step_ids", []):
                if old in old_to_new:
                    new_id = old_to_new[old]
                    if new_id != i and new_id not in mapped:
                        mapped.append(new_id)
            s["prerequisite_step_ids"] = sorted(mapped)

        summarizer_obj["steps"] = normalized_steps
        summarizer_obj["timeline"] = [
            {
                "timestamp": s.get("timestamp", ""),
                "actor": s.get("actor", ""),
                "actor_security_awareness": s.get("actor_security_awareness", SecurityAwarenessLevel.MEDIUM.value),
                "action": s.get("action", ""),
                "scene": s.get("scene", ""),
                "asset": s.get("asset", "")
            }
            for s in normalized_steps
        ]
        return summarizer_obj

    def _normalize_attack_chain_steps(self, extracted_data: Dict[str, Any]) -> None:
        """仅标准化攻击链自身的步骤与前置关系，不引入业务链语义。"""
        attack_chain = extracted_data.get("attack_chain", [])
        if not isinstance(attack_chain, list):
            extracted_data["attack_chain"] = []
            return

        normalized: List[Dict[str, Any]] = []
        old_to_new: Dict[int, int] = {}

        for idx, step in enumerate(attack_chain, start=1):
            step = step if isinstance(step, dict) else {}
            old_step_id = self._safe_int(step.get("step_id"))
            old_step_number = self._safe_int(step.get("step_number"))
            source_id = old_step_id if old_step_id is not None else (old_step_number if old_step_number is not None else idx)
            old_to_new[source_id] = idx

            normalized_step = dict(step)
            normalized_step["step_id"] = idx
            normalized_step["step_number"] = idx
            normalized.append(normalized_step)

        for step in normalized:
            raw_prereq = step.get("prerequisite_step_ids", [])
            if not isinstance(raw_prereq, list):
                raw_prereq = [raw_prereq]

            if not raw_prereq:
                single_prereq = self._safe_int(step.get("prerequisite"))
                if single_prereq is not None:
                    raw_prereq = [single_prereq]

            mapped_prereq: List[int] = []
            for p in raw_prereq:
                p_int = self._safe_int(p)
                if p_int is None:
                    continue
                new_id = old_to_new.get(p_int, p_int)
                if new_id > 0 and new_id != step["step_id"] and new_id not in mapped_prereq:
                    mapped_prereq.append(new_id)

            step["prerequisite_step_ids"] = sorted(mapped_prereq)
            step.pop("prerequisite", None)

        extracted_data["attack_chain"] = normalized

    @staticmethod
    def _tokenize_text(value: Any) -> set:
        text = str(value or "").lower()
        tokens = re.findall(r"[a-z0-9_]+", text)
        stopwords = {
            "the", "a", "an", "and", "or", "to", "of", "in", "on", "for", "with", "by",
            "from", "at", "as", "is", "are", "was", "were", "be", "this", "that", "it",
            "step", "asset", "action", "scene", "role", "target", "number", "required"
        }
        return {t for t in tokens if len(t) > 2 and t not in stopwords}

    def _run_attack_chain_refiner(
        self,
        attack_chain: List[Dict[str, Any]],
        business_chain: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """基于攻击链与业务链交叉重分析攻击依赖与映射。"""
        prompt = f"""
Refine attack-chain dependencies with cross-linking to business-chain steps.

Definitions:
- Business chain: behavior progression of actors in scenario.
- Attack chain: actual attack progression in the scenario.
- They are correlated and can cross-link, but are not identical.

Task:
- Keep attack_chain semantic fields unchanged as much as possible.
- Infer attack prerequisites based on asset dependency and attack logic.
- Support branching: one step can depend on multiple prior steps.
- Add `prerequisite_step_ids` as numeric array.
- Add `related_business_step_ids` as numeric array indicating which business steps this attack step intersects with.
- Add short `dependency_reason` for why the prerequisites are needed.
- Do NOT force linear chain if evidence supports branching.
- All output strings and field values must be in English.
- Return strict JSON only.

JSON format:
{{
  "attack_chain": [
    {{
      "step_number": 1,
      "victim_role": "",
      "target_asset": "",
      "technique": "",
      "targeted_vulnerabilities": [],
      "victim_info": [],
      "description": "",
      "step_id": 1,
      "prerequisite_step_ids": [],
      "related_business_step_ids": [],
      "dependency_reason": ""
    }}
  ]
}}

Attack chain:
{json.dumps(attack_chain, ensure_ascii=False, indent=2)}

Business chain:
{json.dumps(business_chain, ensure_ascii=False, indent=2)}
"""
        return self._call_json_stage(
            stage_name="attack_chain_refiner",
            system_prompt="You refine attack-chain dependencies and cross-link to business-chain semantics. Output valid JSON only. All output text must be English.",
            user_prompt=prompt,
            temperature=0
        )

    def _heuristic_refine_attack_chain_with_business_chain(
        self,
        extracted_data: Dict[str, Any]
    ) -> None:
        """当模型重分析失败时，使用规则法推断攻击前置与业务链映射。"""
        attack_chain = extracted_data.get("attack_chain", [])
        business_chain = extracted_data.get("business_chain", {})
        business_steps = business_chain.get("steps", []) if isinstance(business_chain, dict) else []

        if not isinstance(attack_chain, list):
            return

        business_assets = []
        business_prereq_map: Dict[int, List[int]] = {}
        for bs in business_steps:
            if isinstance(bs, dict):
                bs_id = self._safe_int(bs.get("step_id")) or 0
                prereq_raw = bs.get("prerequisite_step_ids", [])
                if not isinstance(prereq_raw, list):
                    prereq_raw = [prereq_raw]
                prereq_ids: List[int] = []
                for p in prereq_raw:
                    p_int = self._safe_int(p)
                    if p_int is not None and p_int > 0 and p_int not in prereq_ids:
                        prereq_ids.append(p_int)
                if bs_id > 0:
                    business_prereq_map[bs_id] = prereq_ids

                business_assets.append((
                    bs_id,
                    str(bs.get("asset", "")),
                    str(bs.get("action", ""))
                ))

        attack_related_business: List[List[int]] = []

        # 第一轮：仅计算每个攻击步骤映射到的业务步骤（Top-K），避免过度泛化
        for idx, step in enumerate(attack_chain, start=1):
            if not isinstance(step, dict):
                attack_related_business.append([])
                continue

            desc = str(step.get("description", ""))
            target_asset = str(step.get("target_asset", ""))
            cur_tokens = self._tokenize_text(desc + " " + target_asset)

            # 1) 关联业务步骤：基于asset/action token重合
            scored_business: List[tuple] = []
            for bs_id, bs_asset, bs_action in business_assets:
                if bs_id <= 0:
                    continue
                bs_tokens = self._tokenize_text(bs_asset + " " + bs_action)
                overlap = len(cur_tokens.intersection(bs_tokens))
                if overlap >= 3:
                    scored_business.append((overlap, bs_id))

            scored_business.sort(key=lambda x: (-x[0], x[1]))
            related_business_ids = []
            for _, bs_id in scored_business:
                if bs_id not in related_business_ids:
                    related_business_ids.append(bs_id)
                if len(related_business_ids) >= 3:
                    break

            attack_related_business.append(sorted(related_business_ids))

        # 第二轮：推断攻击前置（融合已有前置、资产依赖、业务前置映射）
        for idx, step in enumerate(attack_chain, start=1):
            if not isinstance(step, dict):
                continue

            desc = str(step.get("description", ""))
            target_asset = str(step.get("target_asset", ""))
            cur_tokens = self._tokenize_text(desc + " " + target_asset)
            related_business_ids = attack_related_business[idx - 1] if idx - 1 < len(attack_related_business) else []

            prereq_ids: List[int] = []

            # 优先保留原有前置
            existing = step.get("prerequisite_step_ids", [])
            if not isinstance(existing, list):
                existing = [existing]
            for p in existing:
                p_int = self._safe_int(p)
                if p_int is not None and 1 <= p_int < idx and p_int not in prereq_ids:
                    prereq_ids.append(p_int)

            single = self._safe_int(step.get("prerequisite"))
            if single is not None and 1 <= single < idx and single not in prereq_ids:
                prereq_ids.append(single)

            # 资产依赖
            for pidx in range(1, idx):
                prev = attack_chain[pidx - 1]
                if not isinstance(prev, dict):
                    continue
                prev_asset_tokens = self._tokenize_text(prev.get("target_asset", ""))
                if len(cur_tokens.intersection(prev_asset_tokens)) >= 3 and pidx not in prereq_ids:
                    prereq_ids.append(pidx)

            # 业务前置映射到攻击前置
            for bs_id in related_business_ids:
                for bs_pre in business_prereq_map.get(bs_id, []):
                    candidates = []
                    for pidx in range(1, idx):
                        rel_prev = attack_related_business[pidx - 1] if pidx - 1 < len(attack_related_business) else []
                        if bs_pre in rel_prev:
                            candidates.append(pidx)
                    if candidates:
                        chosen = max(candidates)
                        if chosen not in prereq_ids:
                            prereq_ids.append(chosen)

            prereq_ids = sorted(prereq_ids)
            if len(prereq_ids) > 3:
                prereq_ids = prereq_ids[-3:]

            step["prerequisite_step_ids"] = prereq_ids
            step["related_business_step_ids"] = related_business_ids
            if prereq_ids:
                step["dependency_reason"] = "Depends on prior asset acquisition and cross-step authorization conditions."
            else:
                step["dependency_reason"] = "Initial or independently executable attack step."

    def _refine_attack_chain_with_business_chain(self, extracted_data: Dict[str, Any]) -> None:
        """优先用模型交叉重分析攻击链依赖；失败时回退到启发式规则。"""
        attack_chain = extracted_data.get("attack_chain", [])
        business_chain = extracted_data.get("business_chain", {})

        if not isinstance(attack_chain, list) or not attack_chain:
            return
        if not isinstance(business_chain, dict) or not business_chain.get("steps"):
            return

        refined = self._run_attack_chain_refiner(attack_chain, business_chain)
        refined_chain = refined.get("attack_chain", []) if isinstance(refined, dict) else []

        if isinstance(refined_chain, list) and refined_chain:
            normalized_refined: List[Dict[str, Any]] = []
            for idx, step in enumerate(refined_chain, start=1):
                step = step if isinstance(step, dict) else {}

                step_id = self._safe_int(step.get("step_id")) or idx

                prereq_raw = step.get("prerequisite_step_ids", [])
                if not isinstance(prereq_raw, list):
                    prereq_raw = [prereq_raw]
                prereq_ids: List[int] = []
                for p in prereq_raw:
                    p_int = self._safe_int(p)
                    if p_int is not None and 1 <= p_int and p_int != step_id and p_int not in prereq_ids:
                        prereq_ids.append(p_int)

                rel_raw = step.get("related_business_step_ids", [])
                if not isinstance(rel_raw, list):
                    rel_raw = [rel_raw]
                rel_ids: List[int] = []
                for r in rel_raw:
                    r_int = self._safe_int(r)
                    if r_int is not None and r_int > 0 and r_int not in rel_ids:
                        rel_ids.append(r_int)

                normalized_refined.append({
                    "step_number": step_id,
                    "victim_role": str(step.get("victim_role", "")).strip(),
                    "target_asset": str(step.get("target_asset", "")).strip(),
                    "technique": str(step.get("technique", "unknown")).strip() or "unknown",
                    "targeted_vulnerabilities": step.get("targeted_vulnerabilities", []),
                    "victim_info": step.get("victim_info", []),
                    "description": str(step.get("description", "")).strip(),
                    "step_id": step_id,
                    "prerequisite_step_ids": sorted(prereq_ids),
                    "related_business_step_ids": sorted(rel_ids),
                    "dependency_reason": str(step.get("dependency_reason", "")).strip()
                })

            extracted_data["attack_chain"] = normalized_refined
            return

        self._heuristic_refine_attack_chain_with_business_chain(extracted_data)

    def _attach_business_chain(
        self,
        extracted_data: Dict[str, Any],
        summarizer_obj: Dict[str, Any]
    ) -> None:
        """将业务链独立挂载到主输出，避免与攻击链混淆。"""
        if not isinstance(summarizer_obj, dict):
            return

        steps = summarizer_obj.get("steps", [])
        if not isinstance(steps, list):
            steps = []

        business_chain = {
            "chain_overview": summarizer_obj.get("chain_overview", ""),
            "business_chain_text": summarizer_obj.get("business_chain_text", ""),
            "key_actors": summarizer_obj.get("key_actors", []),
            "key_assets": summarizer_obj.get("key_assets", []),
            "critical_actions": summarizer_obj.get("critical_actions", []),
            "steps": []
        }

        for idx, step in enumerate(steps, start=1):
            step = step if isinstance(step, dict) else {}
            step_id = self._safe_int(step.get("step_id")) or idx

            prereq_raw = step.get("prerequisite_step_ids", [])
            if not isinstance(prereq_raw, list):
                prereq_raw = [prereq_raw]

            prereq_ids: List[int] = []
            for p in prereq_raw:
                p_int = self._safe_int(p)
                if p_int is not None and p_int not in prereq_ids:
                    prereq_ids.append(p_int)

            business_chain["steps"].append({
                "step_id": step_id,
                "prerequisite_step_ids": sorted(prereq_ids),
                "actor": str(step.get("actor", "")).strip(),
                "actor_security_awareness": self._normalize_awareness_level(step.get("actor_security_awareness")),
                "action": str(step.get("action", "")).strip(),
                "scene": str(step.get("scene", "")).strip(),
                "asset": str(step.get("asset", "")).strip(),
                "timestamp": str(step.get("timestamp", "")).strip()
            })

        extracted_data["business_chain"] = business_chain

    def run_workflow(
        self,
        case_id: str,
        case_text: str,
        extracted_data: Dict[str, Any],
        case_dir: Path
    ) -> Dict[str, Any]:
        """运行四阶段工作流，并保存每个中间结果。"""
        manifest = self._build_manifest_base(case_id, case_text)
        error_report = []

        rewriter_global = None
        rewriter_by_step = None
        parser_events = None
        identifier_obj = None
        summarizer_obj = None

        try:
            t0 = time.time()
            rewriter_global = self._run_rewriter_global(case_text)
            duration = time.time() - t0
            if rewriter_global is None:
                raise RuntimeError("rewriter_global failed")
            rewriter_global_file = case_dir / "rewriter_global.json"
            self.save_to_json(rewriter_global, str(rewriter_global_file))
            self._record_stage_result(
                manifest,
                "rewriter_global",
                "success",
                duration,
                rewriter_global_file
            )
        except Exception as e:
            err = f"rewriter_global: {e}"
            error_report.append(err)
            self._record_stage_result(manifest, "rewriter_global", "failed", 0, error=err)

        try:
            t0 = time.time()
            rewriter_by_step = self._run_rewriter_by_step(case_text, extracted_data)
            duration = time.time() - t0
            if rewriter_by_step is None:
                raise RuntimeError("rewriter_by_step failed")
            rewriter_by_step_file = case_dir / "rewriter_by_step.json"
            self.save_to_json(rewriter_by_step, str(rewriter_by_step_file))
            self._record_stage_result(
                manifest,
                "rewriter_by_step",
                "success",
                duration,
                rewriter_by_step_file
            )
        except Exception as e:
            err = f"rewriter_by_step: {e}"
            error_report.append(err)
            self._record_stage_result(manifest, "rewriter_by_step", "failed", 0, error=err)

        try:
            t0 = time.time()
            if rewriter_global is None or rewriter_by_step is None:
                raise RuntimeError("missing rewriter outputs")
            parser_events = self._run_parser(case_id, rewriter_global, rewriter_by_step)
            duration = time.time() - t0
            if parser_events is None:
                raise RuntimeError("parser failed")
            parser_events_file = case_dir / "parser_events.json"
            self.save_to_json(parser_events, str(parser_events_file))
            self._record_stage_result(
                manifest,
                "parser",
                "success",
                duration,
                parser_events_file
            )
        except Exception as e:
            err = f"parser: {e}"
            error_report.append(err)
            self._record_stage_result(manifest, "parser", "failed", 0, error=err)

        try:
            t0 = time.time()
            if parser_events is None:
                raise RuntimeError("missing parser output")
            identifier_obj = self._run_identifier(parser_events)
            duration = time.time() - t0
            if identifier_obj is None:
                raise RuntimeError("identifier failed")

            identifier_events = {
                "events": identifier_obj.get("events", [])
            }
            identifier_mapping_report = {
                "mapping_report": identifier_obj.get("mapping_report", {})
            }

            identifier_events_file = case_dir / "identifier_events_normalized.json"
            identifier_mapping_file = case_dir / "identifier_mapping_report.json"
            self.save_to_json(identifier_events, str(identifier_events_file))
            self.save_to_json(identifier_mapping_report, str(identifier_mapping_file))
            self._record_stage_result(
                manifest,
                "identifier",
                "success",
                duration,
                identifier_events_file
            )
            manifest["files"]["identifier_mapping_report"] = str(identifier_mapping_file)
        except Exception as e:
            err = f"identifier: {e}"
            error_report.append(err)
            self._record_stage_result(manifest, "identifier", "failed", 0, error=err)

        try:
            t0 = time.time()
            if identifier_obj is None:
                raise RuntimeError("missing identifier output")
            summarizer_obj = self._run_summarizer(identifier_obj)
            duration = time.time() - t0
            if summarizer_obj is None:
                raise RuntimeError("summarizer failed")

            summarizer_obj = self._normalize_summarizer_steps(summarizer_obj)

            summarizer_json_file = case_dir / "summarizer_business_chain.json"
            summarizer_txt_file = case_dir / "summarizer_business_chain.txt"
            self.save_to_json(summarizer_obj, str(summarizer_json_file))
            with open(summarizer_txt_file, "w", encoding="utf-8") as f:
                f.write(summarizer_obj.get("business_chain_text", ""))

            self._record_stage_result(
                manifest,
                "summarizer",
                "success",
                duration,
                summarizer_json_file
            )
            manifest["files"]["summarizer_text"] = str(summarizer_txt_file)
        except Exception as e:
            err = f"summarizer: {e}"
            error_report.append(err)
            self._record_stage_result(manifest, "summarizer", "failed", 0, error=err)

        manifest["workflow_status"] = "success" if not error_report else "partial_failed"

        if error_report:
            error_report_file = case_dir / "error_report.json"
            self.save_to_json({"errors": error_report}, str(error_report_file))
            manifest["files"]["error_report"] = str(error_report_file)

        manifest_path = self._save_manifest(manifest, case_dir)

        pipeline_summary = {
            "workflow_version": self.WORKFLOW_VERSION,
            "workflow_status": manifest["workflow_status"],
            "manifest_file": str(manifest_path),
            "generated_files": manifest.get("files", {}),
            "required_event_fields": self.WORKFLOW_EVENT_FIELDS
        }

        final_steps = summarizer_obj.get("steps", []) if isinstance(summarizer_obj, dict) else []
        map_model = config.scene_map_model
        if map_model is None:
            map_model = partial(self._call_json_stage, "scene_map", "Return the requested tile layout as JSON.")
        maps = case_scene_maps((step.get("scene") for step in final_steps if isinstance(step, dict)), map_model)

        return {
            "pipeline_summary": pipeline_summary,
            "manifest": manifest,
            "scene_maps": relative_map_paths(maps, case_dir),
            "final_steps": final_steps,
            "summarizer": summarizer_obj if isinstance(summarizer_obj, dict) else {}
        }

    def format_output(self, extracted_data: Dict[str, Any]) -> str:
        """
        格式化输出提取的信息

        Args:
            extracted_data: 提取的数据字典

        Returns:
            格式化的字符串
        """
        if not extracted_data:
            return "Extraction failed"

        output = []
        output.append("=" * 80)
        output.append("Social Engineering Attack Case Analysis Results")
        output.append("=" * 80)

        # 攻击链
        output.append("\n[Attack Chain Analysis]")
        output.append("-" * 80)
        for step in extracted_data.get("attack_chain", []):
            if not isinstance(step, dict):
                continue

            output.append(f"\nStep {step.get('step_number', 'unknown')}:")
            prereq_ids = step.get('prerequisite_step_ids', [])
            if isinstance(prereq_ids, list) and prereq_ids:
                output.append(f"  Prerequisite Steps: {', '.join(str(x) for x in prereq_ids)}")
            output.append(f"  Victim Role: {step.get('victim_role', 'not_specified')}")
            output.append(f"  Target Asset: {step.get('target_asset', 'not_mentioned')}")
            output.append(f"  Technique: {step.get('technique', 'not_mentioned')}")

            related_business = step.get('related_business_step_ids', [])
            if isinstance(related_business, list) and related_business:
                output.append(f"  Related Business Steps: {', '.join(str(x) for x in related_business)}")

            dependency_reason = step.get('dependency_reason', '')
            if isinstance(dependency_reason, str) and dependency_reason.strip():
                output.append(f"  Dependency Reason: {dependency_reason}")

            targeted_vulns = step.get('targeted_vulnerabilities', [])
            if isinstance(targeted_vulns, list):
                vuln_text = ', '.join(str(v) for v in targeted_vulns)
            else:
                vuln_text = str(targeted_vulns)
            output.append(f"  Targeted Vulnerabilities: {vuln_text}")
            output.append(f"  Description: {step.get('description', '')}")

            victim_info = step.get('victim_info', {})
            if isinstance(victim_info, dict) and any(victim_info.values()):
                output.append("  Victim Information:")
                for key, value in victim_info.items():
                    if value:
                        output.append(f"    - {key}: {value}")
            elif isinstance(victim_info, list) and victim_info:
                output.append("  Victim Information:")
                for item in victim_info:
                    output.append(f"    - {item}")
            elif isinstance(victim_info, str) and victim_info.strip():
                output.append("  Victim Information:")
                output.append(f"    - {victim_info}")

        # 业务链
        business_chain = extracted_data.get("business_chain", {})
        if isinstance(business_chain, dict) and business_chain.get("steps"):
            output.append("\n[Business Chain Analysis]")
            output.append("-" * 80)

            chain_overview = business_chain.get("chain_overview", "")
            if chain_overview:
                output.append(f"Overview: {chain_overview}")

            for step in business_chain.get("steps", []):
                if not isinstance(step, dict):
                    continue
                output.append(f"\nBusiness Step {step.get('step_id', 'unknown')}:")
                prereq = step.get("prerequisite_step_ids", [])
                if isinstance(prereq, list) and prereq:
                    output.append(f"  Prerequisites: {', '.join(str(x) for x in prereq)}")
                output.append(f"  Actor: {step.get('actor', '')}")
                output.append(f"  Actor Security Awareness: {step.get('actor_security_awareness', SecurityAwarenessLevel.MEDIUM.value)}")
                output.append(f"  Action: {step.get('action', '')}")
                output.append(f"  Scene: {step.get('scene', '')}")
                output.append(f"  Asset: {step.get('asset', '')}")
                output.append(f"  Timestamp: {step.get('timestamp', '')}")

        if self.ENABLE_VICTIM_PROFILE:
            # 受害者信息
            output.append("\n[Victim Detailed Information]")
            output.append("-" * 80)
            for idx, victim in enumerate(extracted_data.get("victims", []), 1):
                output.append(f"\nVictim {idx}:")
                output.append(f"  Name: {victim.get('name', 'unknown')}")
                output.append(f"  Role: {victim.get('role', 'unknown')}")
                output.append(f"  Organization: {victim.get('organization', 'unknown')}")
                output.append(
                    f"  Assets: {', '.join(victim.get('assets', [])) if isinstance(victim.get('assets'), list) else victim.get('assets', '')}")
                output.append(f"  Security Awareness: {victim.get('security_awareness', 'unknown')}")
                output.append(f"  Vulnerabilities: {', '.join(victim.get('vulnerabilities', []))}")
                output.append(f"  Trust Roles: {', '.join(victim.get('trust_roles', []))}")

                context = victim.get('context', {})
                if isinstance(context, dict) and any(context.values()):
                    output.append("  Context:")
                    for key, value in context.items():
                        if value:
                            output.append(f"    - {key}: {value}")
                elif isinstance(context, str) and context.strip():
                    output.append("  Context:")
                    output.append(f"    - {context}")

                # 添加额外信息输出
                additional_info = victim.get('victim_additional_info', {})
                if additional_info:
                    output.append("  Additional Information:")
                    related_individuals = additional_info.get('related_individuals', [])
                    if related_individuals:
                        output.append("    Related Individuals:")
                        for person in related_individuals:
                            output.append(f"      - {person.get('name', 'unknown')} ({person.get('role', 'unknown')})")
                            output.append(f"        Relationship: {person.get('relationship', 'not_specified')}")
                            output.append(f"        Relevance: {person.get('relevance', 'not_specified')}")

                    other_context = additional_info.get('other_context', '')
                    if other_context:
                        output.append(f"    Other Context: {other_context}")

        output.append("\n" + "=" * 80)
        return "\n".join(output)

    def save_to_json(self, extracted_data: Dict[str, Any], filename: str):
        """
        将提取的数据保存为JSON文件

        Args:
            extracted_data: 提取的数据
            filename: 输出文件名
        """
        # 确保目录存在
        Path(filename).parent.mkdir(parents=True, exist_ok=True)

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(extracted_data, f, ensure_ascii=False, indent=2)
        print(f"Data saved to: {filename}")

    def export_to_csv(self, extracted_data: Dict[str, Any], filename: str):
        """
        将提取的数据导出为CSV格式(扁平化结构)

        Args:
            extracted_data: 提取的数据
            filename: 输出文件名
        """
        import csv

        def to_csv_text(value: Any) -> str:
            if value is None:
                return ""
            if isinstance(value, list):
                return ", ".join(str(v) for v in value)
            if isinstance(value, dict):
                return json.dumps(value, ensure_ascii=False)
            return str(value)

        # 确保目录存在
        Path(filename).parent.mkdir(parents=True, exist_ok=True)

        # 导出攻击链
        attack_chain_file = filename.replace('.csv', '_attack_chain.csv')
        with open(attack_chain_file, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow([
                'step_number', 'prerequisite_step_ids', 'related_business_step_ids',
                'victim_role', 'target_asset', 'technique', 'targeted_vulnerabilities',
                'description', 'dependency_reason', 'victim_additional_info'
            ])

            for step in extracted_data.get('attack_chain', []):
                if not isinstance(step, dict):
                    continue

                targeted_vulns = step.get('targeted_vulnerabilities', [])
                writer.writerow([
                    step.get('step_number', ''),
                    to_csv_text(step.get('prerequisite_step_ids', [])),
                    to_csv_text(step.get('related_business_step_ids', [])),
                    step.get('victim_role', ''),
                    step.get('target_asset', ''),
                    step.get('technique', ''),
                    to_csv_text(targeted_vulns),
                    step.get('description', ''),
                    step.get('dependency_reason', ''),
                    to_csv_text(step.get('victim_info', {}))
                ])

        # 导出业务链
        business_chain_file = filename.replace('.csv', '_business_chain.csv')
        business_chain = extracted_data.get('business_chain', {})
        with open(business_chain_file, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow([
                'step_id', 'prerequisite_step_ids', 'actor', 'actor_security_awareness', 'action',
                'scene', 'asset', 'timestamp'
            ])

            steps = business_chain.get('steps', []) if isinstance(business_chain, dict) else []
            for step in steps:
                if not isinstance(step, dict):
                    continue
                writer.writerow([
                    step.get('step_id', ''),
                    to_csv_text(step.get('prerequisite_step_ids', [])),
                    step.get('actor', ''),
                    step.get('actor_security_awareness', SecurityAwarenessLevel.MEDIUM.value),
                    step.get('action', ''),
                    step.get('scene', ''),
                    step.get('asset', ''),
                    step.get('timestamp', '')
                ])

        victims_file = filename.replace('.csv', '_victims.csv')
        if self.ENABLE_VICTIM_PROFILE:
            # 导出受害者信息
            with open(victims_file, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.writer(f)
                writer.writerow([
                    'name', 'role', 'organization', 'assets', 'security_awareness',
                    'vulnerabilities', 'trust_roles', 'context', 'victim_additional_info'
                ])

                for victim in extracted_data.get('victims', []):
                    if not isinstance(victim, dict):
                        continue

                    # 处理assets字段,确保使用逗号分隔
                    assets_str = to_csv_text(victim.get('assets', []))

                    writer.writerow([
                        victim.get('name', ''),
                        victim.get('role', ''),
                        victim.get('organization', ''),
                        assets_str,
                        victim.get('security_awareness', ''),
                        to_csv_text(victim.get('vulnerabilities', [])),
                        to_csv_text(victim.get('trust_roles', [])),
                        to_csv_text(victim.get('context', {})),
                        to_csv_text(victim.get('victim_additional_info', {}))
                    ])

        print(f"Attack chain data saved to: {attack_chain_file}")
        print(f"Business chain data saved to: {business_chain_file}")
        if self.ENABLE_VICTIM_PROFILE:
            print(f"Victim data saved to: {victims_file}")
        else:
            print("Victim profile export skipped (business-chain-only mode).")

    def process_excel(self, excel_file: str, case_column: str = "案例详情"):
        """
        处理Excel文件,读取每一行案例并提取信息

        Args:
            excel_file: Excel文件路径
            case_column: 包含案例详情的列名
        """
        try:
            # 读取Excel文件
            df = pd.read_excel(excel_file)
            run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

            # 检查列是否存在
            if case_column not in df.columns:
                print(f"Error: Column '{case_column}' not found in Excel file.")
                print(f"Available columns: {', '.join(df.columns)}")
                return

            # 创建带时间戳的dataset目录，避免覆盖历史结果
            dataset_dir = Path(f"dataset_{run_timestamp}")
            dataset_dir.mkdir(exist_ok=True)

            # 统计处理结果
            total_cases = 0
            successful_cases = 0
            failed_cases = 0

            # 遍历每一行
            for idx, row in df.iterrows():
                total_cases += 1
                case_text = row[case_column]

                # 跳过空值
                if pd.isna(case_text) or str(case_text).strip() == "":
                    print(f"Skipping row {idx + 1}: empty case text")
                    failed_cases += 1
                    continue

                print(f"\n{'=' * 80}")
                print(f"Processing case {idx + 1}...")
                print(f"{'=' * 80}")

                # 创建案例目录
                case_dir = dataset_dir / f"case{idx + 1}"
                case_dir.mkdir(exist_ok=True)
                case_id = f"case{idx + 1}"

                # 提取信息(带重试机制)
                result = self.extract_info(str(case_text))

                if result:
                    # 执行四阶段工作流（统一走当前接口）
                    workflow_result = self.run_workflow(
                        case_id=case_id,
                        case_text=str(case_text),
                        extracted_data=result,
                        case_dir=case_dir
                    )

                    # 非破坏性扩展主输出
                    result["pipeline_summary"] = workflow_result.get("pipeline_summary", {})
                    self._normalize_attack_chain_steps(result)
                    self._attach_business_chain(result, workflow_result.get("summarizer", {}))
                    self._refine_attack_chain_with_business_chain(result)
                    result["scene_maps"] = workflow_result["scene_maps"]

                    # 打印格式化输出
                    print(self.format_output(result))

                    # 保存为JSON
                    json_file = case_dir / "case_analysis.json"
                    self.save_to_json(result, str(json_file))

                    # 导出为CSV
                    csv_file = case_dir / "case_analysis.csv"
                    self.export_to_csv(result, str(csv_file))

                    print(f"\nCase {idx + 1} processing completed successfully! Output: {case_dir}")
                    successful_cases += 1
                else:
                    print(f"Case {idx + 1} extraction failed after all retries")
                    failed_cases += 1

            # 打印统计结果
            print(f"\n{'=' * 80}")
            print(f"Processing Summary:")
            print(f"Total cases: {total_cases}")
            print(f"Successful: {successful_cases}")
            print(f"Failed: {failed_cases}")
            print(f"Success rate: {(successful_cases / total_cases * 100):.2f}%")
            print(f"{'=' * 80}")

        except Exception as e:
            print(f"Error processing Excel file: {str(e)}")
            traceback.print_exc()


# 使用示例
if __name__ == "__main__":
    # 配置API
    API_KEY = os.getenv("OPENAI_API_KEY", "")
    BASE_URL = os.getenv("OPENAI_BASE_URL", "")
    if not API_KEY:
        raise RuntimeError("Set OPENAI_API_KEY before running this extractor.")

    # 创建提取器 (最大重试3次)
    extractor = SocialEngineeringExtractor(API_KEY, BASE_URL, max_retries=3)

    # 处理Excel文件
    # 请将 'your_excel_file.xlsx' 替换为实际的Excel文件路径
    # 如果列名不是"案例详情",请在第二个参数中指定正确的列名
    excel_file_path = "case_dataset.xlsx"  # 替换为实际文件路径
    extractor.process_excel(excel_file_path, case_column="案例详情")
