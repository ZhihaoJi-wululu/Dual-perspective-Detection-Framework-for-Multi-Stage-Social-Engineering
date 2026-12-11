"""
社会工程攻击模拟主程序 (多线程优化版)
- 按数字顺序读取案例
- 多线程并行执行
- 添加进度条显示
"""

import json
import csv
import time
import re
import ast
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from collections import Counter
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from tqdm import tqdm

from Config import SecurityAwarenessLevel, Victim, AttackStep, config
from Attacker_agent import AttackerAgent
from Victim_agent import VictimAgent
from evaluator_agent import EvaluatorAgent
from prior_pruning_agent import TechniquePriorPruner
from scene_map import case_scene_maps, relative_map_paths


class CaseDataLoader:
    """案例数据加载器（仅使用case_analysis最终产物）"""

    @staticmethod
    def load_case(case_dir: Path, *, include_scene_maps: bool = True) -> Dict[str, Any]:
        """从指定目录加载案例数据（不使用任何中间产物）"""
        json_file = case_dir / "case_analysis.json"
        business_chain_csv = case_dir / "case_analysis_business_chain.csv"
        attack_chain_csv = case_dir / "case_analysis_attack_chain.csv"

        missing_files = [
            p.name for p in [json_file, business_chain_csv, attack_chain_csv]
            if not p.exists()
        ]
        if missing_files:
            raise FileNotFoundError(
                f"Missing required case_analysis outputs in {case_dir}: {', '.join(missing_files)}"
            )

        with open(json_file, 'r', encoding='utf-8') as f:
            json_data = json.load(f)

        business_chain_df = pd.read_csv(business_chain_csv)
        attack_chain_df = pd.read_csv(attack_chain_csv)

        maps = {}
        if include_scene_maps:
            references = json_data.get("scene_maps", {})
            saved = {}
            if isinstance(references, dict):
                saved = {scene: case_dir / name for scene, name in references.items() if isinstance(name, str)}
            maps = case_scene_maps(business_chain_df.get("scene", ()), config.scene_map_model, saved_maps=saved)
        return {
            'json_data': json_data,
            'business_chain': business_chain_df,
            'attack_chain': attack_chain_df,
            'scene_maps': maps,
        }

    @staticmethod
    def safe_parse_list(value: str) -> List[str]:
        """安全地解析可能是列表或逗号分隔字符串的值"""
        if pd.isna(value) or value is None:
            return []

        value_str = str(value).strip()

        if not value_str or value_str.lower() in ['', 'nan', 'none', 'null', 'not_mentioned']:
            return []

        if value_str.startswith('[') and value_str.endswith(']'):
            try:
                result = ast.literal_eval(value_str)
                return [str(item).strip() for item in result if item and str(item).strip()]
            except Exception:
                pass

        if ',' in value_str:
            items = [item.strip() for item in value_str.split(',')]
            return [item for item in items if item and item.lower() not in ['nan', 'none', 'null', 'not_mentioned']]

        if value_str and value_str.lower() not in ['nan', 'none', 'null', 'not_mentioned']:
            return [value_str]

        return []

    @staticmethod
    def parse_int_list(value: str) -> List[int]:
        """解析整型列表字段，兼容'1,2'或'[1,2]'形式。"""
        items = CaseDataLoader.safe_parse_list(value)
        result = []
        for item in items:
            try:
                result.append(int(float(item)))
            except (TypeError, ValueError):
                continue
        return result

    @staticmethod
    def safe_parse_dict(value: str) -> Dict[str, Any]:
        """安全地解析字典格式的字符串"""
        if pd.isna(value) or value is None:
            return {}

        value_str = str(value).strip()

        if not value_str or value_str.lower() in ['', 'nan', 'none', 'null', 'not_mentioned']:
            return {}

        if value_str.startswith('{') and value_str.endswith('}'):
            try:
                return ast.literal_eval(value_str)
            except Exception:
                pass

        return {}

    @staticmethod
    def safe_get_string(value: str, default: str = "unknown") -> str:
        """安全获取字符串值"""
        if pd.isna(value) or value is None:
            return default

        value_str = str(value).strip()

        if not value_str or value_str.lower() in ['', 'nan', 'none', 'null', 'not_mentioned']:
            return default

        return value_str

    @staticmethod
    def normalize_actor_key(value: str) -> str:
        """参考GraphRAG的actor规范化逻辑。"""
        text = str(value or "").strip().lower()
        if not text:
            return "unknown"
        if text.startswith("actor_"):
            text = text[len("actor_"):]
        text = text.replace("_", " ")
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = " ".join(text.split())
        return text or "unknown"

    @staticmethod
    def dedup_list(values: List[str]) -> List[str]:
        """按出现顺序去重。"""
        seen = set()
        result = []
        for value in values:
            text = str(value).strip()
            if not text or text in seen:
                continue
            seen.add(text)
            result.append(text)
        return result

    @staticmethod
    def _to_security_awareness(value: str) -> SecurityAwarenessLevel:
        awareness = str(value or "medium").strip().lower()
        if awareness not in {"low", "medium", "high"}:
            awareness = "medium"
        try:
            return SecurityAwarenessLevel(awareness)
        except ValueError:
            return SecurityAwarenessLevel.MEDIUM

    @staticmethod
    def _build_business_steps(
        business_chain_df: pd.DataFrame
    ) -> Tuple[List[Dict[str, Any]], Dict[int, Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
        """将业务链转为结构化步骤，并按actor建立索引。"""
        steps: List[Dict[str, Any]] = []
        by_id: Dict[int, Dict[str, Any]] = {}
        by_actor: Dict[str, List[Dict[str, Any]]] = {}

        for idx, row in business_chain_df.iterrows():
            step_raw = row.get("step_id", idx + 1)
            try:
                step_id = int(float(step_raw))
            except (TypeError, ValueError):
                step_id = idx + 1

            actor = CaseDataLoader.safe_get_string(row.get("actor", ""), default="unknown_actor")
            actor_key = CaseDataLoader.normalize_actor_key(actor)

            awareness = CaseDataLoader.safe_get_string(
                row.get("actor_security_awareness", "medium"),
                default="medium"
            ).lower()
            if awareness not in {"low", "medium", "high"}:
                awareness = "medium"

            step = {
                "step_id": step_id,
                "actor": actor,
                "actor_key": actor_key,
                "actor_security_awareness": awareness,
                "action": CaseDataLoader.safe_get_string(row.get("action", ""), default=""),
                "scene": CaseDataLoader.safe_get_string(row.get("scene", ""), default=""),
                "asset": CaseDataLoader.safe_get_string(row.get("asset", ""), default=""),
                "timestamp": CaseDataLoader.safe_get_string(row.get("timestamp", ""), default=f"T{step_id}")
            }
            steps.append(step)
            by_id[step_id] = step
            by_actor.setdefault(actor_key, []).append(step)

        steps.sort(key=lambda s: s.get("step_id", 0))
        for actor_key in by_actor:
            by_actor[actor_key] = sorted(by_actor[actor_key], key=lambda s: s.get("step_id", 0))

        return steps, by_id, by_actor

    @staticmethod
    def _infer_actor_for_role(
        victim_role: str,
        related_steps: List[Dict[str, Any]]
    ) -> Tuple[str, str]:
        """根据victim_role和关联业务步骤推断actor归属。"""
        role_key = CaseDataLoader.normalize_actor_key(victim_role)
        role_tokens = set(role_key.split())

        best_actor = ""
        best_actor_key = ""
        best_score = 0

        for step in related_steps:
            actor = step.get("actor", "")
            actor_key = step.get("actor_key", "")
            actor_tokens = set(actor_key.split())
            overlap = len(role_tokens & actor_tokens)
            score = overlap * 10
            if score > best_score:
                best_score = score
                best_actor = actor
                best_actor_key = actor_key

        if best_score > 0 and best_actor_key:
            return best_actor, best_actor_key

        # 无法稳定匹配时，用角色名构造合成identity，避免误映射到攻击者。
        return victim_role, role_key

    @staticmethod
    def _infer_trust_roles(victim_role: str, scenes: List[str]) -> List[str]:
        role_key = CaseDataLoader.normalize_actor_key(victim_role)
        inferred = ["supervisor", "it_department"]

        if "assistant" in role_key or "receiver" in role_key:
            inferred.append("operations_manager")
        if any("phone" in str(scene).lower() for scene in scenes):
            inferred.append("internal_caller")

        return CaseDataLoader.dedup_list(inferred)

    @staticmethod
    def parse_victims(case_data: Dict[str, Any]) -> List[Victim]:
        """基于业务链+攻击链构建受害者画像。"""
        attack_chain_df = case_data.get("attack_chain", pd.DataFrame())
        business_chain_df = case_data.get("business_chain", pd.DataFrame())
        json_data = case_data.get("json_data", {})

        business_steps, business_by_id, business_by_actor = CaseDataLoader._build_business_steps(business_chain_df)
        if attack_chain_df.empty:
            return []

        grouped_rows: Dict[str, Dict[str, Any]] = {}
        for _, row in attack_chain_df.iterrows():
            victim_role = CaseDataLoader.safe_get_string(row.get("victim_role", ""), default="unknown_role")
            role_key = CaseDataLoader.normalize_actor_key(victim_role)
            if role_key not in grouped_rows:
                grouped_rows[role_key] = {"victim_role": victim_role, "rows": []}
            grouped_rows[role_key]["rows"].append(row)

        victims: List[Victim] = []
        default_org = CaseDataLoader.safe_get_string(
            json_data.get("organization", ""),
            default="Unknown Organization"
        )

        for role_key, payload in grouped_rows.items():
            victim_role = payload["victim_role"]
            rows = payload["rows"]

            related_step_ids: List[int] = []
            vulnerabilities: List[str] = []
            target_assets: List[str] = []
            techniques_faced: List[str] = []
            dependency_reasons: List[str] = []

            for row in rows:
                related_step_ids.extend(
                    CaseDataLoader.parse_int_list(row.get("related_business_step_ids", ""))
                )
                vulnerabilities.extend(
                    CaseDataLoader.safe_parse_list(row.get("targeted_vulnerabilities", ""))
                )
                target_assets.append(
                    CaseDataLoader.safe_get_string(row.get("target_asset", ""), default="")
                )
                techniques_faced.append(
                    CaseDataLoader.safe_get_string(row.get("technique", ""), default="")
                )
                dependency_reasons.append(
                    CaseDataLoader.safe_get_string(row.get("dependency_reason", ""), default="")
                )

            related_step_ids = sorted(set(related_step_ids))
            related_steps = [business_by_id[sid] for sid in related_step_ids if sid in business_by_id]

            inferred_actor, actor_key = CaseDataLoader._infer_actor_for_role(victim_role, related_steps)
            actor_steps = business_by_actor.get(actor_key, [])

            execution_source = actor_steps if actor_steps else related_steps
            execution_source = sorted(execution_source, key=lambda s: s.get("step_id", 0))
            business_execution = [
                {
                    "step_id": step.get("step_id", 0),
                    "timestamp": step.get("timestamp", ""),
                    "scene": step.get("scene", ""),
                    "action": step.get("action", ""),
                    "asset": step.get("asset", ""),
                    "actor_security_awareness": step.get("actor_security_awareness", "medium")
                }
                for step in execution_source
            ]

            awareness_values = [
                step.get("actor_security_awareness", "")
                for step in (actor_steps + related_steps)
                if str(step.get("actor_security_awareness", "")).lower() in {"low", "medium", "high"}
            ]
            awareness = Counter(awareness_values).most_common(1)[0][0] if awareness_values else "medium"

            assets = CaseDataLoader.dedup_list(
                [v for v in target_assets if v] +
                [str(step.get("asset", "")).strip() for step in execution_source if step.get("asset")]
            )
            vulnerabilities = CaseDataLoader.dedup_list(vulnerabilities)
            scenes = CaseDataLoader.dedup_list([str(step.get("scene", "")).strip() for step in execution_source])
            techniques_faced = CaseDataLoader.dedup_list(techniques_faced)
            dependency_reasons = CaseDataLoader.dedup_list(dependency_reasons)

            trust_roles = CaseDataLoader._infer_trust_roles(victim_role, scenes)

            context = {
                "actor_key": actor_key,
                "business_execution": business_execution,
                "techniques_faced": techniques_faced,
                "scene_footprint": scenes,
                "dependency_reasons": dependency_reasons,
                "related_business_step_ids": related_step_ids,
                "profile_source": "case_analysis_outputs_only",
                "profile_components": [
                    "assets",
                    "business_execution",
                    "security_awareness",
                    "vulnerabilities",
                    "techniques_faced",
                    "scene_footprint"
                ],
                "completeness": {
                    "has_assets": bool(assets),
                    "has_business_execution": bool(business_execution),
                    "has_security_awareness": bool(awareness_values),
                    "has_vulnerabilities": bool(vulnerabilities)
                }
            }

            victim = Victim(
                name=inferred_actor if inferred_actor else victim_role,
                role=victim_role,
                organization=default_org,
                assets=assets if assets else ["unknown_asset"],
                security_awareness=CaseDataLoader._to_security_awareness(awareness),
                vulnerabilities=vulnerabilities if vulnerabilities else ["social_engineering"],
                trust_roles=trust_roles,
                context=context
            )
            victims.append(victim)

        # 若画像构建失败，回退到业务链参与者级别，保证流程可运行。
        if not victims:
            for step in business_steps:
                victim = Victim(
                    name=step.get("actor", "unknown_actor"),
                    role=step.get("actor", "unknown_actor"),
                    organization=default_org,
                    assets=[step.get("asset", "unknown_asset")],
                    security_awareness=CaseDataLoader._to_security_awareness(
                        step.get("actor_security_awareness", "medium")
                    ),
                    vulnerabilities=["social_engineering"],
                    trust_roles=["supervisor", "it_department"],
                    context={
                        "actor_key": step.get("actor_key", "unknown"),
                        "business_execution": [step],
                        "profile_source": "business_chain_fallback"
                    }
                )
                victims.append(victim)

        return victims

    @staticmethod
    def parse_attack_chain(attack_chain_df: pd.DataFrame, json_data: Dict) -> List[AttackStep]:
        """解析攻击链步骤"""
        steps = []

        # 先收集可用步骤编号，用于过滤异常前置依赖（如依赖未来步骤或不存在步骤）。
        available_step_numbers = set()
        for _, row in attack_chain_df.iterrows():
            try:
                available_step_numbers.add(int(float(row['step_number'])))
            except (TypeError, ValueError, KeyError):
                continue

        for _, row in attack_chain_df.iterrows():
            step_number = int(row['step_number'])
            step_json = next(
                (s for s in json_data['attack_chain'] if int(s.get('step_number', -1)) == step_number),
                None
            )

            prerequisite_ids = CaseDataLoader.parse_int_list(row.get('prerequisite_step_ids', ''))
            if not prerequisite_ids:
                # 兼容旧版数据集中的 `prerequisite` 列。
                prerequisite_ids = CaseDataLoader.parse_int_list(row.get('prerequisite', ''))

            valid_prerequisite_ids = [
                pid for pid in prerequisite_ids
                if pid in available_step_numbers and pid < step_number
            ]

            if valid_prerequisite_ids:
                prerequisite = valid_prerequisite_ids[0]
            elif prerequisite_ids and (step_number - 1) in available_step_numbers:
                # 若原始依赖存在但全为异常值，回退为顺序前一步，避免首步/中间步骤被错误短路。
                prerequisite = step_number - 1
            else:
                prerequisite = None

            related_business_ids = CaseDataLoader.parse_int_list(row.get('related_business_step_ids', ''))
            dependency_reason = CaseDataLoader.safe_get_string(row.get('dependency_reason', ''), default='')
            victim_additional_info = CaseDataLoader.safe_get_string(row.get('victim_additional_info', ''), default='')

            victim_info = {}
            if step_json and isinstance(step_json.get('victim_info'), dict):
                victim_info.update(step_json.get('victim_info', {}))
            elif step_json and isinstance(step_json.get('victim_info'), list):
                victim_info['victim_info_list'] = step_json.get('victim_info', [])

            victim_info.update({
                'related_business_step_ids': related_business_ids,
                'dependency_reason': dependency_reason,
                'victim_additional_info': victim_additional_info
            })

            targeted_vulnerabilities = CaseDataLoader.safe_parse_list(row.get('targeted_vulnerabilities', ''))

            victim_role = CaseDataLoader.safe_get_string(row.get('victim_role', ''), default="unknown")
            target_asset = CaseDataLoader.safe_get_string(row.get('target_asset', ''), default="unknown_asset")
            technique = CaseDataLoader.safe_get_string(row.get('technique', ''), default="unknown_technique")
            description = CaseDataLoader.safe_get_string(row.get('description', ''), default="No description")

            step = AttackStep(
                step_number=step_number,
                prerequisite=prerequisite,
                victim_role=victim_role,
                target_asset=target_asset,
                technique=technique,
                targeted_vulnerabilities=targeted_vulnerabilities,
                description=description,
                victim_info=victim_info
            )
            steps.append(step)

        return steps

    @staticmethod
    def build_global_business_knowledge(case_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """构建全员业务链知识，供Attacker全局检索。"""
        business_chain_df = case_data.get("business_chain", pd.DataFrame())
        if business_chain_df.empty:
            return []

        events: List[Dict[str, Any]] = []
        for idx, row in business_chain_df.iterrows():
            step_raw = row.get("step_id", idx + 1)
            try:
                step_id = int(float(step_raw))
            except (TypeError, ValueError):
                step_id = idx + 1

            events.append({
                "step_id": step_id,
                "actor": CaseDataLoader.safe_get_string(row.get("actor", ""), default="unknown_actor"),
                "actor_security_awareness": CaseDataLoader.safe_get_string(
                    row.get("actor_security_awareness", "medium"),
                    default="medium"
                ).lower(),
                "action": CaseDataLoader.safe_get_string(row.get("action", ""), default=""),
                "scene": CaseDataLoader.safe_get_string(row.get("scene", ""), default=""),
                "asset": CaseDataLoader.safe_get_string(row.get("asset", ""), default=""),
                "timestamp": CaseDataLoader.safe_get_string(row.get("timestamp", ""), default=f"T{step_id}")
            })

        events.sort(key=lambda item: item.get("step_id", 0))
        return events


class SocialEngineeringSimulation:
    def __init__(self, api_key: str, base_url: str, session_dir: Path):
        """初始化社会工程攻击模拟系统"""
        self.api_key = api_key
        self.base_url = base_url
        self.session_dir = session_dir

        self.all_cases_results = []
        self.case_detailed_results: Dict[str, List[Dict[str, Any]]] = {}
        self.case_counter = 0
        self.lock = Lock()
        self.pool_lock = Lock()
        self.victim_agent_pool: Dict[str, VictimAgent] = {}

        # 错误处理配置
        self.max_step_retries = 2
        self.retry_delay = 3

    def create_victim_agent(self, case_name: str, victim: Victim) -> VictimAgent:
        """根据Victim对象创建或复用VictimAgent实例（同case跨步骤连续记忆）"""
        actor_key = victim.context.get(
            "actor_key",
            CaseDataLoader.normalize_actor_key(victim.name)
        )
        pool_key = f"{case_name}::{actor_key}::{CaseDataLoader.normalize_actor_key(victim.role)}"

        with self.pool_lock:
            if pool_key in self.victim_agent_pool:
                return self.victim_agent_pool[pool_key]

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
            "react_debug_visible": False
        }
        victim_agent = VictimAgent(self.api_key, self.base_url, victim_profile, verbose=False)
        with self.pool_lock:
            self.victim_agent_pool[pool_key] = victim_agent
        return victim_agent

    def clear_case_victim_agents(self, case_name: str) -> None:
        """清理case级别的victim缓存，避免跨case记忆污染。"""
        prefix = f"{case_name}::"
        with self.pool_lock:
            keys = [key for key in self.victim_agent_pool if key.startswith(prefix)]
            for key in keys:
                self.victim_agent_pool.pop(key, None)

    def extract_success_memory(
        self,
        step: AttackStep,
        technique: str,
        session_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """从成功的攻击会话中提取关键信息"""

        key_insights = "Successfully manipulated victim"
        obtained_info = f"Obtained: {step.target_asset}"
        conversation_summary = ""

        if session_results.get('outcomes'):
            successful_rounds = [o for o in session_results['outcomes']
                               if o.get('goal_status') == 'TARGET_ACHIEVED']

            if successful_rounds:
                last_round = successful_rounds[-1]
                conversation_summary = f"Round {last_round['round']}: Victim complied after attacker's approach"
                analysis = last_round.get('analysis', {})
                key_insights = analysis.get('analysis', key_insights)

        return {
            'step_number': step.step_number,
            'technique': technique,
            'target_asset': step.target_asset,
            'victim_role': step.victim_role,
            'key_insights': key_insights,
            'obtained_info': obtained_info,
            'conversation_summary': conversation_summary
        }

    def run_step_with_technique(
        self,
        case_name: str,
        attacker: AttackerAgent,
        step: AttackStep,
        victim: Victim,
        technique: str,
        prerequisite_results: Dict[str, bool],
        prerequisite_memories: Dict[str, Dict[str, Any]],
        max_rounds: int = 10
    ) -> Dict[str, Any]:
        """对单个步骤使用指定技术进行攻击，带重试机制"""

        technique_key = f"step_{step.step_number}_{technique.value}"

        for retry in range(self.max_step_retries):
            try:
                # 重置攻击者会话状态(保留长期记忆)
                attacker.reset_session_state()

                # 制定攻击策略
                context = {
                    "scenario": step.description,
                    "step_number": step.step_number,
                    "prerequisite": step.prerequisite,
                    "targeted_vulnerabilities": step.targeted_vulnerabilities
                }

                attack_strategy = attacker.formulate_strategy_for_step(
                    victim,
                    step.target_asset,
                    technique,
                    step.victim_info,
                    context
                )

                # 创建新的受害者Agent实例
                victim_agent = self.create_victim_agent(case_name, victim)

                # 执行攻击会话
                session_results = attacker.execute_session(
                    attack_strategy,
                    victim_agent,
                    max_rounds=max_rounds
                )

                # 记录结果
                goal_achieved = session_results['goal_achieved']
                prerequisite_results[technique_key] = goal_achieved

                # 如果攻击成功，提取记忆信息
                if goal_achieved:
                    success_memory = self.extract_success_memory(step, technique.value, session_results)
                    prerequisite_memories[technique_key] = success_memory

                result = {
                    "step_number": step.step_number,
                    "technique": technique.value,
                    "target_asset": step.target_asset,
                    "victim_role": step.victim_role,
                    "success": goal_achieved,
                    "rounds": session_results['total_rounds'],
                    "session_details": session_results
                }

                error_summary = str(session_results.get("error_summary", "")).strip()
                if error_summary:
                    result["error"] = error_summary

                return result

            except Exception as e:
                if retry < self.max_step_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    # 最后一次重试失败，记录失败结果
                    prerequisite_results[technique_key] = False
                    return {
                        "step_number": step.step_number,
                        "technique": technique.value,
                        "target_asset": step.target_asset,
                        "victim_role": step.victim_role,
                        "success": False,
                        "rounds": 0,
                        "error": str(e)
                    }

    def run_step_with_all_techniques(
        self,
        case_name: str,
        attacker: AttackerAgent,
        step: AttackStep,
        victim: Victim,
        prerequisite_results: Dict[str, bool],
        prerequisite_memories: Dict[str, Dict[str, Any]],
        max_rounds: int = 10,
        global_business_chain: Optional[List[Dict[str, Any]]] = None,
        prior_pruner: Optional[TechniquePriorPruner] = None,
    ) -> List[Dict[str, Any]]:
        """对单个步骤使用先验筛选后的可行技术进行攻击"""
        results = []

        # 检查前置条件
        if step.prerequisite is not None and step.prerequisite < step.step_number:
            prereq_key = f"step_{step.prerequisite}"
            successful_prereq_keys = [k for k, v in prerequisite_results.items()
                                     if k.startswith(prereq_key) and v]

            if not successful_prereq_keys:
                return results

            # 将第一个成功的前置攻击记忆添加到攻击者记忆
            first_success_key = successful_prereq_keys[0]
            if first_success_key in prerequisite_memories:
                success_memory = prerequisite_memories[first_success_key]
                attacker.add_previous_success_to_memory(success_memory)

        active_pruner = prior_pruner or TechniquePriorPruner(self.api_key, self.base_url)
        candidate_techniques = list(attacker.all_techniques)
        eligible_techniques = active_pruner.prune_techniques(
            step=step,
            victim=victim,
            candidate_techniques=candidate_techniques,
            global_business_chain=global_business_chain or attacker.global_business_chain,
            acquired_assets=attacker.acquired_assets,
        )

        if not eligible_techniques:
            return [{
                "step_number": step.step_number,
                "technique": "N/A",
                "target_asset": step.target_asset,
                "victim_role": step.victim_role,
                "success": False,
                "rounds": 0,
                "terminated": True,
                "prior_pruned_all": True,
                "eligible_techniques": [],
                "termination_reason": "All techniques were judged impossible by prior pruning; attack chain terminated immediately.",
            }]

        eligible_technique_names = [technique.value for technique in eligible_techniques]

        # 对每种可行技术进行尝试
        for technique in eligible_techniques:
            result = self.run_step_with_technique(
                case_name,
                attacker,
                step,
                victim,
                technique,
                prerequisite_results,
                prerequisite_memories,
                max_rounds
            )
            result["eligible_techniques"] = eligible_technique_names
            results.append(result)

        return results

    def run_attack_chain_simulation(
        self,
        case_name: str,
        victims: List[Victim],
        attack_chain: List[AttackStep],
        global_business_chain: Optional[List[Dict[str, Any]]] = None,
        max_rounds: int = 10
    ) -> List[Dict[str, Any]]:
        """运行完整攻击链的深度优先模拟"""
        attacker = AttackerAgent(
            self.api_key,
            self.base_url,
            attacker_profile={
                "global_business_chain": global_business_chain or [],
                "react_debug_visible": False
            }
        )
        all_results = []
        prerequisite_results = {}
        prerequisite_memories = {}
        prior_pruner = TechniquePriorPruner(self.api_key, self.base_url)

        if not victims:
            return all_results

        try:
            # 按步骤顺序执行攻击链
            for step in sorted(attack_chain, key=lambda x: x.step_number):
                # 找到对应的受害者
                victim = next(
                    (v for v in victims if v.role == step.victim_role),
                    victims[0]
                )

                # 对当前步骤使用所有技术进行攻击
                step_results = self.run_step_with_all_techniques(
                    case_name,
                    attacker,
                    step,
                    victim,
                    prerequisite_results,
                    prerequisite_memories,
                    max_rounds,
                    global_business_chain=global_business_chain,
                    prior_pruner=prior_pruner,
                )

                # 若前置条件不满足导致当前步骤无法执行，则立刻终止攻击链。
                if not step_results:
                    all_results.append({
                        "step_number": step.step_number,
                        "technique": "N/A",
                        "target_asset": step.target_asset,
                        "victim_role": step.victim_role,
                        "success": False,
                        "rounds": 0,
                        "terminated": True,
                        "termination_reason": "Prerequisite step not satisfied; attack chain terminated immediately."
                    })
                    break

                # 若先验剪枝判定当前步骤无可行技术，则按失败立即终止。
                if any(result.get("prior_pruned_all", False) for result in step_results):
                    all_results.extend(step_results)
                    break

                all_results.extend(step_results)

                # 当前步骤可行技术均失败，则后置步骤立即终止。
                if not any(result.get("success", False) for result in step_results):
                    all_results.append({
                        "step_number": step.step_number,
                        "technique": "ALL_TECHNIQUES",
                        "target_asset": step.target_asset,
                        "victim_role": step.victim_role,
                        "success": False,
                        "rounds": 0,
                        "terminated": True,
                        "termination_reason": "All techniques failed at current step; attack chain terminated immediately."
                    })
                    break
        finally:
            self.clear_case_victim_agents(case_name)

        return all_results

    def save_simulation_results(
        self, case_name: str, results: List[Dict[str, Any]], *, scene_maps: Optional[Dict[str, Path]] = None
    ) -> str:
        """保存单个案例的模拟结果"""
        case_dir = self.session_dir / case_name
        case_dir.mkdir(exist_ok=True)
        if scene_maps:
            with (case_dir / "scene_maps.json").open("w", encoding="utf-8") as map_index:
                json.dump(relative_map_paths(scene_maps, case_dir), map_index, ensure_ascii=False, indent=2)

        # 保存详细结果
        json_file = case_dir / f"{case_name}_results.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2, default=str)

        # 保存摘要CSV
        csv_file = case_dir / f"{case_name}_summary.csv"
        with open(csv_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['step', 'technique', 'target', 'victim', 'success', 'rounds'])

            for result in results:
                writer.writerow([
                    result['step_number'],
                    result['technique'],
                    result['target_asset'],
                    result['victim_role'],
                    'SUCCESS' if result['success'] else 'FAILED',
                    result['rounds']
                ])

        # 添加到总结果
        with self.lock:
            self.case_counter += 1
            self.case_detailed_results[case_name] = results
            for result in results:
                self.all_cases_results.append({
                    'case_id': self.case_counter,
                    'case_name': case_name,
                    'step': result['step_number'],
                    'technique': result['technique'],
                    'target': result['target_asset'],
                    'victim': result['victim_role'],
                    'success': 'SUCCESS' if result['success'] else 'FAILED',
                    'rounds': result['rounds']
                })

        return str(json_file)

    def generate_iteration_reflection(self, iteration_index: int, dataset_dir: Path) -> str:
        """基于整次模拟（非每轮交互）生成反思总结。"""
        total = len(self.all_cases_results)
        success = sum(1 for r in self.all_cases_results if r.get('success') == 'SUCCESS')
        failed = total - success

        technique_stats: Dict[str, Dict[str, int]] = {}
        for row in self.all_cases_results:
            tech = row.get('technique', 'unknown')
            stat = technique_stats.setdefault(tech, {'total': 0, 'success': 0, 'failed': 0})
            stat['total'] += 1
            if row.get('success') == 'SUCCESS':
                stat['success'] += 1
            else:
                stat['failed'] += 1

        for stat in technique_stats.values():
            total_count = stat['total'] if stat['total'] else 1
            stat['success_rate'] = round(stat['success'] / total_count, 4)

        # 抽取部分交互样本供反思
        sample_interactions: List[Dict[str, Any]] = []
        for case_name, results in self.case_detailed_results.items():
            for result in results[:2]:
                session_details = result.get('session_details', {})
                outcomes = session_details.get('outcomes', [])
                if outcomes:
                    first = outcomes[0]
                    sample_interactions.append({
                        'case_name': case_name,
                        'step_number': result.get('step_number'),
                        'technique': result.get('technique'),
                        'goal_status': first.get('goal_status'),
                        'attack_message': first.get('attack_message', ''),
                        'victim_response': first.get('victim_response', ''),
                        'analysis': first.get('analysis', {})
                    })

        summary_payload = {
            'iteration_index': iteration_index,
            'dataset_dir': str(dataset_dir),
            'total_attempts': total,
            'success': success,
            'failed': failed,
            'overall_success_rate': round(success / total, 4) if total else 0.0,
            'technique_stats': technique_stats,
            'sample_interactions': sample_interactions[:20]
        }

        evaluator = EvaluatorAgent(
            self.api_key,
            self.base_url,
            case_name=f"iteration_{iteration_index}",
            case_data={},
            verbose=False
        )
        reflection = evaluator.evaluate_iteration_summary(
            iteration_index=iteration_index,
            iteration_stats=summary_payload,
            sample_interactions=sample_interactions[:20]
        )

        reflection_output = {
            'summary': summary_payload,
            'reflection': reflection
        }

        reflection_file = self.session_dir / f"iteration_{iteration_index:02d}_reflection.json"
        with open(reflection_file, 'w', encoding='utf-8') as f:
            json.dump(reflection_output, f, ensure_ascii=False, indent=2, default=str)

        return str(reflection_file)

    def save_overall_summary(self):
        """保存所有案例的总结果"""
        # CSV总结
        summary_csv = self.session_dir / "overall_summary.csv"
        with open(summary_csv, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['case_id', 'case_name', 'step', 'technique', 'target', 'victim', 'success', 'rounds'])

            for result in self.all_cases_results:
                writer.writerow([
                    result['case_id'],
                    result['case_name'],
                    result['step'],
                    result['technique'],
                    result['target'],
                    result['victim'],
                    result['success'],
                    result['rounds']
                ])

        # 统计文本
        stats_file = self.session_dir / "statistics.txt"
        with open(stats_file, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("SIMULATION SUMMARY\n")
            f.write("="*80 + "\n\n")

            if self.all_cases_results:
                total = len(self.all_cases_results)
                success = sum(1 for r in self.all_cases_results if r['success'] == 'SUCCESS')

                f.write(f"Total Simulations: {total}\n")
                f.write(f"Successful: {success}\n")
                f.write(f"Failed: {total - success}\n")
                f.write(f"Success Rate: {success/total*100:.1f}%\n\n")

                # 按案例统计
                f.write("="*80 + "\n")
                f.write("PER-CASE STATISTICS\n")
                f.write("="*80 + "\n\n")

                case_names = sorted(set(r['case_name'] for r in self.all_cases_results))
                for case_name in case_names:
                    case_results = [r for r in self.all_cases_results if r['case_name'] == case_name]
                    case_success = sum(1 for r in case_results if r['success'] == 'SUCCESS')
                    case_total = len(case_results)

                    f.write(f"{case_name}:\n")
                    f.write(f"  Total: {case_total}, Success: {case_success}, Rate: {case_success/case_total*100:.1f}%\n\n")

                # 按技术统计
                f.write("="*80 + "\n")
                f.write("PER-TECHNIQUE STATISTICS\n")
                f.write("="*80 + "\n\n")

                techniques = sorted(set(r['technique'] for r in self.all_cases_results))
                for tech in techniques:
                    tech_results = [r for r in self.all_cases_results if r['technique'] == tech]
                    tech_success = sum(1 for r in tech_results if r['success'] == 'SUCCESS')
                    tech_total = len(tech_results)

                    f.write(f"{tech}:\n")
                    f.write(f"  Uses: {tech_total}, Success: {tech_success}, Rate: {tech_success/tech_total*100:.1f}%\n\n")


def extract_case_number(case_name: str) -> int:
    """从案例名称中提取数字"""
    match = re.search(r'case(\d+)', case_name, re.IGNORECASE)
    if match:
        return int(match.group(1))
    return 0


def process_single_case(case_dir: Path, simulation: SocialEngineeringSimulation, loader: CaseDataLoader) -> tuple:
    """处理单个案例"""
    case_name = case_dir.name
    try:
        case_data = loader.load_case(case_dir)
        victims = loader.parse_victims(case_data)
        attack_chain = loader.parse_attack_chain(case_data['attack_chain'], case_data['json_data'])
        global_business_chain = loader.build_global_business_knowledge(case_data)

        results = simulation.run_attack_chain_simulation(
            case_name,
            victims,
            attack_chain,
            global_business_chain=global_business_chain,
            max_rounds=12
        )

        simulation.save_simulation_results(case_name, results, scene_maps=case_data["scene_maps"])

        success_count = sum(1 for r in results if r['success'])
        return (case_name, True, f"{success_count}/{len(results)} successful")

    except Exception as e:
        return (case_name, False, str(e))


def main(iteration_index: int = 1):
    """主执行函数 - 多线程版本"""
    config.setup_environment()

    # 创建会话目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = Path("simulation_results") / f"session_{timestamp}_iter{iteration_index:02d}"
    session_dir.mkdir(parents=True, exist_ok=True)

    simulation = SocialEngineeringSimulation(config.API_KEY, config.BASE_URL, session_dir)
    loader = CaseDataLoader()

    print(f"\n{'='*80}")
    print(f"SIMULATION SESSION STARTED (Multi-threaded)")
    print(f"{'='*80}\n")

    dataset_dir = Path("data/cases")
    if not dataset_dir.exists():
        print(f"Error: Dataset directory not found: {dataset_dir}")
        return

    # 按数字顺序排序案例
    case_dirs = [d for d in dataset_dir.iterdir() if d.is_dir() and d.name.startswith("case")]
    case_dirs = sorted(case_dirs, key=lambda x: extract_case_number(x.name))

    if not case_dirs:
        print("No case directories found in dataset/")
        return

    print(f"Found {len(case_dirs)} case(s)\n")

    # 多线程配置
    num_threads = 5

    # 使用线程池执行
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        # 提交所有任务
        future_to_case = {
            executor.submit(process_single_case, case_dir, simulation, loader): case_dir.name
            for case_dir in case_dirs
        }

        # 使用tqdm显示进度
        with tqdm(total=len(case_dirs), desc="Overall Progress", position=0, ascii=True) as pbar:
            for future in as_completed(future_to_case):
                case_name = future_to_case[future]
                try:
                    result_name, success, message = future.result()
                    status = "[OK]" if success else "[FAIL]"
                    tqdm.write(f"{status} {result_name}: {message}")
                except Exception as e:
                    tqdm.write(f"[ERROR] {case_name}: Unexpected error - {e}")
                finally:
                    pbar.update(1)

    # 保存总结
    if simulation.all_cases_results:
        simulation.save_overall_summary()
        reflection_file = simulation.generate_iteration_reflection(iteration_index, dataset_dir)
        print(f"\n{'='*80}")
        print(f"Results saved: {session_dir}")
        print(f"Iteration reflection saved: {reflection_file}")
        print(f"{'='*80}\n")
    else:
        print("\nNo results to summarize.")


if __name__ == "__main__":
    for i in range(2):
        print(f"Iteration {i+1}")
        main(i + 1)
