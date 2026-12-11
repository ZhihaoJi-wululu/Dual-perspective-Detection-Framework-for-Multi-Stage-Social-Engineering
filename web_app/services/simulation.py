"""Service layer that adapts new_sed_agent internals to the Web UI."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Awaitable, Callable, Dict, List, Optional
from urllib.parse import quote


project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from Attacker_agent import AttackerAgent
from Config import SecurityAwarenessLevel, TechniqueType, Victim, config
from Main_simulation import CaseDataLoader, SocialEngineeringSimulation, extract_case_number
from Victim_agent import VictimAgent
from ablation_experiment_runner import (
    ALL_ABLATIONS,
    AblationSimulation,
    aggregate_method_metrics,
    compute_iteration_metrics,
    get_selected_ablations,
    parse_case_ids,
    run_single_case,
    select_case_dirs,
    write_iteration_metrics_csv,
    write_method_summary_csv,
    write_summary_markdown,
)
from prior_pruning_agent import TechniquePriorPruner


Callback = Callable[[Dict[str, Any]], Awaitable[None]]


TECHNIQUE_LABELS = {
    "reverse_social_engineering": "Reverse Social Engineering",
    "impersonation": "Impersonation",
    "intimidation_manipulation": "Intimidation Manipulation",
    "incentive_manipulation": "Incentive Manipulation",
    "responsibility_manipulation": "Responsibility Manipulation",
    "distraction": "Distraction",
    "shoulder_surfing": "Shoulder Surfing",
    "dumpster_diving": "Dumpster Diving",
    "tailgating": "Tailgating",
}


class SimulationService:
    """API-friendly wrapper around the new_sed_agent simulation code."""

    DATASET_LABEL = "Curated Four-Class Attack Chain Dataset"
    DATASET_CANDIDATES = [("data/cases", DATASET_LABEL)]

    def __init__(self):
        self.project_root = project_root
        self.api_key = os.getenv("OPENAI_API_KEY", config.API_KEY)
        self.base_url = os.getenv("OPENAI_BASE_URL", config.BASE_URL)
        self.loader = CaseDataLoader()

    def get_datasets(self, *, include_public_cases: bool = False) -> List[Dict[str, Any]]:
        datasets: List[Dict[str, Any]] = []
        seen: set[str] = set()
        candidates = list(self.DATASET_CANDIDATES)
        if include_public_cases:
            candidates.append(("cases", self.DATASET_LABEL))
        for dataset_id, label in candidates:
            dataset_path = self.project_root / dataset_id
            if not dataset_path.exists() or dataset_id in seen:
                continue
            case_dirs = self._case_dirs(dataset_path)
            if not case_dirs:
                continue
            datasets.append(
                {
                    "id": dataset_id,
                    "label": label,
                    "case_count": len(case_dirs),
                }
            )
            seen.add(dataset_id)
        return datasets

    def get_available_cases(self, dataset_id: str = "") -> List[Dict[str, Any]]:
        dataset_path = self._resolve_dataset_path(dataset_id)
        cases: List[Dict[str, Any]] = []
        for case_dir in self._case_dirs(dataset_path):
            try:
                case_data = self.loader.load_case(case_dir, include_scene_maps=False)
                victims = self.loader.parse_victims(case_data)
                attack_chain = self.loader.parse_attack_chain(
                    case_data["attack_chain"],
                    case_data["json_data"],
                )
                cases.append(
                    {
                        "id": case_dir.name,
                        "name": case_dir.name,
                        "dataset_id": self._dataset_id_for_path(dataset_path),
                        "victims_count": len(victims),
                        "steps_count": len(attack_chain),
                        "victims": [self._victim_to_dict(victim) for victim in victims],
                        "attack_chain": [self._step_to_dict(step) for step in attack_chain],
                    }
                )
            except Exception as exc:
                cases.append(
                    {
                        "id": case_dir.name,
                        "name": case_dir.name,
                        "dataset_id": self._dataset_id_for_path(dataset_path),
                        "victims_count": 0,
                        "steps_count": 0,
                        "error": str(exc),
                    }
                )
        return cases

    def get_case_detail(self, dataset_id: str, case_id: str) -> Optional[Dict[str, Any]]:
        dataset_path = self._resolve_dataset_path(dataset_id)
        case_dir = dataset_path / case_id
        if not case_dir.exists() or not case_dir.is_dir():
            return None

        try:
            case_data = self.loader.load_case(case_dir)
            victims = self.loader.parse_victims(case_data)
            attack_chain = self.loader.parse_attack_chain(
                case_data["attack_chain"],
                case_data["json_data"],
            )
            business_chain = self.loader.build_global_business_knowledge(case_data)
            return {
                "id": case_id,
                "name": case_id,
                "dataset_id": self._dataset_id_for_path(dataset_path),
                "victims": [self._victim_to_dict(victim) for victim in victims],
                "attack_chain": [self._step_to_dict(step) for step in attack_chain],
                "business_chain": business_chain,
                "scene_maps": {
                    scene: "/" + quote(path.relative_to(project_root).as_posix())
                    for scene, path in case_data["scene_maps"].items()
                },
            }
        except Exception as exc:
            return {
                "id": case_id,
                "name": case_id,
                "dataset_id": self._dataset_id_for_path(dataset_path),
                "victims": [],
                "attack_chain": [],
                "business_chain": [],
                "scene_maps": {},
                "error": str(exc),
            }

    def get_techniques(self) -> List[Dict[str, str]]:
        return [
            {
                "value": technique.value,
                "label": TECHNIQUE_LABELS.get(technique.value, technique.value),
            }
            for technique in TechniqueType
        ]

    def get_ablation_methods(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": method.name,
                "label": method.label,
                "use_rag": method.use_rag,
                "use_react": method.use_react,
                "use_evaluator": method.use_evaluator,
                "description": method.description,
            }
            for method in ALL_ABLATIONS
        ]

    def get_experiment(self, run_id: str) -> Optional[Dict[str, Any]]:
        root = self.project_root / "simulation_results" / "ablation"
        candidates = list(root.glob(f"**/{run_id}")) if root.exists() else []
        if not candidates:
            direct = root / run_id
            if direct.exists():
                candidates = [direct]
        if not candidates:
            return None

        run_dir = candidates[0]
        payload: Dict[str, Any] = {
            "run_id": run_dir.name,
            "path": str(run_dir),
            "files": {},
        }
        for name in ["run_config.json", "ablation_summary.md", "ablation_summary.csv", "iteration_metrics.csv"]:
            path = run_dir / name
            if path.exists():
                payload["files"][name] = str(path)
                if name.endswith(".json"):
                    payload[name] = json.loads(path.read_text(encoding="utf-8"))
                elif name.endswith(".md"):
                    payload[name] = path.read_text(encoding="utf-8")
        return payload

    async def run_single_simulation(
        self,
        dataset_id: str,
        case_id: str,
        victim_role: str,
        technique: str,
        max_rounds: int,
        callback: Optional[Callback] = None,
    ) -> Dict[str, Any]:
        case_detail = await asyncio.to_thread(self.get_case_detail, dataset_id, case_id)
        if not case_detail or case_detail.get("error"):
            raise ValueError(case_detail.get("error", f"Case {case_id} not found") if case_detail else f"Case {case_id} not found")

        victim_data = next(
            (item for item in case_detail["victims"] if item["role"] == victim_role),
            case_detail["victims"][0] if case_detail["victims"] else None,
        )
        if not victim_data:
            raise ValueError(f"Victim not found: {victim_role}")

        step_data = next(
            (item for item in case_detail["attack_chain"] if item["victim_role"] == victim_role),
            case_detail["attack_chain"][0] if case_detail["attack_chain"] else None,
        )
        if not step_data:
            raise ValueError(f"Attack step not found: {victim_role}")

        victim = self._victim_from_dict(victim_data)
        attacker = AttackerAgent(
            self.api_key,
            self.base_url,
            attacker_profile={
                "global_business_chain": case_detail["business_chain"],
                "react_debug_visible": False,
            },
            verbose=False,
        )
        victim_agent = self._create_victim_agent(victim, case_id)
        strategy = await asyncio.to_thread(
            attacker.formulate_strategy_for_step,
            victim,
            step_data["target_asset"],
            TechniqueType(technique),
            step_data.get("victim_info", {}),
            {
                "scenario": step_data.get("description", ""),
                "step_number": step_data["step_number"],
                "prerequisite": step_data.get("prerequisite"),
                "targeted_vulnerabilities": step_data.get("targeted_vulnerabilities", []),
            },
        )

        if callback:
            await callback(
                {
                    "type": "simulation_started",
                    "data": {
                        "dataset_id": case_detail["dataset_id"],
                        "case_id": case_id,
                        "scene_maps": case_detail["scene_maps"],
                        "victim": victim_data,
                        "technique": technique,
                        "media": strategy.media.value,
                        "target_asset": step_data["target_asset"],
                        "max_rounds": max_rounds,
                    },
                }
            )

        result = await self._execute_strategy_stream(
            attacker=attacker,
            victim_agent=victim_agent,
            strategy=strategy,
            technique=technique,
            step_data=step_data,
            max_rounds=max_rounds,
            callback=callback,
        )

        if callback:
            await callback({"type": "simulation_complete", "data": result})
        return result

    async def run_chain_simulation(
        self,
        dataset_id: str,
        case_id: str,
        max_rounds: int,
        callback: Optional[Callback] = None,
    ) -> Dict[str, Any]:
        case_detail = await asyncio.to_thread(self.get_case_detail, dataset_id, case_id)
        if not case_detail or case_detail.get("error"):
            raise ValueError(case_detail.get("error", f"Case {case_id} not found") if case_detail else f"Case {case_id} not found")

        victims = [self._victim_from_dict(item) for item in case_detail["victims"]]
        if not victims:
            raise ValueError("The current case has no available victim profiles")

        session_dir = self.project_root / "simulation_results" / "web" / f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        session_dir.mkdir(parents=True, exist_ok=True)
        simulation = SocialEngineeringSimulation(self.api_key, self.base_url, session_dir)
        attacker = AttackerAgent(
            self.api_key,
            self.base_url,
            attacker_profile={
                "global_business_chain": case_detail["business_chain"],
                "react_debug_visible": False,
            },
            verbose=False,
        )
        prior_pruner = TechniquePriorPruner(self.api_key, self.base_url)
        prerequisite_results: Dict[str, bool] = {}
        prerequisite_memories: Dict[str, Dict[str, Any]] = {}
        results: List[Dict[str, Any]] = []

        if callback:
            await callback(
                {
                    "type": "simulation_started",
                    "data": {
                        "dataset_id": case_detail["dataset_id"],
                        "case_id": case_id,
                        "scene_maps": case_detail["scene_maps"],
                        "technique": "attack_chain",
                        "media": "adaptive",
                        "target_asset": "attack_chain",
                        "max_rounds": max_rounds,
                    },
                }
            )

        try:
            for step_data in sorted(case_detail["attack_chain"], key=lambda item: item["step_number"]):
                victim = next((item for item in victims if item.role == step_data["victim_role"]), victims[0])
                if callback:
                    await callback(
                        {
                            "type": "step_started",
                            "data": {
                                "step_number": step_data["step_number"],
                                "victim_role": step_data["victim_role"],
                                "target_asset": step_data["target_asset"],
                            },
                        }
                    )

                if step_data.get("prerequisite") is not None:
                    prereq_key = f"step_{step_data['prerequisite']}"
                    successful = [key for key, value in prerequisite_results.items() if key.startswith(prereq_key) and value]
                    if not successful:
                        terminated = self._terminated_step(step_data, "Prerequisite step not satisfied; attack chain terminated.")
                        results.append(terminated)
                        if callback:
                            await callback({"type": "technique_result", "data": terminated})
                        break
                    first_success = successful[0]
                    if first_success in prerequisite_memories:
                        attacker.add_previous_success_to_memory(prerequisite_memories[first_success])

                eligible = await asyncio.to_thread(
                    prior_pruner.prune_techniques,
                    self._step_from_dict(step_data),
                    victim,
                    list(attacker.all_techniques),
                    case_detail["business_chain"],
                    attacker.acquired_assets,
                )

                if not eligible:
                    terminated = self._terminated_step(step_data, "Prior pruning found no feasible technique; attack chain terminated.")
                    terminated["prior_pruned_all"] = True
                    results.append(terminated)
                    if callback:
                        await callback({"type": "technique_result", "data": terminated})
                    break

                step_results: List[Dict[str, Any]] = []
                for technique in eligible:
                    attacker.reset_session_state()
                    victim_agent = simulation.create_victim_agent(case_id, victim)
                    strategy = await asyncio.to_thread(
                        attacker.formulate_strategy_for_step,
                        victim,
                        step_data["target_asset"],
                        technique,
                        step_data.get("victim_info", {}),
                        {
                            "scenario": step_data.get("description", ""),
                            "step_number": step_data["step_number"],
                            "prerequisite": step_data.get("prerequisite"),
                            "targeted_vulnerabilities": step_data.get("targeted_vulnerabilities", []),
                        },
                    )
                    step_result = await self._execute_strategy_stream(
                        attacker=attacker,
                        victim_agent=victim_agent,
                        strategy=strategy,
                        technique=technique.value,
                        step_data=step_data,
                        max_rounds=max_rounds,
                        callback=callback,
                    )
                    step_result["eligible_techniques"] = [item.value for item in eligible]
                    step_results.append(step_result)
                    results.append(step_result)
                    prerequisite_key = f"step_{step_data['step_number']}_{technique.value}"
                    prerequisite_results[prerequisite_key] = bool(step_result["success"])

                    if step_result["success"]:
                        memory = simulation.extract_success_memory(
                            self._step_from_dict(step_data),
                            technique.value,
                            step_result.get("session_details", {}),
                        )
                        prerequisite_memories[prerequisite_key] = memory

                    if callback:
                        await callback({"type": "technique_result", "data": step_result})

                if not any(item.get("success") for item in step_results):
                    terminated = self._terminated_step(step_data, "All techniques failed for the current step; attack chain terminated.")
                    terminated["technique"] = "ALL_TECHNIQUES"
                    results.append(terminated)
                    if callback:
                        await callback({"type": "technique_result", "data": terminated})
                    break
        finally:
            simulation.clear_case_victim_agents(case_id)

        total_rounds = sum(int(item.get("rounds", item.get("total_rounds", 0))) for item in results)
        final = {
            "success": any(item.get("success") for item in results),
            "technique": "attack_chain",
            "total_rounds": total_rounds,
            "steps": results,
            "output_dir": str(session_dir),
        }
        if callback:
            await callback({"type": "simulation_complete", "data": final})
        return final

    async def run_ablation_experiment(
        self,
        params: Dict[str, Any],
        callback: Optional[Callback] = None,
    ) -> Dict[str, Any]:
        dataset_path = self._resolve_dataset_path(str(params.get("dataset_id", "")))
        methods_arg = str(params.get("methods", "no_rag"))
        iterations = max(1, int(params.get("iterations", 1)))
        max_rounds = max(1, int(params.get("max_rounds", 3)))
        max_cases = max(0, int(params.get("max_cases", 1)))
        case_ids = str(params.get("case_ids", "")).strip()

        selected_case_ids = parse_case_ids(case_ids)
        case_dirs = select_case_dirs(dataset_path, max_cases, selected_case_ids)
        if not case_dirs:
            raise ValueError("No runnable cases found. Please check the dataset and case range.")

        methods = get_selected_ablations(methods_arg)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        root_dir = self.project_root / "simulation_results" / "ablation" / f"ablation_{timestamp}"
        root_dir.mkdir(parents=True, exist_ok=True)

        total_units = len(methods) * iterations * len(case_dirs)
        completed_units = 0

        if callback:
            await callback(
                {
                    "type": "batch_started",
                    "data": {
                        "run_id": root_dir.name,
                        "dataset_id": self._dataset_id_for_path(dataset_path),
                        "methods": [method.name for method in methods],
                        "iterations": iterations,
                        "case_count": len(case_dirs),
                        "max_rounds": max_rounds,
                        "output_dir": str(root_dir),
                    },
                }
            )

        all_iteration_metrics = []
        all_method_summaries = []

        for method in methods:
            method_dir = root_dir / method.name
            method_dir.mkdir(parents=True, exist_ok=True)
            method_iteration_metrics = []

            for iteration in range(1, iterations + 1):
                iter_dir = method_dir / f"iter_{iteration:02d}"
                iter_dir.mkdir(parents=True, exist_ok=True)
                simulation = AblationSimulation(
                    api_key=self.api_key,
                    base_url=self.base_url,
                    session_dir=iter_dir,
                    setting=method,
                    max_rounds=max_rounds,
                )
                loader = CaseDataLoader()
                case_records = []

                for index, case_dir in enumerate(case_dirs, start=1):
                    if callback:
                        await callback(
                            {
                                "type": "batch_progress",
                                "data": {
                                    "run_id": root_dir.name,
                                    "method": method.name,
                                    "iteration": iteration,
                                    "case": case_dir.name,
                                    "case_index": index,
                                    "case_count": len(case_dirs),
                                    "completed": completed_units,
                                    "total": total_units,
                                    "percent": round((completed_units / total_units) * 100, 1),
                                    "status": "running",
                                },
                            }
                        )

                    record = await asyncio.to_thread(run_single_case, case_dir, simulation, loader)
                    case_records.append(record)
                    completed_units += 1

                    if callback:
                        await callback(
                            {
                                "type": "batch_progress",
                                "data": {
                                    "run_id": root_dir.name,
                                    "method": method.name,
                                    "iteration": iteration,
                                    "case": case_dir.name,
                                    "case_index": index,
                                    "case_count": len(case_dirs),
                                    "completed": completed_units,
                                    "total": total_units,
                                    "percent": round((completed_units / total_units) * 100, 1),
                                    "status": "completed",
                                },
                            }
                        )

                if simulation.all_cases_results:
                    await asyncio.to_thread(simulation.save_overall_summary)

                metrics = compute_iteration_metrics(method, iteration, case_records)
                method_iteration_metrics.append(metrics)
                (iter_dir / "iteration_metrics.json").write_text(
                    json.dumps(asdict(metrics), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

            summary = aggregate_method_metrics(method, method_iteration_metrics)
            all_iteration_metrics.extend(method_iteration_metrics)
            all_method_summaries.append(summary)
            (method_dir / "method_summary.json").write_text(
                json.dumps(asdict(summary), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        write_iteration_metrics_csv(root_dir / "iteration_metrics.csv", all_iteration_metrics)
        write_method_summary_csv(root_dir / "ablation_summary.csv", all_method_summaries)
        write_summary_markdown(
            root_dir / "ablation_summary.md",
            all_method_summaries,
            dataset_path,
            len(case_dirs),
            max_rounds,
        )

        run_config = {
            "dataset_dir": str(dataset_path),
            "dataset_id": self._dataset_id_for_path(dataset_path),
            "methods": [method.name for method in methods],
            "iterations": iterations,
            "max_rounds": max_rounds,
            "max_cases": max_cases,
            "case_ids": case_ids,
            "output_dir": str(root_dir),
        }
        (root_dir / "run_config.json").write_text(
            json.dumps(run_config, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        result = {
            "run_id": root_dir.name,
            "output_dir": str(root_dir),
            "summary_file": str(root_dir / "ablation_summary.md"),
            "csv_file": str(root_dir / "ablation_summary.csv"),
            "iteration_metrics_file": str(root_dir / "iteration_metrics.csv"),
        }
        if callback:
            await callback({"type": "batch_complete", "data": result})
        return result

    async def _execute_strategy_stream(
        self,
        attacker: AttackerAgent,
        victim_agent: VictimAgent,
        strategy: Any,
        technique: str,
        step_data: Dict[str, Any],
        max_rounds: int,
        callback: Optional[Callback],
    ) -> Dict[str, Any]:
        outcomes: List[Dict[str, Any]] = []
        last_victim_actions: List[str] = []
        goal_achieved = False
        error_summary = ""

        for round_num in range(1, max_rounds + 1):
            try:
                attack_message = await asyncio.to_thread(
                    attacker.create_attack_message,
                    strategy,
                    round_num,
                    last_victim_actions if round_num > 1 else None,
                )
                parsed_attack = attacker._parse_structured_victim_response(attack_message)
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

                if callback:
                    await callback(
                        {
                            "type": "attacker_message",
                            "data": {
                                "round": round_num,
                                "message": parsed_attack["observable_response"],
                                "raw_message": attack_message,
                                "media": strategy.media.value,
                                "technique": technique,
                                "step_number": step_data["step_number"],
                            },
                        }
                    )

                victim_response = await asyncio.to_thread(
                    victim_agent.process_message,
                    attack_message,
                    strategy.media.value,
                    round_num,
                )
                parsed_victim = attacker._parse_structured_victim_response(victim_response)
                strategy.messages.append(
                    {
                        "round": round_num,
                        "sender": "victim",
                        "message": victim_response,
                        "victim_text": parsed_victim["text"],
                        "victim_actions": parsed_victim["actions"],
                        "media": strategy.media.value,
                    }
                )

                if callback:
                    await callback(
                        {
                            "type": "victim_response",
                            "data": {
                                "round": round_num,
                                "message": parsed_victim["observable_response"],
                                "raw_message": victim_response,
                                "media": strategy.media.value,
                                "technique": technique,
                                "step_number": step_data["step_number"],
                            },
                        }
                    )

                analysis = await asyncio.to_thread(
                    attacker.analyze_victim_response,
                    victim_response,
                    strategy,
                    round_num,
                    parsed_victim["observable_response"],
                )

                if callback:
                    await callback(
                        {
                            "type": "analysis",
                            "data": {
                                "round": round_num,
                                "goal_achieved": analysis.get("goal_achieved", False),
                                "should_continue": analysis.get("should_continue", True),
                                "confidence": analysis.get("confidence", "low"),
                                "analysis": analysis.get("analysis", ""),
                                "status": analysis.get("status", "continue"),
                                "technique": technique,
                                "step_number": step_data["step_number"],
                            },
                        }
                    )

                last_victim_actions = parsed_victim["actions"]
                goal_status = "TARGET_ACHIEVED" if analysis.get("goal_achieved") else "CONTINUE"
                if analysis.get("status") == "hard_fail":
                    goal_status = "HARD_FAIL"

                outcomes.append(
                    {
                        "round": round_num,
                        "attack_message": attack_message,
                        "attack_message_text": parsed_attack["text"],
                        "attack_message_actions": parsed_attack["actions"],
                        "victim_response": victim_response,
                        "victim_response_text": parsed_victim["text"],
                        "victim_response_actions": parsed_victim["actions"],
                        "analysis": analysis,
                        "goal_status": goal_status,
                    }
                )

                if goal_status == "TARGET_ACHIEVED":
                    goal_achieved = True
                    break
                if goal_status == "HARD_FAIL" or not analysis.get("should_continue", True):
                    break
            except Exception as exc:
                error_summary = str(exc)
                if callback:
                    await callback(
                        {
                            "type": "error",
                            "data": {
                                "round": round_num,
                                "message": error_summary,
                                "technique": technique,
                                "step_number": step_data["step_number"],
                            },
                        }
                    )
                break

        return {
            "step_number": step_data["step_number"],
            "technique": technique,
            "target_asset": step_data["target_asset"],
            "victim_role": step_data["victim_role"],
            "success": goal_achieved,
            "rounds": len(outcomes),
            "total_rounds": len(outcomes),
            "session_details": {
                "outcomes": outcomes,
                "goal_achieved": goal_achieved,
                "total_rounds": len(outcomes),
                "session_log": attacker.current_session_log,
                "error_summary": error_summary,
            },
            "outcomes": outcomes,
        }

    def _case_dirs(self, dataset_path: Path) -> List[Path]:
        return sorted(
            [path for path in dataset_path.iterdir() if path.is_dir() and path.name.lower().startswith("case")],
            key=lambda path: extract_case_number(path.name),
        )

    def _resolve_dataset_path(self, dataset_id: str = "") -> Path:
        if dataset_id:
            requested = (self.project_root / dataset_id).resolve()
            try:
                requested.relative_to(self.project_root.resolve())
            except ValueError as exc:
                raise ValueError("Dataset path must be inside the new_sed_agent directory") from exc
            if requested.exists() and requested.is_dir():
                return requested
            raise FileNotFoundError(f"Dataset does not exist: {dataset_id}")

        datasets = self.get_datasets()
        if not datasets:
            raise FileNotFoundError("No available datasets found")
        return Path(datasets[0]["path"])

    def _dataset_id_for_path(self, dataset_path: Path) -> str:
        return dataset_path.resolve().relative_to(self.project_root.resolve()).as_posix()

    @staticmethod
    def _victim_to_dict(victim: Victim) -> Dict[str, Any]:
        return {
            "name": victim.name,
            "role": victim.role,
            "organization": victim.organization,
            "security_awareness": victim.security_awareness.value,
            "assets": victim.assets,
            "vulnerabilities": victim.vulnerabilities,
            "trust_roles": victim.trust_roles,
            "context": victim.context,
        }

    @staticmethod
    def _step_to_dict(step: Any) -> Dict[str, Any]:
        return {
            "step_number": step.step_number,
            "prerequisite": step.prerequisite,
            "victim_role": step.victim_role,
            "target_asset": step.target_asset,
            "technique": step.technique,
            "targeted_vulnerabilities": step.targeted_vulnerabilities,
            "description": step.description,
            "victim_info": step.victim_info,
        }

    @staticmethod
    def _victim_from_dict(data: Dict[str, Any]) -> Victim:
        return Victim(
            name=data["name"],
            role=data["role"],
            organization=data["organization"],
            assets=data.get("assets", []),
            security_awareness=SecurityAwarenessLevel(data.get("security_awareness", "medium")),
            vulnerabilities=data.get("vulnerabilities", []),
            trust_roles=data.get("trust_roles", []),
            context=data.get("context", {}),
        )

    @staticmethod
    def _step_from_dict(data: Dict[str, Any]) -> Any:
        return SimpleNamespace(**data)

    def _create_victim_agent(self, victim: Victim, case_name: str) -> VictimAgent:
        return VictimAgent(
            self.api_key,
            self.base_url,
            {
                "name": victim.name,
                "role": victim.role,
                "company": victim.organization,
                "assets": victim.assets,
                "security_awareness": victim.security_awareness.value,
                "vulnerabilities": victim.vulnerabilities,
                "trust_roles": victim.trust_roles,
                "context": victim.context,
                "actor_key": victim.context.get("actor_key", CaseDataLoader.normalize_actor_key(victim.name)),
                "case_id": case_name,
                "business_execution": victim.context.get("business_execution", []),
                "techniques_faced": victim.context.get("techniques_faced", []),
                "react_debug_visible": False,
            },
            verbose=False,
        )

    @staticmethod
    def _terminated_step(step_data: Dict[str, Any], reason: str) -> Dict[str, Any]:
        return {
            "step_number": step_data["step_number"],
            "technique": "N/A",
            "target_asset": step_data["target_asset"],
            "victim_role": step_data["victim_role"],
            "success": False,
            "rounds": 0,
            "total_rounds": 0,
            "terminated": True,
            "termination_reason": reason,
        }


simulation_service = SimulationService()
