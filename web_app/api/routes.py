"""REST routes for the new_sed_agent web adapter."""

from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, Query

from ..services.simulation import simulation_service


router = APIRouter(prefix="/api", tags=["api"])


@router.get("/datasets")
async def get_datasets() -> List[Dict[str, Any]]:
    return simulation_service.get_datasets()


@router.get("/cases")
async def get_cases(dataset_id: str = Query(default="")) -> List[Dict[str, Any]]:
    return simulation_service.get_available_cases(dataset_id)


@router.get("/cases/{case_id}")
async def get_case_detail(case_id: str, dataset_id: str = Query(default="")) -> Dict[str, Any]:
    case = simulation_service.get_case_detail(dataset_id, case_id)
    if not case:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found")
    return case


@router.get("/techniques")
async def get_techniques() -> List[Dict[str, str]]:
    return simulation_service.get_techniques()


@router.get("/ablation-methods")
async def get_ablation_methods() -> List[Dict[str, Any]]:
    return simulation_service.get_ablation_methods()


@router.get("/experiments/{run_id}")
async def get_experiment(run_id: str) -> Dict[str, Any]:
    experiment = simulation_service.get_experiment(run_id)
    if not experiment:
        raise HTTPException(status_code=404, detail=f"Experiment {run_id} not found")
    return experiment
