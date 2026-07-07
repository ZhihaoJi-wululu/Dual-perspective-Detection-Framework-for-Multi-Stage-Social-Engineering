"""WebSocket handling for real-time simulation and ablation runs."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import WebSocket, WebSocketDisconnect

from ..services.simulation import simulation_service


class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}

    async def connect(self, websocket: WebSocket, client_id: str):
        await websocket.accept()
        self.active_connections[client_id] = websocket

    def disconnect(self, client_id: str):
        self.active_connections.pop(client_id, None)

    async def send_message(self, client_id: str, message: Dict[str, Any]):
        websocket = self.active_connections.get(client_id)
        if websocket:
            await websocket.send_json(message)


manager = ConnectionManager()


async def handle_simulation_websocket(websocket: WebSocket, client_id: str):
    await manager.connect(websocket, client_id)
    try:
        while True:
            data = await websocket.receive_json()
            message_type = data.get("type")
            payload = data.get("data", {})

            if message_type == "start_simulation":
                await handle_start_simulation(client_id, payload)
            elif message_type == "start_chain":
                await handle_start_chain(client_id, payload)
            elif message_type == "start_ablation":
                await handle_start_ablation(client_id, payload)
            elif message_type == "ping":
                await manager.send_message(client_id, {"type": "pong"})
    except WebSocketDisconnect:
        manager.disconnect(client_id)
    except Exception as exc:
        await manager.send_message(
            client_id,
            {"type": "error", "data": {"message": str(exc)}},
        )
        manager.disconnect(client_id)


async def handle_start_simulation(client_id: str, params: Dict[str, Any]):
    required = ["case_id", "victim_role", "technique"]
    if any(not params.get(key) for key in required):
        await manager.send_message(
            client_id,
            {"type": "error", "data": {"message": "Missing case, victim, or attack technique parameter"}},
        )
        return

    async def callback(message: Dict[str, Any]):
        await manager.send_message(client_id, message)

    try:
        await simulation_service.run_single_simulation(
            dataset_id=params.get("dataset_id", ""),
            case_id=params["case_id"],
            victim_role=params["victim_role"],
            technique=params["technique"],
            max_rounds=int(params.get("max_rounds", 12)),
            callback=callback,
        )
    except Exception as exc:
        await manager.send_message(client_id, {"type": "error", "data": {"message": str(exc)}})


async def handle_start_chain(client_id: str, params: Dict[str, Any]):
    if not params.get("case_id"):
        await manager.send_message(
            client_id,
            {"type": "error", "data": {"message": "Missing case parameter"}},
        )
        return

    async def callback(message: Dict[str, Any]):
        await manager.send_message(client_id, message)

    try:
        await simulation_service.run_chain_simulation(
            dataset_id=params.get("dataset_id", ""),
            case_id=params["case_id"],
            max_rounds=int(params.get("max_rounds", 12)),
            callback=callback,
        )
    except Exception as exc:
        await manager.send_message(client_id, {"type": "error", "data": {"message": str(exc)}})


async def handle_start_ablation(client_id: str, params: Dict[str, Any]):
    async def callback(message: Dict[str, Any]):
        await manager.send_message(client_id, message)

    try:
        await simulation_service.run_ablation_experiment(params, callback=callback)
    except Exception as exc:
        await manager.send_message(client_id, {"type": "error", "data": {"message": str(exc)}})
