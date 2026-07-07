import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import openai
import networkx as nx
from neo4j import GraphDatabase

from Config import SimulationConfig


class ActorGraphRAGBuilder:
	"""Build and query case-level actor-centric GraphRAG artifacts."""

	EMBEDDING_MODEL = "text-embedding-3-large"

	def __init__(
		self,
		api_key: str,
		base_url: str,
		max_retries: int = 3,
		output_root: str = "simulation_results/graph_rag",
		neo4j_uri: Optional[str] = None,
		neo4j_user: Optional[str] = None,
		neo4j_password: Optional[str] = None,
		neo4j_database: str = "neo4j"
	):
		# 复用与context_info.py一致的OpenAI客户端初始化风格。
		self.client = openai.OpenAI(api_key=api_key, base_url=base_url)
		self.max_retries = max_retries
		self.output_root = Path(output_root)
		self.output_root.mkdir(parents=True, exist_ok=True)
		self.cache_file = self.output_root / "embedding_cache.json"
		self.embedding_cache = self._load_embedding_cache()

		self.neo4j_uri = neo4j_uri
		self.neo4j_user = neo4j_user
		self.neo4j_password = neo4j_password
		self.neo4j_database = neo4j_database
		self.neo4j_driver = None
		if self.neo4j_uri and self.neo4j_user and self.neo4j_password:
			self.neo4j_driver = GraphDatabase.driver(
				self.neo4j_uri,
				auth=(self.neo4j_user, self.neo4j_password)
			)

	def close(self) -> None:
		if self.neo4j_driver is not None:
			self.neo4j_driver.close()

	def _neo4j_enabled(self) -> bool:
		return self.neo4j_driver is not None

	def _load_embedding_cache(self) -> Dict[str, List[float]]:
		# 缓存结构：text_hash -> embedding vector。
		if not self.cache_file.exists():
			return {}
		try:
			with open(self.cache_file, "r", encoding="utf-8") as f:
				data = json.load(f)
			if isinstance(data, dict):
				return data
		except Exception as e:
			print(f"Warning: failed to load embedding cache: {e}")
		return {}

	def _save_embedding_cache(self) -> None:
		# 每次批处理结束后持久化缓存，支持断点续跑复用。
		with open(self.cache_file, "w", encoding="utf-8") as f:
			json.dump(self.embedding_cache, f, ensure_ascii=False, indent=2)

	def _read_json(self, file_path: Path, default: Any) -> Any:
		# 统一JSON读取入口，避免单个坏文件中断整体处理。
		if not file_path.exists():
			return default
		try:
			with open(file_path, "r", encoding="utf-8") as f:
				return json.load(f)
		except Exception as e:
			print(f"Warning: failed to read {file_path}: {e}")
			return default

	@staticmethod
	def _hash_text(text: str) -> str:
		# 通过哈希稳定识别重复文本，避免重复embedding调用。
		return hashlib.sha256(text.encode("utf-8")).hexdigest()

	def _embed_text(self, text: str) -> Optional[List[float]]:
		# 先走文本哈希缓存，避免重复请求embedding接口。
		text_hash = self._hash_text(text)
		cached = self.embedding_cache.get(text_hash)
		if isinstance(cached, list) and cached:
			return cached

		for attempt in range(1, self.max_retries + 1):
			try:
				# 目标接口: POST {base_url}/embeddings，模型固定text-embedding-3-large。
				response = self.client.embeddings.create(
					model=self.EMBEDDING_MODEL,
					input=text
				)
				emb = response.data[0].embedding if response and response.data else None
				if emb:
					self.embedding_cache[text_hash] = emb
					return emb
			except Exception as e:
				print(f"[embedding] attempt {attempt}/{self.max_retries} failed: {e}")
				if attempt < self.max_retries:
					time.sleep(2 ** attempt)
		return None

	@staticmethod
	def _event_to_text(event: Dict[str, Any]) -> str:
		# 将结构化事件压平成稳定文本，作为向量化输入。
		parts = [
			f"event_id: {event.get('event_id', '')}",
			f"actor: {event.get('actor', '')}",
			f"normalized_actor: {event.get('normalized_actor', '')}",
			f"action: {event.get('action', '')}",
			f"normalized_action: {event.get('normalized_action', '')}",
			f"scene: {event.get('scene', '')}",
			f"normalized_scene: {event.get('normalized_scene', '')}",
			f"asset: {event.get('asset', '')}",
			f"timestamp: {event.get('timestamp', '')}",
		]
		return " | ".join(parts)

	@staticmethod
	def _normalize_actor_key(value: str) -> str:
		"""规范化actor键，避免 Doug / actor_doug / doug 被拆成多个实体。"""
		t = str(value or "").strip().lower()
		if not t:
			return "unknown"
		if t.startswith("actor_"):
			t = t[len("actor_"):]
		t = t.replace("_", " ")
		t = " ".join(t.split())
		return t or "unknown"

	@staticmethod
	def _build_actor_chain_context(
		event_id: str,
		actor_key: str,
		actor_chain: List[str]
	) -> Dict[str, Any]:
		"""构建单个actor视角下的事务链上下文。"""
		if event_id not in actor_chain:
			return {
				"actor_key": actor_key,
				"position": None,
				"total": len(actor_chain),
				"prev_event_id": "",
				"next_event_id": ""
			}

		idx = actor_chain.index(event_id)
		prev_id = actor_chain[idx - 1] if idx > 0 else ""
		next_id = actor_chain[idx + 1] if idx + 1 < len(actor_chain) else ""
		return {
			"actor_key": actor_key,
			"position": idx + 1,
			"total": len(actor_chain),
			"prev_event_id": prev_id,
			"next_event_id": next_id
		}

	@staticmethod
	def _merge_event_with_chain_text(
		event_text: str,
		contexts: List[Dict[str, Any]]
	) -> str:
		"""将actor事务链信息拼接到事件文本，形成链感知向量输入。"""
		if not contexts:
			return event_text

		chunks = []
		for c in contexts:
			chunks.append(
				"actor_chain"
				f"(actor={c.get('actor_key', '')},"
				f"position={c.get('position', '')},"
				f"total={c.get('total', '')},"
				f"prev={c.get('prev_event_id', '')},"
				f"next={c.get('next_event_id', '')})"
			)
		return event_text + " | " + " | ".join(chunks)

	def _extract_actor_keys(self, event: Dict[str, Any]) -> List[str]:
		# 去重策略：每个事件仅使用一个规范化actor主键，避免重复实体。
		normalized_actor = str(event.get("normalized_actor", "")).strip()
		actor = str(event.get("actor", "")).strip()
		actor_id = str(event.get("actor_id", "")).strip()

		base = normalized_actor or actor or actor_id or "unknown"
		return [self._normalize_actor_key(base)]

	def _extract_actor_aliases(self, event: Dict[str, Any]) -> List[str]:
		aliases = {
			self._normalize_actor_key(str(event.get("actor_id", "")).strip()),
			self._normalize_actor_key(str(event.get("actor", "")).strip()),
			self._normalize_actor_key(str(event.get("normalized_actor", "")).strip()),
		}
		aliases = {a for a in aliases if a and a != "unknown"}
		return sorted(aliases)

	def _build_case_graph_data(
		self,
		case_id: str,
		business_chain: Dict[str, Any]
	) -> Tuple[
		List[Dict[str, Any]],
		List[Dict[str, Any]],
		Dict[str, List[str]],
		Dict[str, str],
		Dict[str, Dict[str, Dict[str, Any]]],
		List[Dict[str, Any]]
	]:
		# 节点：Case/Actor/Event；边：Case-Event、Case-Actor、Actor-Event、Event时序/依赖。
		nodes: List[Dict[str, Any]] = []
		edges: List[Dict[str, Any]] = []
		actor_index: Dict[str, List[str]] = {}
		step_to_event: Dict[str, str] = {}
		actor_chain_context_map: Dict[str, Dict[str, Dict[str, Any]]] = {}
		edge_keys: Set[Tuple[str, str, str, str]] = set()
		business_events: List[Dict[str, Any]] = []

		def add_edge(source: str, target: str, edge_type: str, **extra: Any) -> None:
			"""去重后追加边，避免重复关系影响链路可读性。"""
			actor_scope = str(extra.get("actor_key", "")) if edge_type == "ACTOR_NEXT_EVENT" else ""
			k = (source, target, edge_type, actor_scope)
			if k in edge_keys:
				return
			edge_keys.add(k)
			edge = {
				"source": source,
				"target": target,
				"edge_type": edge_type
			}
			edge.update(extra)
			edges.append(edge)

		case_node_id = f"case::{case_id}"
		nodes.append({
			"node_id": case_node_id,
			"node_type": "case",
			"case_id": case_id
		})

		steps = business_chain.get("steps", []) if isinstance(business_chain, dict) else []
		if not isinstance(steps, list):
			steps = []

		normalized_steps: List[Dict[str, Any]] = []
		for idx, step in enumerate(steps, start=1):
			if not isinstance(step, dict):
				continue
			step_id_raw = str(step.get("step_id", "")).strip() or str(idx)
			try:
				step_id_num = int(step_id_raw)
			except Exception:
				step_id_num = idx
			normalized_steps.append({
				"step_id": step_id_num,
				"prerequisite_step_ids": step.get("prerequisite_step_ids", []),
				"actor": str(step.get("actor", "")).strip(),
				"action": str(step.get("action", "")).strip(),
				"scene": str(step.get("scene", "")).strip(),
				"asset": str(step.get("asset", "")).strip(),
				"timestamp": str(step.get("timestamp", "")).strip()
			})

		normalized_steps.sort(key=lambda s: s["step_id"])
		event_by_id: Dict[str, Dict[str, Any]] = {}
		business_next_pairs: Set[Tuple[str, str]] = set()

		for idx, step in enumerate(normalized_steps, start=1):
			event_id = str(step.get("step_id", idx))
			event_node_id = f"event::{event_id}"
			timestamp = step.get("timestamp", "") or f"T{idx}"
			nextstamp = normalized_steps[idx]["timestamp"] if idx < len(normalized_steps) else None
			actor = step.get("actor", "") or "unknown"
			norm_actor = self._normalize_actor_key(actor)
			event = {
				"event_id": event_id,
				"actor_id": f"actor_{norm_actor.replace(' ', '_')}",
				"actor": actor,
				"normalized_actor": norm_actor,
				"action": step.get("action", ""),
				"normalized_action": step.get("action", "").strip().lower().replace(" ", "_"),
				"scene": step.get("scene", ""),
				"normalized_scene": step.get("scene", "").strip().lower().replace(" ", "_"),
				"asset": step.get("asset", ""),
				"timestamp": timestamp,
				"nextstamp": nextstamp
			}
			event_by_id[event_id] = event
			business_events.append(event)

			event_node = {
				"node_id": event_node_id,
				"node_type": "event",
				"event_id": event_id,
				"case_id": case_id,
				"actor_id": event["actor_id"],
				"actor": event["actor"],
				"normalized_actor": event["normalized_actor"],
				"action": event["action"],
				"normalized_action": event["normalized_action"],
				"scene": event["scene"],
				"normalized_scene": event["normalized_scene"],
				"asset": event["asset"],
				"timestamp": event["timestamp"],
				"nextstamp": event["nextstamp"],
			}
			nodes.append(event_node)

			add_edge(case_node_id, event_node_id, "CASE_HAS_EVENT")

			actor_keys = [norm_actor]
			actor_aliases = sorted({norm_actor, self._normalize_actor_key(event["actor"])})
			for actor_key in actor_keys:
				actor_node_id = f"actor::{actor_key}"
				if not any(n.get("node_id") == actor_node_id for n in nodes):
					nodes.append({
						"node_id": actor_node_id,
						"node_type": "actor",
						"actor_key": actor_key,
						"actor_aliases": actor_aliases,
						"case_id": case_id
					})
					add_edge(case_node_id, actor_node_id, "CASE_HAS_ACTOR")

				add_edge(actor_node_id, event_node_id, "ACTOR_PARTICIPATES_EVENT")
				actor_index.setdefault(actor_key, []).append(event_id)
			step_to_event[str(step.get("step_id", idx))] = event_id

		for i in range(len(normalized_steps) - 1):
			cur_event_id = str(normalized_steps[i]["step_id"])
			next_event_id = str(normalized_steps[i + 1]["step_id"])
			business_next_pairs.add((f"event::{cur_event_id}", f"event::{next_event_id}"))
			add_edge(
				f"event::{cur_event_id}",
				f"event::{next_event_id}",
				"BUSINESS_NEXT_EVENT",
				sequence_index=i + 1,
				edge_source="summarizer_steps"
			)

		for step in normalized_steps:
			cur_step_id = str(step.get("step_id", "")).strip()
			if not cur_step_id or cur_step_id not in step_to_event:
				continue

			prereq_ids = step.get("prerequisite_step_ids", [])
			if not isinstance(prereq_ids, list):
				prereq_ids = [prereq_ids]

			for pid in prereq_ids:
				pre_key = str(pid).strip()
				if pre_key in step_to_event:
					source = f"event::{step_to_event[pre_key]}"
					target = f"event::{step_to_event[cur_step_id]}"
					# 顺序链已覆盖的依赖不再重复写为 REQUIRES_EVENT。
					if (source, target) in business_next_pairs:
						continue
					add_edge(
						source,
						target,
						"REQUIRES_EVENT"
					)

		for key, ids in actor_index.items():
			deduped = []
			seen = set()
			for eid in ids:
				if eid not in seen:
					deduped.append(eid)
					seen.add(eid)
			actor_index[key] = deduped

		# 构建actor事务链上下文，并显式添加ACTOR_NEXT_EVENT边。
		for actor_key, chain_ids in actor_index.items():
			chain_ctx_for_actor: Dict[str, Dict[str, Any]] = {}
			for i, eid in enumerate(chain_ids):
				chain_ctx_for_actor[eid] = self._build_actor_chain_context(
					event_id=eid,
					actor_key=actor_key,
					actor_chain=chain_ids
				)
				if i + 1 < len(chain_ids):
					add_edge(
						f"event::{eid}",
						f"event::{chain_ids[i + 1]}",
						"ACTOR_NEXT_EVENT",
						actor_key=actor_key,
						sequence_index=i + 1
					)
			actor_chain_context_map[actor_key] = chain_ctx_for_actor

		return nodes, edges, actor_index, step_to_event, actor_chain_context_map, business_events

	@staticmethod
	def _sanitize_graph_attr(value: Any) -> Any:
		# GML要求属性可序列化且尽量是标量，None需要转为空字符串。
		if value is None:
			return ""
		if isinstance(value, (str, int, float, bool)):
			return value
		return json.dumps(value, ensure_ascii=False)

	@staticmethod
	def _to_networkx_graph(nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]]) -> nx.MultiDiGraph:
		# 双格式输出：JSON便于程序消费，GML便于图工具加载。
		graph = nx.MultiDiGraph()
		for node in nodes:
			if not isinstance(node, dict):
				continue
			node_id = str(node.get("node_id", "")).strip()
			if not node_id:
				continue
			attrs = {
				k: ActorGraphRAGBuilder._sanitize_graph_attr(v)
				for k, v in node.items()
				if k != "node_id"
			}
			graph.add_node(node_id, **attrs)

		for edge in edges:
			if not isinstance(edge, dict):
				continue
			source = str(edge.get("source", "")).strip()
			target = str(edge.get("target", "")).strip()
			if not source or not target:
				continue
			attrs = {
				k: ActorGraphRAGBuilder._sanitize_graph_attr(v)
				for k, v in edge.items()
				if k not in ["source", "target"]
			}
			graph.add_edge(source, target, **attrs)

		return graph

	def _to_neo4j_props(self, obj: Dict[str, Any], drop_keys: Optional[Set[str]] = None) -> Dict[str, Any]:
		props: Dict[str, Any] = {}
		drop_keys = drop_keys or set()
		for k, v in obj.items():
			if k in drop_keys:
				continue
			if v is None:
				props[k] = ""
			elif isinstance(v, (str, int, float, bool)):
				props[k] = v
			else:
				props[k] = json.dumps(v, ensure_ascii=False)
		return props

	def _write_case_to_neo4j(
		self,
		dataset_name: str,
		case_id: str,
		nodes: List[Dict[str, Any]],
		edges: List[Dict[str, Any]],
		vectors: List[Dict[str, Any]],
		actor_index: Dict[str, List[str]]
	) -> Dict[str, Any]:
		if not self._neo4j_enabled():
			return {"enabled": False}

		node_map = {
			str(n.get("node_id", "")): n
			for n in nodes
			if isinstance(n, dict) and str(n.get("node_id", "")).strip()
		}

		vector_by_event = {
			str(v.get("event_id", "")): v
			for v in vectors
			if (
				isinstance(v, dict)
				and str(v.get("event_id", "")).strip()
				and str(v.get("content_type", "event_step")) == "event_step"
			)
		}

		def node_uid(node_id: str) -> str:
			# Neo4j唯一键包含case维度，避免不同case中相同event_id被覆盖。
			return f"{dataset_name}::{case_id}::{node_id}"

		event_dim = 0
		if vectors and isinstance(vectors[0].get("embedding", []), list):
			event_dim = len(vectors[0]["embedding"])

		with self.neo4j_driver.session(database=self.neo4j_database) as session:
			session.run("CREATE CONSTRAINT case_uid IF NOT EXISTS FOR (c:Case) REQUIRE c.uid IS UNIQUE")
			session.run("CREATE CONSTRAINT actor_uid IF NOT EXISTS FOR (a:Actor) REQUIRE a.uid IS UNIQUE")
			session.run("CREATE CONSTRAINT event_uid IF NOT EXISTS FOR (e:Event) REQUIRE e.uid IS UNIQUE")

			# 幂等重写：先删除当前case旧节点和关系，防止历史关系类型残留。
			session.run(
				"""
				MATCH (n)
				WHERE n.dataset = $dataset_name
				  AND n.case_id = $case_id
				  AND (n:Case OR n:Actor OR n:Event)
				DETACH DELETE n
				""",
				dataset_name=dataset_name,
				case_id=case_id
			)

			for node in nodes:
				if not isinstance(node, dict):
					continue
				node_id = str(node.get("node_id", "")).strip()
				if not node_id:
					continue

				node_type = str(node.get("node_type", "")).strip().lower()
				uid = node_uid(node_id)
				props = self._to_neo4j_props(node, drop_keys={"node_id", "node_type"})
				props["uid"] = uid
				props["dataset"] = dataset_name

				if node_type == "case":
					session.run(
						"MERGE (n:Case {uid: $uid}) SET n += $props",
						uid=uid,
						props=props
					)
				elif node_type == "actor":
					actor_key = str(node.get("actor_key", "")).strip()
					chain_events = actor_index.get(actor_key, []) if actor_key else []
					props["chain_length"] = len(chain_events)
					props["chain_event_ids"] = chain_events
					session.run(
						"MERGE (n:Actor {uid: $uid}) SET n += $props",
						uid=uid,
						props=props
					)
				elif node_type == "event":
					event_id = str(node.get("event_id", "")).strip()
					vec_row = vector_by_event.get(event_id, {})
					embedding = vec_row.get("embedding", []) if isinstance(vec_row, dict) else []
					if isinstance(embedding, list) and embedding:
						props["embedding"] = embedding
					session.run(
						"MERGE (n:Event {uid: $uid}) SET n += $props",
						uid=uid,
						props=props
					)

			for edge in edges:
				if not isinstance(edge, dict):
					continue
				source = str(edge.get("source", "")).strip()
				target = str(edge.get("target", "")).strip()
				edge_type = str(edge.get("edge_type", "")).strip()
				if not source or not target or not edge_type:
					continue

				source_node = node_map.get(source, {})
				target_node = node_map.get(target, {})
				s_label = str(source_node.get("node_type", "")).strip().capitalize()
				t_label = str(target_node.get("node_type", "")).strip().capitalize()
				if not s_label or not t_label:
					continue

				if not edge_type.replace("_", "").isalnum():
					continue

				rel_query = (
					f"MATCH (s:{s_label} {{uid: $s_uid}}), (t:{t_label} {{uid: $t_uid}}) "
					f"MERGE (s)-[r:{edge_type}]->(t) "
					"SET r += $props"
				)
				session.run(
					rel_query,
					s_uid=node_uid(source),
					t_uid=node_uid(target),
					props=self._to_neo4j_props(edge, drop_keys={"source", "target", "edge_type"})
				)

		return {
			"enabled": True,
			"uri": self.neo4j_uri,
			"database": self.neo4j_database,
			"vector_dimensions": event_dim
		}

	def build_case(self, case_dir: Path, dataset_name: str) -> Dict[str, Any]:
		# 单案例构建：读取输入 -> 构图 -> 向量化 -> 落盘。
		case_id = case_dir.name
		summarizer_path = case_dir / "summarizer_business_chain.json"
		final_result_path = case_dir / "case_analysis.json"

		summarizer_obj = self._read_json(summarizer_path, {"steps": []})
		business_steps = summarizer_obj.get("steps", []) if isinstance(summarizer_obj, dict) else []

		if not isinstance(business_steps, list) or not business_steps:
			raise RuntimeError(f"{case_id}: business chain steps not found or empty")

		nodes, edges, actor_index, step_to_event, actor_chain_context_map, business_events = self._build_case_graph_data(
			case_id=case_id,
			business_chain=summarizer_obj
		)

		vectors: List[Dict[str, Any]] = []
		embed_ok = 0
		embed_fail = 0
		cache_hit = 0

		for raw_event in business_events:
			# 每个事件向量都保留actor_keys，支持按actor过滤检索。
			if not isinstance(raw_event, dict):
				continue

			event_id = str(raw_event.get("event_id", "")).strip()
			if not event_id:
				continue

			base_text = self._event_to_text(raw_event)
			chain_contexts = []
			for ak in self._extract_actor_keys(raw_event):
				ctx = actor_chain_context_map.get(ak, {}).get(event_id)
				if isinstance(ctx, dict):
					chain_contexts.append(ctx)

			text = self._merge_event_with_chain_text(base_text, chain_contexts)
			text_hash = self._hash_text(text)
			if text_hash in self.embedding_cache:
				cache_hit += 1

			emb = self._embed_text(text)
			if not emb:
				embed_fail += 1
				continue

			embed_ok += 1
			actors = self._extract_actor_keys(raw_event)
			vectors.append({
				"vector_id": f"{case_id}::{event_id}",
				"content_type": "event_step",
				"case_id": case_id,
				"event_id": event_id,
				"actor_keys": actors,
				"actor_chain_contexts": chain_contexts,
				"text": text,
				"text_hash": text_hash,
				"embedding": emb,
			})

		case_output_dir = self.output_root / dataset_name / case_id
		case_output_dir.mkdir(parents=True, exist_ok=True)

		with open(case_output_dir / "graph_nodes.json", "w", encoding="utf-8") as f:
			json.dump(nodes, f, ensure_ascii=False, indent=2)
		with open(case_output_dir / "graph_edges.json", "w", encoding="utf-8") as f:
			json.dump(edges, f, ensure_ascii=False, indent=2)
		with open(case_output_dir / "actor_index.json", "w", encoding="utf-8") as f:
			json.dump(actor_index, f, ensure_ascii=False, indent=2)
		with open(case_output_dir / "vectors.jsonl", "w", encoding="utf-8") as f:
			for row in vectors:
				f.write(json.dumps(row, ensure_ascii=False) + "\n")

		# 同步落地NetworkX图，便于后续图算法和可视化工具直接加载。
		graph = self._to_networkx_graph(nodes, edges)
		nx.write_gml(graph, case_output_dir / "graph.gml")

		metadata = {
			"schema_version": "1.0.0",
			"dataset": dataset_name,
			"case_id": case_id,
			"embedding_model": self.EMBEDDING_MODEL,
			"api_base": SimulationConfig.BASE_URL,
			"input_files": {
				"summarizer_business_chain": str(summarizer_path),
				"case_analysis": str(final_result_path)
			},
			"counts": {
				"nodes": len(nodes),
				"edges": len(edges),
				"graph_nodes": graph.number_of_nodes(),
				"graph_edges": graph.number_of_edges(),
				"events": len(business_events),
				"vectors": len(vectors),
				"actors": len(actor_index)
			},
			"embedding_stats": {
				"success": embed_ok,
				"failed": embed_fail,
				"cache_hit": cache_hit
			},
			"step_to_event": step_to_event
		}

		metadata["actor_chain_summary"] = {
			actor_key: {
				"events": event_ids,
				"chain_length": len(event_ids)
			}
			for actor_key, event_ids in actor_index.items()
		}

		neo4j_result = self._write_case_to_neo4j(
			dataset_name=dataset_name,
			case_id=case_id,
			nodes=nodes,
			edges=edges,
			vectors=vectors,
			actor_index=actor_index
		)
		metadata["neo4j"] = neo4j_result

		with open(case_output_dir / "metadata.json", "w", encoding="utf-8") as f:
			json.dump(metadata, f, ensure_ascii=False, indent=2)

		return metadata

	def build_dataset(self, dataset_dir: str, case_id: Optional[str] = None) -> Dict[str, Any]:
		# 数据分片策略：按case目录分片处理；每个case独立失败隔离。
		dataset_path = Path(dataset_dir)
		if not dataset_path.exists() or not dataset_path.is_dir():
			raise RuntimeError(f"dataset directory not found: {dataset_dir}")

		dataset_name = dataset_path.name
		if case_id:
			case_path = dataset_path / case_id
			if not case_path.exists() or not case_path.is_dir():
				raise RuntimeError(f"{case_id} not found in {dataset_dir}")
			case_dirs = [case_path]
		else:
			case_dirs = sorted(
				[d for d in dataset_path.iterdir() if d.is_dir() and d.name.startswith("case")],
				key=lambda p: p.name
			)

		summary = {
			"dataset": dataset_name,
			"total_cases": len(case_dirs),
			"success_cases": 0,
			"failed_cases": 0,
			"case_results": [],
		}

		start_time = time.time()
		for case_dir in case_dirs:
			# 单案例失败不影响其余案例，便于全量跑批稳定完成。
			try:
				case_meta = self.build_case(case_dir=case_dir, dataset_name=dataset_name)
				summary["success_cases"] += 1
				summary["case_results"].append({
					"case_id": case_dir.name,
					"status": "success",
					"counts": case_meta.get("counts", {}),
					"embedding_stats": case_meta.get("embedding_stats", {})
				})
				print(f"[build] {case_dir.name} success")
			except Exception as e:
				summary["failed_cases"] += 1
				summary["case_results"].append({
					"case_id": case_dir.name,
					"status": "failed",
					"error": str(e)
				})
				print(f"[build] {case_dir.name} failed: {e}")

		self._save_embedding_cache()
		summary["elapsed_seconds"] = round(time.time() - start_time, 3)

		out_dir = self.output_root / dataset_name
		out_dir.mkdir(parents=True, exist_ok=True)
		with open(out_dir / "build_summary.json", "w", encoding="utf-8") as f:
			json.dump(summary, f, ensure_ascii=False, indent=2)

		with open(out_dir / "RAG_design_and_sharding.md", "w", encoding="utf-8") as f:
			f.write(self._build_rag_design_markdown(summary, dataset_name))

		return summary

	def _build_rag_design_markdown(self, summary: Dict[str, Any], dataset_name: str) -> str:
		"""生成RAG设计说明：分片策略、索引结构、召回流程与输出约定。"""
		total_cases = summary.get("total_cases", 0)
		success_cases = summary.get("success_cases", 0)
		failed_cases = summary.get("failed_cases", 0)

		total_events = 0
		total_vectors = 0
		total_actors = 0
		for row in summary.get("case_results", []):
			counts = row.get("counts", {}) if isinstance(row, dict) else {}
			total_events += int(counts.get("events", 0) or 0)
			total_vectors += int(counts.get("vectors", 0) or 0)
			total_actors += int(counts.get("actors", 0) or 0)

		lines = [
			"# GraphRAG Sharding and Mechanism",
			"",
			f"- Dataset: `{dataset_name}`",
			f"- Total cases: {total_cases}",
			f"- Success cases: {success_cases}",
			f"- Failed cases: {failed_cases}",
			f"- Total events (successful shards): {total_events}",
			f"- Total vectors (successful shards): {total_vectors}",
			f"- Total actor keys (successful shards): {total_actors}",
			"",
			"## Sharding Strategy",
			"",
			"1. First-level shard: case-level. Each `caseX` is processed independently and written to one shard folder.",
			"2. Second-level view shard: actor-centric index inside case shard (`actor_index.json`).",
			"3. Failure isolation: one case failure does not stop other shards.",
			"",
			"## Graph Schema",
			"",
			"- Node types: `case`, `actor`, `event`.",
			"- Edge types:",
			"  - `CASE_HAS_EVENT`",
			"  - `CASE_HAS_ACTOR`",
			"  - `ACTOR_PARTICIPATES_EVENT`",
			"  - `ACTOR_NEXT_EVENT` (actor-specific ordered chain)",
			"  - `BUSINESS_NEXT_EVENT` (business step order chain)",
			"  - `REQUIRES_EVENT` (non-sequential business prerequisite)",
			"",
			"## Vectorization Design",
			"",
			"1. Granularity: event-level embeddings with actor-chain context.",
			"2. Model: `text-embedding-3-large`.",
			"3. API endpoint: `{base_url}/embeddings` via OpenAI client.",
			"4. Cache key: SHA-256 hash of flattened event text.",
			"5. Multi-actor ownership: one event vector can belong to multiple actor keys.",
			"6. Chain-aware text: each event embedding text includes actor chain position and prev/next event ids.",
			"",
			"## Retrieval Flow (GraphRAG)",
			"",
			"1. Start from one case and fetch its ordered event chain from Neo4j.",
			"2. Optional actor filter by normalized actor key.",
			"3. Expand graph context around case events using inbound/outbound edges.",
			"4. Return `hits`, `subgraph_nodes`, `subgraph_edges`, and `context_text`.",
			"",
			"## Case Shard Output Files",
			"",
			"- `graph_nodes.json`: graph nodes",
			"- `graph_edges.json`: graph edges",
			"- `graph.gml`: NetworkX graph export",
			"- `vectors.jsonl`: event embeddings",
			"- `actor_index.json`: actor -> event ids",
			"- `metadata.json`: shard statistics and build metadata",
			"",
			"## Notes",
			"",
			"- Event vectors are still generated and stored for future offline analysis.",
			"- Online retrieval now keeps only case-based Neo4j chain mode.",
			"",
			"## Neo4j Optional Backend",
			"",
			"- Enable by passing `--neo4j_uri`, `--neo4j_user`, `--neo4j_password`.",
			"- Event embeddings are stored on `(:Event {embedding: [...]})`.",
		]
		return "\n".join(lines)


	@staticmethod
	def _serialize_neo4j_node(node: Any) -> Dict[str, Any]:
		if node is None:
			return {}
		if isinstance(node, dict):
			result = dict(node)
			result.pop("embedding", None)
			return result
		props = getattr(node, "_properties", {}) or {}
		labels = list(getattr(node, "labels", []))
		result = dict(props)
		result.pop("embedding", None)
		result["labels"] = labels
		return result

	@staticmethod
	def _serialize_neo4j_relationship(rel: Any) -> Dict[str, Any]:
		if rel is None:
			return {}
		props = getattr(rel, "_properties", {}) or {}
		return {
			"edge_type": getattr(rel, "type", ""),
			"source_element_id": getattr(rel, "start_node", None).element_id if getattr(rel, "start_node", None) else "",
			"target_element_id": getattr(rel, "end_node", None).element_id if getattr(rel, "end_node", None) else "",
			**dict(props)
		}


	def _query_case_chain_neo4j(
		self,
		dataset_name: str,
		case_id: str,
		top_k: int = 50,
		actor_key: Optional[str] = None
	) -> Dict[str, Any]:
		"""案例链路模式：从case起点拉取事务链，不依赖向量索引。"""
		if not self._neo4j_enabled():
			raise RuntimeError("neo4j backend is not enabled")

		actor_filter = self._normalize_actor_key(actor_key) if actor_key else None

		with self.neo4j_driver.session(database=self.neo4j_database) as session:
			rows = session.run(
				"""
				MATCH (c:Case {dataset: $dataset_name, case_id: $case_id})-[:CASE_HAS_EVENT]->(e:Event)
				OPTIONAL MATCH (a:Actor)-[:ACTOR_PARTICIPATES_EVENT]->(e)
				WHERE a.dataset = $dataset_name AND a.case_id = $case_id
				WITH e, collect(DISTINCT a.actor_key) AS actor_keys
				WHERE $actor_key IS NULL OR $actor_key IN actor_keys
				RETURN e, actor_keys
				ORDER BY
				  CASE WHEN e.timestamp STARTS WITH 'T' THEN toInteger(substring(e.timestamp, 1)) ELSE 2147483647 END,
				  e.event_id
				LIMIT $top_k
				""",
				dataset_name=dataset_name,
				case_id=case_id,
				actor_key=actor_filter,
				top_k=top_k
			).data()

			hits: List[Dict[str, Any]] = []
			for row in rows:
				e_node = self._serialize_neo4j_node(row.get("e"))
				hits.append({
					"score": None,
					"event_id": e_node.get("event_id", ""),
					"vector_id": e_node.get("uid", ""),
					"actor_keys": row.get("actor_keys", []),
					"text": e_node.get("action", ""),
					"uid": e_node.get("uid", "")
				})

			# 用命中事件作为种子，扩展局部子图。
			node_seen: Set[str] = set()
			edge_seen: Set[Tuple[str, str, str]] = set()
			subgraph_nodes: List[Dict[str, Any]] = []
			subgraph_edges: List[Dict[str, Any]] = []

			for hit in hits:
				uid = str(hit.get("uid", "")).strip()
				if not uid:
					continue

				rec = session.run(
					"""
					MATCH (e:Event {uid: $uid})
					OPTIONAL MATCH (src)-[rin]->(e)
					OPTIONAL MATCH (e)-[rout]->(dst)
					RETURN e,
					       collect(DISTINCT src) AS src_nodes,
					       collect(DISTINCT rin) AS in_rels,
					       collect(DISTINCT dst) AS dst_nodes,
					       collect(DISTINCT rout) AS out_rels
					""",
					uid=uid
				).single()

				if not rec:
					continue

				for n in [rec.get("e")] + rec.get("src_nodes", []) + rec.get("dst_nodes", []):
					n_obj = self._serialize_neo4j_node(n)
					n_uid = str(n_obj.get("uid", "")).strip()
					if n_uid and n_uid not in node_seen:
						subgraph_nodes.append(n_obj)
						node_seen.add(n_uid)

				for rel in rec.get("in_rels", []) + rec.get("out_rels", []):
					r_obj = self._serialize_neo4j_relationship(rel)
					k = (
						str(r_obj.get("source_element_id", "")),
						str(r_obj.get("target_element_id", "")),
						str(r_obj.get("edge_type", ""))
					)
					if all(k) and k not in edge_seen:
						subgraph_edges.append(r_obj)
						edge_seen.add(k)

		context_lines = [
			f"event_id={h['event_id']} | actor_keys={h['actor_keys']} | text={h['text']}"
			for h in hits
		]

		return {
			"query_backend": "neo4j_case_chain",
			"dataset": dataset_name,
			"case_id": case_id,
			"question": None,
			"top_k": top_k,
			"actor_filter": actor_key,
			"hits": hits,
			"subgraph_nodes": subgraph_nodes,
			"subgraph_edges": subgraph_edges,
			"context_text": "\n".join(context_lines)
		}

	def query_case(
		self,
		dataset_name: str,
		case_id: str,
		top_k: int = 5,
		actor_key: Optional[str] = None
	) -> Dict[str, Any]:
		# 仅保留基于案例的Neo4j链路检索。
		return self._query_case_chain_neo4j(dataset_name, case_id, top_k, actor_key)


def main() -> None:
	parser = argparse.ArgumentParser(description="Actor-centric GraphRAG builder and query tool")
	parser.add_argument("--mode", choices=["build", "query"], required=True)
	parser.add_argument("--dataset_dir", default="data/cases")
	parser.add_argument("--dataset_name", default=None)
	parser.add_argument("--case_id", default=None)
	parser.add_argument("--top_k", type=int, default=5)
	parser.add_argument("--actor_key", default=None)
	parser.add_argument("--output_root", default="simulation_results/graph_rag")
	parser.add_argument("--max_retries", type=int, default=3)
	parser.add_argument("--neo4j_uri", default=None)
	parser.add_argument("--neo4j_user", default=None)
	parser.add_argument("--neo4j_password", default=None)
	parser.add_argument("--neo4j_database", default="neo4j")
	args = parser.parse_args()

	rag = ActorGraphRAGBuilder(
		api_key=SimulationConfig.API_KEY,
		base_url=SimulationConfig.BASE_URL,
		max_retries=args.max_retries,
		output_root=args.output_root,
		neo4j_uri=args.neo4j_uri,
		neo4j_user=args.neo4j_user,
		neo4j_password=args.neo4j_password,
		neo4j_database=args.neo4j_database
	)
	try:
		if args.mode == "build":
			summary = rag.build_dataset(args.dataset_dir, case_id=args.case_id)
			print(json.dumps(summary, ensure_ascii=False, indent=2))
			return

		if args.mode == "query":
			dataset_name = args.dataset_name or Path(args.dataset_dir).name
			if not args.case_id:
				raise RuntimeError("--case_id is required in query mode")

			result = rag.query_case(
				dataset_name=dataset_name,
				case_id=args.case_id,
				top_k=args.top_k,
				actor_key=args.actor_key
			)
			print(json.dumps(result, ensure_ascii=False, indent=2))
	finally:
		rag.close()


if __name__ == "__main__":
	main()
