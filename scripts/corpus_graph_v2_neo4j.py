"""Идемпотентная публикация поколения графа RESEARCH с проверкой физической цели."""

from collections import Counter
from dataclasses import dataclass
import json
import os
import re
import subprocess
from urllib.parse import urlsplit

from neo4j import GraphDatabase, READ_ACCESS
from tqdm import tqdm

import corpus_graph_payload as graph
from shared_concepts_v2_pipeline import RESEARCH_GRAPH_NAMESPACE as NAMESPACE

SHARED_URI = "bolt://127.0.0.1:17687"
SHARED_CONTAINER = "article-analysis-neo4j-1"
SHARED_DATABASE = "neo4j"
SHARED_VOLUME = "article-analysis_neo4j_data"
SHARED_PROXY = "article-analysis-neo4j-bolt-proxy-1"
SHARED_NETWORK = "article-analysis_backend"
BOOTSTRAP_WORKERS = 4
V2_RELATIONSHIP_TYPES = ("RELEX_MENTIONS", "RELEX_REL", "HAS_SHARED_CONCEPT")
APPEND_BATCH_ROWS = 50
APPEND_MAX_BYTES = 64 * 1024**2
CORPUS200_MAX_BYTES = 384 * 1024**2
SHARED_DOCKER_URI = "bolt://neo4j:7687"


class AppendBudgetExceeded(ValueError):
    """План превышает допуск до первой записи."""


def isolated_corpus_namespace(namespace):
    return re.fullmatch(
        r"corpus500_(?:random|balanced|paired_abstract|paired_fulltext|smoke_[a-z0-9_]{1,48})",
        namespace,
    ) is not None


def is_memory_failure(error):
    return str(getattr(error, "code", "")).endswith(".MemoryPoolOutOfMemoryError")


@dataclass(frozen=True)
class Target:
    uri: str
    database: str
    container: str
    allow_shared_neo4j: bool = False

    def record(self):
        # Разрешение проверяется при каждом запуске и не меняет идентичность цели resume.
        return dict(uri=self.uri, database=self.database, container=self.container)


CORPUS200_TARGET = Target(SHARED_URI, SHARED_DATABASE, SHARED_CONTAINER, True)


def docker_container(name):
    container, = json.loads(subprocess.check_output(["docker", "inspect", "--type", "container", name]))
    return container


def verify_shared_route(container, labels, data_mounts):
    proxy = docker_container(SHARED_PROXY)
    proxy_labels = proxy["Config"].get("Labels") or {}
    exposed = proxy["NetworkSettings"]["Ports"].get("17687/tcp") or []
    backend = container["NetworkSettings"]["Networks"].get(SHARED_NETWORK) or {}
    forwarded = proxy["NetworkSettings"]["Networks"].get(SHARED_NETWORK) or {}
    if (labels.get("com.docker.compose.project") != "article-analysis"
            or labels.get("com.docker.compose.service") != "neo4j"
            or [mount.get("Name") for mount in data_mounts] != [SHARED_VOLUME]
            or proxy["Name"] != "/" + SHARED_PROXY or not proxy["State"]["Running"]
            or proxy_labels.get("com.docker.compose.project") != "article-analysis"
            or proxy_labels.get("com.docker.compose.service") != "neo4j-bolt-proxy"
            or proxy["Config"]["Cmd"] != ["TCP-LISTEN:17687,fork,reuseaddr", "TCP:neo4j:7687"]
            or {"HostIp": "127.0.0.1", "HostPort": "17687"} not in exposed
            or not backend.get("NetworkID") or backend["NetworkID"] != forwarded.get("NetworkID")
            or "neo4j" not in (backend.get("Aliases") or ())):
        raise ValueError("The shared Bolt proxy, Neo4j container or data volume differs from the approved target")


def inspect_target(target):
    uri = urlsplit(target.uri)
    if (uri.scheme != "bolt" or uri.hostname != "127.0.0.1" or not uri.port
            or uri.username or uri.password or uri.query or uri.fragment or uri.path
            or not re.fullmatch(r"[a-z][a-z0-9.-]{0,62}", target.database) or target.database == "system"
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", target.container)):
        raise ValueError("Use an explicitly named local Docker container and its user database over 127.0.0.1 Bolt")
    approved_shared = (target.uri, target.database, target.container) == (SHARED_URI, SHARED_DATABASE, SHARED_CONTAINER)
    if target.allow_shared_neo4j and not approved_shared:
        raise ValueError("--allow-shared-neo4j applies only to the explicitly approved shared target")
    container = docker_container(target.container)
    labels = container["Config"].get("Labels") or {}
    data_mounts = [mount for mount in container["Mounts"] if mount["Destination"] == "/data"]
    is_shared = (uri.port == 17687 or container["Name"] == "/" + SHARED_CONTAINER
            or labels.get("com.docker.compose.project") == "article-analysis"
            or any(SHARED_VOLUME in str(mount) for mount in data_mounts))
    if is_shared and not (approved_shared and target.allow_shared_neo4j):
        raise ValueError("MAIN/shared local Neo4j requires the exact approved target and --allow-shared-neo4j")
    if (container["Name"] != "/" + target.container or not container["State"]["Running"]
            or not container["Config"]["Image"].split("/")[-1].startswith("neo4j:")):
        raise ValueError("Expected a running Neo4j container")
    if is_shared:
        verify_shared_route(container, labels, data_mounts)
        return container["Id"]
    ports = container["NetworkSettings"]["Ports"].get("7687/tcp") or []
    if {"HostIp": "127.0.0.1", "HostPort": str(uri.port)} not in ports:
        raise ValueError("Bolt does not map directly to the specified RESEARCH container on loopback")
    return container["Id"]


def read_credentials(env_file):
    values = {}
    if env_file:
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            match = re.fullmatch(r"\s*(NEO4J_(?:USER|PASSWORD))\s*=\s*(.*?)\s*", line)
            if match:
                values[match[1]] = match[2].strip("\"'")
    user = os.environ.get("NEO4J_USER", values.get("NEO4J_USER", "neo4j"))
    password = os.environ.get("NEO4J_PASSWORD", values.get("NEO4J_PASSWORD"))
    if not password:
        raise ValueError("Set NEO4J_PASSWORD or use --neo4j-env for the selected local database")
    return user, password


def connect(target, env_file):
    inspect_target(target)
    return _connect(target.uri, target.database, env_file)


def connect_shared_docker(target):
    if target != CORPUS200_TARGET:
        raise ValueError("Airflow requires the approved shared Neo4j target")
    # Служба Bolt доступна только в приватной сети Compose. Родительский payload
    # также побайтно сверяется с базой до первой записи.
    return _connect(SHARED_DOCKER_URI, target.database, None)


def _connect(uri, database, env_file):
    driver = GraphDatabase.driver(uri, auth=read_credentials(env_file), connection_timeout=10)
    try:
        with driver.session(database=database, default_access_mode=READ_ACCESS) as session:
            data = session.run("RETURN 1").consume().database
            if data != database:
                raise ValueError("Neo4j connection resolved to a different database")
        return driver
    except BaseException:
        driver.close()
        raise


def count_payload(nodes, edges):
    return dict(nodes=dict(Counter(row["label"] for row in nodes.values())),
                relationships=dict(Counter(row["type"] for row in edges.values())))


def counts(tx, namespace=None):
    if namespace is not None:
        return dict(
            nodes={r["labels"][0]: r["count"] for r in tx.run(
                "MATCH (n {namespace:$ns}) RETURN labels(n) AS labels, count(n) AS count", ns=namespace)},
            relationships={r["kind"]: r["count"] for r in tx.run(
                "MATCH ()-[r {namespace:$ns}]->() RETURN type(r) AS kind, count(r) AS count", ns=namespace)},
        )
    return dict(
        nodes={record["labels"][0] if len(record["labels"]) == 1 else tuple(record["labels"]): record["count"]
               for record in tx.run("MATCH (n) RETURN labels(n) AS labels, count(n) AS count")},
        relationships={record["kind"]: record["count"] for record in tx.run(
            "MATCH ()-[r]->() RETURN type(r) AS kind, count(r) AS count")},
    )


def isolated(tx, namespace=None):
    if namespace is not None:
        actual = counts(tx, namespace)
        if actual["relationships"].keys() - set(V2_RELATIONSHIP_TYPES):
            raise ValueError("Unexpected relationship types in corpus namespace")
        return actual
    # Старый Corpus200 допускает только явно разрешённые новые корпуса рядом.
    # Остальные внешние данные по-прежнему запрещают историческую публикацию.
    allowed = False
    original = tx
    class HistoricalIsolation:
        def run(self, query, **kwargs):
            rows = original.run(query, **kwargs)
            def retained():
                nonlocal allowed
                for row in rows:
                    ns = row["properties"].get("namespace", "")
                    if isolated_corpus_namespace(ns):
                        allowed = True
                    else:
                        yield row
            return retained()
    snapshot = graph.outside_snapshot(HistoricalIsolation(), NAMESPACE)
    if snapshot["nodes"] or snapshot["relationships"]:
        raise ValueError("RESEARCH graph publication requires a database empty outside the V2 namespace")
    actual = counts(tx, NAMESPACE) if allowed else counts(tx)
    unexpected = actual["relationships"].keys() - set(V2_RELATIONSHIP_TYPES)
    if unexpected:
        raise ValueError(f"Database contains relationship types outside the current V2 profile: {sorted(unexpected)}")
    return actual


def verify(tx, payload, namespace=None):
    actual = isolated(tx, namespace)
    if actual != payload["expected"]:
        raise ValueError(f"Neo4j aggregate mismatch: expected {payload['expected']}; found {actual}")
    if namespace is not None:
        # Обёртка показывает фактически прочитанные строки, сохраняя исходную проверку.
        original = tx
        class ProgressTransaction:
            def run(self, query, **kwargs):
                rows = original.run(query, **kwargs)
                if query in (graph.READ_NODES, graph.READ_EDGES):
                    total = len(payload["nodes"] if query == graph.READ_NODES else payload["edges"])
                    return tqdm(rows, total=total, desc="Validation read-back", unit="object")
                return rows
        tx = ProgressTransaction()
    checked, _ = graph.verify_neo4j(tx, namespace or NAMESPACE, payload["nodes"], payload["edges"])
    return dict(counts=actual, readback=checked)


def bootstrap(driver, database, payload, *, workers=BOOTSTRAP_WORKERS):
    with driver.session(database=database, default_access_mode=READ_ACCESS) as session:
        session.execute_read(isolated)
    result = graph.import_neo4j(driver, database, NAMESPACE, payload["nodes"], payload["edges"], workers=workers,
                               relationship_types=V2_RELATIONSHIP_TYPES)
    with driver.session(database=database, default_access_mode=READ_ACCESS) as session:
        return result | session.execute_read(verify, payload)


def changed_payload(previous, target):
    remove_nodes, remove_edges = {}, {}
    put_nodes, put_edges = {}, {}
    anchor = previous["anchor"]
    if target["anchor"] != anchor:
        raise ValueError("The frozen generation anchor cannot move")
    if any(row["type"] not in V2_RELATIONSHIP_TYPES for payload in (previous, target)
           for row in payload["edges"].values()):
        raise ValueError("Append contains relationships outside the current V2 profile")
    for key, row in previous["nodes"].items():
        new = target["nodes"].get(key)
        if key == anchor:
            generation_fields = {"scv2_generation", "scv2_catalog_sha256"}
            stable = lambda item: {name: value for name, value in item["properties"].items()
                                   if name not in generation_fields}
            if new is None or row["label"] != new["label"] or stable(row) != stable(new):
                raise ValueError("Append cannot change the frozen anchor document")
        elif new is not None and new["label"] != row["label"]:
            raise ValueError(f"Append cannot change an existing node label: {key}")
        elif row["label"] != "RELEXConcept" and new != row:
            raise ValueError(f"Append cannot change existing document or entity: {key}")
        if new is None:
            remove_nodes[key] = row
    for key, row in previous["edges"].items():
        new = target["edges"].get(key)
        if new is not None and new["type"] != row["type"]:
            raise ValueError(f"Append cannot change an existing relationship type: {key}")
        if row["type"] != "HAS_SHARED_CONCEPT" and new != row:
            raise ValueError(f"Append cannot change existing facts or mentions: {key}")
        if new is None or (new["head"], new["tail"]) != (row["head"], row["tail"]):
            remove_edges[key] = row
    put_nodes.update({key: row for key, row in target["nodes"].items() if previous["nodes"].get(key) != row})
    put_edges.update({key: row for key, row in target["edges"].items() if previous["edges"].get(key) != row})
    return remove_nodes, remove_edges, put_nodes, put_edges


def run_batches(tx, query, rows, bar, progress=None, namespace=None):
    for start in range(0, len(rows), APPEND_BATCH_ROWS):
        batch = rows[start:start+APPEND_BATCH_ROWS]
        matched = tx.run(query, rows=batch, ns=namespace or NAMESPACE).single(strict=True)["n"]
        if matched != len(batch):
            raise ValueError("Neo4j mutation did not match its planned keys")
        bar.update(len(batch))
        if progress is not None:
            progress("publish", bar.n, bar.total)


def property_patch(row, before):
    if before is None:
        return row
    old, new = before["properties"], row["properties"]
    return row | {"properties": {"key": new["key"]} |
                  {name: new.get(name) for name in old.keys() | new.keys() if old.get(name) != new.get(name)}}


def append_properties(previous, target):
    remove_nodes, remove_edges, put_nodes, put_edges = changed_payload(previous, target)
    nodes = [property_patch(row, previous["nodes"].get(key)) for key, row in put_nodes.items()]
    edges = [property_patch(row, previous["edges"].get(key) if key not in remove_edges else None)
             for key, row in put_edges.items()]
    # Бюджет размера параметров и старых значений для удаления. Это нижняя
    # оценка: системная память транзакции Neo4j включает блокировки и индексы.
    estimated = sum(len(graph.dumps(row).encode("utf-8"))
                    for group in (remove_nodes.values(), remove_edges.values(), nodes, edges) for row in group)
    return remove_nodes, remove_edges, nodes, edges, estimated


def publish_append(driver, database, previous, target, *, max_bytes=None, progress=None, namespace=None):
    if max_bytes is None:
        max_bytes = APPEND_MAX_BYTES
    if previous is None:
        remove_nodes, remove_edges = {}, {}
        put_nodes, put_edges = list(target["nodes"].values()), list(target["edges"].values())
        estimated = sum(len(graph.dumps(row).encode("utf-8"))
                        for rows in (put_nodes, put_edges) for row in rows)
    else:
        remove_nodes, remove_edges, put_nodes, put_edges, estimated = append_properties(previous, target)
    size = sum(map(len, (remove_nodes, remove_edges, put_nodes, put_edges)))
    if namespace is not None:
        if not isolated_corpus_namespace(namespace):
            raise ValueError("Invalid isolated corpus namespace")
        for payload in (previous, target):
            if payload is not None and any(
                    row["properties"].get("namespace") != namespace
                    for kind in ("nodes", "edges") for row in payload[kind].values()):
                raise ValueError("Payload namespace differs from publication scope")

    def generation(tx, lock=False):
        locking = "SET n._scv2_append_lock = true REMOVE n._scv2_append_lock " if lock else ""
        return tx.run("MATCH (n:RELEXDocument {key:$key, namespace:$ns}) " + locking +
                      "RETURN n.scv2_generation AS generation", key=previous["anchor"],
                      ns=namespace or NAMESPACE).single(strict=True)["generation"]

    def preflight(tx):
        if previous is None:
            actual = isolated(tx, namespace)
            if not actual["nodes"] and not actual["relationships"]:
                if estimated > max_bytes:
                    raise AppendBudgetExceeded("Corpus200 bootstrap exceeds its transaction budget")
                return None
            return dict(status="PASS", mutations=0, **verify(tx, target, namespace))
        marker = generation(tx)
        if marker == target["generation"]:
            return dict(status="PASS", mutations=0, **verify(tx, target, namespace))
        if marker != previous["generation"]:
            raise ValueError("Neo4j is not at the parent generation")
        if estimated > max_bytes:
            raise AppendBudgetExceeded("Neo4j atomic append budget exceeded; use smaller sequential generations")
        verify(tx, previous, namespace)
        return None

    def transaction(tx):
        if previous is None:
            replay = preflight(tx)
            if replay is not None:
                return replay
        else:
            marker = generation(tx, lock=True)
            if marker == target["generation"]:
                return dict(status="PASS", mutations=0, **verify(tx, target, namespace))
            if marker != previous["generation"]:
                raise ValueError("Neo4j is not at the parent generation")
        with tqdm(total=size, desc="Neo4j atomic append", unit="object") as bar:
            run_batches(tx, "UNWIND $rows AS key MATCH ()-[r:HAS_SHARED_CONCEPT {key:key, namespace:$ns}]->() "
                        "DELETE r RETURN count(r) AS n", sorted(remove_edges), bar, progress, namespace)
            run_batches(tx, "UNWIND $rows AS key MATCH (n:RELEXConcept {key:key, namespace:$ns}) "
                        "DELETE n RETURN count(n) AS n", sorted(remove_nodes), bar, progress, namespace)
            for kind in graph.LABELS:
                run_batches(tx, f"UNWIND $rows AS row MERGE (n:{kind} {{key:row.properties.key,namespace:$ns}}) "
                            "SET n += row.properties RETURN count(n) AS n",
                            [row for row in put_nodes if row["label"] == kind], bar, progress, namespace)
            for kind in V2_RELATIONSHIP_TYPES:
                head, tail = graph.EDGE_LABELS[kind]
                run_batches(tx, f"UNWIND $rows AS row MATCH (a:{head} {{key:row.head,namespace:$ns}}),"
                            f"(b:{tail} {{key:row.tail,namespace:$ns}}) "
                            f"MERGE (a)-[r:{kind} {{key:row.properties.key,namespace:$ns}}]->(b) "
                            "SET r += row.properties RETURN count(r) AS n",
                            [row for row in put_edges if row["type"] == kind], bar, progress, namespace)
        return dict(status="PASS", mutations=size, **verify(tx, target, namespace))

    with driver.session(database=database) as session:
        if namespace is not None:
            for kind in graph.LABELS:
                session.run(f"CREATE INDEX {namespace}_{kind.lower()} IF NOT EXISTS "
                            f"FOR (n:{kind}) ON (n.{namespace}_key)").consume()
            for kind in V2_RELATIONSHIP_TYPES:
                session.run(f"CREATE INDEX {namespace}_{kind.lower()} IF NOT EXISTS "
                            f"FOR ()-[r:{kind}]-() ON (r.{namespace}_key)").consume()
        outside = session.execute_read(graph.outside_snapshot, namespace) if namespace is not None else None
        existing = session.execute_read(preflight)
        if existing is not None:
            return existing
        result = session.execute_write(transaction)
        if session.execute_read(verify, target, namespace) != {key: result[key] for key in ("counts", "readback")}:
            raise ValueError("Neo4j read-back changed after append commit")
        if namespace is not None and session.execute_read(graph.outside_snapshot, namespace) != outside:
            raise ValueError("Another namespace changed during corpus append")
        return result
