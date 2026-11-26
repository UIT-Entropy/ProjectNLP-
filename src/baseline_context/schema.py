"""Context identity, deterministic grounding checks, and artifact validation."""
import copy
import hashlib
import json
import pandas as pd
from baseline.runtime import load_table, filter_stereotype_yes, clean_cell

SCHEMA = "context-graph-v1"
FIELDS = ("title", "description")
KINDS = {"PERSON", "GROUP", "IDENTITY", "INSTITUTION", "THING", "CONCEPT", "OTHER"}
ROLES = {"agent", "patient", "recipient", "experiencer", "referent", "theme", "context", "speaker"}


def raw_cell(value):
    return "" if value is None or pd.isna(value) else str(value)


def context_fields(row):
    return {field: raw_cell(row.get(field)) for field in FIELDS}


def video_key(fields):
    payload = json.dumps([fields[field] for field in FIELDS], ensure_ascii=False, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()


def selected_data(path, language=None):
    data = filter_stereotype_yes(load_table(path, language))
    required = {"StereoQueerEval_id", "title", "description", "comment"}
    if not required <= set(data.columns):
        raise ValueError("Dataset needs sample ID and title/description/comment fields")
    ids = data["StereoQueerEval_id"].map(clean_cell)
    if data.empty or ids.eq("").any() or ids.duplicated().any():
        raise ValueError("Selected sample IDs must be nonempty and unique")
    return data


def text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def anchor(record, fields, span_key, start_key, end_key, diagnostics):
    source = record.get("source")
    if source not in FIELDS:
        raise ValueError("Source misattribution: only title or description is allowed")
    span = text(record.get(span_key), span_key)
    start, end = record.get(start_key), record.get(end_key)
    original = fields[source]
    if (type(start) is int and type(end) is int and 0 <= start < end <= len(original)
            and original[start:end] == span):
        return
    positions, offset = [], 0
    while True:
        position = original.find(span, offset)
        if position < 0:
            break
        positions.append(position)
        offset = position + 1
    if len(positions) != 1:
        raise ValueError("Invalid span: absent or ambiguous evidence; supply exact offsets")
    record[start_key], record[end_key] = positions[0], positions[0] + len(span)
    diagnostics.append({"kind": "offset_repaired", "source": source, "span": span})


def validate_graph(candidate, fields):
    if not isinstance(candidate, dict) or set(candidate) != {"objects", "facts", "alias_edges"}:
        raise ValueError("Expected exactly objects, facts and alias_edges")
    graph = copy.deepcopy(candidate)
    if any(not isinstance(graph[key], list) for key in graph):
        raise ValueError("Graph arrays must be lists")
    diagnostics, objects, fact_ids = [], {}, set()
    for obj in graph["objects"]:
        if not isinstance(obj, dict) or set(obj) != {"id", "text", "kind", "mentions"}:
            raise ValueError("Invalid object schema")
        oid = text(obj["id"], "object ID")
        if not oid.startswith("V_O") or oid in objects:
            raise ValueError("Object IDs must be unique and start with V_O")
        text(obj["text"], "object text")
        if obj["kind"] not in KINDS or not isinstance(obj["mentions"], list) or not obj["mentions"]:
            raise ValueError("Object needs a valid kind and grounded mentions")
        for mention in obj["mentions"]:
            if not isinstance(mention, dict) or set(mention) != {"source", "span", "start", "end"}:
                raise ValueError("Invalid mention schema")
            anchor(mention, fields, "span", "start", "end", diagnostics)
        objects[oid] = obj
    for fact in graph["facts"]:
        keys = {"id", "proposition", "source", "evidence_span", "evidence_start", "evidence_end",
                "participants", "attribution", "polarity"}
        if not isinstance(fact, dict) or set(fact) != keys:
            raise ValueError("Invalid fact schema")
        fid = text(fact["id"], "fact ID")
        if not fid.startswith("V_F") or fid in fact_ids:
            raise ValueError("Fact IDs must be unique and start with V_F")
        fact_ids.add(fid)
        for key in ("proposition", "attribution", "polarity"):
            text(fact[key], key)
        anchor(fact, fields, "evidence_span", "evidence_start", "evidence_end", diagnostics)
        if not isinstance(fact["participants"], list):
            raise ValueError("participants must be a list; an empty list is allowed")
        for participant in fact["participants"]:
            if (not isinstance(participant, dict) or set(participant) != {"object_id", "role"}
                    or participant["object_id"] not in objects or participant["role"] not in ROLES):
                raise ValueError("Invalid participant reference or role")
    # Conservative V1: shared canonical nodes cover unambiguous aliases. Separate
    # alias edges are optional in the requested schema and intentionally disabled.
    if graph["alias_edges"]:
        raise ValueError("V1 uses shared objects for clear aliases; alias_edges must be empty")
    seen, facts = set(), []
    for fact in graph["facts"]:
        signature = json.dumps({k: v for k, v in fact.items() if k != "id"}, sort_keys=True)
        if signature in seen:
            diagnostics.append({"kind": "duplicate_fact_removed", "id": fact["id"]})
        else:
            seen.add(signature)
            facts.append(fact)
    graph["facts"] = facts
    if any(value.strip() for value in fields.values()) and not facts and not objects:
        raise ValueError("Empty facts on nonempty context")
    if objects and not facts:
        diagnostics.append({"kind": "object_only_graph", "message": "No safe atomic claim; grounded objects retained"})
    return graph, diagnostics


def read_records(path, key, expected_config=None, repair_tail=False):
    from baseline.artifacts import indexed_records
    return indexed_records(path, key=key, schema_field="schema_version", schema=SCHEMA,
                           expected_config=expected_config, repair_tail=repair_tail)
