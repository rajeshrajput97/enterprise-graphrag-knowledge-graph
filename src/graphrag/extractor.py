"""Entity and relationship extraction with offline deterministic mock and live LLM hook."""

from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from .models import Chunk


@dataclass(frozen=True)
class ExtractedEntity:
    name: str
    entity_type: str


@dataclass(frozen=True)
class ExtractedRelation:
    source: str
    relation_type: str
    target: str
    evidence: str


@dataclass(frozen=True)
class ExtractionResult:
    entities: list[ExtractedEntity]
    relations: list[ExtractedRelation]


class EntityRelationExtractor(Protocol):
    """Pluggable interface for entity and relation extraction."""

    def extract(self, chunk: Chunk) -> ExtractionResult: ...


_TYPE_SUFFIX_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bTeam\b$"), "TEAM"),
    (re.compile(r"\bPolicy\b$"), "POLICY"),
    (re.compile(r"\bModel\b$"), "MODEL"),
    (re.compile(r"\bIncident\b$"), "INCIDENT"),
    (re.compile(r"\bRisk\b$"), "RISK"),
    (re.compile(r"\bPlaybook\b$"), "PLAYBOOK"),
    (re.compile(r"\b(East US|West Europe|North Europe|Central India|US East)\b"), "REGION"),
    (
        re.compile(
            r"\b(Service|Assistant|Pipeline|Index|Store|Layer|Provider|Analyzer)\b$"
        ),
        "SERVICE",
    ),
]

_ENTITY_PHRASE = (
    r"(?:"
    r"[A-Z][A-Za-z0-9&\-]*"
    r"(?:\s+(?:of|for)?\s*[A-Z][A-Za-z0-9&\-]*)*"
    r")"
)

_RELATION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "OWNED_BY",
        re.compile(
            rf"(?P<src>{_ENTITY_PHRASE})\s+(?:is|was)\s+owned\s+by\s+(?P<tgt>{_ENTITY_PHRASE})"
        ),
    ),
    (
        "HOSTED_IN",
        re.compile(
            rf"(?P<src>{_ENTITY_PHRASE})\s+(?:is|was)?\s*hosted\s+in\s+(?P<tgt>{_ENTITY_PHRASE})"
        ),
    ),
    (
        "DEPENDS_ON",
        re.compile(
            rf"(?P<src>{_ENTITY_PHRASE})\s+depends\s+on\s+(?P<tgt>{_ENTITY_PHRASE})"
            rf"(?:\s+and\s+(?P<tgt2>{_ENTITY_PHRASE}))?"
        ),
    ),
    (
        "INTEGRATES_WITH",
        re.compile(
            rf"(?P<src>{_ENTITY_PHRASE})\s+integrates\s+with\s+(?P<tgt>{_ENTITY_PHRASE})"
        ),
    ),
    (
        "GOVERNED_BY",
        re.compile(
            rf"(?P<src>{_ENTITY_PHRASE})\s+(?:is|was)?\s*governed\s+by\s+(?P<tgt>{_ENTITY_PHRASE})"
        ),
    ),
    (
        "USES_MODEL",
        re.compile(
            rf"(?P<src>{_ENTITY_PHRASE})\s+uses\s+(?P<tgt>{_ENTITY_PHRASE})"
            rf"(?:\s+for\s+[^.,;]+?\s+and\s+(?P<tgt2>{_ENTITY_PHRASE}))?"
        ),
    ),
    (
        "AFFECTED_BY",
        re.compile(
            rf"(?P<src>{_ENTITY_PHRASE})\s+(?:was|is)\s+affected\s+by\s+(?P<tgt>{_ENTITY_PHRASE})"
        ),
    ),
    (
        "AFFECTS",
        re.compile(
            rf"(?P<src>{_ENTITY_PHRASE})\s+affected\s+(?P<tgt>{_ENTITY_PHRASE})"
            rf"(?:\s+through\s+(?P<via>{_ENTITY_PHRASE}))?"
        ),
    ),
    (
        "MITIGATES",
        re.compile(
            rf"(?P<src>{_ENTITY_PHRASE})\s+mitigates\s+(?P<tgt>{_ENTITY_PHRASE})"
            rf"(?:\s+and\s+(?P<tgt2>{_ENTITY_PHRASE}))?"
        ),
    ),
]

# Handle compound clauses such as "X is owned by Y and hosted in Z" or "X integrates with Y and is governed by Z"
_COMPOUND_CLAUSES: list[tuple[str, re.Pattern[str]]] = [
    ("HOSTED_IN", re.compile(rf"and\s+(?:is\s+)?hosted\s+in\s+(?P<tgt>{_ENTITY_PHRASE})")),
    ("GOVERNED_BY", re.compile(rf"and\s+(?:is\s+)?governed\s+by\s+(?P<tgt>{_ENTITY_PHRASE})")),
    ("OWNED_BY", re.compile(rf"and\s+(?:is\s+)?owned\s+by\s+(?P<tgt>{_ENTITY_PHRASE})")),
    ("DEPENDS_ON", re.compile(rf"and\s+depends\s+on\s+(?P<tgt>{_ENTITY_PHRASE})")),
]

_STOP_PHRASES = {"The", "This", "That", "During", "For", "With", "Through"}


def _clean_entity_name(raw: str) -> str:
    name = re.sub(r"\s+", " ", raw).strip(" .,;:")
    return name


def _infer_entity_type(name: str) -> str:
    for pattern, entity_type in _TYPE_SUFFIX_RULES:
        if pattern.search(name):
            return entity_type
    return "CONCEPT"


class OfflineRuleExtractor:
    """Deterministic rule-based extractor so tests and demos run completely offline."""

    def extract(self, chunk: Chunk) -> ExtractionResult:
        entities_map: dict[str, ExtractedEntity] = {}
        relations: list[ExtractedRelation] = []
        seen_edges: set[tuple[str, str, str]] = set()

        def register_entity(name: str) -> str | None:
            cleaned = _clean_entity_name(name)
            if not cleaned or cleaned in _STOP_PHRASES or len(cleaned) < 3:
                return None
            key = cleaned.lower()
            if key not in entities_map:
                entities_map[key] = ExtractedEntity(
                    name=cleaned, entity_type=_infer_entity_type(cleaned)
                )
            return entities_map[key].name

        def add_relation(src: str, rel: str, tgt: str, evidence: str) -> None:
            s_name = register_entity(src)
            t_name = register_entity(tgt)
            if not s_name or not t_name or s_name.lower() == t_name.lower():
                return
            edge = (s_name.lower(), rel, t_name.lower())
            if edge not in seen_edges:
                seen_edges.add(edge)
                relations.append(
                    ExtractedRelation(
                        source=s_name,
                        relation_type=rel,
                        target=t_name,
                        evidence=evidence.strip(),
                    )
                )

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk.text) if s.strip()]
        for sentence in sentences:
            primary_subject: str | None = None

            for rel_type, pattern in _RELATION_PATTERNS:
                for match in pattern.finditer(sentence):
                    src = match.group("src")
                    tgt = match.group("tgt")
                    if primary_subject is None:
                        primary_subject = src
                    add_relation(src, rel_type, tgt, sentence)
                    if "tgt2" in match.groupdict() and match.group("tgt2"):
                        add_relation(src, rel_type, match.group("tgt2"), sentence)
                    if "via" in match.groupdict() and match.group("via"):
                        via = match.group("via")
                        add_relation(src, "PROPAGATES_VIA", via, sentence)
                        add_relation(via, "AFFECTS", tgt, sentence)

            if primary_subject:
                for rel_type, comp_pattern in _COMPOUND_CLAUSES:
                    for match in comp_pattern.finditer(sentence):
                        add_relation(primary_subject, rel_type, match.group("tgt"), sentence)

        return ExtractionResult(
            entities=list(entities_map.values()),
            relations=relations,
        )


class OpenAIExtractor:
    """Optional live LLM extractor using OpenAI-compatible chat completions (stdlib HTTP)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1/chat/completions",
        timeout_seconds: int = 30,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAIExtractor")
        self.model = model
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds

    def extract(self, chunk: Chunk) -> ExtractionResult:
        prompt = (
            "Extract entities and typed relationships from the text as strict JSON: "
            '{"entities":[{"name":"...","entity_type":"SERVICE|TEAM|POLICY|REGION|MODEL|INCIDENT|RISK|PLAYBOOK|CONCEPT"}],'
            '"relations":[{"source":"...","relation_type":"...","target":"...","evidence":"..."}]}. '
            f"Text: {chunk.text}"
        )
        payload = json.dumps(
            {
                "model": self.model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": "You are a precise knowledge graph extractor."},
                    {"role": "user", "content": prompt},
                ],
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            self.base_url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            body = json.loads(resp.read().decode("utf-8"))

        content = json.loads(body["choices"][0]["message"]["content"])
        entities = [
            ExtractedEntity(name=e["name"], entity_type=e.get("entity_type", "CONCEPT"))
            for e in content.get("entities", [])
        ]
        relations = [
            ExtractedRelation(
                source=r["source"],
                relation_type=r["relation_type"],
                target=r["target"],
                evidence=r.get("evidence", chunk.text),
            )
            for r in content.get("relations", [])
        ]
        return ExtractionResult(entities=entities, relations=relations)
