"""Implementação enxuta da estratégia Tree of Thoughts (ToT).

Fluxo:
1. Gerar três ramos concorrentes.
2. Avaliar explicitamente todos os ramos com o Gemini.
3. Selecionar um ramo com base na avaliação do Gemini.
4. Sintetizar a resposta final a partir do ramo selecionado.

Não há regras de domínio, solver ou cálculo especializado neste módulo.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any



BRANCHES_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "problem_summary": {"type": "STRING"},
        "branches": {
            "type": "ARRAY",
            "minItems": 3,
            "maxItems": 3,
            "items": {
                "type": "OBJECT",
                "properties": {
                    "title": {"type": "STRING"},
                    "approach": {"type": "STRING"},
                    "reasoning": {"type": "STRING"},
                },
                "required": ["title", "approach", "reasoning"],
            },
        },
    },
    "required": ["problem_summary", "branches"],
}

EVALUATION_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "evaluations": {
            "type": "ARRAY",
            "minItems": 3,
            "maxItems": 3,
            "items": {
                "type": "OBJECT",
                "properties": {
                    "branch_id": {"type": "STRING"},
                    "score": {"type": "INTEGER"},
                    "rationale": {"type": "STRING"},
                    "strengths": {"type": "STRING"},
                    "limitations": {"type": "STRING"},
                },
                "required": [
                    "branch_id",
                    "score",
                    "rationale",
                    "strengths",
                    "limitations",
                ],
            },
        },
        "selected_branch_id": {"type": "STRING"},
        "selection_rationale": {"type": "STRING"},
    },
    "required": [
        "evaluations",
        "selected_branch_id",
        "selection_rationale",
    ],
}


@dataclass
class ToTResult:
    problem_summary: str
    branches: list[dict[str, Any]]
    selected_branch_id: str
    selection_rationale: str
    answer: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _history_text(messages: list[dict[str, str]], limit: int = 8) -> str:
    """Converte os turnos anteriores em contexto textual para o Gemini."""
    if not messages:
        return "Sem histórico anterior."

    recent = messages[-limit:]
    return "\n".join(
        f"{'Usuário' if item['role'] == 'user' else 'Assistente'}: "
        f"{item['content']}"
        for item in recent
    )


def _json_call(
    client: Any,
    model_name: str,
    prompt: str,
    schema: dict[str, Any],
) -> dict[str, Any]:
    from google.genai import types

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.3,
            response_mime_type="application/json",
            response_json_schema=schema,
        ),
    )

    if response.parsed is not None:
        parsed = response.parsed
        if hasattr(parsed, "model_dump"):
            parsed = parsed.model_dump()
        if isinstance(parsed, dict):
            return parsed

    if not response.text:
        raise ValueError("Gemini retornou uma resposta estruturada vazia.")

    parsed_json = json.loads(response.text)
    if not isinstance(parsed_json, dict):
        raise ValueError("A resposta estruturada do Gemini não é um objeto JSON.")
    return parsed_json


def _text_call(
    client: Any,
    model_name: str,
    prompt: str,
) -> str:
    from google.genai import types

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.3),
    )
    answer = (response.text or "").strip()
    if not answer:
        raise ValueError("Gemini não retornou a síntese final.")
    return answer


def run_tree_of_thoughts(
    client: Any,
    model_name: str,
    user_prompt: str,
    conversation_context: list[dict[str, str]] | None = None,
) -> ToTResult:
    """Executa geração, avaliação, seleção e síntese de três ramos ToT."""
    history = _history_text(conversation_context or [])

    # C1 — Geração de três caminhos concorrentes e distintos.
    generation_prompt = f"""
Você está executando a etapa de geração da estratégia Tree of Thoughts (ToT).
Considere o histórico para resolver referências a mensagens anteriores.

HISTÓRICO:
{history}

PERGUNTA ATUAL:
{user_prompt}

Gere exatamente três caminhos de raciocínio concorrentes e materialmente distintos
para abordar o problema. Cada caminho deve apresentar uma abordagem plausível,
com raciocínio resumido e específico para a pergunta. Não produza três paráfrases
da mesma solução. Não invente dados ausentes; explicite hipóteses quando necessário.
Não escolha ainda o melhor caminho.
"""
    generated = _json_call(client, model_name, generation_prompt, BRANCHES_SCHEMA)

    raw_branches = generated.get("branches", [])
    if len(raw_branches) != 3:
        raise ValueError("A etapa de geração deve retornar exatamente três ramos.")

    branches: list[dict[str, Any]] = []
    for index, branch in enumerate(raw_branches):
        branches.append({
            "id": chr(ord("A") + index),
            "title": str(branch["title"]),
            "approach": str(branch["approach"]),
            "reasoning": str(branch["reasoning"]),
        })

    # C2 — Avaliação explícita de TODOS os ramos pelo Gemini.
    evaluation_prompt = f"""
Você está executando a etapa de avaliação da estratégia Tree of Thoughts (ToT).

HISTÓRICO:
{history}

PERGUNTA ATUAL:
{user_prompt}

RESUMO DO PROBLEMA:
{generated.get("problem_summary", "")}

AVALIE INDIVIDUALMENTE TODOS OS TRÊS RAMOS:
{json.dumps(branches, ensure_ascii=False, indent=2)}

Para cada ramo, atribua uma nota inteira de 1 a 5 e explique:
- rationale: qualidade e adequação do caminho ao problema;
- strengths: principais pontos fortes;
- limitations: limitações, riscos ou incertezas.

Use a mesma escala para os três ramos. Não omita nenhum deles.
Depois de avaliar todos, selecione o melhor caminho usando as avaliações como
fundamento. selected_branch_id deve ser A, B ou C. A justificativa deve comparar
os caminhos e explicar por que o selecionado é superior para esta pergunta.
Não escolha um ramo apenas por sua posição na lista.
"""
    evaluated = _json_call(
        client, model_name, evaluation_prompt, EVALUATION_SCHEMA
    )

    evaluations = evaluated.get("evaluations", [])
    evaluation_by_id = {
        item.get("branch_id"): item for item in evaluations
        if isinstance(item, dict)
    }

    expected_ids = {branch["id"] for branch in branches}
    if set(evaluation_by_id) != expected_ids or len(evaluations) != 3:
        raise ValueError(
            "A avaliação deve conter exatamente uma avaliação para cada ramo A, B e C."
        )

    for branch in branches:
        evaluation = evaluation_by_id[branch["id"]]
        score = evaluation.get("score")
        if not isinstance(score, int) or isinstance(score, bool) or not 1 <= score <= 5:
            raise ValueError(
                f"A nota do ramo {branch['id']} deve ser um inteiro entre 1 e 5."
            )
        branch["evaluation"] = {
            "score": score,
            "rationale": str(evaluation["rationale"]),
            "strengths": str(evaluation["strengths"]),
            "limitations": str(evaluation["limitations"]),
        }

    # C3 — Verifica se a seleção do Gemini referencia um ramo avaliado.
    selected_id = evaluated.get("selected_branch_id")
    if selected_id not in expected_ids:
        raise ValueError("Gemini selecionou um ramo inexistente ou não avaliado.")

    selection_rationale = str(evaluated.get("selection_rationale", "")).strip()
    if not selection_rationale:
        raise ValueError("A justificativa da seleção não foi fornecida.")

    selected_branch = next(
        branch for branch in branches if branch["id"] == selected_id
    )

    # Síntese final baseada no caminho selecionado e no histórico da conversa.
    synthesis_prompt = f"""
Responda em português brasileiro à pergunta atual, utilizando o caminho selecionado
pela estratégia Tree of Thoughts. O texto final deve ser claro, completo e adequado
ao usuário. Não apresente os raciocínios internos completos dos outros ramos.
Não invente fatos ou dados ausentes. Diferencie fatos, hipóteses e limitações.

HISTÓRICO DA CONVERSA:
{history}

PERGUNTA ATUAL:
{user_prompt}

RESUMO DO PROBLEMA:
{generated.get("problem_summary", "")}

CAMINHO SELECIONADO:
{json.dumps(selected_branch, ensure_ascii=False, indent=2)}

JUSTIFICATIVA DA SELEÇÃO:
{selection_rationale}

Produza a resposta final ao usuário com base nesse caminho.
"""
    answer = _text_call(client, model_name, synthesis_prompt)

    return ToTResult(
        problem_summary=str(generated.get("problem_summary", "")),
        branches=branches,
        selected_branch_id=selected_id,
        selection_rationale=selection_rationale,
        answer=answer,
    )
