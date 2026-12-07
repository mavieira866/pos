from types import ModuleType, SimpleNamespace
import sys

# Stub mínimo do SDK: os testes validam o fluxo ToT sem chamadas externas.
fake_genai_module = ModuleType("google.genai")
fake_genai_module.types = SimpleNamespace(
    GenerateContentConfig=lambda **kwargs: kwargs
)
sys.modules.setdefault("google.genai", fake_genai_module)

from strategies.tree_of_thoughts import run_tree_of_thoughts


class FakeModels:
    def __init__(self):
        self.calls = []
        self.responses = [
            {
                "problem_summary": "Escolha de uma abordagem para um problema.",
                "branches": [
                    {"title": "Análise direta", "approach": "Examinar os dados.", "reasoning": "Começar pelos fatos."},
                    {"title": "Decomposição", "approach": "Dividir em partes.", "reasoning": "Resolver cada parte."},
                    {"title": "Comparação", "approach": "Comparar cenários.", "reasoning": "Avaliar consequências."},
                ],
            },
            {
                "evaluations": [
                    {"branch_id": "A", "score": 3, "rationale": "Adequado.", "strengths": "Simples.", "limitations": "Pouca profundidade."},
                    {"branch_id": "B", "score": 5, "rationale": "Mais completo.", "strengths": "Estruturado.", "limitations": "Exige mais etapas."},
                    {"branch_id": "C", "score": 4, "rationale": "Boa comparação.", "strengths": "Abrangente.", "limitations": "Depende de cenários."},
                ],
                "selected_branch_id": "B",
                "selection_rationale": "B apresenta melhor adequação e cobertura.",
            },
            "Resposta final baseada na decomposição.",
        ]

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        value = self.responses.pop(0)
        if isinstance(value, str):
            return SimpleNamespace(parsed=None, text=value)
        return SimpleNamespace(parsed=value, text=None)


class FakeClient:
    def __init__(self):
        self.models = FakeModels()


def test_tot_generates_evaluates_selects_and_synthesizes_three_branches():
    client = FakeClient()
    result = run_tree_of_thoughts(
        client=client,
        model_name="fake-model",
        user_prompt="Analise este problema.",
        conversation_context=[{"role": "user", "content": "Contexto anterior"}],
    )

    assert len(result.branches) == 3
    assert [branch["id"] for branch in result.branches] == ["A", "B", "C"]
    assert all("evaluation" in branch for branch in result.branches)
    assert result.selected_branch_id == "B"
    assert result.answer == "Resposta final baseada na decomposição."
    assert len(client.models.calls) == 3


def test_evaluation_must_include_all_three_branches():
    client = FakeClient()
    client.models.responses[1] = {
        "evaluations": [
            {"branch_id": "A", "score": 3, "rationale": "x", "strengths": "x", "limitations": "x"},
            {"branch_id": "B", "score": 4, "rationale": "x", "strengths": "x", "limitations": "x"},
        ],
        "selected_branch_id": "B",
        "selection_rationale": "B foi escolhido.",
    }

    try:
        run_tree_of_thoughts(client, "fake-model", "Pergunta", [])
    except ValueError as exc:
        assert "exatamente uma avaliação" in str(exc)
    else:
        raise AssertionError("A avaliação incompleta deveria ser rejeitada.")


def test_selection_must_reference_an_existing_branch():
    client = FakeClient()
    client.models.responses[1]["selected_branch_id"] = "D"

    try:
        run_tree_of_thoughts(client, "fake-model", "Pergunta", [])
    except ValueError as exc:
        assert "ramo inexistente" in str(exc)
    else:
        raise AssertionError("A seleção inválida deveria ser rejeitada.")
