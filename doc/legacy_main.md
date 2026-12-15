# `src/main.py` — `AdaptiveJuryAgent` (implementação legada/paralela)

**Não é o caminho usado em produção.** O pipeline real é o grafo LangGraph
em `src/agent/` (ver [agent.md](agent.md)); este arquivo é uma versão mais
antiga da mesma ideia, implementada como uma classe única, sem LangGraph e
sem checkpointing. Ele usa as **mesmas classes de baixo nível** do pipeline
novo — `ContextAnalyzer`, `TaskClassifier`, `CriteriaGenerator` (e,
portanto, o catálogo de rubricas), `HeuristicChecker`, o mesmo
`EvaluatorPanel` com votação booleana por critério, `FinalScoreCalculator`
—, então mudanças nessas classes chegam aqui. O que é dele, e está
desatualizado, é só a orquestração em volta delas. A saída também é
outra: um dict cru (`jury_evaluation`, `accuracy_metrics`,
`final_score_breakdown`, `evaluation_report`), não o `EvaluationOutput`
de `schema.py`.

Fora dele mesmo, só é referenciado por `example_usage.py` na raiz do
projeto. O arquivo também tem um `main()` sob `if __name__ == "__main__"`
(uma avaliação de demonstração com conversa fixa), que é o que roda em
`python3 -m src.main`.

## Estrutura

`AdaptiveJuryAgent.__init__` instancia **todos** os componentes de todos os
módulos, incluindo os que o pipeline LangGraph atual não usa:
`JuryComposition`, `ThresholdCalculator` (de `metrics/`, ver
[metrics.md](metrics.md)) e `CalibrationManager` (de `memory_manager/`, ver
[memory_manager.md](memory_manager.md)) — mas, assim como no pipeline novo,
**nenhum deles é efetivamente chamado** dentro de `evaluate()`; só ficam
guardados como atributos.

`evaluate(conversation, response, query="")` (método `async`, apesar de não
ter nenhum `await` de verdade lá dentro — é só a assinatura) roda os mesmos
4 estágios manualmente, em sequência, com cache por
`hash(conversation + response)` — o `hash()` do Python, que é aleatorizado
por processo (o que não importa aqui, já que o cache é em memória). Diferente
do pipeline novo, `response` e `query` são **argumentos**, não extraídos da
conversa:

```
_analyze_context -> _generate_rules -> _evaluate_with_jury -> _aggregate_metrics -> _update_memory
```

Diferenças notáveis em relação ao pipeline novo (`src/agent/nodes.py`):

- **Sem checkpointing por nó** — se falhar no meio, perde todo o progresso
  daquela avaliação (o `except` em `evaluate()` só loga e relança).
- **`_evaluate_with_jury` passa o `context` cru** (sem achatar
  `task_type`/`complexity_score`) pro `EvaluatorPanel.evaluate` — tem o
  mesmo bug de contexto que existia no pipeline novo antes da correção
  documentada em [agent.md](agent.md), e aqui **não foi corrigido**.
- IDs de avaliação fixos (`"eval_001"`) em vez de gerados por chamada —
  chamadas concorrentes colidiriam no histórico/HITL.
- `_update_memory` sempre registra `task_type="general"` fixo, ignorando o
  `task_type` real classificado em `_generate_rules`.
- O `main()` de demonstração captura e só loga qualquer exceção — como o
  painel levanta quando um juiz falha (ver
  [jury.md](jury.md#falhas-de-um-juiz)), num ambiente sem as três
  credenciais de juiz `python3 -m src.main` termina com
  `"Error during evaluation: ..."` no log, sem código de saída de erro.

## Quando isso importa

Se for dar manutenção ou remover código morto do projeto, `main.py` é
candidato: ele duplica a lógica de `src/agent/nodes.py` com uma versão mais
simples e desatualizada. Qualquer fix aplicado no pipeline LangGraph (como a
correção do `jury_context` em `jury_evaluation_node`) **não se propaga
automaticamente para cá** — são implementações independentes que só
compartilham as classes de baixo nível (`ContextAnalyzer`, `EvaluatorPanel`,
etc.), não o fluxo de orquestração.
