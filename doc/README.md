# adapteval-agent2 — Documentação dos Módulos

Este projeto avalia respostas de um assistente em conversas multi-turn usando
um pipeline de 4 estágios ("Análise de Contexto -> Gerador de Regras -> LLM
as a Jury -> Agregação das métricas"), implementado como um grafo LangGraph
com checkpointing por nó.

## Índice

| Arquivo | Conteúdo |
|---|---|
| [agent.md](agent.md) | Orquestração do pipeline: grafo LangGraph, nós, estado, schema de saída, front-end conversacional (`deepagents`) |
| [context_analysis.md](context_analysis.md) | Estágio 1 — análise estrutural, semântica, de complexidade e de intenção da conversa |
| [rule_generator.md](rule_generator.md) | Estágio 2 — classificação de tarefa, definição de objetivos, geração de critérios (rubrica) e checks heurísticos |
| [jury.md](jury.md) | Estágio 3 — painel de juízes (LLM + Typesafe), votação majoritária por critério booleano, human-in-the-loop |
| [metrics.md](metrics.md) | Estágio 4 — consolidação da nota final ponderada; módulos de composição/threshold ainda não usados pelo pipeline atual |
| [memory_manager.md](memory_manager.md) | Cache, histórico, detecção de erros, calibração e persistência em PostgreSQL |
| [shared.md](shared.md) | Infraestrutura compartilhada: cliente LLM, classificador JSON, gestão de prompts (Langfuse), cliente Typesafe, emojis, utilitários, logging |
| [config.md](config.md) | Todas as variáveis de ambiente/configuração (`src/config.py`) |
| [legacy_main.md](legacy_main.md) | `src/main.py` — implementação antiga/paralela do agente, não é o caminho usado em produção |
| [Coleta de rubricas…](Coleta%20de%20rubricas%20para%20o%20Adaptive%20LLM-as-a-Jury%20Agent.md) | Relatório (out/2026) de como a biblioteca de 181 rubricas em `data/rubrics/` foi montada — o uso dela no código está em [rule_generator.md](rule_generator.md#o-que-o-catálogo-vem-carregado-com) |
| [diagrams/](diagrams/) | Diagrama da arquitetura agêntica (`.mmd` fonte, `.svg`/`.png` renderizados) — ver [agent.md](agent.md#diagrama-da-arquitetura-agêntica) |

## Visão geral do pipeline

```mermaid
flowchart LR
    A[conversation] --> B[context_analysis]
    B --> C[rule_generation]
    C --> D[jury_evaluation]
    D --> E[metrics_aggregation]
    E --> F[evaluation_output]

    B -.-> CA[context_analysis/*]
    C -.-> RG[rule_generator/*]
    D -.-> JU[jury/*]
    E -.-> ME[metrics/*]
```

Cada nó do grafo (definido em `src/agent/nodes.py`, montado em
`src/agent/pipeline_graph.py`) escreve numa chave própria do estado
(`src/agent/state.py`); o LangGraph mescla essas chaves e o checkpointer
salva um snapshot do estado após cada nó.

## Pontos de entrada

- **`scripts/run_deep_agent.py`** — roda o pipeline (`run_pipeline`, chamada
  direta ao grafo) sobre um dataset inteiro (lista de conversas exportadas do
  Langfuse), escrevendo o resultado estruturado incrementalmente em JSON. É o
  caminho recomendado para avaliação em lote: schema garantido, sem passar
  pelo front-end conversacional. Flags: `--dataset`, `--output`,
  `--item-id` (só um item) e `--use-agent` (passa pelo `deepagents`). Sem
  o arquivo de dataset, roda uma conversa de exemplo embutida. Um item que
  levanta exceção vira `{"id": ..., "error": "..."}` e o lote continua.
- **`src.agent.evaluate_conversation`** — mesma coisa, mas via o agente
  conversacional (`deepagents`), que chama a ferramenta `run_thesis_pipeline`
  internamente. Útil para testar/demonstrar o front-end; para uso
  programático prefira `run_pipeline` diretamente.
- **`src/main.py`** (`AdaptiveJuryAgent`) — implementação legada e paralela,
  não orquestrada por LangGraph. Ver [legacy_main.md](legacy_main.md).

### Scripts auxiliares (não rodam o pipeline inteiro)

- **`scripts/run_context_analysis.py`** / **`scripts/run_intent_analysis.py`**
  — rodam só o estágio 1 (`ContextAnalyzer` completo, ou só o
  `IntentAnalyzer`) sobre um dataset, para inspecionar a análise de contexto
  sem pagar o custo do júri. Ver [context_analysis.md](context_analysis.md).
- **`scripts/eval_intent_accuracy.py`** — mede a acurácia do
  `IntentAnalyzer` contra os goldensets Bitext (27 intents de atendimento),
  construindo o analisador em modo closed-set sobre a própria taxonomia do
  goldenset. Uma chamada de LLM por utterance, então use `--limit`/
  `--workers`.
- **`scripts/dump_criteria.py`** — dumpa o catálogo de rubricas (tabela
  `evaluation_criteria`) em JSON, tabela Markdown ou SQL; com `--seed`
  carrega num banco novo os critérios padrão **e** a biblioteca de rubricas
  de `data/rubrics/*.csv`, e com `--import-csv` só a biblioteca. Ver
  [rule_generator.md](rule_generator.md#dump-do-catálogo--scriptsdump_criteriapy).
- **`scripts/convert_multiturn_csv.py`** — converte o CSV multi-turn do
  Kaggle (colunas `P1,R1,...,P5`) para o schema de dataset JSON que
  `run_deep_agent.py` espera.
- **`scripts/push_prompts_to_langfuse.py`** — publica os templates locais de
  `src/shared/llm/prompts.py` no Langfuse. Ver [shared.md](shared.md).

## Saída estruturada

Toda avaliação produz um `EvaluationOutput` (`src/agent/schema.py`) com três
partes:

- `avaliacao`: lista de `MetricaAvaliada { metrica, valor, confianca }` —
  inclui o veredito booleano (1.0/0.0) de cada juiz por critério
  (`LLM-<provider>.<criterio>`), o veredito majoritário do painel
  (`jury.<criterio>`), e os 4 componentes da nota final consolidada
  (`final.jury`, `final.heuristic`, `final.accuracy`, `final.context`, estes
  em escala 0-10).
- `nota_confianca_global`: confiança geral da avaliação (0-1).
- `relatorio_consolidacao_metricas`: nota final ponderada, recomendação
  textual, pontos fortes/fracos e o detalhamento por componente.

## Coisas não óbvias que valem a pena saber

- **Juízes votam booleano, não dão nota.** Cada critério da rubrica
  (gerada em `rule_generator/criteria.py`, sempre formulada como
  pergunta sim/não) é respondido True/False por cada juiz; o painel decide
  o veredito de cada critério por maioria dos juízes que responderam
  (empate fecha em False). Ver [jury.md](jury.md).
- **Os juízes rodam em paralelo, e sem rede de proteção.** O
  `EvaluatorPanel` dispara os juízes num `ThreadPoolExecutor` (um por
  provider), então a latência do estágio 3 é a do juiz mais lento, não a
  soma. E cada juiz é construído com `fallbacks=()`: diferente do resto do
  pipeline, um provider fora do ar **não** cai no modelo de outro vendor.
  ⚠️ Mas o painel também não isola a falha: **um juiz que levanta derruba a
  avaliação inteira**, em vez de sair da votação. E os três providers sempre
  viram juízes, com ou sem credencial — num ambiente sem Typesafe
  configurado, toda avaliação falha no estágio 3. Ver
  [jury.md](jury.md#falhas-de-um-juiz) e
  [config.md](config.md#júri-evaluatorpanel).
- **Uma resposta com vários parágrafos é avaliada só pelo último.** A
  conversa é quebrada em `\n\n`, e um bloco sem `User:`/`Assistant:` vira
  um turno de assistente à parte. Ver [agent.md](agent.md#nodespy--pipelinenodes-e-os-4-nós).
- **Prompts são gerenciados pelo Langfuse**, não só pelo texto em
  `src/shared/llm/prompts.py`: uma vez publicado lá, a versão do Langfuse
  tem prioridade sobre o default local. Editar o texto em `prompts.py` não
  tem efeito até rodar `scripts/push_prompts_to_langfuse.py`. Ver
  [shared.md](shared.md).
- **Módulos instanciados mas não usados pelo pipeline atual**:
  `CalibrationManager` (memory_manager) e `JuryComposition`/
  `ThresholdCalculator` (metrics) existem e são instanciados por `main.py`
  (legado), mas nem lá nem no `PipelineNodes`/LangGraph atual algum método
  deles é chamado. Quatro templates de prompt (`context_analysis`,
  `rule_generation`, `jury_evaluation`, `metrics_aggregation`) também são
  órfãos ([shared.md](shared.md#llmpromptspy--promptmanager)).
- **`shared/infra/`** (`VectorStore`, `InMemoryQueue`, `TaskProcessor`) são
  placeholders não conectados a nada no pipeline real.
- **Vários números da saída hoje são constantes ou quase**, por limitações
  do código atual, não da conversa avaliada:
  - `final.accuracy` é sempre 5.0 com confiança 0.0: nada carrega dados
    anotados ([jury.md](jury.md#accuracypy--accuracycalculator)).
  - `nota_confianca_global` nunca passa de 0.7, pelo mesmo motivo
    ([metrics.md](metrics.md)).
  - `complexity_score` satura (até `"User: hi"` dá ~8.8), então
    `final.context` fica perto de 5.8 e o critério `Technical Depth` entra
    em quase toda rubrica
    ([context_analysis.md](context_analysis.md#complexitypy--complexityanalyzer)).
  - O limiar efetivo de revisão humana é 0.9, não 0.7
    ([jury.md](jury.md#hitlpy--humanintheloop)).
  - O `ErrorDetector` loga "Found 2 evaluation errors" em toda run
    ([memory_manager.md](memory_manager.md#error_detectionpy--errordetector)).
