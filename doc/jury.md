# `src/jury/` — Estágio 3: LLM as a Jury

Painel de juízes que avalia a resposta contra a rubrica gerada no estágio 2.
**Os juízes não dão nota (0-10): cada um responde True/False para cada
critério**, e o painel decide o veredito final de cada critério por
**votação majoritária** entre os juízes que responderam aquele critério.

## `evaluators.py`

### `Evaluator` (ABC)

Interface: `evaluate(response, criteria, context) -> Dict` e `get_name()`.

### `LLMEvaluator` — juiz genérico via chat completion

Usado para qualquer provider de `JURY_PROVIDERS` exceto `typesafe` (hoje:
DeepSeek e OpenAI). Um `LLMClient` próprio por instância, construído com:

- `max_tokens=JURY_LLM_MAX_TOKENS` (default `8000`, bem maior que o
  `LLM_MAX_TOKENS` do resto do pipeline: modelos de raciocínio gastam parte
  do orçamento em tokens ocultos antes de escrever o veredito — ver
  [config.md](config.md#júri-evaluatorpanel));
- **`fallbacks=()`** — ao contrário de todo outro `LLMClient` do projeto, o
  juiz **não** tem cadeia de fallback entre providers. Um jurado que
  respondesse silenciosamente com o modelo de outro vendor quebraria a única
  propriedade em que o painel se sustenta (um provider por jurado, nenhum
  vendor se avaliando). Sem fallback, esgotadas as tentativas o
  `LLMClient` **levanta** o erro — e o painel hoje não o captura (ver
  [Falhas de um juiz](#falhas-de-um-juiz)).

- `_build_eval_prompt`: monta `criteria_text` (`"- Nome: descrição"` por
  critério) e chama o template Langfuse `llm_evaluation` (ver
  [shared.md](shared.md)) com `task_type`, `complexity_score`, `response` e
  `criteria_text`.
- O prompt pede uma linha `"<Nome do Critério>: True|False"` por critério,
  na ordem da rubrica, seguida de `Confidence: <0-1>` e `Reasoning: ...`.
- `_parse_evaluation(eval_text, criterion_names)`: para cada nome de
  critério esperado, procura uma linha que comece com
  `"<nome em minúsculo>:"` e extrai `True`/`False`. **Um critério que o
  modelo não respondeu nesse formato simplesmente não entra no dict
  `verdicts`** — o juiz "se abstém" daquele critério em vez de receber um
  valor forçado/adivinhado. `Confidence:` é parseada à parte (default 0.5
  se ausente ou não numérica). Uma resposta vazia (orçamento esgotado em
  raciocínio, `finish_reason: "length"`) vira abstenção em **todos** os
  critérios, não erro.
- `get_name()` devolve `LLM-<provider>` (`LLM-deepseek`, `LLM-openai`) — é
  a chave do voto e o prefixo das métricas `<evaluator>.<criterio>` na
  saída.
- Retorna `{ verdicts: {criterio: bool}, confidence: float, reasoning: str,
  evaluator, evaluator_type }`.

### `TypesafeEvaluator` — juiz via API estruturada Typesafe

Não é uma chat completion: usa `TypesafeClient.ask(state, questions)`, uma
pergunta tipada por critério, tipo `"noul"` (yes/no).

- Uma pergunta por critério, chave `criterion_{i}`, com `instructions`
  contendo o mesmo padrão de rigor do prompt do `LLMEvaluator` ("responda
  True só se a resposta satisfaz completa e claramente o critério; sem
  crédito parcial") — isso é deliberado, para não deixar esse juiz com um
  padrão mais frouxo só por ter uma API diferente.
- **A API do Typesafe não devolve `true`/`false` literal**: o campo `noul`
  é sempre um float 0-1 (`{"type": "noul", "noul": 0.83}`). O código
  converte: `verdicts[nome] = noul >= 0.5`. Isso é visível cru no Langfuse
  (você vai ver `0.83`, não `"True"`) — é o formato nativo da API, não um
  bug.
- Como `noul` não vem com um campo de confiança separado, a confiança do
  veredito é derivada da distância até o limiar de decisão:
  `confidence = abs(noul - 0.5) * 2` (0.5 de resposta = confiança 0; 0.0 ou
  1.0 = confiança máxima). Guardado por critério em
  `criterion_confidences`.
- **O Typesafe não se abstém.** Uma pergunta sem resposta em `answers`
  cai em `noul = 0.5`, ou seja `verdict = True` com confiança `0.0` — um
  voto `True` de fato, não uma ausência. Com confiança 0 ele não pesa na
  confiança do critério, mas conta na maioria.
- `get_name()` é fixo: `"LLM-typesafe"`.
- Chamada traceada manualmente no Langfuse
  (`start_as_current_observation`, `as_type="generation"`), já que o
  `TypesafeClient` é `httpx` puro e não passa pelo wrapper
  `langfuse.openai`.
- Retorna `{ verdicts, criterion_confidences, confidence (média das
  criterion_confidences), evaluator, evaluator_type }`.

### `RulesBasedEvaluator` — não usado pelo painel atual

Dá nota 0-10 por regras simples de string-matching (tamanho da resposta,
presença de palavras de erro, comprimento médio de sentença). **Não está
listado em `EvaluatorPanel._init_evaluators` nem em `JURY_PROVIDERS`** —
código morto/histórico, mantido no arquivo mas não instanciado por ninguém.

### `EvaluatorPanel` — orquestra o painel e vota

`__init__(providers=None)` instancia um `TypesafeEvaluator` para o provider
`"typesafe"` e um `LLMEvaluator` para cada outro provider de
`JURY_PROVIDERS` (default: DeepSeek, OpenAI, Typesafe — 3 juízes, batendo
com `MIN_EVALUATORS=3`). Faz `providers or JURY_PROVIDERS`, então
`providers=[]` **não** dá um painel vazio, dá o configurado; para testes,
substitua `panel.evaluators` depois de construir. Nenhum provider é
contatado na construção, e nenhuma credencial é validada ali — juiz sem key
só falha na hora de avaliar.

`evaluate(response, criteria, context)`:

1. Chama `evaluator.evaluate(...)` em **todos os juízes em paralelo**, num
   `ThreadPoolExecutor` com uma thread por juiz, e coleta a lista bruta em
   `evaluations`. Os juízes são independentes (cada um responde a rubrica
   inteira sozinho, e a votação abaixo é indexada por nome de juiz), e
   passam quase todo o tempo esperando uma chamada HTTP — então a latência
   do painel deixa de ser a soma dos juízes e passa a ser a do juiz mais
   lento. `pool.map` preserva a ordem dos providers, de modo que a lista
   `evaluations` (que vai pra saída final) continua estável entre runs.
2. Para cada critério distinto em `criteria["weighted_criteria"]`, chama
   `_vote_on_criterion(nome, evaluations)`.
3. Agrega: `panel_size`, `passed_count`, `criteria_count`,
   `pass_rate = passed_count/criteria_count`, `confidence` (média da
   confiança de cada veredito de critério).
4. Inclui `average_score = pass_rate * 10` — **isto é só um número de
   compatibilidade** para os consumidores que ainda esperam uma nota 0-10
   (`FinalScoreCalculator`, `AccuracyCalculator`, `HumanInTheLoop`); não é
   uma nota dada por nenhum juiz.

`_vote_on_criterion(criterion_name, evaluations)` — a votação em si:

- Só conta o voto dos juízes que têm esse critério em `verdicts` (juízes
  que se abstiveram não contam nem a favor nem contra).
- Sem nenhum voto: `passed=False`, `confidence=0.0` (critério não avaliado
  por ninguém conta como reprovado).
- Lado com mais votos (`True` vs `False`) vence; a confiança do critério é
  a média da confiança **só dos juízes concordantes** (o lado vencedor) —
  um juiz dissidente não pesa na confiança do veredito.
- A confiança de cada juiz é lida de `criterion_confidences[criterio]`
  quando o juiz publica isso (só o `TypesafeEvaluator`, pela distância do
  `noul` até 0.5); caso contrário cai no `confidence` geral do juiz. Sem
  essa preferência, todos os critérios de um mesmo juiz ficariam achatados
  no mesmo número.
- `agreement` no resultado do critério diz se **todos** os juízes que
  votaram ficaram do lado vencedor (`len(concordant) == len(votes)`), não se
  o painel inteiro votou.
- **Empate exato → falha fechado** (`passed=False`, `concordant=[]`,
  `confidence=0.0`): sem maioria real, o critério é tratado como não
  satisfeito em vez de escolher um lado arbitrariamente.

```mermaid
flowchart TD
    R[response + criteria + context] -->|thread| D[LLMEvaluator: DeepSeek]
    R -->|thread| O[LLMEvaluator: OpenAI]
    R -->|thread| T[TypesafeEvaluator]
    D -->|verdicts por critério| V[_vote_on_criterion por critério]
    O -->|verdicts por critério| V
    T -->|verdicts por critério| V
    V --> P[panel_result: verdicts, pass_rate, confidence, average_score]
```

### Falhas de um juiz

⚠️ **Hoje um juiz que falha derruba o painel inteiro, e não sai da
votação.** `evaluate` chama `pool.map(...)` sem `try/except` em volta de
cada `evaluator.evaluate`, então a exceção de um juiz é relançada por
`list(pool.map(...))`. Ela sobe por `jury_evaluation_node` e
`run_pipeline`, e a avaliação inteira falha. Os checkpoints dos estágios 1
e 2 ficam salvos sob o `thread_id`. Em `scripts/run_deep_agent.py` o item
vira `{"id": ..., "error": "..."}` e o lote segue.

Os casos que levantam:

- `LLMEvaluator`: provider fora do ar depois de `LLM_MAX_RETRIES`
  tentativas, key inválida ou vazia (401), modelo inexistente, ou 400 de
  requisição. Com `fallbacks=()` não há próximo target, então o
  `LLMClient` levanta o último erro.
- `TypesafeEvaluator`: qualquer erro do `TypesafeClient.ask` (3 tentativas
  com backoff em 5xx/429/rede), **inclusive a configuração vazia**, que é o
  default (`TYPESAFE_BASE_URL=""` → `httpx.UnsupportedProtocol`). Ver
  [config.md](config.md#júri-evaluatorpanel).

A abstenção (critério ausente de `verdicts`) só acontece quando o juiz
**responde** mas não no formato esperado. Para obter o comportamento
"provider fora sai da votação", o painel teria que capturar a exceção por
juiz e devolver `{"verdicts": {}, "evaluator": nome}`.

## `accuracy.py` — `AccuracyCalculator`

Compara a nota do painel (`average_score`, o número de compatibilidade
0-10) contra dados **anotados manualmente** (`load_annotated_data`, lista de
`{"score": float, ...}`). Sem dados carregados, sempre devolve
`{"accuracy": 0.5, "confidence": 0.0}` — é por isso que os runs sem dataset
anotado sempre mostram `final.accuracy = 5.0, confianca = 0.0` na saída.
**Nenhum caminho do pipeline chama `load_annotated_data`** — nem lê
`ANNOTATED_DATA_DIR` —, então hoje esse é o resultado de toda run.
`calculate_accuracy` mede `accuracy = 1 - |predicted - média_referência|/10`.
Também tem `calculate_criterion_accuracy` (por critério individual,
numérico ou categórico) e `compare_to_baseline` — nenhum dos dois é chamado
pelo pipeline atual.

## `hitl.py` — `HumanInTheLoop`

Gerencia fila de revisão humana em memória (não persiste em banco).

- `should_request_review(confidence, confidence_threshold=0.7, score=5.0)`:
  `True` se `confidence < threshold`, ou se a nota estiver na faixa
  borderline `[4.5, 5.5]` e a confiança for menor que
  `threshold + 0.2`. É essa função que `jury_evaluation_node` chama com a
  `confidence` do painel (a média de confiança dos vereditos de critério).
  ⚠️ O nó chama `should_request_review(confidence)` **sem passar
  `score`**, então vale o default `5.0`, que está sempre na faixa
  borderline: **o limiar efetivo do pipeline é `0.7 + 0.2 = 0.9`**, não
  0.7: toda avaliação com confiança de painel abaixo de 0.9 sai com
  `human_review_requested: true`. O `average_score` real do painel só é
  usado depois, em `request_review`.
- `request_review(...)` guarda a solicitação em `pending_reviews`.
- `submit_feedback(...)` registra a nota/feedback humano e calcula
  `discrepancy` vs. a nota automática — não há nenhum caller desse método
  no pipeline atual (seria o próximo passo para fechar o loop humano).
