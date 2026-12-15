# `src/config.py` — Configuração

Tudo lido de variáveis de ambiente (via `python-dotenv`, `.env` na raiz do
projeto) com defaults sensatos. `validate_config()` só checa se
`LLM_API_KEY`/`LLM_MODEL` estão setados (aviso, não bloqueia).

## Caminhos

| Variável | Default | Uso |
|---|---|---|
| `PROJECT_ROOT`, `DATA_DIR`, `RAW_DATA_DIR`, `ANNOTATED_DATA_DIR`, `OUTPUT_DATA_DIR` | relativos a `src/config.py` | `RAW_DATA_DIR`/`ANNOTATED_DATA_DIR`/`OUTPUT_DATA_DIR` são criados automaticamente no import (`mkdir(parents=True, exist_ok=True)`). `scripts/run_deep_agent.py` usa `RAW_DATA_DIR`/`OUTPUT_DATA_DIR` como defaults de `--dataset`/`--output`. `ANNOTATED_DATA_DIR` não é lido por ninguém — o `AccuracyCalculator` não carrega dados dali (ver [jury.md](jury.md#accuracypy--accuracycalculator)) |

## LLM padrão (`LLMClient` default e agente conversacional)

Estes valores são os defaults do construtor de `LLMClient`
([shared.md](shared.md#llmclientpy--llmclient)) — ou seja, o modelo
primário de **todo** cliente que não passa `model`/`api_key`/`base_url`
explícitos (`TaskClassifier`, `CriteriaGenerator`, os classificadores do
estágio 1) — e também o modelo do `deep_agent.py`. Os juízes **não** usam
estes valores: cada um recebe o seu de `JURY_PROVIDERS`.

| Variável (constante) | Env lida | Default | Observação |
|---|---|---|---|
| `LLM_MODEL` | `LLM_MODEL` | `deepseek-v4-pro` | |
| `LLM_API_KEY` | `DEEP_SEEK_API_KEY` | `""` | Não existe env `LLM_API_KEY`: a constante lê a chave da DeepSeek |
| `LLM_BASE_URL` | `DEEP_SEEK_BASE_URL` | `https://api.deepseek.com` | Idem: não existe env `LLM_BASE_URL` |
| `LLM_TEMPERATURE` | `LLM_TEMPERATURE` | `0.7` | Os classificadores sobrescrevem com `CLASSIFIER_LLM_TEMPERATURE` |
| `LLM_MAX_TOKENS` | `LLM_MAX_TOKENS` | `2048` | **Não** é o orçamento dos juízes nem dos classificadores, ver `JURY_LLM_MAX_TOKENS` e `CLASSIFIER_LLM_MAX_TOKENS`. Na prática só o `TaskClassifier` (que nem chama o LLM) e o agente conversacional ficam com ele |
| `LLM_TIMEOUT` | `LLM_TIMEOUT` | `60` (s) | Vale para todo `LLMClient`, juízes inclusive |

## Retry e fallback (todas as chamadas via `LLMClient`)

| Variável | Default | Uso |
|---|---|---|
| `LLM_MAX_RETRIES` | `3` | Tentativas **por modelo** antes da cadeia passar para o próximo; sobrescrevível por chamada (`call(..., max_retries=N)`) |
| `LLM_RETRY_BASE_DELAY` | `1.0` (s) | Base do backoff exponencial, com jitter (`uniform(d/2, d)`) para um pool não tentar de novo em uníssono |
| `LLM_RETRY_MAX_DELAY` | `30.0` (s) | Teto de cada espera, inclusive de um `Retry-After` exagerado do provider |
| `LLM_FALLBACK_PROVIDERS` | `openai` | Nomes de `PROVIDERS`, em ordem, tentados depois do primário. Vazio desliga o fallback |

`PROVIDERS`: registro único de vendors (`deepseek` via `LLM_MODEL_DEEP_SEEK`/
`DEEP_SEEK_API_KEY`/`DEEP_SEEK_BASE_URL`, `openai` via `LLM_MODEL_OPEN_AI`/
`OPEN_AI_API_KEY`/`OPEN_AI_BASE_URL`, `typesafe` via `LLM_MODEL_TYPESAFE`/
`TYPESAFE_API_KEY`/`TYPESAFE_BASE_URL`), de onde saem `JURY_PROVIDERS` e
`LLM_FALLBACK_PROVIDERS`. Só os de `OPENAI_COMPATIBLE_PROVIDERS`
(`deepseek`, `openai`) podem ser fallback — o Typesafe tem API própria.
Entradas sem `api_key` ou sem `model` são descartadas da cadeia (seriam só
uma forma mais lenta de falhar), e `validate_config()` avisa quais nomes
pedidos foram ignorados. Qual erro é retriável, qual pula de provider e qual
levanta na hora está em [shared.md](shared.md#llmclientpy--llmclient).

## Júri (`EvaluatorPanel`)

`JURY_PROVIDERS`: um dict (`name`, `model`, `api_key`, `base_url`) por juiz,
derivado de `PROVIDERS` na mesma ordem. `name == "typesafe"` é o que faz
`EvaluatorPanel._init_evaluators` escolher `TypesafeEvaluator` em vez de
`LLMEvaluator` para essa entrada. Cada `LLMEvaluator` constrói seu cliente
com `fallbacks=()`: um jurado respondendo com o modelo de outro vendor
quebraria a independência do painel.

⚠️ Diferente de `LLM_FALLBACK_PROVIDERS`, **`JURY_PROVIDERS` não descarta
provider sem credencial**: as três entradas de `PROVIDERS` sempre viram
juízes. Como os defaults do Typesafe (`LLM_MODEL_TYPESAFE`,
`TYPESAFE_API_KEY`, `TYPESAFE_BASE_URL`) são strings vazias, um ambiente
sem Typesafe configurado ainda tem o juiz Typesafe no painel, e ele falha
em toda chamada (URL sem protocolo). O mesmo vale para uma `OPEN_AI_API_KEY`
vazia (401). Como o painel não isola a falha de um juiz, isso derruba o
estágio 3 — ver [jury.md](jury.md#falhas-de-um-juiz). Para rodar com menos
juízes, passe `providers=` explícito ao `EvaluatorPanel`.

`JURY_LLM_MAX_TOKENS` (default `8000`): orçamento de tokens passado só pros
`LLMEvaluator`s (não afeta `LLM_MAX_TOKENS`/o agente conversacional, nem o
Typesafe, que não usa esse parâmetro). Precisa ser bem maior que o padrão
porque modelos de raciocínio gastam parte do orçamento em tokens de
raciocínio ocultos antes de escrever o veredito visível — com uma rubrica de
muitos critérios, um orçamento pequeno pode esgotar em raciocínio e devolver
texto vazio/cortado (`finish_reason: "length"`). Ver [jury.md](jury.md).

## Classificadores do pipeline

`CLASSIFIER_LLM_MAX_TOKENS` (default `8000`): orçamento dos estágios que não
são o júri mas também pedem JSON estruturado a um modelo de raciocínio —
todo classificador construído pelo `JSONClassifier`
([shared.md](shared.md#llmclassifierpy--jsonclassifier)), ou seja, os três
do `SemanticAnalyzer` e os quatro do `IntentAnalyzer`
([context_analysis.md](context_analysis.md)); a geração de critérios
dinâmicos do `CriteriaGenerator` ([rule_generator.md](rule_generator.md));
e o cliente de `scripts/eval_intent_accuracy.py`.

`CLASSIFIER_LLM_TEMPERATURE` (default `0.0`): temperatura dos clientes
criados pelo `JSONClassifier` (estágio 1). Classificar tem uma resposta
certa, e amostrar com o `LLM_TEMPERATURE` global (0.7) só adiciona
variância: medido no goldenset Bitext, duas runs do mesmo prompt diferiam
~1pp só pelo sampler. ⚠️ O `CriteriaGenerator` **não** usa este valor —
constrói seu cliente só com `max_tokens`, então gera critérios dinâmicos a
0.7.

Mesma causa do `JURY_LLM_MAX_TOKENS`, mas com uma falha **silenciosa**: cada
classificador degrada de forma independente, então um orçamento pequeno não
levanta erro — devolve o campo vazio e só registra o nome do prompt em
`classifier_failures`. Medido no `deepseek-v4-pro`, o prompt de key phrases
gasta ~7.4k tokens de raciocínio numa única conversa, ou seja: com o default
`LLM_MAX_TOKENS` (2048) ele nunca produzia saída alguma
(`finish_reason: "length"`, `completion_tokens == reasoning_tokens`, conteúdo
vazio). O `LLMClient` agora loga um aviso nomeando essa causa sempre que
`finish_reason == "length"`, em vez de devolver `""` sem explicação.

## Banco de dados / persistência

| Variável | Default | Uso |
|---|---|---|
| `DB_HOST`/`DB_PORT`/`DB_USER`/`DB_PASSWORD`/`DB_NAME` | `localhost`/`5432`/`admin`/``/`adapteval_agent` | Postgres, usado por `PostgresConnector` e no DSN do `PostgresSaver` (checkpointer do LangGraph) |
| `USE_POSTGRES_MEMORY` | `False` | Liga persistência do histórico de avaliações (`HistoryTracker`) e do checkpointer do LangGraph em Postgres; sem isso, tudo fica só em memória do processo |
| `USE_POSTGRES_CRITERIA` | `True` | Lê/grava o catálogo de rubricas (`evaluation_criteria`) no Postgres. Vem ligado porque o catálogo é a fonte de verdade da rubrica, não um arquivo opcional — ver [rule_generator.md](rule_generator.md#criteria_storepy--criteriarepository). Com `false`, ou sem banco acessível, o catálogo roda em memória: serve as mesmas rubricas padrão, mas critérios criados em runtime morrem com o processo |
| `VECTOR_DB_HOST`/`VECTOR_DB_PORT`/`VECTOR_DB_NAME` | `localhost`/`6379`/`adapteval_vectors` | Lidas mas não consumidas por ninguém — nem pelo `VectorStore` placeholder, que tem `localhost:6379` como default no próprio construtor |

## Logging / processamento

| Variável | Default | Uso |
|---|---|---|
| `LOG_LEVEL` | `INFO` | Nível de log de todos os loggers (`shared/logger.py`) |
| `LOG_FILE` | `logs/adapteval.log` | Arquivo de log rotativo (10MB x 5 backups) |
| `BATCH_SIZE`, `NUM_WORKERS`, `ASYNC_PROCESSING` | `32`/`4`/`False` | Lidas mas não consumidas por nenhum módulo do pipeline atual |

## Avaliação

| Variável | Default | Uso |
|---|---|---|
| `CONFIDENCE_THRESHOLD` | `0.7` | **Não é lida por nenhum módulo.** O `0.7` de `HumanInTheLoop.should_request_review` é um default literal do método, não esta variável — mudar a env não muda nada. E o limiar efetivo do pipeline é 0.9, não 0.7: ver [jury.md](jury.md#hitlpy--humanintheloop) |
| `MIN_EVALUATORS` | `3` | Documental — só aparece numa docstring do `EvaluatorPanel`. O tamanho do painel é `len(JURY_PROVIDERS)`, e nada valida esse mínimo em runtime |
| `USE_HUMAN_IN_THE_LOOP` | `True` | Lida mas não checada em nenhum `if` do pipeline atual — o HITL é sempre acionado quando a confiança é baixa, independente desta flag |
| `CACHE_SIZE_MB`, `CACHE_TTL_HOURS` | `1024`/`24` | `CacheManager` (cache de avaliação por texto de conversa) |
| `ENABLE_CALIBRATION` | `True` | Lida mas não checada em nenhum lugar — `CalibrationManager` nem é chamado pelo pipeline atual (ver [memory_manager.md](memory_manager.md)) |

## Langfuse

| Variável | Default | Uso |
|---|---|---|
| `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY` | `""` | Sem ambos, tracing e prompt management ficam desligados (fallback local) em todo o pipeline |
| `LANGFUSE_HOST` (env `LANGFUSE_BASE_URL`) | `https://cloud.langfuse.com` | Host da instância Langfuse |
