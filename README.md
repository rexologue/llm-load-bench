# llm-load-bench

Нагрузочный бенчмарк для OpenAI-совместимых inference-серверов **vLLM** и **SGLang**
плюс генератор сравнительных отчётов.

Отличие от `vllm bench` / `genai-perf` и подобных: промпты собираются не из синтетического
шума, а из **реальных диалогов** и **реального system prompt**. Плюс к клиентским замерам
runner снимает `/metrics` бэкенда до и после каждого прогона и приводит разные схемы имён
vLLM и SGLang к одному набору полей — так что результаты двух бэкендов сравнимы напрямую.

Три скрипта:

| Файл | Что делает |
|---|---|
| `bench.py` | Гоняет нагрузку, пишет JSONL — по строке на профиль. |
| `bench_report.py` | Собирает несколько JSONL в сравнительные графики, `summary.csv` и HTML/Confluence-страницу. |
| `confluence_publish.py` | Заливает готовую страницу в self-hosted Confluence через REST. |

---

## Содержание

**Runner**

- [Как это работает](#как-это-работает)
- [Установка](#установка)
- [Что нужно подготовить](#что-нужно-подготовить)
  - [System prompt: файл или директория](#system-prompt-файл-или-директория)
  - [Диалоги](#диалоги)
- [Запуск](#запуск)
- [Конфиг: разбор всех полей](#конфиг-разбор-всех-полей)
- [Профили и раскрытие sweep-осей](#профили-и-раскрытие-sweep-осей)
- [Режимы тестов](#режимы-тестов)
  - [fixed_context](#режим-fixed_context)
  - [dialog_replay](#режим-dialog_replay)
  - [mix](#режим-mix)
- [Формат результата](#формат-результата)
  - [meta](#блок-meta)
  - [recorder](#блок-recorder)
  - [backend](#блок-backend)
- [Cache hit rate](#cache-hit-rate)
- [Разбор результатов вручную](#разбор-результатов-вручную)
- [Записи прогонов: artifacts/](#записи-прогонов-artifacts)

**Отчёты**

- [bench_report.py — графики](#bench_reportpy--графики)
- [bench_report.py — HTML для Confluence](#bench_reportpy--html-для-confluence)
- [confluence_publish.py — публикация в self-hosted Confluence](#confluence_publishpy--публикация-в-self-hosted-confluence)

**Прочее**

- [Требования к серверу](#требования-к-серверу)
- [Подводные камни](#подводные-камни)

---

## Как это работает

Один прогон (профиль) выполняется так:

1. Загружается system prompt — из файла или из директории с пулом промптов.
2. Загружается папка `messages/` с `*.json` диалогами.
3. По правилам режима собираются `RequestSpec` — готовые списки сообщений для каждого запроса.
   Длина промпта при этом меряется через `POST {base_url}/tokenize` бэкенда (с фолбэком на грубую оценку).
4. Снимается снапшот `GET {metrics_url}` — **до** прогона.
5. Запросы отправляются в `POST {base_url}/v1/chat/completions` в режиме streaming,
   `concurrency` воркерами, разбирающими общую очередь.
6. Клиент сам замеряет по SSE-потоку: `ttft`, `tpot`, `itl`, `e2e`, токены, throughput.
7. Снимается снапшот `/metrics` — **после** прогона.
8. Метрики бэкенда считаются как дельта `after - before` (счётчики и гистограммы) либо как
   значение `after` (gauge), имена vLLM/SGLang нормализуются в общие поля.
9. В выходной JSONL дописывается **одна строка на профиль**.

```
systems/ ───┐
            ├─→ build_specs(mode) ─→ [RequestSpec, ...] ─→ streaming /v1/chat/completions ─→ recorder{}
messages/ ──┘                                                                                   │
                                                                                                ▼
/metrics (before) ──────────────────────────────────────→ /metrics (after) ──→ backend{} ──→ JSONL
                                                                                                │
                                                          bench_report.py ←──────────────────────┘
                                                                 │
                                                    plots + summary.csv + HTML/Confluence XML
```

---

## Установка

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` покрывает runner (`httpx`, `PyYAML`) и `bench_report.py` (`numpy`, `pandas`, `matplotlib`).

`confluence_publish.py` обходится тем же `httpx`, что и runner.

---

## Что нужно подготовить

### System prompt: файл или директория

`system_path` принимает два варианта.

**Файл.** Содержимое целиком становится `system`-сообщением, которое подставляется
**в каждый** запрос.

**Директория.** Каждый файл внутри — отдельный system prompt, и они выбираются
**по кругу**. Это нужно, когда один бэкенд обслуживает несколько разных агентов /
сценариев и надо померить нагрузку на их смеси, а не на одном промпте.

```yaml
system_path: "./systems"      # директория вместо файла
system_glob: "*.txt"          # необязательно; по умолчанию — все файлы
```

Правила отбора файлов в директории:

- берутся **все обычные файлы**, отсортированные по имени; расширение неважно;
- скрытые файлы (`.` в начале имени) пропускаются;
- пустые файлы пропускаются с предупреждением в stderr;
- поддиректории игнорируются (рекурсии нет — но `system_glob: "**/*.txt"` её включит);
- если не осталось ни одного пригодного файла — запуск падает с ошибкой.

`system_glob` действует только для директории; для одиночного файла игнорируется.

**Как распределяются промпты по запросам:**

| Режим | Правило |
|---|---|
| `fixed_context` | По кругу **на каждый запрос**: запрос №`i` получает system №`i % N`. Диалоги крутятся по своему кругу, поэтому за прогон перебираются комбинации «диалог × system». |
| `dialog_replay` | По кругу **на каждый диалог**: все ходы одного диалога получают один и тот же system. Иначе соседние ходы перестали бы делить общий префикс, и режим перестал бы воспроизводить реальный call-flow. |
| `mix` | Каждый компонент следует правилу своего режима; `fixed_context`-компоненты продолжают общий счётчик со смещением по предыдущим компонентам. |

Привязка стабильна на весь прогон: пул строится один раз, `shuffle` только переставляет
уже готовые запросы. Строго равномерное распределение получится, только если число
запросов кратно числу system-промптов (а для `dialog_replay` — если число диалогов кратно
ему, и диалоги одинаковой длины). Фактическое распределение всегда видно в результате:

```json
"recorder": {
  "systems": {
    "by_file": {"sales.txt": 34, "support.txt": 33, "billing.txt": 33}
  }
}
```

Если `system_path` не указан — system-сообщение не добавляется вообще.

### Диалоги

Каждый `*.json` файл в `messages_dir` — один диалог. Поддерживаются оба формата:

```json
[
  {"role": "user", "content": "..."},
  {"role": "assistant", "content": "..."}
]
```

```json
{
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

Ключ-обёртка ищется среди: `messages`, `conversation`, `turns`, `dialog`, `dialogue`.

**Нормализация полей.** Роль читается из `role` / `speaker` / `from`, текст — из
`content` / `text` / `message`. Синонимы ролей приводятся к канону:

| В файле | Станет |
|---|---|
| `human`, `customer`, `client` | `user` |
| `bot`, `model`, `ai`, `agent` | `assistant` |
| `system`, `user`, `assistant`, `tool` | без изменений |

Сообщения с любой другой ролью **молча отбрасываются**.

**`system` внутри файлов диалогов отбрасывается** — общий system берётся только из
`system_path`, чтобы не получить два system-промпта в одном запросе.

Файл, который не удалось распарсить, пропускается с предупреждением в stderr
(`[warn] skip <file>: ...`) — прогон при этом не падает. Если в итоге не загрузилось
ни одного диалога — запуск падает с ошибкой.

Чем больше и разнообразнее набор диалогов, тем реалистичнее нагрузка на prefix cache.
Практический минимум — десятки файлов, лучше 100+.

---

## Запуск

```bash
python bench.py --config bench.vllm.example.yaml     # vLLM
python bench.py --config bench.sglang.example.yaml   # SGLang
```

Единственный аргумент — путь к YAML-конфигу. **Все относительные пути внутри конфига
(`system_path`, `messages_dir`, `output_jsonl`) резолвятся относительно директории самого
конфига, а не относительно текущего рабочего каталога.** Это позволяет запускать бенч
из любого места.

Прогресс печатается в stdout:

```
Loaded dialogues: 120 from /path/to/messages
Loaded system prompts: 3 (pool) from /path/to/systems
Runs expanded: 63
Output: /path/to/artifacts/records/qwen3.5-35b-a3b.1x6000pro.vllm/run.jsonl

[1/63] ctx_sweep_ctx7000_c1: mode=fixed_context concurrency=1 total_requests=100
  progress 20/100 ok=20 errors=0
  ...
  done ok=100/100 ttft_p95=0.412 tpot_p95=0.019 e2e_p95=2.87 out_tok/s=1204.5
```

---

## Конфиг: разбор всех полей

### Подключение к бэкенду

```yaml
backend_type: "vllm"                            # vllm | sglang | auto
base_url: "http://127.0.0.1:36999"              # БЕЗ /v1
metrics_url: "http://127.0.0.1:36999/metrics"
model: "calls-model"                            # значение поля "model" в запросе
api_key: null                                   # если задан → Authorization: Bearer <key>
```

| Поле | Смысл |
|---|---|
| `backend_type` | Какую карту имён метрик использовать. `auto` — определить по префиксу метрик (`vllm:` / `sglang:`) в первом снапшоте `/metrics`. |
| `base_url` | Корень API. Хвостовой `/v1` автоматически обрезается, так что оба варианта записи работают. От него строятся `POST /v1/chat/completions` и `POST /tokenize`. |
| `metrics_url` | Полный URL Prometheus-эндпоинта. Если не задан — берётся `{base_url}/metrics`. |
| `model` | Имя модели в теле запроса. Должно совпадать с `--served-model-name` сервера. Также используется как кандидат для фильтра по label'ам метрик. |
| `api_key` | Bearer-токен, если сервер поднят с авторизацией. `null` — без авторизации. |

### Данные и вывод

```yaml
system_path: "./system.txt"       # либо директория: "./systems"
# system_glob: "*.txt"
messages_dir: "./messages"
output_jsonl: "./artifacts/records/qwen3.5-35b-a3b.1x6000pro.vllm/run.jsonl"
overwrite_output: true
```

| Поле | Смысл |
|---|---|
| `system_path` | Файл общего system prompt **или директория** с пулом промптов, выбираемых по кругу. Можно опустить/`null` — тогда system не подставляется. Алиас: `system_dir`. |
| `system_glob` | Маска отбора файлов, если `system_path` — директория. По умолчанию `*` (все обычные нескрытые файлы). Для одиночного файла игнорируется. |
| `messages_dir` | Папка с `*.json` диалогами. Можно указать и путь к одному файлу. Алиас: `messages_path`. |
| `output_jsonl` | Куда писать результаты. Директория создаётся автоматически. Алиас: `output_file`. |
| `overwrite_output` | `true` — удалить существующий файл перед стартом. `false` (по умолчанию) — дописывать в конец. |

### Транспорт и прочее

```yaml
request_timeout_sec: 300
http_connection_limit: 0
progress_every: 20
seed: 12345
max_itl_samples_in_memory: 1000000
```

| Поле | Смысл |
|---|---|
| `request_timeout_sec` | Таймаут на один HTTP-запрос целиком, включая весь стрим. При срабатывании запрос попадёт в `recorder.errors`. |
| `http_connection_limit` | Лимит соединений в пуле httpx. `0` — без лимита (по умолчанию). Ставьте >0, только если хотите искусственно ограничить клиента. |
| `progress_every` | Через сколько завершённых запросов печатать строку прогресса. `0` — не печатать. |
| `seed` | База для детерминированного `shuffle`. Для профиля №`i` используется `seed + i`, так что перемешивание в разных профилях разное, но воспроизводимое. |
| `max_itl_samples_in_memory` | Потолок числа ITL-замеров, хранимых **на один запрос**. Защита от разрастания памяти на очень длинных генерациях. |

### Токенизатор

Нужен только для того, чтобы собирать промпты заданного размера в `fixed_context`.
На сам запрос к модели не влияет.

```yaml
tokenizer:
  enabled: true
  mode: "endpoint"          # endpoint | rough
  add_generation_prompt: true
  timeout_sec: 60
  chat_template_kwargs:
    enable_thinking: false
```

- **`mode: endpoint`** — считать реальным токенизатором сервера через `POST {base_url}/tokenize`.
  Runner последовательно пробует несколько форматов тела запроса, пока какой-то не сработает:

  | Стратегия | Тело |
  |---|---|
  | `chat_with_model` | `{model, messages, add_generation_prompt, return_token_strs}` |
  | `chat_without_model` | то же без `model` |
  | `prompt_with_model` | `{model, prompt: <отрендеренный чат>, add_special_tokens: false}` |
  | `text_native` | `{text: <отрендеренный чат>}` |
  | `prompt_native` | `{prompt: <отрендеренный чат>}` |

  Первая сработавшая стратегия **закрепляется жёстко**: дальше пробуется только она, и если
  она вдруг перестанет работать, вызов сразу уходит в грубую оценку, а не перебирает
  остальные варианты. Итоговая стратегия видна в `meta.tokenizer.strategy`.

- **`mode: rough`** (и фолбэк при неработающем `/tokenize`) — грубая оценка: чат рендерится
  в `<|im_start|>role\n...<|im_end|>` и делится на 4 символа на токен. Точность плохая, но
  прогон не падает. Каждое падение эндпоинта пишет предупреждение в stderr и увеличивает
  `meta.tokenizer.endpoint_fail`.

- `chat_template_kwargs` — если не задан явно, наследуется из `payload.chat_template_kwargs`,
  чтобы длина промпта считалась ровно с теми же настройками шаблона, с какими пойдёт запрос.

- Результаты кешируются по хешу списка сообщений (`meta.tokenizer.cache_hit` / `cache_miss`).
  Это критично: бинарный поиск размера промпта делает десятки вызовов на каждый запрос.

### Метрики

```yaml
metrics:
  enabled: true
  url: "http://127.0.0.1:36999/metrics"
  label_filter: {}
  # label_filter:
  #   model_name: "calls-model"
```

- `enabled: false` — не ходить в `/metrics` вообще; блок `backend` будет пустой заглушкой
  с `scrape.disabled = true`.
- `label_filter` — по каким label'ам отбирать серии. Нужен, если один `/metrics` отдаёт
  несколько моделей. Для сервера с одной моделью оставляйте пустым.

**Фильтр по модели умный.** vLLM и SGLang в разных версиях называют label модели
`model`, `model_name` или `served_model_name`. Runner перебирает кандидатов по приоритету:

1. точно ваш `label_filter`;
2. он же, но с заменой ключа модели на каждый из алиасов;
3. только алиас модели со значением из `label_filter`;
4. только алиас модели со значением из корневого `model`;
5. пустой фильтр (без отбора).

Берётся первый кандидат, у которого нашлась хоть одна серия. Благодаря этому метрики не
занулятся молча из-за расхождения в имени label'а. Что реально сработало — видно в полях
`*_source_metric` и `*_source_label_filter`, а полный список кандидатов и найденные
значения label'а модели — в `backend.scrape`.

### Payload запроса

```yaml
payload:
  max_tokens: 128
  temperature: 0.0
  top_p: 1.0
  stream: true
  stream_options:
    include_usage: true
  chat_template_kwargs:
    enable_thinking: false
```

Это тело запроса к `/v1/chat/completions` как есть. Runner сам добавит `model` и `messages`
и принудительно включит `stream`, если его забыли.

- `stream_options.include_usage: true` **строго рекомендуется** — иначе точных
  `prompt_tokens`/`completion_tokens` от сервера не будет и придётся довольствоваться
  оценками. Насколько это реально случилось — покажет `recorder.token_accounting`.
- `extra_body` (понятие из OpenAI SDK) разворачивается в корень тела — это сырой HTTP,
  никакого SDK тут нет.
- `temperature: 0.0` делает генерацию детерминированной, что уменьшает разброс длин
  ответов между профилями.

**Цепочка слияния payload** (каждый следующий уровень перекрывает предыдущий, слияние
рекурсивное по вложенным словарям):

```
payload (корень конфига)  →  runs[].payload  →  components[].payload
```

---

## Профили и раскрытие sweep-осей

**Один профиль = один прогон = одна строка JSONL.**

Поля `concurrency` и `target_tokens` могут быть списками. В этом случае runner
раскрывает их в **декартово произведение** — по профилю на комбинацию:

```yaml
- name: "ctx_sweep"
  mode: "fixed_context"
  target_tokens: [7000, 10000]
  concurrency: [1, 5]
  total_requests: 100
```

даст четыре профиля, в таком порядке (внешний цикл — `concurrency`, внутренний — `target_tokens`):

1. `ctx_sweep_ctx7000_c1`
2. `ctx_sweep_ctx10000_c1`
3. `ctx_sweep_ctx7000_c5`
4. `ctx_sweep_ctx10000_c5`

Каждый профиль отправляет **свои** `total_requests` запросов (в примере — 100 на профиль,
400 суммарно) и агрегирует статистику внутри своей строки. То есть p50/p95/p99 в строке
`ctx_sweep_ctx7000_c1` посчитаны по её собственным 100 запросам.

Схема имени: `{name}_ctx{target_tokens}_c{concurrency}`, либо `{name}_c{concurrency}`,
если `target_tokens` не задан (например, в `dialog_replay` и `mix`).

Исходное имя, режим и оси сохраняются в `meta.profile.base_name` и `meta.profile.key` —
именно по ним `bench_report.py` группирует строки и выбирает оси графиков.

### Общие поля профиля

| Поле | По умолчанию | Смысл |
|---|---|---|
| `name` | значение `mode` | Базовое имя, к которому дописывается суффикс осей. |
| `mode` | `fixed_context` | `fixed_context` \| `dialog_replay` \| `mix`. |
| `concurrency` | `1` | Число параллельных воркеров. Скаляр или список. |
| `total_requests` | `1` | Сколько запросов отправить в этом профиле. |
| `target_tokens` | — | Целевой размер промпта. Обязателен для `fixed_context`. Скаляр или список. |
| `shuffle` | `false` (для `mix` — `true`) | Перемешивать ли запросы перед отправкой, с сидом `seed + индекс_профиля`. |
| `payload` | — | Переопределения тела запроса поверх корневого `payload`. |
| `request_after_roles` | `["user"]` | Только для `dialog_replay`. |
| `components` | — | Только для `mix`. Алиас: `mix`. |

### Как работает concurrency

Все `total_requests` спеки складываются в очередь, поднимается `concurrency` асинхронных
воркеров, каждый в цикле забирает следующую спеку и шлёт запрос. Это **закрытая модель
нагрузки** (closed loop): ровно `concurrency` запросов в полёте, новый уходит только когда
завершился предыдущий. Заданного RPS тут нет и быть не может — фактический RPS определяется
скоростью бэкенда и виден в `recorder.throughput.requests_per_sec`.

---

## Режимы тестов

### Режим `fixed_context`

Строит промпт заданного размера в токенах — для замера того, как бэкенд ведёт себя на
конкретной длине контекста.

```yaml
- name: "ctx_sweep"
  mode: "fixed_context"
  target_tokens: [7000, 10000, 15000, 20000, 26000]
  concurrency: [1, 5, 10, 20, 50, 100]
  total_requests: 100
```

Алгоритм для запроса №`i`:

1. Берётся диалог `dialogues[i % len(dialogues)]` — то есть запросы равномерно
   разбредаются по всему набору диалогов. Если `system_path` — директория, тем же
   индексом `i` выбирается и system prompt (`systems[i % N]`).
2. Реплики диалога добавляются по порядку, а когда диалог кончается —
   **начинают повторяться по кругу** (`messages[i % n]`), пока промпт не достигнет
   `target_tokens`. Сначала удвоением ищется верхняя граница, потом бинарным поиском —
   минимальное число реплик, дающее ≥ `target_tokens`.

> **Зацикливание диалога** — важная деталь. Короткие диалоги не «не дотягивают» до цели,
> они повторяются. Побочный эффект: такой промпт содержит буквальные повторы, и prefix
> cache на нём ведёт себя заметно оптимистичнее, чем на настоящем длинном разговоре.
> Для сравнения движков между собой это не мешает (искажение симметрично), но абсолютные
> цифры cache hit rate берите из `dialog_replay` / `mix`.

> **`target_reached` здесь всегда `true`**, а `target_not_reached_count` всегда 0 —
> бинарный поиск по определению останавливается на длине, дающей ≥ `target_tokens`.
> Поле осталось в схеме для совместимости.

> **Запрос не обязан заканчиваться на `user`.** Промпт обрезается там, где достигнут
> бюджет токенов, так что последней может оказаться реплика `assistant`. А если сам
> system prompt уже ≥ `target_tokens`, бинарный поиск сойдётся к нулю реплик и уйдёт
> **system-only** запрос. Некоторые chat-шаблоны (Qwen-подобные) такие промпты отвергают —
> это вылезет как HTTP-ошибки в `recorder.errors`. Держите минимальный `target_tokens`
> заведомо больше размера system prompt.

### Режим `dialog_replay`

Проигрывает диалоги так, как они шли бы в живом трафике: каждый префикс, заканчивающийся
на `user`, становится отдельным запросом.

```yaml
- name: "dialog_replay"
  mode: "dialog_replay"
  concurrency: [20, 50]
  total_requests: 500
  request_after_roles: ["user"]
```

Как строится пул:

1. Для каждого диалога и каждой позиции `i` — если роль сообщения `i` входит в
   `request_after_roles`, префикс `messages[0..i]` (с добавленным system) становится
   точкой запроса.
2. Пул из всех таких точек по всем диалогам — это и есть множество возможных запросов.
3. При `shuffle: true` пул перемешивается детерминированным сидом.
4. Из пула берётся `total_requests` элементов **по кругу** (`pool[i % len(pool)]`).
   То есть `total_requests` может быть и больше, и меньше размера пула.

`request_after_roles` можно расширить, например `["user", "tool"]` — если нужно
эмулировать ещё и дозапросы после ответа инструмента.

Если `system_path` — директория, system выбирается **на диалог**, а не на запрос:
все точки запроса из диалога №`k` получают `systems[k % N]`. Так все ходы одного
разговора продолжают делить общий префикс.

Это ближе к реальному call-flow, чем один искусственно раздутый большой промпт: длины
промптов естественно распределены, а последовательные ходы одного диалога дают настоящие
попадания в prefix cache. **Абсолютные цифры prefix cache корректнее брать отсюда**, а не
из `ctx_sweep`.

### Режим `mix`

Один профиль = взвешенная смесь разнотипных запросов. Нужен, когда интересен не
изолированный замер, а поведение под трафиком, похожим на продовый.

```yaml
- name: "mixed_callcenter"
  mode: "mix"
  concurrency: [20, 50, 80]
  total_requests: 500
  shuffle: true
  components:
    - name: "dialog_turns"
      mode: "dialog_replay"
      weight: 5
      request_after_roles: ["user"]
      payload:
        max_tokens: 128

    - name: "ctx_7k_short"
      mode: "fixed_context"
      weight: 3
      target_tokens: 7000
      payload:
        max_tokens: 32

    - name: "ctx_15k_normal"
      mode: "fixed_context"
      weight: 1
      target_tokens: 15000
      payload:
        max_tokens: 128
```

Поля компонента:

| Поле | Смысл |
|---|---|
| `name` | Имя компонента; по нему считается фактическое распределение в результате. |
| `mode` | `fixed_context` или `dialog_replay` — та же семантика, что и у профилей верхнего уровня. |
| `weight` | Вес в разбиении. Неотрицательное число, сумма весов должна быть > 0. |
| `target_tokens` | Обязателен для `fixed_context`-компонента. |
| `request_after_roles` | Для `dialog_replay`-компонента. |
| `shuffle` | Перемешать пул внутри `dialog_replay`-компонента. |
| `payload` | Переопределения payload для запросов только этого компонента. |

**Разбиение детерминировано.** `total_requests` делится по весам, дробные остатки
раздаются компонентам с наибольшей дробной частью. Для `total_requests: 500` и весов
`5:3:1` получится `278/167/55`; для весов `5:3` — `312/188`. Никакого рандома.

`fixed_context`-компоненты берут диалоги со смещением, накопленным по предыдущим
компонентам, — чтобы разные компоненты не собирали промпты из одних и тех же диалогов.

`shuffle` для `mix` по умолчанию **включён** (в отличие от обычных профилей): без
перемешивания все запросы одного компонента шли бы подряд, и это была бы не смесь, а
последовательность блоков.

Фактическое распределение попадает в результат:

```json
"recorder": {
  "components": {
    "by_name": {"dialog_turns": 278, "ctx_7k_short": 167, "ctx_15k_normal": 55},
    "by_mode": {"dialog_replay": 278, "fixed_context": 222}
  }
}
```

а ожидаемое (посчитанное до прогона) — в `meta.profile.component_counts_expected`.

---

## Формат результата

Одна строка JSONL на профиль:

```json
{
  "meta":     { "...": "что и как запускали" },
  "recorder": { "...": "что намерил клиент по HTTP-стриму" },
  "backend":  { "...": "что сказал /metrics бэкенда" }
}
```

Смысл разделения: `recorder` — правда с точки зрения клиента (включая сеть и очередь на
стороне сервера), `backend` — правда с точки зрения движка. Расхождение между ними само по
себе диагностично: например, большой клиентский `ttft` при маленьком серверном
`prefill_sec` означает, что время уходит в очереди, а не в вычислениях.

### Блок `meta`

| Поле | Смысл |
|---|---|
| `run_id` | UUID прогона. |
| `run_name` | Развёрнутое имя профиля (`ctx_sweep_ctx7000_c1`). |
| `run_index` | Порядковый номер профиля в этом запуске. |
| `started_at`, `ended_at`, `duration_sec` | Время прогона (UTC ISO-8601). |
| `profile` | Полное описание профиля: `base_name`, `key` (оси до раскрытия), `mode`, `target_tokens`, `concurrency`, `total_requests`, `is_mixed`, а для `mix` — ещё `components` и `component_counts_expected`. |
| `backend_type_configured` | Что было указано в конфиге (`auto` — если определялось автоматически; фактический тип смотрите в `backend.scrape.backend_type`). |
| `base_url`, `metrics_url`, `model` | Куда ходили. |
| `mode`, `concurrency`, `total_requests`, `target_tokens`, `request_after_roles` | Дубли ключевых параметров на верхнем уровне — для удобной фильтрации. |
| `messages_path`, `system_path`, `dialogues_loaded` | Какие данные использовались. |
| `system_glob`, `system_files`, `systems_loaded` | Маска отбора, имена реально загруженных файлов system prompt и их количество. |
| `payload` | Итоговый payload после всех слияний (без `messages`). |
| `tokenizer` | `enabled`, `mode`, сработавшая `strategy`, статистика кеша, число падений эндпоинта. |

### Блок `recorder`

Всё посчитано клиентом по SSE-потоку.

**Как считаются тайминги.** Отсчёт начинается перед отправкой запроса. «Токеном» для
клиента считается chunk, в котором пришёл непустой текст — `delta.content`,
`delta.reasoning_content` или `delta.tool_calls`.

| Метрика | Как считается |
|---|---|
| `ttft_sec` | От старта запроса до **первого** непустого chunk'а. |
| `tpot_sec` | `(время_последнего_chunk − время_первого_chunk) / (completion_tokens − 1)`. Если `completion_tokens` неизвестен или ≤ 1 — берётся среднее по ITL. |
| `itl_sec` | Интервалы **между соседними chunk'ами**. |
| `e2e_sec` | Полная длительность запроса — от отправки до конца стрима. |

> **Важно:** `itl` и `observed_chunks` измеряются в chunk'ах, а не в токенах. Если сервер
> отдаёт больше одного токена на chunk (а он это делает под нагрузкой), ITL — это не
> «межтокенная», а «межчанковая» задержка, и `observed_chunks` меньше реального числа
> токенов. `tpot`, наоборот, считается через `completion_tokens` из `usage` и потому
> честно per-token — при условии, что включён `stream_options.include_usage`.

**Токены.** `prompt_tokens` / `completion_tokens` / `total_tokens` берутся из `usage`
последнего chunk'а. Если `usage` не пришёл — фолбэки: `prompt_tokens` = оценка
токенизатора на этапе сборки промпта, `completion_tokens` = число chunk'ов.

**Насколько этому можно верить — показывает отдельный блок:**

```json
"token_accounting": {
  "usage_present_rate": 1.0,
  "completion_from_usage_rate": 1.0,
  "note": "if completion_from_usage_rate < 1.0, some completion_tokens (hence TPOT and output tok/s) fall back to chunk counts and are approximate"
}
```

Если `completion_from_usage_rate < 1.0` — часть `completion_tokens` посчитана по чанкам,
и всё производное от них (`tpot_sec`, `completion_tokens_per_sec`, `total_tokens_per_sec`)
на этом прогоне приблизительно. Это первое, что надо проверить, если цифры выглядят странно.

`cached_prompt_tokens` — из `usage.prompt_tokens_details.cached_tokens`
(или `input_tokens_details.cache_read_input_tokens`), если сервер это отдаёт.

**Структура блока:**

```json
"recorder": {
  "components": {"by_name": {}, "by_mode": {}},
  "systems": {"by_file": {"sales.txt": 34, "support.txt": 33}},
  "requests": {
    "total": 100, "success": 100, "error": 0, "success_rate": 1.0,
    "status_codes": {"200": 100},
    "target_reached_count": 100,
    "target_not_reached_count": 0
  },
  "throughput": {
    "duration_sec": 42.1,
    "requests_per_sec": 2.37,
    "errors_per_sec": 0.0,
    "prompt_tokens_per_sec": 16612.3,
    "completion_tokens_per_sec": 303.9,
    "total_tokens_per_sec": 16916.2,
    "note": "throughput counts successful requests only, over wall-clock duration"
  },
  "token_accounting": {"usage_present_rate": 1.0, "completion_from_usage_rate": 1.0},
  "ttft_sec": {"count": 100, "min": 0.08, "max": 0.9, "mean": 0.21, "p50": 0.19, "p90": 0.35, "p95": 0.41, "p99": 0.78},
  "tpot_sec": {},
  "itl_sec": {},
  "e2e_sec": {},
  "prompt_tokens": {},
  "completion_tokens": {},
  "total_tokens": {},
  "cached_prompt_tokens": {},
  "observed_chunks": {},
  "message_count": {},
  "errors": {"top": [{"error": "...", "count": 3}]}
}
```

Каждый блок статистики — это `count / min / max / mean / p50 / p90 / p95 / p99`,
перцентили считаются по отсортированному массиву с линейной интерполяцией между соседними
значениями. **Статистики считаются только по успешным запросам**; ошибки видны отдельно
в `requests` и `errors.top` (топ-10 по частоте, текст обрезан до 240 символов).

`throughput` считается по wall-clock всего профиля: в числителе — токены/запросы успешных
запросов, в знаменателе — полная длительность прогона (включая время, потраченное на
неудачные). Поэтому просадка throughput под перегрузом и просадка из-за отказов различимы
только вместе с `errors_per_sec` и `success_rate` — смотрите их рядом.

### Блок `backend`

То же самое, но глазами движка: дельта `/metrics` между снимками до и после прогона.
vLLM и SGLang экспортируют разные имена — runner раскладывает их в одинаковые поля.

**Логические поля, общие для обоих бэкендов:**

| Поле | Что это | vLLM | SGLang |
|---|---|---|---|
| `ttft_sec` | Time to first token | `vllm:time_to_first_token_seconds` | `sglang:time_to_first_token_seconds` |
| `tpot_sec` | Время на выходной токен | `vllm:request_time_per_output_token_seconds` | `sglang:time_per_output_token_seconds` |
| `itl_sec` | Межтокенная задержка | `vllm:inter_token_latency_seconds` | `sglang:inter_token_latency_seconds` |
| `e2e_sec` | Полная латентность запроса | `vllm:e2e_request_latency_seconds` | `sglang:e2e_request_latency_seconds` |
| `queue_sec` | Время в очереди планировщика | `vllm:request_queue_time_seconds` | `sglang:queue_time_seconds` |
| `prefill_sec` | Время префилла | `vllm:request_prefill_time_seconds` | через `per_stage_req_latency_seconds` |
| `decode_sec` | Время декода | `vllm:request_decode_time_seconds` | через `per_stage_req_latency_seconds` |
| `inference_sec` | Prefill + decode | `vllm:request_inference_time_seconds` | — |
| `prompt_tokens` | Гистограмма длин промптов | `vllm:request_prompt_tokens` | `sglang:request_prompt_tokens` |
| `completion_tokens` | Гистограмма длин ответов | `vllm:request_generation_tokens` | `sglang:request_generation_tokens` |

Все эти поля имеют одинаковую форму:

```json
"ttft_sec": {
  "source_metric": "vllm:time_to_first_token_seconds",
  "count": 100, "mean": 0.23, "p50": 0.2, "p90": 0.36, "p95": 0.42, "p99": 0.81
}
```

> **Как считаются перцентили бэкенда.** Из Prometheus-гистограммы берётся **дельта
> бакетов** между снимками (`after − before`), то есть значения относятся именно к этому
> прогону, а не ко всему аптайму сервера. Внутри бакета делается линейная интерполяция.
> Точность ограничена сеткой бакетов бэкенда: если между `0.5` и `1.0` нет границы, p95
> внутри этого диапазона — оценка. Клиентские перцентили из `recorder` точнее, зато
> серверные разбивают латентность на фазы.

**Прочие блоки:**

```json
"backend": {
  "scrape": {
    "ok": true,
    "backend_type": "vllm",
    "metrics_url": "...",
    "series_count": 812,
    "label_filter": {},
    "label_filter_candidates": [{}],
    "model_label_values": {"model_name": ["calls-model"]},
    "present_candidate_metrics": {"ttft": ["vllm:time_to_first_token_seconds"]}
  },
  "tokens": {
    "prompt_total_delta": 1660000,
    "generation_total_delta": 12800,
    "cached_total_delta": null,
    "prompt_cached_total_delta": 1400000,
    "total_delta": 1672800
  },
  "requests": {"success_total_delta": 100, "aborted_total_delta": null},
  "cache": { "...": "см. следующий раздел" },
  "scheduler": {
    "running_after": 0,
    "waiting_after": 0,
    "swapped_after": 0,
    "used_tokens_after": null,
    "max_total_tokens_after": null,
    "preemptions_delta": 0,
    "gen_throughput_after": null
  },
  "stage_latency_sec": {"source_metric": "sglang:per_stage_req_latency_seconds", "label": "stage", "by_stage": {}},
  "prefill_stage_sec": {"by_stage": {}},
  "decode_stage_sec": {"by_stage": {}}
}
```

- Поля `*_delta` — счётчики, разница между снимками, то есть **только за этот прогон**.
- Поля `*_after` — gauge, мгновенное значение **после** прогона. `running_after` и
  `waiting_after` в норме должны быть нулями: если нет — либо кто-то ещё нагружает сервер,
  либо запросы не успели дренироваться.
- `preemptions_delta` > 0 — сигнал, что KV-кэша не хватало и запросы вытеснялись. Это
  главная причина внезапного проседания latency при росте concurrency.
- `scheduler.gen_throughput_after`, `token_usage`, `num_used_tokens`, `max_total_num_tokens` —
  специфика SGLang; у vLLM останутся `null`.
- У каждого значения есть спутники `*_source_metric` и `*_source_label_filter` — из какой
  именно метрики и по какому фильтру оно взято. Первое, куда смотреть, если поле `null`.
- `scrape.present_candidate_metrics` показывает, какие из известных runner'у имён реально
  присутствуют в `/metrics` — быстрый способ понять, чего бэкенд просто не экспортирует.
- `stage_latency_sec` — только SGLang: `per_stage_req_latency_seconds` разложенная по
  label'у `stage`. `prefill_stage_sec` / `decode_stage_sec` — те же данные, отфильтрованные
  по префиксу имени стадии.

Если `/metrics` недоступен или `metrics.enabled: false`, блок вернётся в урезанном виде
с `scrape.ok: false` — прогон при этом не падает, клиентские метрики останутся полными.

---

## Cache hit rate

Отдельный раздел, потому что prefix cache — обычно главное, ради чего этот бенч и
запускают, а бэкенды считают его по-разному.

**Нормализованное поле, на которое нужно смотреть, всегда одно:**

```json
"backend": {
  "cache": {
    "hit_rate": 0.83,
    "hit_rate_source": "counter_delta",
    "hit_rate_source_metric": "vllm:prefix_cache_hits_total/vllm:prefix_cache_queries_total",
    "hit_rate_source_label_filter": {"model_name": "calls-model"}
  }
}
```

`hit_rate_source` говорит, откуда оно взялось:

| `hit_rate_source` | Смысл |
|---|---|
| `counter_delta` | `hits_delta / queries_delta` — посчитано по дельте счётчиков за этот прогон. **Самый достоверный вариант.** |
| `counter_delta_with_external` | То же, но с учётом внешнего KV-коннектора (`external_prefix_cache_*`). |
| `direct_gauge` | Gauge, отданный самим бэкендом (`sglang:cache_hit_rate`). |
| `direct_gauge_legacy` | Legacy-gauge vLLM (`vllm:gpu_prefix_cache_hit_rate` и т.п.) — используется, только если счётчиков нет. |
| `cached_tokens_over_prompt_tokens_delta` | Фолбэк по токенам: `cached_tokens_delta / prompt_tokens_delta`. |
| `cached_tokens_over_cached_plus_prompt_delta` | Фолбэк, когда предыдущее отношение вышло за `[0, 1]` (бэкенд не включает cached в prompt). |

**Приоритеты различаются по бэкендам:**

- **vLLM:** сначала `counter_delta`, потом с внешним кэшем, потом legacy-gauge, потом
  токенный фолбэк. Причина: gauge vLLM — накопленный за весь аптайм сервера и не отражает
  конкретный прогон, а дельта счётчиков — ровно run-local.
- **SGLang:** сначала прямой `sglang:cache_hit_rate`. **Но** если gauge равен нулю, а
  счётчик `cached_tokens_total` при этом сдвинулся, берётся токенный фолбэк — так
  обходится известное поведение, когда gauge не обновляется.
- **auto / неопределённый бэкенд:** `counter_delta` → `direct_gauge` → токенный фолбэк.

Все промежуточные значения тоже сохраняются — `hit_rate_after` (сырой gauge),
`hit_rate_from_counter_delta`, `hits_delta`, `queries_delta`,
`external_hit_rate_from_counter_delta`, `cached_over_prompt_delta`, `fallback_cached_rate`,
`gpu_prefix_hit_rate_after`, `cpu_prefix_hit_rate_after`. Если нормализованное значение
выглядит странно, сверьтесь с ними напрямую.

Ёмкость кэша — там же: `usage_after` (`vllm:kv_cache_usage_perc` / `gpu_cache_usage_perc`)
и `token_usage_after` (`sglang:token_usage`).

---

## Разбор результатов вручную

Обычно этим занимается `bench_report.py` (см. ниже), но для быстрых срезов достаточно `jq`:

```bash
# Сводка по всем профилям
jq -r '[.meta.run_name,
        .meta.concurrency,
        (.meta.target_tokens // "-"),
        .recorder.ttft_sec.p95,
        .recorder.tpot_sec.p95,
        .recorder.e2e_sec.p95,
        .recorder.throughput.completion_tokens_per_sec,
        .backend.cache.hit_rate] | @tsv' artifacts/records/<run>/run.jsonl | column -t
```

```bash
# Где начались ошибки или вытеснения
jq -r 'select(.recorder.requests.error > 0 or (.backend.scheduler.preemptions_delta // 0) > 0)
       | [.meta.run_name, .recorder.requests.error, .backend.scheduler.preemptions_delta] | @tsv' \
  artifacts/records/<run>/run.jsonl
```

```bash
# Где токены посчитаны приблизительно
jq -r 'select(.recorder.token_accounting.completion_from_usage_rate < 1.0)
       | [.meta.run_name, .recorder.token_accounting.completion_from_usage_rate] | @tsv' \
  artifacts/records/<run>/run.jsonl
```

```bash
# Сравнение клиентского и серверного TTFT — сколько времени уходит в очередь
jq -r '[.meta.run_name,
        .recorder.ttft_sec.p95,
        .backend.ttft_sec.p95,
        .backend.queue_sec.p95] | @tsv' artifacts/records/<run>/run.jsonl | column -t
```

На что смотреть в первую очередь:

- `recorder.requests.success_rate` — если не 1.0, все остальные цифры этого профиля надо
  трактовать осторожно.
- `recorder.token_accounting.completion_from_usage_rate` — если не 1.0, TPOT и tok/s приблизительны.
- `recorder.ttft_sec.p95` против `backend.queue_sec.p95` — расхождение показывает, сколько
  съедает очередь, а не вычисления.
- `backend.scheduler.preemptions_delta` — точка, где кончился KV-кэш.
- `recorder.throughput.completion_tokens_per_sec` по оси concurrency — где кривая выходит
  на плато, там и потолок бэкенда.

---

## Записи прогонов: artifacts/

Всё, что не код, лежит в `artifacts/` (в git не попадает):

```
artifacts/
  data_for_bench.zip                         данные бенча (системные промпты, диалоги)
  records/<run>/run.jsonl                    результат прогона (строка на профиль)
  records/<run>/config.yaml                  конфиг, с которым он запущен (output_jsonl: ./run.jsonl)
```

Имя прогона: `<model>[-<quant>].<N>x<gpu>.<engine>[.<variant>]`, например
`gigachat4-37b-a4b-fp8.1x6000pro.sglang`, `qwen3.5-35b-a3b.2x4090.vllm`,
`qwen3.5-fp8.2x5090.vllm.legacy-nocache`. Повторить прогон: `python bench.py artifacts/records/<run>/config.yaml`
(поправив `base_url` и пути к данным под свою машину).

`legacy-*` — прогоны весны 2026 старой версией runner'а (другой набор профилей: `fixed_prod`,
`cold_start_storm`, `long_tail`, `mixed_realistic`, `ramp_mixed`, ...). Они сконвертированы в текущий формат
JSONL: в исходниках были только сводки по профилю, поэтому нет p90 и части полей `meta`; исходная строка целиком
лежит в блоке `legacy`. Сравнивать их стоит между собой, а не с прогонами call-center-набора.

---

## `bench_report.py` — графики

```bash
python bench_report.py --reports-dir ./artifacts/records --out-dir ./plots --labels labels.json   # все прогоны
python bench_report.py --runs artifacts/records/<runA> artifacts/records/<runB> --out-dir ./plots   # выбранные
```

**Один прогон = одна серия (линия) на каждом графике.** Так и делается сравнение движков: прогнали vLLM →
одна папка прогона, SGLang → вторая. Имя серии — имя папки прогона (или файла, если в `--reports-dir`
лежат плоские `*.jsonl`); переопределяется через `--labels` (формат см. `labels.example.json`):

```json
{
  "vllm_qwen35_fp8_2x4090_bench": "vLLM Qwen3.5 35B A3B",
  "sglang_qwen35_fp8_2x4090_bench": "SGLang Qwen3.5 35B A3B"
}
```

Цвета закреплены за сериями и одинаковы на всех фигурах.

**Оси выбираются автоматически** по тому, что реально варьируется в `meta.profile.key`:

| Что варьируется | Что рисуется | Пример пути |
|---|---|---|
| `target_tokens` **и** `concurrency` (`ctx_sweep`) | x = контекст в токенах, отдельная фигура на каждый concurrency | `ctx_sweep/ttft/c20.png` |
| только `concurrency` (`dialog_replay`, `mixed_callcenter`) | x = concurrency | `dialog_replay/ttft.png` |
| только `target_tokens` | x = контекст в токенах | `short_answer/ttft.png` |
| ничего (одна точка, `decode_7k_512`) | сгруппированные столбцы по сериям | `decode_7k_512/summary_bars.png` |

Ось X переключается в лог-масштаб автоматически, если разброс значений большой
(≥8× по контексту, ≥16× по concurrency).

**Что рисуется для каждого профиля:**

- четыре семейства латентности — `ttft`, `e2e`, `tpot`, `itl`; перцентили задаются
  `--percentiles` (по умолчанию `p50 p95 p99 mean`);
- панель **throughput** — output tok/s, total tok/s, req/s;
- панель **reliability** — success rate, errors/s, prefix-cache hit rate.

Единицы времени подбираются сами: ms / s / min в зависимости от масштаба.

**`summary.csv`** рядом с графиками — плоская таблица с ключевыми числами: `ttft_p50/p95/p99`,
`tpot_p95`, `e2e_p95`, `output_tok_s`, `total_tok_s`, `req_s`, `errors_s`, `success_rate`,
`requests`, `completion_from_usage_rate`, `cache_hit_rate` — в разрезе серия × профиль ×
concurrency × target_tokens.

Остальные флаги: `--dpi` (по умолчанию 130).

### Подписи значений на графиках

Кривые латентности почти всегда занимают два порядка на одной оси: 25 мс при
concurrency=1 и 3 секунды при concurrency=100. Низкий конец при этом прижимается к
оси X, и разницу между движками там глазом не взять. Флаг `--annotate` печатает
значение рядом с каждой точкой и каждым столбцом:

```bash
python bench_report.py --reports-dir ./artifacts/records --out-dir ./plots --annotate
```

| Флаг | По умолчанию | Смысл |
|---|---|---|
| `--annotate` | выкл. | Включить подписи значений. |
| `--annotate-fontsize` | `7` | Размер подписи в пунктах. |
| `--annotate-max-labels` | `12` | Не больше стольких подписей на серию в пределах одного subplot. Лишние прореживаются равномерно, но **обе крайние точки подписываются всегда**. `0` — подписывать все. |

Как это устроено, чтобы оставаться читаемым в тесноте:

- **Три значащие цифры на любом масштабе.** Фиксированное число знаков после запятой
  не годится для одной оси: `0.0198` и `47000` должны читаться одинаково хорошо.
  Тысячи разделяются тонким пробелом (`1 765`).
- **Белый ореол** под текстом — цифры не сливаются с сеткой и с чужими кривыми.
- **Стек по одной X.** Подписи серий, попавших в одну вертикаль, раздвигаются вверх,
  а не печатаются друг на друге.
- **Совпавшие значения печатаются один раз**, нейтральным серым. Иначе `success_rate`,
  одинаковый у всех движков, дал бы три копии «1» на каждой точке.
- **Края не обрезаются**: подписи у первой и последней X прижимаются внутрь области
  графика.
- **Легенда переезжает** в угол, который подписи оставили наиболее свободным
  (`loc="best"` в matplotlib учитывает только линии и заливки, но не текст).

Подписи ничего не меняют, когда флаг выключен, — вывод по умолчанию остаётся прежним.

---

## `bench_report.py` — HTML для Confluence

Флаг `--html` дополнительно собирает одну страницу с навигацией: на каждый профиль —
таблица (строки = concurrency с русской плюрализацией «20 потоков», колонки = TTFT / E2E /
TPOT / ITL / Throughput / Reliability), ячейки которой ведут к нужному графику, и ссылка
**(Обратно)** над каждым графиком.

```bash
python bench_report.py --reports-dir ./artifacts/records --out-dir ./plots --labels labels.json --html
```

### Проблема картинок — два режима

**`--html-img embed`** (по умолчанию): картинки вшиваются base64 в сам HTML. Страница
самодостаточна — одна вставка, никаких вложений. Большинство Confluence Cloud сами
превращают вставленные data-URI в аттачменты. Минус — размер: ~150–250 КБ на фигуру,
полный sweep по 11 значениям concurrency даёт 10–20 МБ, и слишком большая вставка может
подвесить редактор.

**`--html-img link`**: фигуры копируются плоским списком в `out/html_assets/` с уникальными
именами, а HTML ссылается на них по голому имени файла (`<img src="ctx_sweep__ttft__c20.png">`).
Confluence сопоставляет каждый `<img>` с **вложением** страницы по имени. Порядок работы:
залить всё из `html_assets/` во вложения страницы, затем вставить HTML.

```bash
# более лёгкая страница для больших sweep'ов
python bench_report.py --reports-dir ./artifacts/records --out-dir ./plots --html --html-img link --dpi 110
```

Прочие HTML-флаги: `--html-name confluence_report.html`, `--title "SGLang vs vLLM на 2x4090"`.

---

## `confluence_publish.py` — публикация в self-hosted Confluence

On-prem Confluence (Server / Data Center) вырезает `data:`-картинки при вставке, поэтому
`--html-img embed` там **не покажет графики**. Нужен путь через вложения.

### A. Одной командой через REST (рекомендуется)

```bash
# 1) собрать storage-format XML + плоские PNG для вложений
python bench_report.py --reports-dir ./artifacts/records --out-dir ./plots --labels labels.json \
    --confluence --title "SGLang vs vLLM на 2x4090"

# 2) создать пустую страницу в UI, взять её числовой pageId, опубликовать:
python confluence_publish.py \
    --base-url https://confluence.corp.local \
    --page-id 123456789 \
    --token "$CONFLUENCE_TOKEN" \
    --body ./plots/confluence_storage.xml \
    --assets ./plots/html_assets
```

`--confluence` пишет `confluence_storage.xml` — нативный Confluence Storage Format
(`<ac:image><ri:attachment>` для фигур, anchor-макросы для таблицы навигации и ссылок
**(Обратно)**) — плюс по одному плоскому PNG на фигуру в `html_assets/`.

`confluence_publish.py` заливает каждый PNG как вложение страницы и заменяет тело страницы —
за один заход, без ручного перетаскивания картинок.

| Флаг | Смысл |
|---|---|
| `--base-url` | Корень Confluence, без хвостового `/`. |
| `--page-id` | Числовой id **уже существующей** страницы; её тело будет перезаписано. |
| `--token` | Personal Access Token (Confluence Server/DC 7.9+: Profile → Settings → Personal Access Tokens). Можно передать через переменную `CONFLUENCE_TOKEN`. |
| `--body` | Путь к `confluence_storage.xml`. |
| `--assets` | Директория `html_assets/` с PNG. |
| `--title` | Необязательно — сменить заголовок страницы (иначе остаётся прежний). |
| `--verify-tls false` | Для самоподписанных корпоративных сертификатов. |
| `--dry-run` | Показать план (что зальётся, что перезапишется) без единого запроса. |

Версия страницы инкрементируется автоматически. Вложения заливаются через `PUT`
(создание-или-обновление), с фолбэком на `POST` для версий, где обновление идёт только так.

> Страница должна существовать заранее — публикатор перезаписывает тело, а не создаёт
> страницу. Начинайте с `--dry-run`.

### B. Без доступа к API (вручную, но всё ещё без перетаскивания по одной)

Если токен получить нельзя: открыть вложения страницы, залить всё из `html_assets/`
одним мультивыбором, затем вставить содержимое `confluence_storage.xml` через
редактор source/storage. Ссылки на картинки разрешатся по именам вложений.

### C. Макрос `{html}` (только если админ его включил)

Если макрос `{html}` разрешён, внутрь него можно вставить вывод `--html --html-img embed`,
и картинки отрисуются из base64. В большинстве закрытых корпоративных инсталляций этот
макрос выключен — тогда путь A.

---

## Требования к серверу

Бенчмарк ничего не поднимает — сервер запускаете вы. Что важно с его стороны:

- **SGLang:** нужен флаг `--enable-metrics`, иначе блок `backend` останется пустым.
  Для гистограмм `request_prompt_tokens` / `request_generation_tokens` нужен ещё
  `--collect-tokens-histogram`.
- **vLLM:** `/metrics` доступен всегда. Переменная окружения `VLLM_SERVER_DEV_MODE=1`
  открывает dev-эндпоинты, включая `POST /reset_prefix_cache` — им удобно чистить
  prefix cache между профилями без рестарта сервера.
- `--served-model-name` сервера должен совпадать с `model` в конфиге бенчмарка.
- Максимальная длина контекста сервера (`--max-model-len` у vLLM, `--context-length`
  у SGLang) должна быть не меньше максимального `target_tokens` плюс `max_tokens`,
  иначе крупные профили будут возвращать ошибки.

---

## Подводные камни

**Prefix cache между профилями не сбрасывается.** Runner ничего не чистит. Профиль,
запущенный после другого профиля на тех же диалогах, стартует с прогретым кэшем и покажет
лучший TTFT. Если нужны честные «холодные» замеры — дёргайте
`POST {base_url}/reset_prefix_cache` между профилями (vLLM с `VLLM_SERVER_DEV_MODE=1`) или
перезапускайте сервер. Если наоборот интересен установившийся режим — прогрейте сервер
перед замером.

**Прогрева нет.** Первый профиль в списке ловит на себе весь холодный старт: пустой кэш,
непрогретые CUDA-графы. Ставьте первым короткий «мусорный» профиль, результат которого не
жалко выкинуть.

**Между профилями нет паузы.** Следующий прогон стартует сразу, и снимок `/metrics`
«до» может застать хвост предыдущего. Отсюда ненулевые `running_after` / `waiting_after`.

**`itl` — межчанковая, а не межтокенная.** См. [recorder](#блок-recorder). Для честного
per-token значения смотрите `tpot_sec` или `backend.itl_sec`.

**Без `include_usage` токены — это оценки.** `prompt_tokens` возьмётся из оценки
токенизатора, `completion_tokens` — из числа chunk'ов. Проверяйте
`recorder.token_accounting.completion_from_usage_rate`.

**`fixed_context` зацикливает короткие диалоги.** Промпт на 26k из диалога на 2k — это
тринадцать копий одного разговора. Prefix cache на таких данных ведёт себя оптимистичнее
реального. Для сравнения движков это нормально (искажение симметрично), но абсолютные
цифры cache hit rate берите из `dialog_replay` / `mix`.

**`fixed_context` может отправить system-only запрос**, если `target_tokens` меньше размера
system prompt. Часть chat-шаблонов такое отвергает — держите минимальный `target_tokens`
заведомо больше system prompt.

**Пустой блок `backend`.** Проверяйте по порядку: `backend.scrape.ok` (доступен ли
`/metrics` вообще) → `backend.scrape.series_count` → `backend.scrape.model_label_values`
(совпадает ли значение label'а модели с вашим `model`) →
`backend.scrape.present_candidate_metrics` (экспортирует ли бэкенд нужные метрики вообще).
Для SGLang первая причина почти всегда — забытый `--enable-metrics`.

**Закрытая модель нагрузки.** `concurrency` — это число одновременных запросов, а не RPS.
Сравнивать результаты с инструментами, задающими фиксированный RPS, напрямую нельзя.

**`total_requests` считается на профиль, а не на весь конфиг.** Sweep из 5 значений
контекста × 11 значений concurrency × 100 запросов — это 5500 запросов и 55 строк в JSONL.
Прикидывайте время заранее.
