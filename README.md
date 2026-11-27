# Bakalárska práca: Využitie veľkých jazykových modelov v programovaní

Tento repozitár obsahuje zdrojový kód, konfigurácie a výsledky experimentov k bakalárskej práci **Využitie veľkých jazykových modelov v programovaní** (FMFI UK v Bratislave, 2026).

Projekt implementuje modulárny spracovateľský reťazec v jazyku Python na automatizovanú optimalizáciu vstupných zadaní pre veľké jazykové modely pri generovaní zdrojového kódu v jazyku Java. Systém extrahuje textové fragmenty z odbornej programátorskej literatúry (PDF), empiricky hodnotí ich prínos pomocou kompilácie (`javac`), spúšťania jednotkových testov (`java`) a metrík statickej analýzy kvality kódu (CCN, NLOC, MI) v izolovanom prostredí a následne deterministicky zostavuje optimálny kontext riešením diskrétneho 0/1 problému batoha pomocou dynamického programovania.

---

## Štruktúra projektu

- `configs/` – centrálna konfigurácia experimentov (`settings.json`) a lokálny súbor `.env` s prístupovými kľúčmi (nie je súčasťou repozitára).
- `dataset/` – dátové sady programovacích úloh v jazyku Java (`mbjp_release_v1.2_clean.jsonl`, `humaneval.jsonl` a ich skrátené `mini` varianty).
- `lib/` – zdrojové knižné publikácie vo formáte PDF (*Effective Java*, *Clean Code*, *Java Concurrency in Practice*, *Java 8 in Action*, *Refactoring*).
- `processed/` – priebežné a finálne JSON dáta:
  - `*_paragraph.json` – rozdelené, tokenizované a ohodnotené odstavce kníh,
  - `prompt_screen_train_*.json` – výsledky predbežného skríningu modelov na trénovacej vzorke,
  - `predictions_*.json` – vygenerované riešenia a telemetria z hodnotenia fragmentov,
  - `knapsack_*.json` – optimálne výbery fragmentov pre jednotlivé limity tokenov,
  - `final_ab_test_report_*.json` – trénovacie porovnania zložených zadaní naprieč limitmi,
  - `prompt_comparison_*.json` – záverečné validačné porovnania na 100 úlohách MBJP,
  - `archive tests/` – archív predchádzajúcich pilotných a ladiacich behov.
- `statistics/` – vypočítané metriky úloh (`metrics.json`), stratifikované rozdelenia (`split_train.json`, `split_val.json`, `split_backup.json`), agregované štatistické reporty (`thesis_analysis_summary.json`, `extra_statistical_tests.json`) a vygenerované grafy (`plots/`).
- `src/core/` – hlavné triedy systému (`PDFParser`, `Tokenizer`, `SafeGuard`, `Predictor`, `Evaluator`, `CodeQualityEvaluator`, `KnapsackSolver`, `FinalPromptTester`, `DatasetLoader`, `ConfigManager`, `DirectoryManager`, `JSONHandler`).
- `src/runners/` – spúšťacie skripty jednotlivých fáz spracovateľského reťazca (`00` až `08`) a staršie pomocné skripty v `utils/`.
- `src/statistics/` – skripty na výpočet metrík datasetu (`compute_metrics.py`), stratifikované rozdelenie (`stratified_split.py`), doplnkové štatistické testy (`extra_stats.py`) a generovanie grafov (`plot_mbjp_metrics_sk.py`).

---

## Požiadavky a inštalácia

- **Python 3.10+**
- **Java JDK** (nástroje `javac` a `java` dostupné v systémovej premennej `PATH`)

Inštalácia potrebných Python knižníc:

```bash
pip install openai python-dotenv requests tiktoken pymupdf lizard scikit-learn matplotlib scipy
```

*(Komunikácia s LiteLLM serverom prebieha priamo cez HTTP rozhranie pomocou knižnice `requests`, takže samostatný Python balík `litellm` nie je potrebné inštalovať.)*

---

## Konfigurácia

1. V priečinku `configs/` vytvorte súbor `.env` s prístupovými údajmi podľa zvoleného poskytovateľa (`openai` alebo `litellm`):

```env
# Pre poskytovateľa "litellm" (HTTP proxy kompatibilné s OpenAI /chat/completions)
LITELLM_BASE_URL=https://vas-litellm-server/v1
LITELLM_API_KEY=vas_litellm_kluc

# Pre poskytovateľa "openai"
OPENAI_API_KEY=vas_openai_kluc
```

2. Všetky parametre experimentu sa riadia centrálne v súbore `configs/settings.json` (spúšťacie skripty nevyžadujú argumenty príkazového riadka):
   - `project.debug_mode` / `project.max_concurrent` – prepínanie medzi ladiacim a plným režimom a počet súbežných vlákien.
   - `literature.books` a `literature.strategies` – povolené publikácie (`enabled: true`) a stratégia delenia (`paragraph`).
   - `datasets.active_dataset` – aktívna dátová sada (`mbjp` alebo `humaneval`).
   - `models` – zoznam modelov, ich poskytovateľ (`litellm` / `openai`), kódovanie tokenov a príznak `enabled`.
   - `knapsack` – testované limity tokenov (`100` až `1000`), cieľová metrika (`test_pass_rate`) a kódovanie (`cl100k_base`).
   - `prompt_comparison` – nastavenia záverečného validačného porovnania (`validation_split`, šablóna základného zadania a konfigurácie pre jednotlivé modely; pri chýbajúcich hodnotách ich skript `07_run_prompts.py` automaticky vyhľadá a doplní).

---

## Postup spustenia spracovateľského reťazca

Všetky skripty sa spúšťajú z koreňového adresára projektu.

### 1. Príprava dátovej sady (voliteľné – rozdelenia sú už vygenerované v `statistics/`)

```bash
python src/statistics/compute_metrics.py
python src/statistics/stratified_split.py
```

### 2. Hlavný experimentálny reťazec

```bash
# 0. Predbežné overenie povolených modelov na trénovacej vzorke (základné zadanie)
python src/runners/00_run_prompts.py

# 1. Extrakcia a rozdelenie povolených PDF publikácií na odstavce
python src/runners/01_main_parse.py

# 2. Výpočet dĺžky fragmentov v tokenoch (cl100k_base, o200k_base)
python src/runners/02_main_tokenize.py

# 3. Generovanie Java riešení na trénovacej vzorke pre každý fragment
python src/runners/03_main_predict.py

# 4. Kompilácia, spustenie jednotkových testov a statická analýza kvality kódu (MI, CCN, NLOC)
python src/runners/04_main_evaluate.py

# 5. Optimalizácia kontextu pomocou dynamického programovania (0/1 problém batoha)
python src/runners/05_main_knapsack.py

# 6. Porovnanie zložených zadaní so základným zadaním na trénovacej vzorke naprieč limitmi
python src/runners/06_final_prompt.py

# 7. Záverečná validácia na nezávislej vzorke 100 úloh (základné zadanie vs. najlepší odstavec vs. batoh)
python src/runners/07_run_prompts.py
```

### 3. Štatistická analýza a generovanie grafov

Skripty spúšťajte v uvedenom poradí (aby `extra_stats.py` prepísal husľový graf času generovania vyfiltrovanou verziou podľa nastavených časových limitov):

```bash
python src/statistics/plot_mbjp_metrics_sk.py
python src/runners/08_analyze_results.py
python src/statistics/extra_stats.py
```

Výstupy analýzy sa ukladajú do `statistics/thesis_analysis_summary.json`, `statistics/extra_statistical_tests.json` a grafy do `statistics/plots/`.

---

## Prehľad hlavných výsledkov

- **Pilotný experiment (HumanEval, 40 úloh, `qwen3-coder-next`):** optimalizovaný kontext (limit 1200 tokenov, 9 fragmentov) zvýšil úspešnosť kompilácie z **97,5 %** na **100,0 %** a úspešnosť testov z **95,0 %** na **100,0 %**.
- **Hlavný experiment – nezávislá validácia (MBJP `val`, 100 úloh, *Effective Java*):**

| Konfigurácia zadania | `minimax-m2.5` (kompilácia / testy) | `mimo-2.6-flash` (kompilácia / testy) |
| :--- | :---: | :---: |
| Jednoduché základné zadanie (`simple_baseline`) | 22,0 % / 20,0 % | **64,0 % / 60,0 %** |
| Najlepší samostatný odstavec (`best_single_paragraph`) | 65,0 % / 60,0 % | 48,0 % / 45,0 % |
| Optimálne zložené zadanie (`best_optimal_prompt`) | **70,0 % / 64,0 %** *(limit 700)* | 62,0 % / 59,0 % *(limit 1000)* |

Pri modeli `minimax-m2.5` dosiahlo optimálne zložené zadanie štatisticky vysoko významné zlepšenie oproti základnému zadaniu (McNemarov test, *p* < 0,000001). Pri modeli `mimo-2.6-flash` spôsobil samostatný odstavec štatisticky významný pokles na 45,0 % (*p* = 0,0041), zatiaľ čo zložený kontext z algoritmu batoha tento pokles štatisticky významne zvrátil na 59,0 % (*p* = 0,0201).