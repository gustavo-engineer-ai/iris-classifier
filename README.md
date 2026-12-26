# Iris Classifier

Projeto End-to-End de Machine Learning em Python para classificação de espécies de flores Iris a partir de medidas morfológicas, estruturado com arquitetura de produção.

## Objetivo do Projeto

Embora utilize o dataset clássico *Iris* (um problema didático que não resolve uma dor de negócio complexa), este projeto foi desenvolvido como estudo prático de **engenharia de Machine Learning de ponta a ponta** — aplicando banco de dados relacional, contratos de dados, prevenção de vazamento de dados (*data leakage*), API REST, testes automatizados, Docker e CI/CD.

## Arquitetura do Pipeline

```text
PostgreSQL -> Ingestão & Extração (CSV) -> Validação de Contrato -> Split Estratificado
    -> Validação Cruzada & Treino (Pipeline) -> Modelo (.joblib) -> API REST (FastAPI + Docker)
```

## Decisões Técnicas

- **Banco de Dados (`PostgreSQL` + `SQLAlchemy`):** Ingestão e extração via SQL simulando fontes corporativas reais em vez de arquivos locais estáticos.
- **Formato `CSV` vs. `Parquet`:** Como o dataset possui apenas 150 linhas (~5 KB), o `CSV` foi escolhido pela legibilidade imediata e zero overhead; `Parquet` entra em cenários de grande volume de dados.
- **Prevenção de Data Leakage (`Pipeline`):** O `StandardScaler` roda encapsulado dentro do `Pipeline` do Scikit-Learn, garantindo ajuste exclusivo nos folds de treino.
- **Guardrail de Baixa Confiança:** Predições com probabilidade abaixo de `0.60` acionam automaticamente a flag `low_confidence: true`.
- **Observabilidade (`logging`):** Logs estruturados direcionados ao `sys.stdout` (padrão *12-Factor App* para containers Docker e nuvem).

## Seleção de Modelo e Análise de Erros

Avaliação com **StratifiedKFold (5 splits)** no conjunto de treino (`80%`) utilizando **F1-Macro**:

| Modelo | Papel | CV F1-Macro | Resultado |
| :--- | :--- | :---: | :--- |
| `DummyClassifier` | Baseline | — | Referência mínima |
| `LogisticRegression` | Campeão | `0.9580 ± 0.0268` | Escolhido pela menor variância e fronteira linear bem ajustada |
| `RandomForestClassifier` | Desafiante | `0.9497 ± 0.0315` | Maior variância entre folds para amostra reduzida (`n = 120`) |

- **100% de acerto** na classe `setosa`.
- **Erros concentrados** exclusivamente na zona de sobreposição entre `versicolor` e `virginica` (`petal_length` entre `4.8` e `5.1 cm`).

![Matriz de Confusão no Conjunto de Teste](reports/figures/confusion_matrix_test.png)

## Tecnologias

- Python 3.12
- PostgreSQL e SQLAlchemy
- Pandas, NumPy e Scikit-Learn
- FastAPI, Uvicorn e Pydantic
- Pytest, Ruff, Docker e GitHub Actions

## Como Executar

### 1. Instalação

```bash
git clone https://github.com/gustavo-engineer-ai/iris-classifier.git
cd iris-classifier
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Subir a API REST

```bash
uvicorn src.api.main:app --reload
```

 Acesse http://localhost:8000/docs para testar no Swagger UI ou envie um POST para /predict:

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

### 3. Docker

```bash
docker build -t iris-classifier-api .
docker run -p 8000:8000 iris-classifier-api
```

### 4. Qualidade de Código e Testes

```bash
ruff check .
ruff format --check .
python -m pytest -v
```

## Status do Projeto

Concluído (v2.0.0 — Pipeline End-to-End, API REST, Testes Automatizados, Docker e CI).

## Autor
Gustavo antônio