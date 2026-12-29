# Detecção de Fraude em Cartão de Crédito

Projeto de Machine Learning para detecção de transações fraudulentas em dados reais de cartão de crédito, cobrindo o pipeline completo: exploração, preparação dos dados, tratamento de desbalanceamento, comparação de modelos, ajuste de limiar de decisão, otimização com `GridSearchCV` e explicabilidade com **SHAP**.

- **Notebook principal:** [`fraud-detection.ipynb`](./fraud-detection.ipynb) (com todas as saídas, tabelas e curvas salvas)
- **Base de dados:** carregada diretamente da URL oficial (`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`), sem versionar o arquivo `.csv` no repositório.

---

## 1. O Problema e por que o Desbalanceamento Muda a Avaliação

O dataset contém **284.807 transações** descritas por `Time` (segundos desde a primeira transação), `Amount` (valor da compra), `V1` a `V28` (variáveis transformadas via PCA por privacidade) e `Class` (`0` = normal, `1` = fraude):

| Classe | Quantidade | Proporção |
| --- | ---: | ---: |
| `0` (Normal) | 284.315 | 99,8273% |
| `1` (Fraude) | 492 | 0,1727% |

Com apenas **0,17%** de fraudes, **a acurácia engana**: um classificador ingênuo que respondesse "não é fraude" para todas as transações atingiria **99,83% de acurácia**, mas deixaria **100% das fraudes passarem** (recall = 0).

Por isso, a avaliação sai da acurácia geral e foca na **classe de fraude (`Class = 1`)**:

- **Recall (Sensibilidade):** de todas as fraudes reais, quantas o modelo conseguiu capturar (reduz falsos negativos — fraudes não detectadas).
- **Precisão (Precision):** de todas as transações marcadas como fraude, quantas realmente eram fraude (reduz falsos positivos — clientes legítimos bloqueados).
- **F1-Score:** média harmônica entre Precisão e Recall, medindo o equilíbrio entre detectar fraudes e evitar falsos alarmes.
- **PR-AUC (Área sob a curva Precision-Recall):** métrica mais informativa que a ROC-AUC em cenários extremamente desbalanceados, pois não é inflada pela grande quantidade de verdadeiros negativos.

---

## 2. Preparação dos Dados e Feature Engineering

No notebook [`fraud-detection.ipynb`](./fraud-detection.ipynb), os dados passaram pelas seguintes etapas:

1. **Carregamento direto pela URL** com `pandas.read_csv`, preservando o repositório leve e dentro do limite do GitHub.
2. **Transformação logarítmica do valor (`Amount_log`):** criada com `np.log1p(df["Amount"])` para reduzir a forte assimetria dos valores das transações.
3. **Padronização (`Amount_scaled`):** aplicada com `StandardScaler` sobre `Amount`, além do uso de `StandardScaler` dentro de `Pipeline` nos modelos sensíveis à escala.
4. **Feature temporal (`Hour`):** extração da hora do dia (`(Time // 3600) % 24`) para capturar padrões de comportamento ao longo do ciclo de 24 horas.
5. **Divisão estratificada (`train_test_split`):** 70% treino (**199.364** transações, **344** fraudes) e 30% teste (**85.443** transações, **148** fraudes) usando `stratify=y` e `random_state=42`, mantendo a proporção original de ~0,17% em ambos os conjuntos.
6. **Balanceamento sem *data leakage*:** tanto o **Undersampling** (344 fraudes + 344 normais) quanto o **Oversampling com SMOTE** foram aplicados **somente no conjunto de treino** (`X_train`, `y_train`), mantendo `X_test` intocado para refletir o cenário real.

---

## 3. Comparação entre os Modelos (Classe de Fraude — `Class = 1`)

Todos os modelos foram avaliados no mesmo conjunto de teste (**85.443** transações, **148** fraudes reais):

| Modelo | Precisão | Recall | F1-Score | ROC-AUC | PR-AUC | TP / FP / FN |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **XGBoost (`scale_pos_weight=10`, limiar `0.5`)** | **0,8788** | 0,7838 | **0,8286** | 0,9684 | **0,8304** | 116 / 16 / 32 |
| **XGBoost (`scale_pos_weight=10`, limiar `0.3`)** | 0,8478 | **0,7905** | 0,8182 | 0,9684 | **0,8304** | 117 / 21 / 31 |
| Random Forest (Pipeline, `class_weight='balanced'`, limiar `0.5`) | 0,8309 | 0,7635 | 0,7958 | **0,9776** | 0,7859 | 113 / 23 / 35 |
| XGBoost `GridSearchCV` (`max_depth=3`, `n_estimators=50`, `scale_pos_weight=20`, limiar `0.5`) | 0,6946 | 0,7838 | 0,7365 | 0,9670 | 0,7671 | 116 / 51 / 32 |
| Random Forest (Pipeline, `class_weight='balanced'`, limiar `0.3`) | 0,6648 | 0,8176 | 0,7333 | **0,9776** | 0,7859 | 121 / 61 / 27 |
| Logistic Regression (Pipeline, limiar `0.5`) | 0,8611 | 0,6284 | 0,7266 | 0,9596 | 0,7091 | 93 / 15 / 55 |
| Logistic Regression (Pipeline, limiar `0.3`) | 0,7869 | 0,6486 | 0,7111 | 0,9596 | 0,7091 | 96 / 26 / 52 |
| XGBoost `GridSearchCV` (limiar `0.3`) | 0,5900 | 0,7973 | 0,6782 | 0,9670 | 0,7671 | 118 / 82 / 30 |
| Logistic Regression + SMOTE | 0,1488 | 0,8514 | 0,2533 | 0,9687 | 0,7155 | 126 / 721 / 22 |
| Logistic Regression + Undersampling | 0,0717 | **0,8649** | 0,1324 | 0,9728 | 0,4644 | 128 / 1.657 / 20 |

### Principais conclusões da comparação

- **Undersampling e SMOTE** atingiram os maiores valores de Recall (`0,8649` e `0,8514`), mas geraram centenas a milhares de falsos positivos (`1.657` e `721`), inviabilizando a experiência do cliente (`Precision` de `7,2%` e `14,9%`).
- **Random Forest** dentro de um `Pipeline` com `class_weight="balanced"` trouxe um salto expressivo sobre o baseline linear (`F1 = 0,7958` no limiar `0.5`; `Recall = 0,8176` no limiar `0.3`).
- **XGBoost (`scale_pos_weight=10`)** obteve o melhor equilíbrio geral, liderando em **PR-AUC (`0,8304`)** e **F1-Score (`0,8286` no limiar `0.5` e `0,8182` no limiar `0.3`)**.
- O **`GridSearchCV` com `scoring="recall"`** selecionou `{'max_depth': 3, 'n_estimators': 50, 'scale_pos_weight': 20}` (recall médio de `0,8372` na validação cruzada), mas no teste manteve o mesmo recall do XGBoost padrão (`0,7838`) com queda acentuada de precisão (`0,6946` vs. `0,8788`), mostrando na prática por que otimizar *apenas* recall sem monitorar PR-AUC/F1 pode inflar falsos positivos.

---

## 4. Limiar de Decisão Escolhido e Explicabilidade com SHAP

### Limiar de decisão (`0.3` vs. `0.5`)

- Em todos os modelos, reduzir o limiar de `0.5` para `0.3` aumentou o **Recall** ao custo de mais falsos positivos:
  - **Logistic Regression:** Recall foi de `0,6284` para `0,6486` (FP de 15 para 26).
  - **Random Forest:** Recall saltou de `0,7635` para `0,8176` (+8 fraudes capturadas, FP de 23 para 61).
  - **XGBoost (`scale_pos_weight=10`):** com **limiar `0.3`**, o modelo captura **79,05% das fraudes** (`117/148`) mantendo **84,78% de precisão** (apenas **21 falsos positivos** em 85.295 transações normais, `F1 = 0,8182`).
- **Escolha:** **XGBoost (`scale_pos_weight=10`) com limiar `0.3`**, pois prioriza a detecção de fraudes mantendo uma taxa de falsos positivos extremamente baixa (`0,025%` das transações legítimas). Caso a operação prefira minimizar ainda mais atrito com clientes, o limiar `0.5` no mesmo modelo entrega `87,88%` de precisão com `F1 = 0,8286`.

### O que o SHAP mostrou

Aplicando **TreeSHAP** sobre o modelo vencedor (**XGBoost**) em uma amostra estratificada do conjunto de teste (todas as **148 fraudes** + **1.852 transações normais**):

- **Impacto Global (`Summary Plot` e média de `|SHAP|`):**
  - As variáveis com maior peso nas decisões foram **`V14` (`2,4557`)**, **`V4` (`1,4652`)**, **`V10` (`0,6231`)**, **`V12` (`0,4159`)**, **`V7` (`0,3940`)**, **`V17` (`0,3651`)**, **`Time` (`0,3447`)** e **`V11` (`0,3447`)**.
  - Enquanto o `feature_importances_` (Gain) do XGBoost colocava `V4` apenas em 5º lugar (`0,0237`), o SHAP revelou que **`V4` é o segundo fator que mais altera as probabilidades individuais** (valores altos de `V4` e valores fortemente negativos de `V14`, `V10`, `V12` e `V17` empurram a transação para fraude).
- **Explicação Local (`Waterfall Plot` — Transação `#43204`):**
  - Para a fraude real `#43204` (`Amount = 106.55`), prevista com probabilidade **`1,0000`**, os fatores que mais empurraram a decisão para fraude foram **`V14` (`+10,74`)**, **`V17` (`+3,42`)**, **`V4` (`+1,54`)**, **`V12` (`+1,25`)** e **`V21` (`+1,13`)**.

---

## 5. O que Mudou em Relação ao que a Expert Fez

Além de percorrer todo o pipeline apresentado nas aulas, este projeto incorporou as seguintes evoluções:

1. **Treinamento e comparação real de Undersampling vs. SMOTE sem *data leakage*:** em vez de apenas gerar os conjuntos reamostrados sobre toda a base, o balanceamento foi aplicado exclusivamente sobre `X_train` e `y_train` e avaliado no `X_test` original para comparar diretamente o impacto no Recall e na Precisão.
2. **Random Forest dentro de um `Pipeline` com ajuste de limiar (`0.5` e `0.3`):** além da Regressão Logística, o ajuste de limiar foi testado também no Random Forest e no XGBoost.
3. **Feature temporal (`Hour`):** criação da variável de hora do dia a partir de `Time`.
4. **Busca ampliada no `GridSearchCV` e avaliação no conjunto de teste:** inclusão de `scale_pos_weight` no grid (`[10, 20]`) e comparação direta do melhor estimador do grid contra o XGBoost padrão no conjunto de teste (evidenciando o trade-off Recall vs. Precisão).
5. **Tabela e gráficos comparativos consolidados:** inclusão de `PR-AUC`, `ROC-AUC`, matriz de confusão (`TN/FP/FN/TP`) e sobreposição das curvas Precision-Recall de todos os algoritmos principais.
6. **Explicabilidade aprimorada:** gráfico de Feature Importance com os nomes reais das colunas (Top 15) combinado com **SHAP global** (beeswarm + barras de `|SHAP|`) e **SHAP local** (waterfall de uma fraude real), com fallback automático para `pred_contribs=True` visando compatibilidade total entre XGBoost 3.x e SHAP.

---

## 6. Como Executar

### Dependências

```bash
pip install numpy pandas matplotlib scikit-learn imbalanced-learn xgboost shap
```

### Execução

Abra o arquivo [`fraud-detection.ipynb`](./fraud-detection.ipynb) no Jupyter / VS Code / Google Colab e execute todas as células em ordem (**Restart & Run All**). A base de dados é baixada automaticamente via URL no início do notebook.
