# Detecção de Fraude em Transações de Cartão de Crédito

Projeto do desafio **Detecção de Anomalias em Transações em Python**, da trilha *Santander – Dados com Python e IA* (DIO).

📓 Notebook: [`deteccao_fraude.ipynb`](deteccao_fraude.ipynb). Roda do início ao fim no Google Colab, com as saídas salvas.

Base de dados (lida direto pelo link; não está no repositório porque passa de 100 MB):
`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`

---

## 1. O problema e por que o desbalanceamento muda a avaliação

A base tem **284.807 transações**, das quais só **492 (0,17%) são fraude**.

Um modelo que responde "não é fraude" para tudo tem **99,83% de acurácia** e **recall 0**: não encontra nenhuma fraude. Por isso a acurácia não serve aqui. Avaliei os modelos pelas métricas **da classe fraude**:

- **Recall**: das fraudes reais, quantas o modelo encontrou (cada fraude perdida é prejuízo).
- **Precisão**: das transações marcadas como fraude, quantas eram fraude mesmo (cada alarme falso é um cliente bloqueado à toa).
- **F1**: equilíbrio entre recall e precisão.
- **PR-AUC**: área sob a curva precisão × recall, mais informativa que a ROC quando a classe positiva é rara.

## 2. Preparação dos dados

- A base não tem valores ausentes. Há 1.081 linhas duplicadas, que mantive, como no fluxo da Expert.
- `Amount` é muito assimétrico, então criei `Amount_log = log1p(Amount)` e removi a coluna original.
- Separei treino e teste em 70/30 com `stratify=y`. A taxa de fraude ficou em 0,17% nos dois: 344 fraudes no treino e 148 no teste.
- Padronizei com `StandardScaler`, ajustado **só no treino**. Na etapa de ajuste ele passa a ficar dentro de um `Pipeline`.

## 3. Comparação dos modelos (teste, limiar 0,5, classe fraude)

| Modelo | Recall | Precisão | F1 | ROC-AUC | PR-AUC | Fraudes perdidas | Alarmes falsos |
|---|---|---|---|---|---|---|---|
| Regressão Logística (baseline) | 0,622 | 0,860 | 0,722 | 0,957 | 0,710 | 56 | 15 |
| Random Forest (`class_weight='balanced'`) | 0,730 | **0,964** | **0,831** | 0,949 | 0,823 | 40 | 4 |
| XGBoost (`scale_pos_weight=578,5`) | **0,797** | 0,837 | 0,817 | **0,973** | **0,837** | 30 | 23 |

Os três modelos passam de 99,9% de acurácia, e mesmo assim o baseline deixa escapar 56 das 148 fraudes do teste. O **XGBoost** foi o que mais encontrou fraudes (recall 0,80) e teve a maior PR-AUC. O **Random Forest** foi o mais preciso, com só 4 alarmes falsos, e teve o melhor F1. Na curva ROC os três parecem quase perfeitos, porque os verdadeiros negativos são muitos. Na curva precisão × recall a diferença entre eles aparece.

## 4. Limiar de decisão e SHAP

**Limiar.** Testei limiares de 0,5 a 0,1 com o Pipeline (padronização + modelo):

| Modelo | Limiar | Recall | Precisão | F1 | Fraudes perdidas | Alarmes falsos |
|---|---|---|---|---|---|---|
| Random Forest | 0,5 | 0,730 | 0,964 | 0,831 | 40 | 4 |
| Random Forest | 0,4 | 0,764 | 0,934 | **0,840** | 35 | 8 |
| Random Forest | **0,3** | 0,777 | 0,871 | 0,821 | 33 | 17 |
| Random Forest | 0,2 | 0,824 | 0,813 | 0,819 | 26 | 28 |
| Regressão Logística | 0,5 | 0,622 | 0,860 | 0,722 | 56 | 15 |
| Regressão Logística | 0,3 | 0,655 | 0,795 | 0,719 | 51 | 25 |

Escolhi o **Random Forest com limiar 0,3**. Em relação a 0,5, ele encontra 7 fraudes a mais (33 perdidas em vez de 40), em troca de 13 alarmes falsos a mais (17 em vez de 4), e a precisão continua em 0,87. Em fraude, deixar uma fraude passar costuma custar mais caro que revisar um alarme falso. Duas alternativas também se justificam: o limiar 0,4 dá o melhor F1 (0,840), e o 0,2 pega mais fraudes (26 perdidas), mas com 28 alarmes falsos. Na regressão logística, baixar o limiar quase não ajuda: o F1 não sai da faixa de 0,72–0,74.

**GridSearchCV.** Busquei `C` (0,01 a 10) e `class_weight` (`None` ou `'balanced'`) da regressão logística, com validação cruzada estratificada de 3 folds, escolhendo pelo recall. A melhor combinação foi `C=0,01` com `class_weight='balanced'`, que teve recall de 0,92 na validação cruzada, mas F1 de só 0,13. No teste ela encontra 87% das fraudes, só que com precisão de 0,067: de cada 15 alertas, 14 são alarme falso. Isso mostra que **escolher só pelo recall é perigoso**, porque premia um modelo que marca quase tudo como fraude. Por isso registrei também PR-AUC e F1.

**Importância e SHAP.** No Random Forest, as variáveis mais importantes foram **V14, V4, V10, V12 e V17**. O SHAP do XGBoost mostra quase o mesmo grupo e indica a direção de cada uma:
- **V14 baixo** é o sinal mais forte de fraude.
- **V4 alto** empurra a previsão para fraude.
- **V10 e V12 baixos** também empurram para fraude.

No exemplo de fraude detalhado (gráfico waterfall), a transação recebeu probabilidade de 1,00. As contribuições que mais pesaram foram V14 = −7,4 (+4,6 no log-odds), V4 = 3,9 (+2,6) e V10 = −8,6 (+2,3).

## 5. O que mudei em relação à Expert

- Incluí um **"modelo burro"**, que diz sempre "normal", para mostrar na prática por que a acurácia engana (99,83% de acurácia e recall 0).
- Levei o **Random Forest para o Pipeline com ajuste de limiar**, e não só a regressão logística. Foi o melhor resultado do projeto.
- No `GridSearchCV`, além do recall, registrei **PR-AUC e F1**, o que revelou o problema de escolher só pelo recall.
- Comparei **sem reamostragem, com undersampling e com oversampling (SMOTE)** na regressão logística, com a reamostragem feita só no treino:

| Estratégia | Recall | Precisão | F1 | PR-AUC |
|---|---|---|---|---|
| sem reamostragem | 0,622 | 0,860 | 0,722 | 0,710 |
| undersampling | 0,878 | 0,058 | 0,110 | 0,547 |
| SMOTE | 0,872 | 0,062 | 0,116 | 0,706 |

As duas reamostragens aumentam o recall de 0,62 para cerca de 0,87, mas a precisão despenca para cerca de 0,06. É o mesmo efeito do `class_weight='balanced'` no grid. O SMOTE mantém a PR-AUC; o undersampling a derruba (0,55), porque descarta quase todas as transações normais. Para esta base, **dar peso à classe no Random Forest e ajustar o limiar funcionou melhor que reamostrar**.

## Como rodar

1. Abra o notebook no [Google Colab](https://colab.research.google.com/) (Arquivo → Fazer upload de notebook).
2. Ambiente de execução → Executar tudo. A primeira célula instala `shap` e `imbalanced-learn`.

Bibliotecas: pandas, NumPy, matplotlib, seaborn, scikit-learn, XGBoost, SHAP, imbalanced-learn.
