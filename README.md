# Triagem automática de chamados de TI com BERTimbau

Trabalho Final de Inteligência Artificial: UFC, Graduação em Computação.

Classificação de texto: dado o texto de um chamado de TI de uma universidade, o modelo prevê para qual fila ele vai: `acesso`, `rede`, `hardware`, `software` ou `sistemas`.

- **Dataset próprio:** 1.247 chamados sintéticos em português, com 10 autores fictícios e divisão por autor. Detalhes em [DATASET.md](DATASET.md).
- **Modelo:** fine-tuning do [BERTimbau](https://huggingface.co/neuralmind/bert-base-portuguese-cased) (Transformer), comparado com um baseline TF-IDF + Regressão Logística.
- **Notebook:** [treino_chamados.ipynb](treino_chamados.ipynb). Ele já está salvo com as saídas de uma execução completa.

## Resultados (conjunto de teste, 247 chamados de 2 autores não vistos)

| Modelo | Acurácia | F1 macro |
|---|---|---|
| TF-IDF + Regressão Logística (baseline) | 0,911 | 0,911 |
| **BERTimbau (fine-tuning, 4 épocas)** | **0,939** | **0,939** |

- Validação (2 outros autores): acurácia 0,976 na melhor época.
- Principal confusão: `software` → `hardware` (5 de 15 erros). São chamados vagos que citam "o computador", mas o problema é um programa.
- O autor "vago, sem termos técnicos" (A07) é mais difícil (92,0%) que o autor com erros de digitação (A09, 95,9%).
- Previsões com confiança ≥ 0,9 cobrem 72% dos chamados com 100% de acerto no teste. Isso permite automatizar esses casos e mandar o resto para um atendente.

Figuras em [`resultados/`](resultados/): exploração dos dados, curvas de treino e matrizes de confusão.

## Estrutura

```
dados/
  brutos/autor_A01.txt ... autor_A10.txt   textos originais, um arquivo por autor
  chamados.csv                             dataset final (id, texto, categoria, autor, conjunto)
  revisao_amostra.csv                      100 chamados sorteados para revisão dos rótulos
montar_dataset.py          brutos -> chamados.csv (divisão por autor + remoção de duplicatas)
gerar_amostra_revisao.py   gera/avalia a amostra de revisão dos rótulos
treino_chamados.ipynb      exploração, baseline, BERTimbau, resultados e análise de erros
resultados/                figuras geradas pelo notebook
DATASET.md                 documentação do dataset (coleta, rotulagem, divisão, ética)
```

## Como rodar

**Google Colab (recomendado, com GPU):**
1. Abra direto no Colab: https://colab.research.google.com/github/caio0411/trabalho_IA/blob/main/treino_chamados.ipynb
2. Ambiente de execução → Alterar tipo de ambiente → **GPU T4**.
3. Ambiente de execução → Executar tudo. O CSV é baixado automaticamente deste repositório.

**Localmente:**
```bash
pip install torch transformers scikit-learn pandas matplotlib jupyter
python montar_dataset.py          # opcional: recria dados/chamados.csv a partir dos brutos
jupyter notebook treino_chamados.ipynb
```
Em CPU o treino leva cerca de 15 min; em GPU, cerca de 1 min.

## Links da entrega

- Repositório: https://github.com/caio0411/trabalho_IA
- Dataset: https://github.com/caio0411/trabalho_IA/blob/main/dados/chamados.csv
- Vídeo: _(colocar o link do YouTube não listado / Google Drive)_
