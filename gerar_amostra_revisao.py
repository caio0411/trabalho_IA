"""
Sorteia 100 chamados (20 por categoria) para revisao manual dos rotulos.

Abra dados/revisao_amostra.csv no Excel/LibreOffice e preencha a coluna
"concordo" com S (concordo com o rotulo) ou N (discordo). Se discordar,
escreva em "rotulo_correto" a categoria que voce daria.
Depois rode:  python gerar_amostra_revisao.py --resultado
"""
import sys
from pathlib import Path
import pandas as pd

PASTA = Path(__file__).parent
ARQ = PASTA / "dados" / "revisao_amostra.csv"

if "--resultado" in sys.argv:
    r = pd.read_csv(ARQ, sep=";", encoding="utf-8-sig")
    r = r[r["concordo"].astype(str).str.upper().isin(["S", "N"])]
    concord = (r["concordo"].str.upper() == "S").mean()
    print(f"Revisados: {len(r)} | concordancia com o rotulo: {concord:.1%}")
    print(r[r["concordo"].str.upper() == "N"][["id", "texto", "categoria", "rotulo_correto"]].to_string(index=False))
else:
    df = pd.read_csv(PASTA / "dados" / "chamados.csv")
    amostra = df.groupby("categoria", group_keys=False).sample(20, random_state=7).sample(frac=1, random_state=7)
    amostra = amostra[["id", "texto", "categoria"]].assign(concordo="", rotulo_correto="")
    amostra.to_csv(ARQ, index=False, sep=";", encoding="utf-8-sig")  # ; e BOM: abre certo no Excel BR
    print(f"Amostra salva em {ARQ}")
