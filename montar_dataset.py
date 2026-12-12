"""
Monta o dataset final (dados/chamados.csv) a partir dos arquivos brutos.

Cada arquivo dados/brutos/autor_AXX.txt tem os chamados de UM autor ficticio,
uma linha por chamado, no formato:   categoria | texto

O script:
  1. le todos os arquivos e valida as categorias;
  2. divide em treino / validacao / teste POR AUTOR (evita vazamento de estilo);
  3. remove duplicatas exatas;
  4. remove de validacao/teste os textos quase identicos a algum texto de treino
     (similaridade de cosseno TF-IDF >= LIMIAR), para o teste ser honesto;
  5. salva dados/chamados.csv e imprime um resumo.

Uso:  python montar_dataset.py
"""
from pathlib import Path
import unicodedata

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PASTA = Path(__file__).parent
BRUTOS = PASTA / "dados" / "brutos"
SAIDA = PASTA / "dados" / "chamados.csv"

CATEGORIAS = ["acesso", "rede", "hardware", "software", "sistemas"]

# Divisao por autor: nenhum autor aparece em mais de um conjunto.
DIVISAO = {
    "treino":    ["A01", "A02", "A03", "A04", "A05", "A06"],
    "validacao": ["A08", "A10"],
    "teste":     ["A07", "A09"],
}
LIMIAR_QUASE_DUPLICATA = 0.80


def normalizar(texto: str) -> str:
    """minusculas e sem acentos (so para comparar textos)."""
    texto = unicodedata.normalize("NFKD", texto.lower())
    return "".join(c for c in texto if not unicodedata.combining(c))


def ler_brutos() -> pd.DataFrame:
    linhas = []
    for arq in sorted(BRUTOS.glob("autor_*.txt")):
        autor = arq.stem.split("_")[1]
        for n, linha in enumerate(arq.read_text(encoding="utf-8").splitlines(), 1):
            linha = linha.strip()
            if not linha or linha.startswith("#"):
                continue
            categoria, texto = [p.strip() for p in linha.split("|", 1)]
            if categoria not in CATEGORIAS:
                raise ValueError(f"{arq.name}:{n} categoria invalida: {categoria}")
            linhas.append({"texto": texto, "categoria": categoria, "autor": autor})
    return pd.DataFrame(linhas)


def main():
    df = ler_brutos()
    autor_para_conjunto = {a: c for c, autores in DIVISAO.items() for a in autores}
    df["conjunto"] = df["autor"].map(autor_para_conjunto)
    print(f"Chamados lidos: {len(df)} de {df['autor'].nunique()} autores")

    # 1) duplicatas exatas (apos normalizar)
    df["_norm"] = df["texto"].map(normalizar)
    antes = len(df)
    df = df.drop_duplicates("_norm", keep="first").reset_index(drop=True)
    print(f"Duplicatas exatas removidas: {antes - len(df)}")

    # 2) quase-duplicatas entre treino e validacao/teste
    vet = TfidfVectorizer(ngram_range=(1, 2)).fit(df["_norm"])
    treino = df[df["conjunto"] == "treino"]
    outros = df[df["conjunto"] != "treino"]
    sim = cosine_similarity(vet.transform(outros["_norm"]), vet.transform(treino["_norm"]))
    max_sim = sim.max(axis=1)
    remover = outros.index[max_sim >= LIMIAR_QUASE_DUPLICATA]
    print(f"\nQuase-duplicatas (cosseno >= {LIMIAR_QUASE_DUPLICATA}) removidas de validacao/teste: {len(remover)}")
    for idx in remover:
        j = sim[outros.index.get_loc(idx)].argmax()
        print(f"  [{df.at[idx, 'conjunto']}] {df.at[idx, 'texto']!r}\n      ~ [treino] {treino.iloc[j]['texto']!r}")
    df = df.drop(index=remover).drop(columns="_norm").reset_index(drop=True)

    # 3) ids e salvar
    df.insert(0, "id", [f"CH{i:04d}" for i in range(1, len(df) + 1)])
    df.to_csv(SAIDA, index=False, encoding="utf-8")

    print(f"\nDataset salvo em {SAIDA} com {len(df)} chamados\n")
    print(pd.crosstab(df["categoria"], df["conjunto"], margins=True, margins_name="total"))
    print("\nAutores por conjunto:", {c: sorted(df[df.conjunto == c].autor.unique()) for c in DIVISAO})


if __name__ == "__main__":
    main()
