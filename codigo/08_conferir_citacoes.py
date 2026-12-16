#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
08_conferir_citacoes.py — confere as citações contra a lista de referências.

A lista de referências do TCC é digitada à mão, sem BibTeX, então nada avisa
quando uma entrada nunca é citada nem quando uma citação não tem entrada. Este
script faz as duas conferências:

  A. Entradas da lista que NÃO aparecem citadas em nenhum capítulo.
  B. Citações no texto que NÃO têm entrada correspondente na lista.

Uso: python codigo/08_conferir_citacoes.py
"""
from __future__ import annotations
import re, unicodedata, collections
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
TEX = RAIZ / "latex_overleaf"
CAPS = sorted((TEX / "2-textuais").glob("*.tex")) + \
       sorted((TEX / "1-pre-textuais").glob("*.tex"))
REFS = TEX / "3-pos-textuais/referencias.tex"


def nrm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).upper()


def limpa_tex(s: str) -> str:
    s = re.sub(r"%.*", "", s)
    s = re.sub(r"\\(?:textbf|emph|textit|url|texttt|textsc)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\[a-zA-Z]+\*?", " ", s)
    s = s.replace("~", " ").replace("{", " ").replace("}", " ")
    return s


def entradas() -> list[dict]:
    bruto = REFS.read_text(encoding="utf-8")
    corpo = bruto.split("parskip}{12pt}")[1].split("endgroup")[0]
    saida = []
    for bloco in re.split(r"\n\s*\n", corpo):
        b = limpa_tex(bloco).strip()
        if not b or len(b) < 25:
            continue
        if not re.match(r"^[A-ZÀ-ÚÇ]", b):
            continue
        # sobrenome: tokens em CAIXA ALTA no começo, até a vírgula ou o ponto
        m = re.match(r"^([A-ZÀ-ÚÇ][A-ZÀ-ÚÇ'\.\- ]{1,60}?)(?:,| --- |\.\s)", b)
        sob = (m.group(1) if m else b[:30]).strip(" .,-")
        # o ano é o último grupo de 4 dígitos plausível
        anos = [a for a in re.findall(r"\b(1[89]\d\d|20[0-4]\d)\b", b)]
        # todos os sobrenomes da entrada, para a conferência inversa:
        # co-autores aparecem em CAIXA ALTA seguidos de vírgula e prenome.
        todos = set(nrm(x) for x in re.findall(r"\b([A-ZÀ-ÚÇ][A-ZÀ-ÚÇ'\-]{2,})\b", b))
        saida.append({"sobrenome": nrm(sob), "ano": anos[-1] if anos else "",
                      "anos": set(anos), "todos": todos, "texto": b[:120]})
    return saida


def citacoes() -> dict[tuple[str, str], int]:
    achados = collections.Counter()
    for f in CAPS:
        t = limpa_tex(f.read_text(encoding="utf-8"))
        tn = nrm(t)
        # (SOBRENOME, 2020) / (SOBRENOME et al., 2020) / (A; B, 2020)
        for m in re.finditer(r"\(([A-ZÀ-ÚÇ][A-ZÀ-ÚÇ;\s\.'\-]{1,90}?),?\s*(?:ET AL\.?,?\s*)?(1[89]\d\d|20[0-4]\d)", tn):
            for nome in re.split(r";", m.group(1)):
                nome = nome.strip(" .,-")
                if len(nome) > 1:
                    achados[(nome, m.group(2))] += 1
        # Sobrenome (2020) / Sobrenome et al. (2020) / A, B e C (2020)
        for m in re.finditer(r"([A-ZÀ-Ú][a-zà-ú'\-]+(?:\s+(?:e|E)\s+[A-ZÀ-Ú][a-zà-ú'\-]+|,\s*[A-ZÀ-Ú][a-zà-ú'\-]+)*)"
                             r"(?:\s+et\s+al\.?)?\s*\((1[89]\d\d|20[0-4]\d)\)", t):
            for nome in re.split(r",|\se\s|\sE\s", m.group(1)):
                nome = nrm(nome).strip(" .,-")
                if len(nome) > 2:
                    achados[(nome, m.group(2))] += 1
    return achados


def main():
    ents = entradas()
    cits = citacoes()
    print(f"lista de referências: {len(ents)} entradas")
    print(f"citações distintas encontradas no texto: {len(cits)}")

    nomes_citados = {n for n, _ in cits}
    print()
    print("=" * 78)
    print("A. ENTRADAS DA LISTA QUE NUNCA SÃO CITADAS NO TEXTO")
    print("=" * 78)
    orfas = []
    for e in ents:
        sob = e["sobrenome"]
        # primeira palavra do sobrenome basta (ABJ, CNJ, ADAMEK, ...)
        chave = sob.split()[0] if sob else ""
        casou = any(chave == n or chave in n.split() or n.split()[0] == chave
                    for n in nomes_citados if n)
        if not casou:
            orfas.append(e)
    for e in orfas:
        print(f"  {e['sobrenome'][:34]:36s} {e['ano']:4s}  {e['texto'][:70]}")
    print(f"\n  total nunca citadas: {len(orfas)} de {len(ents)}")

    print()
    print("=" * 78)
    print("B. CITAÇÕES NO TEXTO SEM ENTRADA NA LISTA")
    print("=" * 78)
    chaves_lista = set()
    for e in ents:
        chaves_lista |= e["todos"]
        for p in e["sobrenome"].split():
            chaves_lista.add(p)
    faltando = collections.Counter()
    for (nome, ano), q in cits.items():
        partes = nome.split()
        if not any(p in chaves_lista for p in partes):
            faltando[(nome, ano)] = q
    if not faltando:
        print("  nenhuma")
    for (nome, ano), q in faltando.most_common():
        print(f"  {nome[:40]:42s} {ano}   citado {q}x")
    print(f"\n  total: {len(faltando)}")


if __name__ == "__main__":
    main()
