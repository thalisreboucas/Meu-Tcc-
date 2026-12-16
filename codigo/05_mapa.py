#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
05_mapa.py — monta o mapa jurídico acórdão por acórdão para o painel.

Une, no nível do acórdão, os sete elos que o pipeline já produz:

    artigo citado  ->  tese  ->  argumento  ->  prova
                   ->  tipo de recurso  ->  decisão  ->  acolhimento

Cada elo tem procedência diferente, e o painel declara qual é:

    artigo      regra (regex com janela de 70 caracteres) sobre o inteiro teor
    tese        regra determinística sobre a ementa (taxonomia fechada)
    argumento   modelo de linguagem, seis elementos de Toulmin
    prova       regra (regex) sobre o inteiro teor, seis marcadores
    recurso     metadado do e-SAJ
    decisão     regra determinística sobre a parte dispositiva
    acolhimento derivado da decisão: provido ou parcial = acolhido

NADA aqui é resultado do TCC. O mapa é descritivo e serve para navegar o corpus.
Dois dos sete elos, artigo citado e prova, são extraídos pelo pipeline mas NÃO
são variáveis de nenhuma análise do trabalho.

Uso:   python codigo/05_mapa.py
Saída: resultados/painel_mapa.json
"""
from __future__ import annotations
import json, re, sys, unicodedata, collections
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "codigo"))
import jurimetria as J  # noqa: E402
RES = RAIZ / "resultados"
SAIDA = RES / "painel_mapa.json"
LIM = 340  # corte de cada campo de texto


def nrm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).lower()


def corta(s: str, n: int = LIM) -> str:
    s = re.sub(r"\s+", " ", (s or "")).strip()
    if len(s) <= n:
        return s
    return s[: n - 1].rsplit(" ", 1)[0] + "…"


# Marcadores de prova. Regra, não leitura: mede o que o texto invoca, não se a
# prova existia nos autos.
PROVA = {
    "onus": (r"onus da prova|art\.? ?373|artigo 373", "Ônus da prova"),
    "reexame": (r"sumula (n\.? ?)?[75]/stj|sumula [75] do stj|reexame de prova"
                r"|revolvimento do acervo", "Reexame de prova vedado"),
    "pericia": (r"pericia|perito|laudo pericial|periciais", "Perícia"),
    "documental": (r"prova documental|documentos juntados|acervo documental"
                   r"|prova pre-constituida", "Prova documental"),
    "testemunhal": (r"prova oral|prova testemunhal|testemunha", "Prova oral"),
    "ausencia": (r"ausencia de prova|nao comprovad|prova fragil"
                 r"|nao restou demonstrad|nao ha prova|sem prova", "Ausência de prova"),
}


def main():
    corpus = json.loads((RAIZ / "dados/processados/corpus_quebra_societaria.json")
                        .read_text(encoding="utf-8"))
    A = [a for a in corpus["acordaos"]
         if (a.get("pertinencia") or {}).get("camada") == "nucleo"
         and not a.get("duplicata_de")]
    teses = json.loads((RES / "teses_extraidas.json").read_text(encoding="utf-8"))
    porid = {t["id"]: t for t in teses["teses"]}

    registros = []
    for a in A:
        t = porid.get(a["id"]) or {}
        texto = nrm(a.get("texto"))
        provas = [k for k, (rx, _) in PROVA.items() if re.search(rx, texto)]
        disp = a.get("dispositivo") or ""
        if not disp.strip():
            # Sem dispositivo separável, usa a cauda do voto. Corta na primeira
            # fronteira de frase para não começar no meio de uma palavra.
            cauda = re.sub(r"\s+", " ", (a.get("voto") or "")[-900:]).strip()
            m = re.search(r"(?<=[.;:]) [A-ZÀ-Ú]", cauda)
            disp = cauda[m.start() + 1:] if m else cauda
        registros.append({
            "id": a["id"],
            "proc": a["numero_processo"],
            # Mesma canonicalização do pipeline: funde Agravo Regimental em
            # Agravo Interno e Apelação em Apelação Cível. Sem isso a coluna de
            # classe do mapa divergiria da tabela oficial do Cap. 6.
            "classe": J.normalizar_classe(a.get("classe_esaj") or a.get("classe")),
            "orgao": a["orgao_julgador"],
            "relator": a["relator_canonico"],
            "data": a["data_julgamento"],
            "ano": (a["data_julgamento"] or "")[-4:],
            # elo 1
            "arts": sorted(set(a.get("dispositivos_citados") or [])),
            "sums": sorted(set(a.get("sumulas_citadas") or [])),
            # elo 2
            "teses": a.get("taxonomia") or [],
            "deveres": a.get("deveres_discutidos") or [],
            "criterios": a.get("criterios_haveres") or [],
            # elo 3, do modelo de linguagem
            "llm": None if not t else {
                "valido": bool(t.get("valido")),
                "tipo": t.get("tipo_acao") or "",
                "alegacao": corta(t.get("alegacao")),
                "dados": corta(t.get("dados")),
                "garantia": corta(t.get("garantia")),
                "respaldo": corta(t.get("respaldo")),
                "qualificador": corta(t.get("qualificador")),
                "refutacao": corta(t.get("refutacao")),
                "ratio": corta(t.get("ratio_decidendi")),
                "papel": t.get("papel_do_acordao") or "",
                "confere": t.get("papel_confere_com_regra"),
                "literal": bool((t.get("grounding") or {}).get("literal")),
                "trecho": corta(t.get("trecho_base"), 260),
            },
            # elo 4
            "provas": provas,
            # elos 6 e 7
            "desfecho": a.get("desfecho"),
            "ementa_diz": a.get("desfecho_declarado_na_ementa"),
            "coerencia": a.get("coerencia_desfecho"),
            "acolhido": (None if a.get("desfecho") in ("nao_conhecido", "indeterminado")
                         else a.get("desfecho") in ("provido", "parcial")),
            "decisao": corta(disp, 420),
            "segmentacao": a.get("qualidade_segmentacao"),
        })

    # Fluxo tese -> classe -> acolhimento, só com desfecho de mérito.
    #
    # Peso FRACIONÁRIO: um acórdão com k teses entra com 1/k em cada uma. Sem
    # isso o diagrama não conserva — a coluna de classe e a de desfecho ficariam
    # infladas pela sobreposição da taxonomia e contradiriam a tabela oficial.
    # Com 1/k, a soma de cada coluna é exatamente 384.
    fluxo = collections.defaultdict(float)
    for r in registros:
        if r["acolhido"] is None:
            continue
        ts = r["teses"] or ["sem_tese"]
        w = 1.0 / len(ts)
        fim = "acolhido" if r["acolhido"] else "nao"
        for tese in ts:
            fluxo[(tese, r["classe"], fim)] += w

    total = sum(fluxo.values())
    assert abs(total - sum(1 for r in registros if r["acolhido"] is not None)) < 1e-6, total
    porclasse = collections.defaultdict(float)
    for (t, c, f), w in fluxo.items():
        porclasse[c] += w

    # cruzamento artigo x classe, para os artigos mais citados
    freq = collections.Counter()
    for r in registros:
        freq.update(r["arts"])
    topo = [a for a, n in freq.most_common(40)
            if "(s/ diploma)" not in a and n >= 20][:14]
    cruz = {a: collections.Counter() for a in topo}
    for r in registros:
        for a in r["arts"]:
            if a in cruz:
                cruz[a][r["classe"]] += 1

    def conta(f):
        return sum(1 for r in registros if f(r))

    cobertura = {
        "artigo": conta(lambda r: bool(r["arts"])),
        "tese": conta(lambda r: bool(r["teses"])),
        "argumento": conta(lambda r: r["llm"] and r["llm"]["valido"]),
        "argumento_ancorado": conta(lambda r: r["llm"] and r["llm"]["literal"]),
        "prova": conta(lambda r: bool(r["provas"])),
        "recurso": conta(lambda r: bool(r["classe"])),
        "decisao": conta(lambda r: r["segmentacao"] != "sem_dispositivo"),
        "acolhimento": conta(lambda r: r["acolhido"] is not None),
    }
    cobertura["cadeia_completa"] = conta(
        lambda r: r["arts"] and r["teses"] and r["llm"] and r["llm"]["valido"]
        and r["provas"] and r["segmentacao"] != "sem_dispositivo"
        and r["acolhido"] is not None)

    out = {
        "gerado_por": "codigo/05_mapa.py",
        "cobertura_elos": cobertura,
        "hash_corpus": corpus["metadados"]["hash_corpus"],
        "n": len(registros),
        "rotulos_prova": {k: v[1] for k, v in PROVA.items()},
        "regex_prova": {k: v[0] for k, v in PROVA.items()},
        "fluxo": [{"tese": k[0], "classe": k[1], "fim": k[2], "n": round(v, 6)}
                  for k, v in sorted(fluxo.items(), key=lambda x: -x[1])],
        "fluxo_total": round(total, 6),
        "fluxo_por_classe": {k: round(v, 4) for k, v in
                             sorted(porclasse.items(), key=lambda x: -x[1])},
        "cruzamento": {a: dict(c) for a, c in cruz.items()},
        "contagem_prova": {k: sum(1 for r in registros if k in r["provas"])
                           for k in PROVA},
        "registros": registros,
    }
    SAIDA.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")),
                     encoding="utf-8")
    kb = SAIDA.stat().st_size / 1024
    print(f"gravado: {SAIDA}  ({kb:.0f} KB)")
    print("registros:", out["n"], "| com extração do LLM:",
          sum(1 for r in registros if r["llm"]))
    print("prova:", out["contagem_prova"])
    print("cobertura dos elos:", cobertura)
    print("fluxo total (deve ser 384):", out["fluxo_total"])
    print("fluxo por classe:", out["fluxo_por_classe"])


if __name__ == "__main__":
    main()
