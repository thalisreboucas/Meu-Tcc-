#!/usr/bin/env python3
"""
09_metricas_extracao.py

Recalcula, a partir de resultados/teses_extraidas.json e do corpus, todas as
metricas do bloco de extracao por modelo de linguagem reportadas na Secao 6.3
do TCC, e persiste o resultado em resultados/metricas_extracao.json.

Motivo: resultados/jurimetria.json e anterior a teses_extraidas.json, de modo
que os numeros da Secao 6.3 nao tinham arquivo de origem persistido. Este
script fecha essa lacuna SEM tocar na familia de testes de hipotese: ele nao
executa nenhum teste, nao recalcula nenhum valor-p e nao escreve em
jurimetria.json.

Cada metrica e comparada com o valor publicado no TCC. Saida: OK ou DIVERGE.
"""

import json
import math
import os
import re
import statistics
import sys
from collections import Counter

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTR = os.path.join(RAIZ, "resultados", "teses_extraidas.json")
CORP = os.path.join(RAIZ, "dados", "processados", "corpus_quebra_societaria.json")
SAIDA = os.path.join(RAIZ, "resultados", "metricas_extracao.json")

Z975 = 1.959963984540054


def ic_wilson(k, n):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + Z975 ** 2 / n
    c = p + Z975 ** 2 / (2 * n)
    r = Z975 * math.sqrt(p * (1 - p) / n + Z975 ** 2 / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def pct(k, n):
    return round(100 * k / n, 1) if n else None


def binariza(d):
    """acolhido = provido ou parcial; None = fora de comparacao."""
    if d in ("provido", "parcial"):
        return True
    if d in ("desprovido",):
        return False
    return None


def bool_ou_none(x):
    """No corpus, 'acolhido' e float com NaN para nao conhecido e indeterminado.
    NaN nao e None e quebra qualquer comparacao, entao normaliza aqui."""
    if x is None:
        return None
    if isinstance(x, float) and math.isnan(x):
        return None
    return bool(x)


def main():
    extr = json.load(open(EXTR, encoding="utf-8"))
    teses = extr["teses"]
    corpus = {a["id"]: a for a in json.load(open(CORP, encoding="utf-8"))["acordaos"]}

    res = {
        "gerado_em_da_extracao": extr["metadados"]["gerado_em"],
        "modelo": extr["metadados"]["modelo"],
        "temperatura": extr["metadados"]["temperatura"],
        "prompt_sha256": extr["metadados"]["prompt_sha256"],
        "n_submetidos": len(teses),
    }
    conf = []  # (rotulo, calculado, publicado)

    # ------------------------------------------------------------------
    # 1. Validade das respostas
    # ------------------------------------------------------------------
    validos = [t for t in teses if t.get("valido")]
    res["validade"] = {
        "n_submetidos": len(teses),
        "n_validos": len(validos),
        "pct_validos": pct(len(validos), len(teses)),
        "n_falhas": len(teses) - len(validos),
    }
    conf += [
        ("submetidos", len(teses), 426),
        ("validos", len(validos), 389),
        ("pct validos", pct(len(validos), len(teses)), 91.3),
        ("falhas", len(teses) - len(validos), 37),
    ]

    # campos individuais fora do dominio, entre as validas
    campos = Counter()
    for t in validos:
        for c in t.get("campos_invalidos") or []:
            campos[c] += 1
    res["campos_invalidos_entre_validas"] = dict(campos)
    conf += [
        ("dever societario fora do dominio",
         campos.get("deveres_violados_fora_do_dominio", 0), 22),
        ("tipo de acao fora da taxonomia", campos.get("tipo_acao", 0), 13),
        ("respaldo truncado", campos.get("respaldo_truncado", 0), 5),
        ("criterio de haveres rejeitado",
         campos.get("criterio_haveres_rejeitado", 0), 2),
        ("qualificador truncado", campos.get("qualificador_truncado", 0), 2),
    ]

    # ------------------------------------------------------------------
    # 2. Cobertura dos seis elementos de Toulmin
    # ------------------------------------------------------------------
    ELEM = [
        ("alegacao", "Alegacao"),
        ("dados", "Dados"),
        ("garantia", "Garantia"),
        ("respaldo", "Respaldo"),
        ("refutacao", "Refutacao"),
        ("qualificador", "Qualificador"),
    ]
    # "Conteudo substantivo", como o TCC define a cobertura: pelo menos 3
    # palavras no campo. Nao basta estar preenchido. Sem esse criterio, o
    # qualificador sobe de 346 para 387 porque entram respostas de uma palavra
    # ("Nenhuma.", "E como voto.", "impossivel"), que nao sao modalizacao.
    MIN_PALAVRAS = 3
    cob = {}
    for k, rot in ELEM:
        n = sum(1 for t in validos
                if len((t.get(k) or "").split()) >= MIN_PALAVRAS)
        cob[rot] = {"n": n, "pct": pct(n, len(validos))}
    media = round(sum(v["pct"] for v in cob.values()) / len(cob), 1)
    res["cobertura_toulmin"] = {"por_elemento": cob, "media_pct": media,
                                "denominador": len(validos),
                                "criterio": f"campo com >= {MIN_PALAVRAS} palavras"}
    conf += [
        ("cobertura alegacao", cob["Alegacao"]["n"], 389),
        ("cobertura dados", cob["Dados"]["n"], 389),
        ("cobertura garantia", cob["Garantia"]["n"], 389),
        ("cobertura respaldo", cob["Respaldo"]["n"], 386),
        ("cobertura refutacao", cob["Refutacao"]["n"], 386),
        ("cobertura qualificador", cob["Qualificador"]["n"], 346),
        ("cobertura media pct", media, 97.9),
    ]

    # ------------------------------------------------------------------
    # 3. Ancoragem no documento de origem
    # ------------------------------------------------------------------
    g = [t.get("grounding") or {} for t in validos]
    literais = [x for x in g if x.get("literal")]
    motivos = Counter(x.get("motivo") for x in g)
    sobrep = [x.get("sobreposicao") for x in g if x.get("sobreposicao") is not None]
    res["ancoragem"] = {
        "n_literais": len(literais),
        "pct_literais": pct(len(literais), len(validos)),
        "sobreposicao_mediana": round(statistics.median(sobrep), 3) if sobrep else None,
        "motivos": dict(motivos),
        "denominador": len(validos),
    }
    conf += [
        ("ancoragem literais", len(literais), 338),
        ("ancoragem pct", pct(len(literais), len(validos)), 86.9),
        ("ancoragem exatos", motivos.get("exato", 0), 293),
    ]

    # ------------------------------------------------------------------
    # 4. Comparacao com o rotulador deterministico
    # ------------------------------------------------------------------
    pares = []
    for t in validos:
        a = corpus.get(t["id"])
        if not a:
            continue
        if not (a.get("dispositivo") or "").strip():
            continue
        regra = bool_ou_none(a.get("acolhido"))
        llm = binariza(t.get("desfecho_llm"))
        pares.append((t["id"], regra, llm, a.get("desfecho"), t.get("desfecho_llm")))

    comp = [p for p in pares if p[1] is not None and p[2] is not None]
    conc = sum(1 for p in comp if p[1] == p[2])
    # assimetria: llm acolhe e regra nao; e o inverso
    llm_mais = sum(1 for p in comp if p[2] and not p[1])
    regra_mais = sum(1 for p in comp if p[1] and not p[2])

    res["concordancia_regra_llm"] = {
        "n_comparaveis": len(comp),
        "n_concordantes": conc,
        "pct": pct(conc, len(comp)),
        "llm_acolhe_regra_nao": {"n": llm_mais, "pct": pct(llm_mais, len(comp))},
        "regra_acolhe_llm_nao": {"n": regra_mais, "pct": pct(regra_mais, len(comp))},
        "razao_assimetria": round(llm_mais / regra_mais, 2) if regra_mais else None,
    }
    conf += [
        ("comparaveis", len(comp), 282),
        ("concordantes", conc, 247),
        ("concordancia pct", pct(conc, len(comp)), 87.6),
        ("llm acolhe a mais", llm_mais, 24),
        ("regra acolhe a mais", regra_mais, 11),
    ]

    # inclusao no denominador: ambos tratam o caso como tendo merito julgado
    inc_regra = {p[0]: (p[1] is not None) for p in pares}
    inc_llm = {p[0]: (p[2] is not None) for p in pares}
    ids_val = [t["id"] for t in validos]
    conc_inc = sum(1 for i in ids_val
                   if inc_regra.get(i, False) == inc_llm.get(i, False))
    res["concordancia_inclusao_denominador"] = {
        "n": len(ids_val), "n_concordantes": conc_inc,
        "pct": pct(conc_inc, len(ids_val)),
    }

    # cinco categorias, apenas diagnostico
    MAPA5 = {"provido": "provido", "parcial": "parcial", "desprovido": "desprovido",
             "nao_conhecido": "nao_conhecido", "indeterminado": "indeterminado"}
    cinco = [(corpus[t["id"]].get("desfecho"), MAPA5.get(t.get("desfecho_llm")))
             for t in validos if t["id"] in corpus]
    cinco = [(a, b) for a, b in cinco if a and b]
    conc5 = sum(1 for a, b in cinco if a == b)
    res["concordancia_cinco_categorias"] = {
        "n": len(cinco), "n_concordantes": conc5, "pct": pct(conc5, len(cinco)),
    }

    # taxas de acolhimento sob cada leitura
    tx_regra = [p[1] for p in pares if p[1] is not None]
    tx_llm = [p[2] for p in pares if p[2] is not None]
    for rot, v, chave in (("regra", tx_regra, "taxa_sob_regra"),
                          ("llm", tx_llm, "taxa_sob_llm")):
        k, n = sum(v), len(v)
        lo, hi = ic_wilson(k, n)
        res[chave] = {"k": k, "n": n, "taxa": round(k / n, 4) if n else None,
                      "ic95": [round(lo, 4), round(hi, 4)]}
    if res["taxa_sob_regra"]["taxa"] and res["taxa_sob_llm"]["taxa"]:
        res["diferenca_pp"] = round(
            100 * (res["taxa_sob_llm"]["taxa"] - res["taxa_sob_regra"]["taxa"]), 1)

    # ------------------------------------------------------------------
    # 5. Tres leituras independentes
    # ------------------------------------------------------------------
    tri = []
    for t in validos:
        a = corpus.get(t["id"])
        if not a:
            continue
        regra = bool_ou_none(a.get("acolhido"))
        em = a.get("desfecho_declarado_na_ementa")
        emb = binariza(em) if isinstance(em, str) else em
        llm = binariza(t.get("desfecho_llm"))
        if regra is None or emb is None or llm is None:
            continue
        tri.append((regra, emb, llm))
    if tri:
        n = len(tri)
        re_em = sum(1 for r, e, l in tri if r == e)
        em_ll = sum(1 for r, e, l in tri if e == l)
        re_ll = sum(1 for r, e, l in tri if r == l)
        tres = sum(1 for r, e, l in tri if r == e == l)
        res["tres_leituras"] = {
            "n": n,
            "regra_x_ementa": {"n": re_em, "pct": pct(re_em, n)},
            "ementa_x_llm": {"n": em_ll, "pct": pct(em_ll, n)},
            "regra_x_llm": {"n": re_ll, "pct": pct(re_ll, n)},
            "as_tres": {"n": tres, "pct": pct(tres, n)},
        }
        conf += [
            ("tres leituras n", n, 248),
            ("regra x ementa", re_em, 239),
            ("ementa x llm", em_ll, 223),
            ("regra x llm", re_ll, 220),
            ("as tres", tres, 217),
        ]

    # ------------------------------------------------------------------
    # 6. Concordancias fracas
    # ------------------------------------------------------------------
    papel = [t.get("papel_confere_com_regra") for t in validos
             if t.get("papel_confere_com_regra") is not None]
    if papel:
        k = sum(1 for x in papel if x)
        res["concordancia_papel"] = {"n": len(papel), "k": k, "pct": pct(k, len(papel))}
        conf += [("papel concordantes", k, 246),
                 ("papel pct", pct(k, len(papel)), 63.2)]

    crit = [t.get("criterio_confere_com_regex") for t in validos
            if t.get("criterio_confere_com_regex") is not None]
    if crit:
        k = sum(1 for x in crit if x)
        res["concordancia_criterio_haveres"] = {
            "n": len(crit), "k": k, "pct": pct(k, len(crit))}
        conf += [("criterio haveres n", len(crit), 63),
                 ("criterio haveres pct", pct(k, len(crit)), 27.0)]

    # ------------------------------------------------------------------
    # Conferencia contra os valores publicados
    # ------------------------------------------------------------------
    linhas = []
    div = 0
    for rot, calc, pub in conf:
        ok = (calc == pub) or (
            isinstance(calc, float) and isinstance(pub, float)
            and abs(calc - pub) <= 0.15)
        if not ok:
            div += 1
        linhas.append({"metrica": rot, "calculado": calc, "publicado": pub,
                       "situacao": "OK" if ok else "DIVERGE"})
    res["conferencia"] = {"itens": linhas, "n_ok": len(linhas) - div,
                          "n_diverge": div}

    os.makedirs(os.path.dirname(SAIDA), exist_ok=True)
    with open(SAIDA, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print(f"{'METRICA':34s} {'CALC':>10s} {'PUBLICADO':>10s}  SITUACAO")
    print("-" * 70)
    for l in linhas:
        print(f"{l['metrica']:34s} {str(l['calculado']):>10s} "
              f"{str(l['publicado']):>10s}  {l['situacao']}")
    print("-" * 70)
    print(f"{len(linhas) - div} de {len(linhas)} conferem. Saida em {SAIDA}")
    return 1 if div else 0


if __name__ == "__main__":
    sys.exit(main())
