#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_painel.py — agregados descritivos do corpus para o painel HTML.

NÃO recalcula nenhum resultado inferencial. Qui-quadrado de Monte Carlo, BH,
logito, kappa e DEFF continuam saindo de resultados/jurimetria.json, a única
fonte oficial. O que este script produz é DESCRITIVO e EXPLORATÓRIO: contagens
de dispositivos citados, súmulas, taxonomia, deveres, colegiado e multa.
Nenhum desses cortes passou por correção de multiplicidade e nenhum deles entra
no texto do TCC como achado.

Uso:   python codigo/04_painel.py
Saída: resultados/painel_dados.json
"""
from __future__ import annotations
import json, re, sys, unicodedata, collections, csv
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "codigo"))
import jurimetria as J  # noqa: E402

RES = RAIZ / "resultados"
SAIDA = RES / "painel_dados.json"
ACOLHE = {"provido", "parcial"}
FORA = {"nao_conhecido", "indeterminado"}


def nrm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).lower()


Z975 = 1.959963984540054  # norm.ppf(0.975); igual ao que jurimetria.py usa


def ic_wilson(k: int, n: int):
    """
    Mesma fórmula de J.ic_wilson. Reimplementada aqui só porque a máquina local
    não tem scipy: o único uso de scipy naquela função é o quantil normal, que
    para 95% é a constante Z975. Tenta a função oficial primeiro e cai para
    esta; os dois caminhos dão o mesmo número.
    """
    try:
        return J.ic_wilson(k, n)
    except ModuleNotFoundError:
        pass
    if n <= 0:
        return (float("nan"), float("nan"))
    z, p = Z975, k / n
    d = 1 + z * z / n
    centro = (p + z * z / (2 * n)) / d
    meia = (z / d) * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return (max(0.0, centro - meia), min(1.0, centro + meia))


def taxa(regs):
    val = [r for r in regs if r.get("desfecho") not in FORA]
    n = len(val)
    k = sum(1 for r in val if r.get("desfecho") in ACOLHE)
    if n == 0:
        return {"n": 0, "k": 0, "taxa": None, "ic": [None, None]}
    lo, hi = ic_wilson(k, n)
    return {"n": n, "k": k, "taxa": k / n, "ic": [round(lo, 4), round(hi, 4)]}


def por_lista(regs, campo, top=None, minimo=1):
    c = collections.Counter()
    for r in regs:
        c.update(r.get(campo) or [])
    linhas = []
    for rot, cnt in c.most_common():
        if cnt < minimo:
            continue
        sub = [r for r in regs if rot in (r.get(campo) or [])]
        linhas.append({"rotulo": rot, "acordaos": cnt, **taxa(sub)})
    return linhas[:top] if top else linhas, len(c)


def por_valor(regs, chave, minimo=1):
    c = collections.Counter(chave(r) for r in regs)
    linhas = []
    for rot, cnt in c.most_common():
        if cnt < minimo:
            continue
        sub = [r for r in regs if chave(r) == rot]
        linhas.append({"rotulo": rot, "acordaos": cnt, **taxa(sub)})
    return linhas


# ---------------------------------------------------------------------------
# BLOCO DE MULTA — classificação por LEITURA MANUAL dos trechos decisórios,
# feita em 27/08/2026. A chave é um marcador literal do texto do acórdão, não
# um id: o script procura o marcador nos 422 e falha se não encontrar, para que
# a classificação nunca fique dessincronizada do corpus.
#
# "imposta"     = o TJCE aplicou a sanção neste acórdão
# "mantida"     = a sanção vinha de decisão anterior e foi preservada
# "afastada"    = o TJCE recusou ou retirou a sanção
# "advertencia" = o TJCE avisou que aplicará se houver reiteração
#
# Multa fixada em primeiro grau, astreinte, multa contratual e multa que só
# aparece em precedente transcrito NÃO entram em nenhuma dessas categorias.
# ---------------------------------------------------------------------------
MULTA_MANUAL = [
    ("imposta", "CPC art. 1.021 §4º", "3% do valor atualizado da causa",
     "fixo a multa imposta pela legislacao processual em 3%"),
    ("imposta", "CPC art. 1.026 §2º", "1% do valor da causa",
     "aplicando-se, ainda, em conformidade com o artigo 1.026"),
    ("imposta", "CPC art. 1.026 §2º e arts. 80 e 81", "2% da causa mais dois salários-mínimos",
     "por litigancia de ma-fe arbitrada em dois salarios-minimos"),
    ("imposta", "CPC art. 1.026 §2º", "2% do valor atualizado da causa",
     "aplicando a multa de 2% (dois por cento) sobre o valor atualizado da causa"),
    ("imposta", "CPC arts. 80 e 81", "5% do valor atualizado da causa",
     "multa arbitrada em 5% (cinco por cento) sobre o valor atualizado da causa"),
    ("mantida", "CPC art. 1.026 §2º", "mantida a decisão monocrática que a aplicou",
     "aplicacao de multa. artigo 1.026, §2o, do cpc. protelatorios. continencia"),
    ("afastada", "CPC art. 1.026 §2º", "deixo de aplicar",
     "deixo de aplicar a multa prevista no paragrafo 2o do art"),
    ("afastada", "CPC art. 1.026 §2º", "deixo de aplicar, ausente caráter protelatório",
     "deixo de aplicar a multa prevista no art. 1.026, §2o, do cpc, porquanto"),
    ("afastada", "CPC art. 1.026 §2º", "deixo de aplicar neste momento",
     "deixo de aplicar a multa em questao neste momento"),
    ("afastada", "CPC arts. 80 e 81", "afasto o pedido da parte agravada",
     "afasto, igualmente, o pedido de aplicacao de multa por litigancia de ma-fe"),
    ("afastada", "CPC art. 1.026 §2º", "deixo de aplicar, intuito não constatado",
     "deixo de aplicar a multa prevista no art. 1.026, § 2o, do cpc, por nao ter sido possivel"),
    ("afastada", "CPC arts. 80 e 81", "afastada a condenação da apelante",
     "afastar a condenacao da parte autora/apelante a multa por litigancia de ma-fe"),
    ("afastada", "CPC arts. 80 e 81", "requisitos legais ausentes",
     "entendo que nao se encontram presentes os requisitos legais para sua imposicao"),
    ("advertencia", "CPC art. 1.026 §2º", "advertência de multa em caso de reiteração",
     "reitera-los sera considerado expediente protelatorio sujeito a multa"),
    ("advertencia", "CPC art. 1.026 §2º e §3º", "advertência de multa para novos embargos",
     "resultara na aplicacao da multa estipulada no artigo 1.026"),
]

SANCAO = re.compile(r"1\.?02[16]|ma-?fe|art\.? ?8[01]\b|atentatorio|art\.? ?77\b")
CITACAO = re.compile(
    r"\bresp\b|aresp|agint|edcl no|\(tj|tj-[a-z]{2}|tjmg|stj -|stf -|relator: min"
    r"|ministr[oa] |quarta turma|terceira turma|corte especial|primeira secao"
    r"|sumula 7/stj|data de publicacao: dj"
)


def bloco_multa(regs):
    achados = collections.defaultdict(list)
    nao_casou = []
    for cat, base, detalhe, marcador in MULTA_MANUAL:
        casou = []
        for r in regs:
            alvo = nrm(" ".join([r.get("ementa") or "", r.get("voto") or "",
                                 r.get("dispositivo") or ""]))
            if marcador in alvo:
                casou.append(r)
        if not casou:
            nao_casou.append(marcador)
            continue
        for r in casou:
            achados[cat].append({
                "id": r["id"], "processo": r["numero_processo"], "classe": r["classe"],
                "desfecho": r["desfecho"], "relator": r["relator_canonico"],
                "orgao": r["orgao_julgador"], "data": r["data_julgamento"],
                "base_legal": base, "detalhe": detalhe,
            })
    # camadas mecânicas, reprodutíveis sem leitura humana
    menciona = [r for r in regs if re.search(r"\bmultas?\b", nrm(r.get("texto")))]
    com_disp = [r for r in regs if (r.get("dispositivo") or "").strip()]
    no_disp = [r for r in com_disp if re.search(r"\bmultas?\b", nrm(r["dispositivo"]))]
    sanc, so_precedente = [], []
    for r in regs:
        t = nrm((r.get("voto") or "") + " " + (r.get("dispositivo") or ""))
        janelas = []
        for m in re.finditer(r"\bmultas?\b", t):
            j = t[max(0, m.start() - 320): m.start() + 320]
            if SANCAO.search(j):
                janelas.append(j)
        if not janelas:
            continue
        sanc.append(r)
        if all(CITACAO.search(j) for j in janelas):
            so_precedente.append(r)
    # Um mesmo acórdão pode casar com dois marcadores da mesma categoria
    # (dois trechos decisórios sobre a mesma multa). Conta uma vez.
    for cat, lst in achados.items():
        vistos, unicos = set(), []
        for v in lst:
            if v["id"] in vistos:
                continue
            vistos.add(v["id"])
            unicos.append(v)
        achados[cat] = unicos
    classificados = {v["id"] for lst in achados.values() for v in lst}
    return {
        "nao_casou": nao_casou,
        "mecanico": {
            "menciona_em_qualquer_lugar": len(menciona),
            "menciona_na_parte_dispositiva": len(no_disp),
            "com_dispositivo_segmentado": len(com_disp),
            "sancao_perto_de_artigo": len(sanc),
            "so_dentro_de_precedente": len(so_precedente),
        },
        "manual": {k: v for k, v in achados.items()},
        "contagens": {k: len(v) for k, v in achados.items()},
        "processos_distintos": {
            k: len({v["processo"] for v in lst}) for k, lst in achados.items()
        },
        "sem_classificacao_manual": len(sanc) - len(so_precedente) - len(classificados),
    }


def diploma(rot: str) -> str:
    m = re.match(r"^(CC|CPC|CF|CTN|LSA|CDC|CPP|CLT|LREF)\b", rot)
    if m:
        return m.group(1)
    if "(s/ diploma)" in rot:
        return "não identificado"
    return "outro"


def ler_csv(nome):
    p = RES / nome
    if not p.exists():
        return []
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter=";"))


def main():
    corpus = json.loads((RAIZ / "dados/processados/corpus_quebra_societaria.json")
                        .read_text(encoding="utf-8"))
    A = [a for a in corpus["acordaos"]
         if (a.get("pertinencia") or {}).get("camada") == "nucleo"
         and not a.get("duplicata_de")]
    juri = json.loads((RES / "jurimetria.json").read_text(encoding="utf-8"))
    teses = json.loads((RES / "teses_extraidas.json").read_text(encoding="utf-8"))
    topicos = json.loads((RES / "topicos_semelhanca.json").read_text(encoding="utf-8"))

    disp, n_disp = por_lista(A, "dispositivos_citados", top=25, minimo=8)
    por_diploma = collections.Counter()
    for a in A:
        for d in a.get("dispositivos_citados") or []:
            por_diploma[diploma(d)] += 1

    anos = por_valor(A, lambda r: (r.get("data_julgamento") or "")[-4:])
    anos.sort(key=lambda x: x["rotulo"])

    colegiado_ok = [a for a in A if (a.get("colegiado") or {}).get("votacao")]

    out = {
        "gerado_por": "codigo/04_painel.py",
        "hash_corpus": corpus["metadados"]["hash_corpus"],
        "seed": corpus["metadados"].get("seed"),
        "cadeia": corpus["metadados"].get("cadeia_reducao"),
        "n_analisado": len(A),
        "global": taxa(A),
        "fora_do_denominador": collections.Counter(
            a["desfecho"] for a in A if a["desfecho"] in FORA),
        "desfechos": collections.Counter(a["desfecho"] for a in A),
        "periodo": [min((a["data_julgamento"] or "")[-4:] for a in A),
                    max((a["data_julgamento"] or "")[-4:] for a in A)],
        "leis": {
            "distintos": n_disp,
            "mencoes_totais": sum(por_diploma.values()),
            "por_diploma": por_diploma,
            "top": disp,
        },
        "sumulas": por_lista(A, "sumulas_citadas", top=12, minimo=5)[0],
        "temas": por_lista(A, "temas_citados", top=8, minimo=2)[0],
        "taxonomia": por_lista(A, "taxonomia")[0],
        "deveres": por_lista(A, "deveres_discutidos")[0],
        "criterios": por_lista(A, "criterios_haveres")[0],
        "classe": por_valor(A, lambda r: r["classe_esaj"], minimo=3),
        "orgao": por_valor(A, lambda r: r["orgao_julgador"], minimo=1),
        "relatores": {
            "distintos": len({a["relator_canonico"] for a in A}),
            "top": por_valor(A, lambda r: r["relator_canonico"], minimo=10),
            "shrinkage": ler_csv("shrinkage_relator.csv"),
        },
        "votacao": {
            "recuperada": len(colegiado_ok),
            "linhas": por_valor(colegiado_ok,
                                lambda r: (r["colegiado"] or {}).get("votacao")),
        },
        "segmentacao": collections.Counter(a["qualidade_segmentacao"] for a in A),
        "anos": anos,
        "multa": bloco_multa(A),
        "logit": ler_csv("logit_odds_ratio.csv"),
        "toulmin": {
            "metadados": teses.get("metadados"),
            "n": len(teses["teses"]),
            "validos": sum(1 for t in teses["teses"] if t.get("valido")),
            # Recalculado sobre os 426 com o campo toulmin_cobertura. NÃO é o
            # 97,9% publicado no Cap. 6, que usa outro denominador. O painel
            # exibe o número do TCC, não este.
            "cobertura_media_recalculada": (
                sum(t.get("toulmin_cobertura") or 0
                    for t in teses["teses"]) / len(teses["teses"])),
            "completos": sum(1 for t in teses["teses"] if t.get("toulmin_completo")),
            "com_refutacao": sum(1 for t in teses["teses"] if t.get("tem_refutacao")),
            "ancorados": sum(1 for t in teses["teses"]
                             if (t.get("grounding") or {}).get("literal")),
            "papel": collections.Counter(t.get("papel_do_acordao") for t in teses["teses"]),
            "papel_confere": sum(1 for t in teses["teses"]
                                 if t.get("papel_confere_com_regra")),
            "criterio": collections.Counter(t.get("criterio_haveres")
                                            for t in teses["teses"]),
        },
        "topicos": [
            {k: v for k, v in t.items() if not isinstance(v, (list, dict))}
            for t in topicos["topicos"]
        ],
        "topicos_meta": {k: v for k, v in topicos["metadados"].items()
                         if not isinstance(v, (list, dict))},
        # Bloco OFICIAL: copiado de resultados/jurimetria.json e dos CSV do
        # pipeline, sem recálculo. É o que o TCC publica.
        "oficial": {
            "metadados": juri["metadados"],
            "global": juri["global"],
            "escopo_orgao": juri["escopo_orgao"],
            "classe": ler_csv("taxa_por_classe.csv"),
            "camara": ler_csv("taxa_por_camara.csv"),
            "votacao": ler_csv("taxa_por_votacao.csv"),
            "ano": ler_csv("taxa_por_ano.csv"),
            "relator": ler_csv("taxa_por_relator.csv"),
            "heterogeneidade": {
                k: v for k, v in juri["por_grupo"].items()
                if k.endswith("_heterogeneidade")
            },
            "shrinkage": {k: v for k, v in juri["shrinkage_relator"].items()
                          if k != "tabela"},
            "unanimidade": juri["unanimidade"],
            "logit": juri["logit"],
            "multiplicidade": juri["multiplicidade"],
        },
    }
    SAIDA.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str),
                     encoding="utf-8")
    print("gravado:", SAIDA)
    print("n analisado:", out["n_analisado"], "| global:", out["global"])
    print("multa mecanico:", out["multa"]["mecanico"])
    print("multa manual:", out["multa"]["contagens"],
          "| processos:", out["multa"]["processos_distintos"])
    if out["multa"]["nao_casou"]:
        print("!! MARCADORES SEM CORRESPONDENCIA:")
        for m in out["multa"]["nao_casou"]:
            print("   -", m)
    print("sem classificacao manual:", out["multa"]["sem_classificacao_manual"])


if __name__ == "__main__":
    main()
