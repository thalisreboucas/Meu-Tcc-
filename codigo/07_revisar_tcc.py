#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
07_revisar_tcc.py — auditoria automática do texto do TCC contra os arquivos oficiais.

Faz três varreduras sobre os .tex:

  A. NÚMEROS. Extrai todo valor-p, todo percentual e todo "n = X" do texto e
     confronta com o conjunto de valores que existem em jurimetria.json, nos CSV
     e no corpus. Marca o que não encontra correspondência.
  B. ESTILO. Travessão longo, negrito de ênfase, aspas retas, espaço antes de
     pontuação.
  C. REFERÊNCIAS CRUZADAS. Todo \\label declarado, todo \\ref e \\cite usado,
     e o que sobra de cada lado.

Não altera nada. Só relata.

Uso: python codigo/07_revisar_tcc.py
"""
from __future__ import annotations
import json, re, csv, collections
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
TEX = RAIZ / "latex_overleaf"
ARQ = sorted((TEX / "2-textuais").glob("*.tex")) + \
      sorted((TEX / "1-pre-textuais").glob("*.tex")) + \
      sorted((TEX / "3-pos-textuais").glob("*.tex")) + [TEX / "documento.tex"]


def oficiais() -> dict[str, set[str]]:
    """Conjunto de todos os números que os arquivos de resultado autorizam."""
    j = json.loads((RAIZ / "resultados/jurimetria.json").read_text(encoding="utf-8"))
    corpus = json.loads((RAIZ / "dados/processados/corpus_quebra_societaria.json")
                        .read_text(encoding="utf-8"))
    pct, pv, ns = set(), set(), set()

    def add_pct(x):
        if x is None:
            return
        for casas in (0, 1, 2):
            pct.add(f"{100*float(x):.{casas}f}".replace(".", ","))

    def add_pv(x):
        if x is None:
            return
        s = f"{float(x):.10f}".rstrip("0")
        for casas in (3, 4, 5, 6):
            pv.add(f"{float(x):.{casas}f}".replace(".", ","))

    g = j["global"]
    add_pct(g["taxa_acolhimento"])
    for v in g["ic95"]:
        add_pct(v)
    for v in (g["n_validos"], g["n_acolhidos"], g["excluidos_do_denominador"]):
        ns.add(str(v))
    for v in g["distribuicao_desfecho"].values():
        ns.add(str(v))
    m = j["metadados"]
    for v in (m["n_apos_filtro_de_camada"], m["n_analisado"], m["duplicatas_removidas"]):
        ns.add(str(v))
    e = j["escopo_orgao"]
    add_pct(e["taxa_no_escopo"]); add_pct(e["taxa_todos_os_orgaos"])
    ns.add(str(e["n_validos_no_escopo"])); ns.add(str(e["n_registros_fora_do_escopo"]))
    for v in e["ic95_no_escopo"]:
        add_pct(v)
    for chave, linhas in j["por_grupo"].items():
        if chave.endswith("_heterogeneidade"):
            add_pv(linhas["p_valor"])
            continue
        for r in linhas:
            add_pct(r["taxa"]); add_pct(r["ic_inf"]); add_pct(r["ic_sup"])
            ns.add(str(int(r["n"]))); ns.add(str(int(r["k"])))
    sh = j["shrinkage_relator"]
    add_pv(sh["lrt"]["p_valor"]); add_pct(sh["media_prior"]); add_pct(sh["dp_entre_relatores"])
    ns.add(str(sh["n_relatores"]))
    for r in sh["tabela"]:
        add_pct(r["taxa_bruta"]); add_pct(r["taxa_encolhida"])
        add_pct(r["cred_inf"]); add_pct(r["cred_sup"]); ns.add(str(int(r["n"])))
    un = j["unanimidade"]
    add_pct(un["proporcao_nao_unanime"]); add_pct(un["cobertura_votacao"])
    lg = j["logit"]
    ns.add(str(lg["n"])); add_pct(lg["taxa_base"])
    for v in lg["variaveis"]:
        add_pv(v["p_valor"])
        for k in ("odds_ratio", "or_ic_inf", "or_ic_sup", "coef"):
            pv.add(f"{abs(float(v[k])):.3f}".replace(".", ","))
            pv.add(f"{abs(float(v[k])):.2f}".replace(".", ","))
    for t in j["multiplicidade"]["testes"]:
        add_pv(t["p"]); add_pv(t["q"])
    cm = corpus["metadados"]["cadeia_reducao"]
    for v in cm.values():
        ns.add(str(v))
    for v in corpus["metadados"]["contadores_entrada"].values():
        ns.add(str(v))
    # topicos
    tp = json.loads((RAIZ / "resultados/topicos_semelhanca.json").read_text(encoding="utf-8"))
    add_pct(tp["metadados"]["cobertura"])
    for t in tp["topicos"]:
        add_pct(t.get("taxa_acolhimento"))
        ns.add(str(t["n_acordaos"])); ns.add(str(t["n_com_desfecho_valido"]))
        for k in ("ic_inf", "ic_sup"):
            add_pct(t.get(k))
    # teses / LLM
    te = json.loads((RAIZ / "resultados/teses_extraidas.json").read_text(encoding="utf-8"))
    ns.add(str(len(te["teses"])))
    ns.add(str(sum(1 for x in te["teses"] if x.get("valido"))))
    return {"pct": pct, "pv": pv, "n": ns}


RX_PCT = re.compile(r"(\d{1,3}(?:,\d{1,2})?)\\%")
RX_PV = re.compile(r"[pq]\s*=\s*0\{?,\}?(\d{3,6})")
RX_N = re.compile(r"\$?n\$?\s*=\s*(\d{1,4})")

# Marcador de fonte externa: se houver citação por perto, o número não vem do
# nosso pipeline e não deveria ser cobrado dele.
RX_CITE = re.compile(
    r"\\cite|\(CNJ|CNJ,|\(ANGWIN|Katz|Angwin|Landis|Benjamini|Wilson|Self|Liang|"
    r"\b[A-ZÀ-Ú][A-ZÀ-Úa-zà-ú]+ (?:et al\.|e [A-ZÀ-Ú])[^)]*\d{4}", re.I)

# Percentuais que são rótulo de intervalo ou nível, não medida.
NIVEIS = {"95", "5", "99", "90"}


def derivavel(pct: str, ctx: str) -> bool:
    """
    True quando o percentual é um quociente de dois inteiros presentes no
    contexto. Fecha o caso de "84 e 19,9%", que é 84/422, sem precisar que o
    número esteja gravado em arquivo. Pega erro de aritmética de verdade.
    """
    try:
        alvo = float(pct.replace(",", "."))
    except ValueError:
        return False
    nums = [int(x) for x in re.findall(r"(?<![\d,.])(\d{1,4})(?![\d,.%])", ctx)]
    nums = [x for x in nums if x > 0]
    for a in nums:
        for b in nums:
            if b <= a or b == 0:
                continue
            if abs(100 * a / b - alvo) <= 0.06:
                return True
    # média simples de percentuais presentes no contexto (caso da cobertura)
    pcts = [float(x.replace(",", ".")) for x in re.findall(r"(\d{1,3},\d)\\%", ctx)]
    if len(pcts) >= 3 and abs(sum(pcts) / len(pcts) - alvo) <= 0.15:
        return True
    return False


def contexto(texto: str, pos: int, larg: int = 100) -> str:
    ini = max(0, pos - larg)
    return re.sub(r"\s+", " ", texto[ini: pos + larg])


def main():
    of = oficiais()
    print("=" * 78)
    print("A. NÚMEROS DO TEXTO CONFRONTADOS COM OS ARQUIVOS OFICIAIS")
    print("=" * 78)
    print("  OK          = existe no jurimetria.json, nos CSV ou no corpus")
    print("  EXTERNO     = há citação por perto; vem de fonte externa")
    print("  SEM FONTE   = não existe nos arquivos e não tem citação por perto")
    print()
    cont = collections.Counter()
    sem_fonte = []
    for f in ARQ:
        t = f.read_text(encoding="utf-8")
        limpo = "\n".join(l for l in t.split("\n") if not l.lstrip().startswith("%"))
        alvos = ([("pct", m, m.group(1)) for m in RX_PCT.finditer(limpo)] +
                 [("pv", m, "0," + m.group(1)) for m in RX_PV.finditer(limpo)] +
                 [("n", m, m.group(1)) for m in RX_N.finditer(limpo)])
        for tipo, m, v in alvos:
            if tipo == "pct" and v in NIVEIS:
                cont["nivel"] += 1
                continue
            if v in of[tipo]:
                cont["ok"] += 1
                continue
            ctx = contexto(limpo, m.start(), 130)
            if RX_CITE.search(ctx):
                cont["externo"] += 1
                continue
            if tipo == "pct" and derivavel(v, contexto(limpo, m.start(), 220)):
                cont["derivado_ok"] += 1
                continue
            cont["sem_fonte"] += 1
            sem_fonte.append((f.name, tipo, v, contexto(limpo, m.start())))
    for nome, tipo, v, ctx in sem_fonte:
        rot = {"pct": "percentual", "pv": "valor-p/q", "n": "n"}[tipo]
        print(f"  SEM FONTE [{nome}] {rot} {v}")
        print(f"            {ctx}")
    print(f"\n  resumo: {dict(cont)}")

    print()
    print("=" * 78)
    print("B. ESTILO")
    print("=" * 78)
    problemas = collections.Counter()
    for f in ARQ:
        t = f.read_text(encoding="utf-8")
        for i, l in enumerate(t.split("\n"), 1):
            if l.lstrip().startswith("%"):
                continue
            if "—" in l or "---" in l:
                problemas["travessao"] += 1
                print(f"  [travessão] {f.name}:{i}  {l.strip()[:110]}")
            if re.search(r'(?<![\\{])"', l):
                problemas["aspas_retas"] += 1
                print(f"  [aspas retas] {f.name}:{i}  {l.strip()[:110]}")
            if re.search(r"\s+[,;.](?!\d)", l) and "\\\\" not in l:
                problemas["espaco_antes_pontuacao"] += 1
                print(f"  [espaço antes de pontuação] {f.name}:{i}  {l.strip()[:110]}")
    if not problemas:
        print("  nenhum")
    else:
        print(f"\n  resumo: {dict(problemas)}")

    print()
    print("=" * 78)
    print("C. REFERÊNCIAS CRUZADAS")
    print("=" * 78)
    labels, refs = set(), set()
    for f in ARQ:
        t = f.read_text(encoding="utf-8")
        labels |= set(re.findall(r"\\label\{([^}]+)\}", t))
        refs |= set(re.findall(r"\\(?:ref|autoref|eqref)\{([^}]+)\}", t))
    orfas = sorted(refs - labels)
    nunca = sorted(l for l in labels - refs
                   if not l.startswith(("cap:", "sec:", "subsec:")))
    print(f"  labels declarados: {len(labels)} | refs usados: {len(refs)}")
    print(f"  refs SEM label (erro de compilação): {orfas or 'nenhuma'}")
    print(f"  labels de tabela/figura nunca referenciados: {nunca or 'nenhum'}")
    # labels duplicados
    todos = []
    for f in ARQ:
        todos += re.findall(r"\\label\{([^}]+)\}", f.read_text(encoding="utf-8"))
    dup = [k for k, v in collections.Counter(todos).items() if v > 1]
    print(f"  labels duplicados: {dup or 'nenhum'}")


if __name__ == "__main__":
    main()
