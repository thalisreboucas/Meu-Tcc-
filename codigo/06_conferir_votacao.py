#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
06_conferir_votacao.py — conferência independente do bloco de votação.

Feito em 28/08/2026 a pedido, para verificar os números do teste de
heterogeneidade por votação (linha 3 da família de 17 testes).

Duas coisas, nesta ordem:

  PARTE A. Recalcula, a partir do CORPUS e não do jurimetria.json, tudo o que foi
  afirmado sobre o bloco de votação, e confronta com o que está gravado. As
  contas centrais (qui-quadrado, Monte Carlo, Wilson) são reimplementadas aqui,
  com semente DIFERENTE da do pipeline, para que a conferência seja de fato
  independente.

  PARTE B. Audita a própria classificação da votação, acórdão a acórdão. A regra
  de extração aceita o marcador em qualquer ponto do dispositivo mais os últimos
  4.000 caracteres do texto. Esta auditoria exige que o marcador esteja ancorado
  na fórmula do próprio tribunal ("acordam ... por unanimidade") e sem marcador
  de citação por perto.

Uso:   python codigo/06_conferir_votacao.py
Saída: resultados/auditoria_votacao.json e relatório no terminal.
"""
from __future__ import annotations
import json, re, math, collections
from pathlib import Path
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "resultados/auditoria_votacao.json"
Z = 1.959963984540054
ACOLHE = {"provido", "parcial"}
FORA = {"nao_conhecido", "indeterminado"}

# As mesmas expressões que jurimetria.py usa em _RX_VOTACAO.
RX = {
    "unanimidade": re.compile(r"(?:por|[àa])\s+unanimidade|unanimemente|un[âa]nime", re.I),
    "maioria": re.compile(r"por\s+maioria|maioria\s+de\s+votos", re.I),
    "voto_vencido": re.compile(r"vencid[oa]s?\s+(?:o|a|os|as)\b|voto\s+vencido|"
                               r"com\s+ressalva\s+de\s+entendimento", re.I),
}
ACORDA = re.compile(r"acorda[m]?\b", re.I)
CITACAO = re.compile(
    r"\bREsp\b|AREsp|AgInt|\(TJ|TJ-[A-Z]{2}|TJSC|TJDF|TJMG|TJRS|TJSP|STJ\s*-|STF\s*-|"
    r"Relator\(a\)|[ÓO]rg[ãa]o Julgador:|Data de Julgamento:|C[âa]mara C[íi]vel|"
    r"Turma C[íi]vel|Corte Especial|stj\.jus\.br|Art\.\s*\d|artigo\s+\d", re.I)


def wilson(k, n):
    if n <= 0:
        return (float("nan"), float("nan"))
    p, d = k / n, 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    m = (Z / d) * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    return (max(0.0, c - m), min(1.0, c + m))


def x2(y, n, p0):
    y, n = np.asarray(y, float), np.asarray(n, float)
    e1, e0 = n * p0, n * (1 - p0)
    return float((((y - e1) ** 2 / e1) + (((n - y) - e0) ** 2 / e0)).sum())


def mc(y, n, n_sim=20_000, seed=2026):
    y, n = np.asarray(y, float), np.asarray(n, float)
    p0 = y.sum() / n.sum()
    obs = x2(y, n, p0)
    rng = np.random.default_rng(seed)
    sim = rng.binomial(n.astype(int), p0, size=(n_sim, len(n))).astype(float)
    e1, e0 = n * p0, n * (1 - p0)
    xs = (((sim - e1) ** 2 / e1) + (((n - sim) - e0) ** 2 / e0)).sum(axis=1)
    quantos = int((xs >= obs).sum())
    return obs, (1 + quantos) / (1 + n_sim), float(p0), quantos


def fonte(a: dict) -> str:
    """A MESMA região que jurimetria.extrair_colegiado inspeciona."""
    return re.sub(r"\s+", " ", f"{a.get('dispositivo') or ''}\n{(a.get('texto') or '')[-4000:]}")


def votacao(a: dict) -> str:
    return (a.get("colegiado") or {}).get("votacao") or ""


def main():
    corpus = json.loads((RAIZ / "dados/processados/corpus_quebra_societaria.json")
                        .read_text(encoding="utf-8"))
    A = [a for a in corpus["acordaos"]
         if (a.get("pertinencia") or {}).get("camada") == "nucleo"
         and not a.get("duplicata_de")]
    assert len(A) == 422, len(A)
    juri = json.loads((RAIZ / "resultados/jurimetria.json").read_text(encoding="utf-8"))
    rel = {"gerado_em": "2026-08-28", "n_corpus": len(A)}

    print("=" * 78)
    print("PARTE A — os números do bloco de votação, recalculados do corpus")
    print("=" * 78)

    cont = collections.Counter(votacao(a) for a in A)
    ident = sum(v for k, v in cont.items() if k)
    print(f"\ncampo votacao nos {len(A)}: " +
          ", ".join(f"{k or '(vazio)'}={v}" for k, v in cont.most_common()))
    print(f"identificados: {ident}   cobertura = {ident/len(A):.4f}")

    M = [a for a in A if a.get("desfecho") not in FORA]
    tab = collections.defaultdict(lambda: [0, 0])
    for a in M:
        g = tab[votacao(a)]
        g[1] += 1
        g[0] += int(a.get("desfecho") in ACOLHE)
    print(f"\ncom mérito: {len(M)}")
    for k in sorted(tab, key=lambda x: -tab[x][1]):
        kk, nn = tab[k]
        lo, hi = wilson(kk, nn)
        print(f"  {k or '(não identificada)':22s} n={nn:4d} k={kk:4d} "
              f"taxa={kk/nn:.4f} IC=[{lo:.4f}; {hi:.4f}]")

    grupos = {k: v for k, v in tab.items() if v[1] >= 3}
    obs, p, p0, quantos = mc([grupos[k][0] for k in grupos],
                             [grupos[k][1] for k in grupos])
    print(f"\nteste com {len(grupos)} grupos (n >= 3): p0={p0:.5f}  X2={obs:.4f}")
    print(f"  Monte Carlo semente 2026: p={p:.5f} ({quantos}/20.000)")
    contrib = {}
    for k, (kk, nn) in grupos.items():
        e1, e0 = nn * p0, nn * (1 - p0)
        contrib[k or "(não identificada)"] = (kk - e1) ** 2 / e1 + ((nn - kk) - e0) ** 2 / e0
    for k, c in sorted(contrib.items(), key=lambda x: -x[1]):
        print(f"    {k:22s} contribui {c:6.4f} = {100*c/obs:5.1f}% do X2")

    het = juri["por_grupo"]["votacao_heterogeneidade"]
    un = juri["unanimidade"]
    nao_un = sum(1 for a in A if votacao(a) in ("maioria", "voto_vencido"))
    conf = [
        ("X2", round(obs, 4), round(het["X2"], 4)),
        ("p0", round(p0, 5), round(het["p0"], 5)),
        ("n de grupos", len(grupos), het["graus_liberdade_nominal"] + 1),
        ("cobertura", round(ident / len(A), 4), un["cobertura_votacao"]),
        ("prop. não unânime", round(nao_un / len(A), 4), un["proporcao_nao_unanime"]),
    ]
    print("\nconfronto com jurimetria.json:")
    for nome, meu, grav in conf:
        print(f"  {'CONFERE' if str(meu)==str(grav) else 'DIVERGE':8s} {nome:20s} "
              f"recalculado={meu}  gravado={grav}")
    print(f"  (o p difere por ser outra semente: {p:.4f} contra {het['p_valor']:.4f}; "
          f"o erro de simulação com 20.000 réplicas é da ordem de 0,002)")
    print(f"\nproporção de não unânimes: {nao_un}/{len(A)} = {nao_un/len(A):.4f} "
          f"sobre o corpus, e {nao_un}/{ident} = {nao_un/ident:.4f} sobre os identificados")

    rel["parte_a"] = {
        "cobertura": round(ident / len(A), 4),
        "X2": round(obs, 4), "p0": round(p0, 5),
        "p_mc_semente_2026": round(p, 5),
        "p_mc_gravado_semente_42": het["p_valor"],
        "contribuicao_por_grupo": {k: round(v, 4) for k, v in contrib.items()},
        "tabela": {k or "(não identificada)": {"n": v[1], "k": v[0]} for k, v in tab.items()},
        "nao_unanimes": nao_un,
        "prop_sobre_corpus": round(nao_un / len(A), 4),
        "prop_sobre_identificados": round(nao_un / ident, 4),
    }

    print()
    print("=" * 78)
    print("PARTE B — a classificação da votação é confiável?")
    print("=" * 78)
    print("\nregra da auditoria: o marcador só vale se estiver até 320 caracteres")
    print("depois de um 'acordam' e sem marcador de citação na vizinhança imediata\n")

    audit = collections.defaultdict(lambda: {"ok": 0, "falha": 0, "casos": []})
    for a in A:
        v = votacao(a)
        if not v:
            continue
        f = fonte(a)
        ancoras = [m.end() for m in ACORDA.finditer(f)]
        legit, trecho = False, ""
        for m in RX[v].finditer(f):
            perto = any(0 <= m.start() - p <= 320 for p in ancoras)
            viz = f[max(0, m.start() - 120): m.end() + 120]
            if perto and not CITACAO.search(viz):
                legit = True
                break
            if not trecho:
                trecho = f[max(0, m.start() - 130): m.end() + 130]
        audit[v]["ok" if legit else "falha"] += 1
        if not legit:
            audit[v]["casos"].append({"processo": a["numero_processo"],
                                      "classe": a["classe"], "trecho": trecho})

    for v in ("unanimidade", "maioria", "voto_vencido"):
        d = audit[v]
        tot = d["ok"] + d["falha"]
        if tot:
            print(f"  {v:14s} {d['ok']:3d} de {tot:3d} sobrevivem "
                  f"({d['falha']} sem âncora)")
    ok_total = sum(d["ok"] for d in audit.values())
    nao_un_ok = audit["maioria"]["ok"] + audit["voto_vencido"]["ok"]
    print(f"\n  TOTAL: {ok_total} de {ident} sobrevivem, "
          f"cobertura real de {ok_total/len(A):.1%} dos {len(A)}")
    print(f"  Decisões NÃO UNÂNIMES que sobrevivem: {nao_un_ok}")

    print("\n  Os casos que falham em 'voto_vencido' e 'maioria', para leitura:")
    for v in ("voto_vencido", "maioria"):
        for c in audit[v]["casos"]:
            print(f"    [{v}] {c['processo']}")
            print(f"        ...{c['trecho'][:210]}...")

    rel["parte_b"] = {v: {"ok": d["ok"], "falha": d["falha"],
                          "casos_que_falham": d["casos"]}
                      for v, d in audit.items()}
    rel["parte_b"]["total_sobrevive"] = ok_total
    rel["parte_b"]["nao_unanimes_que_sobrevivem"] = nao_un_ok
    SAIDA.write_text(json.dumps(rel, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\ngravado: {SAIDA}")


if __name__ == "__main__":
    main()
