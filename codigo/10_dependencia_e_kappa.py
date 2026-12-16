"""
10_dependencia_e_kappa.py

Reproduz, a partir do corpus curado, os números da Seção 6.4.3 (dependência
entre acórdãos do mesmo processo) e da Seção 6.1.3 (kappa regra × ementa),
que não tinham script próprio no pacote:

  - efeito de desenho por bootstrap no nível do processo (4.000 réplicas);
  - IC de Wilson × IC por bootstrap de processo, por classe (Tabela 11);
  - teste de permutação por blocos de processos de mesmo tamanho (20.000);
  - seleção aleatória de um acórdão por processo (500 réplicas);
  - kappa de Cohen entre o desfecho do dispositivo e o declarado na ementa,
    com IC por bootstrap (2.000 réplicas).

Usa exatamente o mesmo carregamento, camada e remoção de duplicatas da etapa
de jurimetria (02_analisar.py), para que os denominadores coincidam com os de
resultados/jurimetria.json. Semente: jurimetria.SEED (42).

Uso:  python 10_dependencia_e_kappa.py [--camadas nucleo]
Saída: resultados/dependencia_e_kappa.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy import stats

import jurimetria as J

CLASSES = ["Conflito de competência cível", "Apelação Cível", "Agravo de Instrumento",
           "Agravo Interno Cível", "Embargos de Declaração Cível"]


def _carregar_analisar():
    caminho = Path(__file__).with_name("02_analisar.py")
    spec = importlib.util.spec_from_file_location("analisar", caminho)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _x2(k: np.ndarray, n: np.ndarray) -> float:
    p0 = k.sum() / n.sum()
    e1, e0 = n * p0, n * (1 - p0)
    return float((((k - e1) ** 2) / e1 + (((n - k) - e0) ** 2) / e0).sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camadas", nargs="+", default=["nucleo"])
    ap.add_argument("--manter-duplicatas", action="store_true",
                    help="mantém as 4 duplicatas exatas (426 registros). Foi a base "
                         "usada no texto para a Tabela 11, o efeito de desenho, a "
                         "permutação e o kappa da Seção 6.1.3.")
    args = ap.parse_args()

    A = _carregar_analisar()
    regs, _ = J.carregar_corpus(J.CORPUS_CURADO, camadas=args.camadas)
    df = A._montar_df(regs)
    if not args.manter_duplicatas:
        df = df[~df["duplicata"]].copy()
    n_analisado = len(df)

    base = df[df["acolhido"].notna()].copy()
    base["acolhido"] = base["acolhido"].astype(float)
    n_validos = len(base)

    # classes recursais (a hipótese é sobre devolutividade)
    cl = base[base["classe"].isin(CLASSES)].copy()
    rotulos = sorted(cl["classe"].unique(), key=CLASSES.index)
    cod = cl["classe"].map({c: i for i, c in enumerate(rotulos)}).to_numpy()
    y = cl["acolhido"].to_numpy()
    proc = cl["numero_processo"].astype(str).to_numpy()
    uniq, inv = np.unique(proc, return_inverse=True)
    tam = np.bincount(inv)
    G = len(rotulos)

    def contagens(yy, cc):
        k = np.bincount(cc, weights=yy, minlength=G)
        n = np.bincount(cc, minlength=G).astype(float)
        return k, n

    k_obs, n_obs = contagens(y, cod)
    x2_obs = _x2(k_obs, n_obs)

    rng = np.random.default_rng(J.SEED)

    # ---- bootstrap no nível do processo -------------------------------------
    membros = [np.where(inv == g)[0] for g in range(len(uniq))]
    B = 4000
    taxa_global_b = np.empty(B)
    taxa_classe_b = np.full((B, G), np.nan)
    for b in range(B):
        sel = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([membros[s] for s in sel])
        taxa_global_b[b] = y[idx].mean()
        kk, nn = contagens(y[idx], cod[idx])
        with np.errstate(invalid="ignore", divide="ignore"):
            taxa_classe_b[b] = kk / nn
    p_hat = y.mean()
    ep_indep = float(np.sqrt(p_hat * (1 - p_hat) / len(y)))
    ep_agrup = float(taxa_global_b.std(ddof=1))
    deff = (ep_agrup / ep_indep) ** 2

    tabela = []
    for g, rot in enumerate(rotulos):
        k, n = int(k_obs[g]), int(n_obs[g])
        lo, hi = J.ic_wilson(k, n)
        blo, bhi = np.nanpercentile(taxa_classe_b[:, g], [2.5, 97.5])
        tabela.append({"classe": rot, "k": k, "n": n, "taxa": k / n,
                       "ic_wilson": [lo, hi], "ic_bootstrap": [float(blo), float(bhi)],
                       "razao_larguras": float((bhi - blo) / (hi - lo))})

    # ---- permutação por blocos de processos de mesmo tamanho ----------------
    blocos_por_tam = {}
    for g, t in enumerate(tam):
        blocos_por_tam.setdefault(int(t), []).append(g)
    R = 20000
    maiores = 0
    for _ in range(R):
        yp = np.empty_like(y)
        for t, procs in blocos_por_tam.items():
            destino = rng.permutation(procs)
            for origem, dest in zip(procs, destino):
                yp[membros[dest]] = y[membros[origem]]
        kk, nn = contagens(yp, cod)
        maiores += _x2(kk, nn) >= x2_obs - 1e-12
    p_perm = (1 + maiores) / (1 + R)

    # ---- um acórdão por processo, ao acaso ----------------------------------
    ps = []
    for _ in range(500):
        idx = np.array([rng.choice(m) for m in membros])
        kk, nn = contagens(y[idx], cod[idx])
        ok = nn > 0
        ps.append(stats.chi2.sf(_x2(kk[ok], nn[ok]), ok.sum() - 1))
    ps = np.array(ps)

    # ---- kappa: desfecho do dispositivo × declarado na ementa ---------------
    ids = set(df["id"])
    # só os acórdãos em que a ementa declara o resultado (coerencia_desfecho
    # 'ok' ou 'divergente'); 'sem_declaracao' fica fora, como na Seção 6.1.3.
    pares = [(r.get("desfecho"), r.get("desfecho_declarado_na_ementa"))
             for r in regs if r["id"] in ids
             and r.get("coerencia_desfecho") in ("ok", "divergente")]
    a = [p[0] for p in pares]
    b = [p[1] for p in pares]
    kap = J.kappa_cohen(a, b) if pares else {}
    conc = float(np.mean([x == z for x, z in pares])) if pares else float("nan")
    # Mesma medida sobre a camada antes da remoção das 4 duplicatas (426),
    # que é o denominador usado no texto da Seção 6.1.3 (325 acórdãos).
    pares_426 = [(r.get("desfecho"), r.get("desfecho_declarado_na_ementa"))
                 for r in regs if r.get("coerencia_desfecho") in ("ok", "divergente")]
    kap_426 = J.kappa_cohen([p[0] for p in pares_426], [p[1] for p in pares_426])
    conc_426 = float(np.mean([x == z for x, z in pares_426]))

    out = {
        "n_analisado": n_analisado, "n_validos": n_validos,
        "classes": {"n": int(n_obs.sum()), "k": int(k_obs.sum()), "X2": x2_obs},
        "processos": {"n_processos": int(len(uniq)), "tamanho_medio": float(tam.mean()),
                      "distribuicao_tamanhos": {int(t): int((tam == t).sum()) for t in np.unique(tam)}},
        "efeito_de_desenho": {"ep_independencia": ep_indep, "ep_agrupado": ep_agrup,
                              "deff": deff, "n_efetivo": float(len(y) / deff), "n_boot": B},
        "por_classe": tabela,
        "permutacao_blocos": {"X2_observado": x2_obs, "p_valor": p_perm, "n_perm": R},
        "um_por_processo": {"n_rep": 500, "p_mediano": float(np.median(ps)),
                            "prop_p_menor_005": float((ps < 0.05).mean())},
        "kappa_regra_ementa": {"n": len(pares), "concordancia": conc, **kap},
        "kappa_regra_ementa_com_duplicatas": {"n": len(pares_426), "concordancia": conc_426, **kap_426},
        "semente": J.SEED,
    }
    out["base"] = "426 (com duplicatas)" if args.manter_duplicatas else "422 (sem duplicatas)"
    sufixo = "_com_duplicatas" if args.manter_duplicatas else ""
    destino = J.DIR_RESULTADOS / f"dependencia_e_kappa{sufixo}.json"
    destino.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
