#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Checagem de sanidade da etapa 2 (extração de Toulmin por LLM).

Roda sobre `resultados/teses_extraidas.json` e responde três perguntas, nesta
ordem de importância:

  1. O modelo respondeu no formato pedido? (validade, campos inválidos)
  2. O que ele escreveu está NO ACÓRDÃO? (ancoragem por 5-gramas)
  3. O que ele extraiu bate com o que a REGRA determinística já dizia?
     (desfecho, papel do acórdão, critério de haveres)

A terceira é a mais valiosa e é a que justifica a etapa no texto: são três
leituras independentes do mesmo documento (regex sobre o dispositivo, ementa
declarada e LLM), e a concordância entre elas é número reportável.

Uso:
    python checar_teses.py                # relatório no terminal
    python checar_teses.py --amostra 5    # mostra 5 extrações por extenso
    python checar_teses.py --csv saida.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import jurimetria as J

CAMPOS_TOULMIN = ["alegacao", "dados", "garantia", "respaldo",
                  "qualificador", "refutacao"]

#: A variável dependente do trabalho é BINÁRIA: acolhido = provido ou parcial.
#: (Confere: 84 providos + 59 parciais = 143 acolhidos, que é a taxa de 37,2%.)
#: Medir concordância na escala de cinco categorias pune o modelo por distinguir
#: provido de parcial, distinção que o trabalho não usa — e que é justamente a
#: fronteira em que a própria regra determinística já teve defeito documentado.
ACOLHE = {"provido", "parcial"}
FORA_DO_DENOMINADOR = {"nao_conhecido", "indeterminado"}

VERDE, AMARELO, VERMELHO, FIM = "\033[92m", "\033[93m", "\033[91m", "\033[0m"


def cor(valor: float, bom: float, ruim: float) -> str:
    if valor >= bom:
        return f"{VERDE}{valor:5.1f}%{FIM}"
    if valor >= ruim:
        return f"{AMARELO}{valor:5.1f}%{FIM}"
    return f"{VERMELHO}{valor:5.1f}%{FIM}"


def pct(n: int, d: int) -> float:
    return 100.0 * n / d if d else 0.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--amostra", type=int, default=3,
                    help="quantas extrações mostrar por extenso (0 = nenhuma)")
    ap.add_argument("--csv", type=str, nargs="?", const="AUTO", default="",
                    help="grava um CSV com uma linha por acórdão. Sem valor, "
                         "grava em resultados/sanidade_teses.csv")
    args = ap.parse_args()

    arq = J.TESES_EXTRAIDAS
    if not Path(arq).exists():
        print(f"{VERMELHO}Não encontrei {arq}.{FIM}")
        print("Rode antes:  python 02_analisar.py --etapa teses --provedor ollama --limite 20")
        return 1

    dados = json.loads(Path(arq).read_text(encoding="utf-8"))
    teses = dados.get("teses", [])
    meta = dados.get("metadados", {})

    corpus = {r["id"]: r for r in J.carregar_corpus(J.CORPUS_CURADO,
                                                    camadas=["nucleo"])[0]}

    n = len(teses)
    validos = [t for t in teses if t.get("valido")]
    print()
    print("=" * 72)
    print("  CHECAGEM DE SANIDADE — extração de Toulmin")
    print("=" * 72)
    print(f"  modelo      : {meta.get('modelo')}  ({meta.get('provedor')})")
    print(f"  temperatura : {meta.get('temperatura')}")
    print(f"  prompt      : sha256 {meta.get('prompt_sha256')}")
    print(f"  gerado em   : {meta.get('gerado_em')}")
    print(f"  alvo/feitos : {meta.get('n_alvo')} / {n}")
    print()

    # ---------------------------------------------------------------- 1. formato
    print("-" * 72)
    print("  1. FORMATO — o modelo respondeu como foi pedido?")
    print("-" * 72)
    print(f"  respostas válidas          {cor(pct(len(validos), n), 90, 75)}"
          f"   ({len(validos)}/{n})")
    erros = Counter(t.get("erro") for t in teses if not t.get("valido"))
    for e, c in erros.most_common():
        print(f"     └ {e or 'sem_erro_declarado'}: {c}")
    invalidos = Counter()
    for t in validos:
        for c in t.get("campos_invalidos") or []:
            invalidos[c] += 1
    if invalidos:
        print("  campos marcados como inválidos:")
        for c, q in invalidos.most_common(8):
            print(f"     └ {c}: {q}  ({pct(q, len(validos)):.0f}% dos válidos)")
    else:
        print("  nenhum campo marcado como inválido")
    print()

    # ------------------------------------------------------------- 2. cobertura
    print("-" * 72)
    print("  2. COBERTURA — os seis elementos foram preenchidos?")
    print("-" * 72)
    preench = Counter()
    cobs = []
    for t in validos:
        c = 0
        for campo in CAMPOS_TOULMIN:
            v = (t.get(campo) or "").strip()
            if len(v.split()) >= 3:
                preench[campo] += 1
                c += 1
        cobs.append(c / len(CAMPOS_TOULMIN))
    for campo in CAMPOS_TOULMIN:
        q = preench[campo]
        print(f"  {campo:<14} {cor(pct(q, len(validos)), 85, 60)}   ({q}/{len(validos)})")
    media = 100 * sum(cobs) / len(cobs) if cobs else 0
    print(f"  {'MÉDIA':<14} {cor(media, 85, 60)}")
    print()

    # ------------------------------------------------------------- 3. ancoragem
    print("-" * 72)
    print("  3. ANCORAGEM — o trecho citado existe no acórdão?")
    print("-" * 72)
    lit = [t for t in validos if (t.get("grounding") or {}).get("literal")]
    sobrep = [(t.get("grounding") or {}).get("sobreposicao", 0.0) for t in validos]
    sobrep_ok = [s for s in sobrep if s]
    print(f"  citação literal            {cor(pct(len(lit), len(validos)), 80, 60)}"
          f"   ({len(lit)}/{len(validos)})")
    if sobrep_ok:
        sobrep_ok.sort()
        print(f"  sobreposição mediana       {sobrep_ok[len(sobrep_ok)//2]:.3f}")
        print(f"  sobreposição mínima        {sobrep_ok[0]:.3f}")
    motivos = Counter((t.get("grounding") or {}).get("motivo") for t in validos)
    for m, q in motivos.most_common():
        print(f"     └ {m}: {q}")
    print()

    # ------------------------------------ 4. concordância com a regra (o que importa)
    print("-" * 72)
    print("  4. CONCORDÂNCIA COM A REGRA DETERMINÍSTICA")
    print("     (é isto que vira número no Capítulo 6)")
    print("-" * 72)
    par = [(t, corpus.get(t["id"])) for t in validos if corpus.get(t["id"])]

    # --- 4a. A MEDIDA QUE IMPORTA: a variável binária do trabalho -------------
    bin_pares = []
    for t, r in par:
        a, b = r.get("desfecho"), t.get("desfecho_llm")
        if a in FORA_DO_DENOMINADOR or b in FORA_DO_DENOMINADOR:
            continue
        if not (r.get("dispositivo") or "").strip():
            continue          # sem dispositivo o modelo não teve o que ler
        bin_pares.append((a in ACOLHE, b in ACOLHE, a, b, t.get("numero_processo")))
    ok_bin = [1 for x, y, *_ in bin_pares if x == y]
    taxa_bin = pct(len(ok_bin), len(bin_pares))
    print(f"  acolhido sim/não           {cor(taxa_bin, 75, 60)}"
          f"   ({len(ok_bin)}/{len(bin_pares)})")
    print("     (provido+parcial contra o resto; só onde há dispositivo)")
    for x, y, a, b, proc in bin_pares:
        if x != y:
            print(f"     └ {proc}  regra={a:<14} llm={b}")

    # --- 4b. inclusão no denominador ----------------------------------------
    inc = [((r.get("desfecho") not in FORA_DO_DENOMINADOR),
            (t.get("desfecho_llm") not in FORA_DO_DENOMINADOR))
           for t, r in par]
    ok_inc = [1 for x, y in inc if x == y]
    taxa_inc = pct(len(ok_inc), len(inc))
    print(f"  entra no denominador?      {cor(taxa_inc, 80, 65)}"
          f"   ({len(ok_inc)}/{len(inc)})")

    # --- 4c. escala de 5 categorias: diagnóstico, sem piso -------------------
    comp = [(t.get("desfecho_llm"), r.get("desfecho")) for t, r in par
            if t.get("desfecho_llm") and r.get("desfecho")]
    iguais = [1 for a, b in comp if a == b]
    print(f"  escala de 5 categorias     {pct(len(iguais), len(comp)):5.1f}%"
          f"   ({len(iguais)}/{len(comp)})   [diagnóstico, sem piso]")
    disc = Counter((b, a) for a, b in comp if a != b)
    for (regra, llm), q in disc.most_common(6):
        marca = "  (mesma classe binária)" if (regra in ACOLHE) == (llm in ACOLHE) else ""
        print(f"     └ regra={regra:<14} llm={llm:<14} {q}{marca}")

    papel = [t for t in validos if t.get("papel_confere_com_regra") is not None]
    ok_papel = [t for t in papel if t.get("papel_confere_com_regra")]
    if papel:
        print(f"  papel do acórdão × regra   {pct(len(ok_papel), len(papel)):5.1f}%"
              f"   ({len(ok_papel)}/{len(papel)})   [diagnóstico, sem piso]")

    crit = [t for t in validos if t.get("criterio_confere_com_regex") is not None]
    ok_crit = [t for t in crit if t.get("criterio_confere_com_regex")]
    if crit:
        print(f"  critério haveres × regex   {pct(len(ok_crit), len(crit)):5.1f}%"
              f"   ({len(ok_crit)}/{len(crit)})   [diagnóstico, sem piso]")
    print()

    # ---------------------------------------------------------------- veredicto
    print("=" * 72)
    problemas = []
    if pct(len(validos), n) < 85:
        problemas.append("taxa de resposta válida abaixo de 85%")
    if media < 70:
        problemas.append("cobertura média dos elementos abaixo de 70%")
    if pct(len(lit), len(validos)) < 60:
        problemas.append("ancoragem literal abaixo de 60% — o modelo está parafraseando")
    if bin_pares and taxa_bin < 75:
        problemas.append("concordância na variável binária abaixo de 75% — "
                         "o modelo não está lendo o dispositivo")
    if inc and taxa_inc < 65:
        problemas.append("concordância sobre inclusão no denominador abaixo de 65%")
    if problemas:
        print(f"  {VERMELHO}NÃO SOLTE NOS 422 AINDA.{FIM}")
        for p in problemas:
            print(f"    · {p}")
        print()
        print("  Antes de rodar tudo, tente nesta ordem:")
        print("    1. modelo maior  (--modelo qwen2.5:14b-instruct, se couber na VRAM)")
        print("    2. contexto maior (--num-ctx 12288)")
        print("    3. se persistir, o prompt precisa de ajuste — não o modelo")
    else:
        alvo = meta.get("n_alvo") or 0
        if alvo and n >= alvo:
            print(f"  {VERDE}EXTRAÇÃO COMPLETA E APROVADA.{FIM}")
            print(f"  {n} de {alvo} processados. Nenhum indicador abaixo do piso.")
            print("  Próximo passo: escrever a subseção do Capítulo 6 com estes números.")
            print("  NÃO rode --etapa topicos: reagruparia por tese e mudaria")
            print("  os oito tópicos, as taxas e a calibração do qualificador.")
        else:
            print(f"  {VERDE}PODE SOLTAR NO CORPUS INTEIRO.{FIM}")
            print(f"  {n} de {alvo} processados até aqui. Rode sem --limite;")
            print("  o checkpoint aproveita os já extraídos.")
    print("=" * 72)
    print()

    # ------------------------------------------------------------------ amostra
    if args.amostra:
        print("-" * 72)
        print(f"  AMOSTRA — {args.amostra} extrações por extenso (leia de verdade)")
        print("-" * 72)
        for t in validos[:args.amostra]:
            r = corpus.get(t["id"], {})
            print(f"\n  ### {t.get('numero_processo')}  ({r.get('classe','?')})")
            print(f"  desfecho: regra={r.get('desfecho')}  llm={t.get('desfecho_llm')}")
            for campo in CAMPOS_TOULMIN:
                v = (t.get(campo) or "").strip() or "— vazio —"
                print(f"  {campo:<13}: {v[:150]}")
            g = t.get("grounding") or {}
            print(f"  trecho_base  : {(t.get('trecho_base') or '')[:150]}")
            print(f"  ancoragem    : literal={g.get('literal')} "
                  f"sobreposição={g.get('sobreposicao')}")
        print()

    # ---------------------------------------------------------------------- csv
    if args.csv:
        destino = (str(Path(J.DIR_RESULTADOS) / "sanidade_teses.csv")
                   if args.csv == "AUTO" else args.csv)
        with open(destino, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["numero_processo", "valido", "desfecho_regra", "desfecho_llm",
                        "concorda", "cobertura", "ancoragem_literal", "sobreposicao",
                        *CAMPOS_TOULMIN, "trecho_base", "campos_invalidos"])
            for t in teses:
                r = corpus.get(t["id"], {})
                g = t.get("grounding") or {}
                cob = sum(1 for c in CAMPOS_TOULMIN
                          if len((t.get(c) or "").split()) >= 3) / len(CAMPOS_TOULMIN)
                w.writerow([
                    t.get("numero_processo"), t.get("valido"),
                    r.get("desfecho"), t.get("desfecho_llm"),
                    r.get("desfecho") == t.get("desfecho_llm"),
                    f"{cob:.3f}", g.get("literal"), g.get("sobreposicao"),
                    *[(t.get(c) or "").replace("\n", " ") for c in CAMPOS_TOULMIN],
                    (t.get("trecho_base") or "").replace("\n", " ")[:400],
                    "|".join(t.get("campos_invalidos") or []),
                ])
        print(f"  CSV gravado em {destino}\n")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
