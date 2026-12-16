#!/usr/bin/env python3
"""
02_analisar.py — Extração de teses, tópicos de semelhança e jurimetria.

Substitui 03, 04, 05, 07, 08, 09, 10, 12, 13, 14, 15, 16, 17, 18, 20, 21
(dezesseis scripts, ~330 KB, com 6 cópias divergentes da binarização do
desfecho, 3 de intervalo de confiança e 3 semânticas de "dispositivo citado").

O QUE ESTE SCRIPT ENTREGA E O ANTERIOR NÃO ENTREGAVA
----------------------------------------------------
1. TÓPICOS DE SEMELHANÇA POR TESE JURÍDICA. O pipeline antigo tinha três coisas
   que pareciam agrupamento e não eram: componentes conexos por redação idêntica
   (mede copia-e-cola dentro do gabinete), rótulo herdado do termo de busca no
   e-SAJ (é rótulo de query, não classificação de mérito), e um campo
   `Tese_Juridica_Vencedora` que era escrito no CSV e que NENHUM script lia.
   Aqui a tese extraída é embutida, agrupada e nomeada, e cada tópico sai com
   taxa de acolhimento, IC, composição de julgadores e acórdãos exemplares.

2. COMPOSIÇÃO DO COLEGIADO NA ANÁLISE. O script antigo chamado
   "07_jurimetria_composicao.py" não usava órgão julgador nem votação — só
   relator e comarca. Os dois campos estavam no corpus e ficavam ociosos.

3. ANTI-VAZAMENTO POR CONSTRUÇÃO. A máscara vem de jurimetria.MASCARA_DESFECHO,
   derivada do próprio rotulador. A versão anterior mascarava "provido/improvido"
   e deixava passar "acolhido", "rejeito", "anulada", "sentença mantida" — que
   eram parte do critério de rotulagem. O F1 "mitigado" continuava vazado, e o
   ΔF1 declarado como "número canônico do texto" era calculado sobre base suja.

4. CONTROLE DE MULTIPLICIDADE. Benjamini-Hochberg em todo conjunto de p-valores.
   Não existia nenhuma correção no projeto: 8 p-valores Wald, ranking de ~10
   relatores e top-8 z-scores por gabinete eram lidos individualmente a 5%.

5. VERIFICAÇÃO DE GROUNDING. O prompt pede citação literal; aqui a citação é
   conferida contra o texto-fonte e vira métrica. Antes o mecanismo existia no
   prompt e era ignorado no código.

USO
---
  python 02_analisar.py --etapa teses        # LLM: tese, ratio, Toulmin (com cache)
  python 02_analisar.py --etapa topicos      # embeddings + clustering + nomeação
  python 02_analisar.py --etapa jurimetria   # taxas, IC, shrinkage, OR, testes
  python 02_analisar.py --etapa tudo
  python 02_analisar.py --etapa topicos --sem-llm   # 100% determinístico
"""

from __future__ import annotations

import argparse
import hashlib
import json
import html
import os
import re
import textwrap
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import jurimetria as J

log = J.logger("02_analisar")

#: `--n-sim` precisa alcançar TODOS os Monte Carlo, inclusive os chamados de
#: dentro de funções auxiliares. Sem isso a flag de reprodutibilidade valia para
#: 4 dos 5 testes.
_N_SIM_ATUAL = [20_000]

CACHE_LLM = J.DIR_RESULTADOS / "cache_llm"
ARQ_TESES = J.TESES_EXTRAIDAS
ARQ_TOPICOS = J.TOPICOS_SEMELHANCA
ARQ_JURIMETRIA = J.JURIMETRIA_JSON
ARQ_EMBEDDINGS = J.DIR_RESULTADOS / "embeddings_teses.npz"

MODELO_LLM = os.getenv("MODELO_LLM", "llama-3.3-70b-versatile")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
TEMPERATURA = 0.0          # tudo que alimenta número fica em 0.0
PAUSA_API = 2.1

MODELO_EMB = os.getenv("MODELO_EMB", "rufimelo/Legal-BERTimbau-sts-base")


# ===========================================================================
# 1. CLIENTE LLM ÚNICO, COM CACHE POR HASH DE PROMPT
# ===========================================================================

class ClienteLLM:
    """
    Cliente único para Groq e Ollama.

    Cache em disco por SHA-256 de (provedor, modelo, temperatura, prompt).
    A versão anterior tinha três clientes, dois parsers de JSON e cache por ID
    de acórdão — trocar o prompt ou o modelo não invalidava nada, e o checkpoint
    virava mistura silenciosa de versões.

    `num_ctx` é enviado EXPLICITAMENTE ao Ollama. Sem isso o servidor aplica o
    default histórico de 2048 tokens e descarta o excedente do prompt em
    silêncio — o modelo segue respondendo em tom assertivo com contexto amputado.
    """

    def __init__(self, provedor: str = "groq", modelo: str = MODELO_LLM,
                 temperatura: float = TEMPERATURA, num_ctx: int = 8192):
        self.provedor = provedor
        self.modelo = modelo
        self.temperatura = temperatura
        self.num_ctx = num_ctx
        self.chave = os.getenv("GROQ_API_KEY", "").strip()
        CACHE_LLM.mkdir(parents=True, exist_ok=True)
        self.stats = Counter()
        if provedor == "groq" and not self.chave:
            raise RuntimeError(
                "GROQ_API_KEY ausente. Defina no ambiente ou em codigo/.env, "
                "ou rode com --provedor ollama, ou com --sem-llm."
            )

    def _caminho_cache(self, prompt: str) -> Path:
        h = hashlib.sha256(
            f"{self.provedor}|{self.modelo}|{self.temperatura}|{prompt}".encode()
        ).hexdigest()
        return CACHE_LLM / f"{h}.json"

    def chamar(self, prompt: str, max_tokens: int = 1200,
               json_estrito: bool = True, tentativas: int = 4) -> tuple[str, str]:
        """
        Devolve (conteudo, origem). `origem` ∈ {cache, api, erro_api}.

        Distinguir erro_api de resposta inválida é essencial: no pipeline antigo
        um 429 persistente gravava "invalido" para sempre no checkpoint e nunca
        era reprocessado, contaminando a taxa de respostas válidas reportada no
        capítulo de concordância.
        """
        cache = self._caminho_cache(prompt)
        if cache.exists():
            self.stats["cache"] += 1
            return json.loads(cache.read_text(encoding="utf-8"))["conteudo"], "cache"

        import requests
        for t in range(tentativas):
            try:
                if self.provedor == "groq":
                    corpo: dict[str, Any] = {
                        "model": self.modelo,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": self.temperatura,
                        "max_tokens": max_tokens,
                    }
                    if json_estrito:
                        corpo["response_format"] = {"type": "json_object"}
                    r = requests.post(
                        GROQ_URL,
                        headers={"Authorization": f"Bearer {self.chave}",
                                 "Content-Type": "application/json"},
                        json=corpo, timeout=180,
                    )
                    if r.status_code == 429:
                        espera = float(r.headers.get("retry-after", 20)) + 5 * t
                        log.warning("  429 — aguardando %.0fs", espera)
                        time.sleep(espera)
                        continue
                    r.raise_for_status()
                    dados = r.json()
                    conteudo = dados["choices"][0]["message"]["content"]
                    uso = dados.get("usage", {})
                else:
                    r = requests.post(OLLAMA_URL, json={
                        "model": self.modelo,
                        "messages": [{"role": "user", "content": prompt}],
                        "stream": False,
                        "format": "json" if json_estrito else None,
                        "options": {"temperature": self.temperatura,
                                    "num_ctx": self.num_ctx,
                                    "num_predict": max_tokens},
                    }, timeout=900)

                    # 404 no /api/chat é quase sempre modelo ausente, e o corpo
                    # da resposta diz qual. Repetir não resolve: falha rápido,
                    # com a instrução exata, em vez de queimar 4 tentativas
                    # vezes 422 acórdãos.
                    if r.status_code == 404:
                        try:
                            detalhe = r.json().get("error", r.text[:200])
                        except Exception:
                            detalhe = r.text[:200]
                        raise RuntimeError(
                            f"Ollama respondeu 404: {detalhe}\n"
                            f"    O modelo '{self.modelo}' não está instalado.\n"
                            f"    Rode:  ollama list          (ver o que existe)\n"
                            f"           ollama pull {self.modelo}\n"
                            f"    A tag precisa bater EXATAMENTE, inclusive o sufixo."
                        )
                    if r.status_code >= 400:
                        try:
                            detalhe = r.json().get("error", r.text[:300])
                        except Exception:
                            detalhe = r.text[:300]
                        log.warning("  Ollama HTTP %d: %s", r.status_code, detalhe)
                    r.raise_for_status()
                    dados = r.json()
                    conteudo = dados["message"]["content"]
                    uso = {"total_tokens": dados.get("eval_count", 0)}

                # NÃO cacheia resposta que não é JSON quando se pediu JSON: a
                # versão anterior gravava antes de qualquer validação, e o
                # checkpoint reprocessava para sempre lendo o mesmo lixo do
                # cache. --recomecar não limpava o cache.
                if json_estrito and extrair_json(conteudo) is None:
                    log.warning("  resposta não-JSON descartada (não cacheada)")
                    self.stats["json_invalido"] += 1
                    time.sleep(2)
                    continue
                cache.write_text(json.dumps({
                    "conteudo": conteudo, "modelo": self.modelo,
                    "provedor": self.provedor, "temperatura": self.temperatura,
                    "uso": uso, "prompt_sha256": self._caminho_cache(prompt).stem,
                    "prompt_chars": len(prompt),
                    "em": datetime.now().isoformat(timespec="seconds"),
                }, ensure_ascii=False), encoding="utf-8")
                self.stats["api"] += 1
                self.stats["tokens"] += int(uso.get("total_tokens", 0) or 0)
                time.sleep(PAUSA_API)
                return conteudo, "api"
            except RuntimeError:
                # Erro de configuração (modelo ausente, chave inválida): repetir
                # não resolve e o usuário precisa ver a mensagem inteira.
                raise
            except Exception as e:
                if "Connection refused" in str(e) or "Max retries" in str(e):
                    raise RuntimeError(
                        f"Não consegui falar com o Ollama em {OLLAMA_URL}.\n"
                        f"    Verifique se o servidor está no ar:\n"
                        f"           ollama list\n"
                        f"           curl http://localhost:11434/api/tags\n"
                        f"    Se estiver em outra porta ou máquina, defina OLLAMA_URL."
                    ) from e
                log.warning("  tentativa %d/%d falhou: %s", t + 1, tentativas, e)
                time.sleep(5 * (t + 1))
        self.stats["erro_api"] += 1
        return "", "erro_api"


def extrair_json(bruto: str) -> dict | None:
    """Parser tolerante a cercas markdown. Um só, para todo o projeto."""
    if not bruto:
        return None
    t = bruto.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.M)
    ini, fim = t.find("{"), t.rfind("}")
    if ini < 0 or fim <= ini:
        return None
    try:
        return json.loads(t[ini:fim + 1])
    except json.JSONDecodeError:
        try:
            return json.loads(re.sub(r",\s*([}\]])", r"\1", t[ini:fim + 1]))
        except json.JSONDecodeError:
            return None


# ===========================================================================
# 2. ETAPA TESES — extração estruturada com grounding verificável
# ===========================================================================

TIPOS_ACAO = [
    "Exclusão de sócio", "Dissolução parcial de sociedade",
    "Dissolução total de sociedade", "Apuração de haveres",
    "Direito de retirada", "Reconhecimento de sociedade de fato",
    "Descumprimento de acordo de sócios",
    "Desconsideração da personalidade jurídica",
    "Responsabilidade de administrador",
    "Prestação de contas / exibição de documentos", "Outros",
]
CRITERIOS_LLM = list(J.CRITERIOS_HAVERES) + ["nao_tratou"]
DEVERES_LLM = list(J.DEVERES_SOCIETARIOS)
DESFECHOS_LLM = ["provido", "parcial", "desprovido", "nao_conhecido", "indeterminado"]

#: Prompt de extração TOULMIN. O modelo central do trabalho.
#:
#: Duas coisas que este prompt faz e que a versão FIRAC não fazia:
#:
#: 1. Pede o QUALIFICADOR TAL COMO O ACÓRDÃO O ENUNCIA. Saber se o colegiado
#:    disse "é firme a jurisprudência" ou "excepcionalmente se admite" é o que
#:    permite comparar a força afirmada no precedente com a força que a peça
#:    pretende afirmar — e é insumo da calibração empírica.
#:
#: 2. Pede o PAPEL do acórdão: garantia autônoma ou respaldo. Forçá-lo sempre
#:    para respaldo descreveria mal a estrutura do argumento em apuração de
#:    haveres, onde o art. 606 do CPC não resolve a disputa e a tese do STJ é a
#:    própria garantia.
PROMPT_TESE = """Você é um jurista especializado em direito societário e em teoria da argumentação jurídica, analisando um acórdão sobre quebra do vínculo societário.

Tribunal: {tribunal_nome} ({tribunal_papel}).

Decomponha o argumento do colegiado segundo o MODELO ARGUMENTATIVO DE TOULMIN e responda APENAS com um objeto JSON válido.

{{
  "alegacao": a conclusão que o colegiado sustentou (claim), redigida como proposição aplicável a outros casos, sem nomes de partes e sem número de processo. Comece por substantivo, não por "O tribunal". Máximo 30 palavras.
  "dados": os fatos e as provas que o colegiado tomou como base (data/grounds), sem valoração. Máximo 45 palavras.
  "garantia": a regra que autoriza passar dos fatos à conclusão (warrant). Frequentemente implícita: enuncie-a mesmo que o acórdão não a formule expressamente. Máximo 35 palavras.
  "respaldo": a autoridade que valida a garantia (backing) — dispositivo legal, súmula, tema repetitivo ou precedente citado, com a formulação que o acórdão usa. Máximo 30 palavras.
  "qualificador": o grau de força COM QUE O PRÓPRIO ACÓRDÃO afirma a conclusão, citando a expressão modal que ele usa (ex.: "é firme a jurisprudência", "excepcionalmente se admite", "em regra"). "" se o acórdão não modaliza. Máximo 25 palavras.
  "refutacao": a exceção, ressalva ou condição que o próprio acórdão reconheceu como limite da conclusão (rebuttal) — inclusive a tese da parte vencida, se o acórdão a enfrentou. "" se não houver. Máximo 35 palavras.

  "papel_do_acordao": uma destas opções exatas: ["garantia_autonoma", "respaldo", "ambos"]. Use "garantia_autonoma" quando a questão decidida NÃO é resolvida pelo texto legal e a tese jurisprudencial é a própria regra de passagem (típico do critério de apuração de haveres); "respaldo" quando a decisão apenas aplica dispositivo identificável; "ambos" quando faz as duas coisas.

  "tese_vencida": o argumento rejeitado, do recorrente vencido ou do voto divergente. "" se não houver. Máximo 30 palavras.

  "tipo_acao": uma destas opções exatas: {tipos},
  "desfecho": uma destas opções exatas: {desfechos},

  "criterio_haveres": se a decisão tratou de apuração de haveres, o critério que ela ADOTOU, em uma destas opções exatas: {criterios}. Use "nao_tratou" se não decide sobre critério.
  "criterio_haveres_rejeitado": o critério que a decisão AFASTOU, mesma lista, ou "" se não afastou nenhum expressamente.
  "fundamento_do_criterio": por que a decisão escolheu esse critério — é o núcleo da controvérsia do art. 606 do CPC. Máximo 40 palavras. "" se não tratou.

  "deveres_violados": lista dos deveres societários que a decisão reconheceu violados, apenas entre estas opções: {deveres}. Lista vazia se nenhum foi reconhecido.

  "trecho_base": uma citação LITERAL e CONTÍNUA de 12 a 30 palavras, copiada exatamente do acórdão, que sustenta a "garantia" e a "alegacao". Copie caractere por caractere, sem reescrever, sem corrigir e sem abreviar.
}}

Regras:
- Campo que o acórdão não permite preencher recebe "".
- Não invente dispositivo legal, súmula ou precedente que não esteja no texto.
- "desfecho" é o resultado do RECURSO, não o mérito da ação de origem.
- Distinga ratio decidendi de obiter dictum: "garantia" e "respaldo" devem conter só o que foi determinante do resultado.
- A "refutacao" é o elemento mais negligenciado e o mais útil: procure ativamente a ressalva que o acórdão reconhece, ainda que em uma única frase.

ACÓRDÃO:
{texto}
"""


def montar_texto_llm(reg: dict, orcamento: int = 9000) -> str:
    """
    Monta a entrada do LLM garantindo EMENTA e DISPOSITIVO; o voto preenche o
    resto. Truncar pelo início (como faz um `texto[:6000]` puro) descarta o
    dispositivo, que é justamente onde está a tese adotada.
    """
    ementa = (reg.get("ementa") or "")[:2200]
    disp = (reg.get("dispositivo") or "")[-2200:]
    resto = orcamento - len(ementa) - len(disp) - 120
    voto = (reg.get("voto") or reg.get("texto") or "")[:max(resto, 0)]
    partes = []
    if ementa:
        partes.append(f"[EMENTA]\n{ementa}")
    if voto:
        partes.append(f"[VOTO / FUNDAMENTAÇÃO]\n{voto}")
    if disp:
        partes.append(f"[DISPOSITIVO]\n{disp}")
    return "\n\n".join(partes)


#: A verificação de grounding vive em jurimetria.py — é usada também pelo
#: 03_peca.py para conferir a citação de cada ato de gestão alegado.
verificar_grounding = J.verificar_grounding_texto


def validar_tese(obj: dict, reg: dict) -> dict:
    """Coage tipos, valida domínios e mede grounding. Campos inválidos são
    marcados, não silenciosamente aceitos."""
    out: dict[str, Any] = {}
    invalidos = []

    tipo = str(obj.get("tipo_acao", "")).strip()
    out["tipo_acao"] = tipo if tipo in TIPOS_ACAO else "Outros"
    if tipo not in TIPOS_ACAO:
        invalidos.append("tipo_acao")

    d = J.normalizar(str(obj.get("desfecho", ""))).strip()
    mapa = {"provido": "provido", "parcial": "parcial",
            "parcialmente provido": "parcial", "negado": "desprovido",
            "desprovido": "desprovido", "improvido": "desprovido",
            "nao conhecido": "nao_conhecido", "nao_conhecido": "nao_conhecido",
            "inadmitido": "nao_conhecido", "indeterminado": "indeterminado"}
    out["desfecho_llm"] = mapa.get(d, "indeterminado")
    if d not in mapa:
        invalidos.append("desfecho")

    # Os seis elementos de Toulmin, mais os derivados. O limite é ~1,8x o pedido
    # no prompt: truncar em excesso destrói a proposição, e o objetivo do limite
    # é pegar o modelo que escreveu um parágrafo onde se pediu uma frase.
    for campo, limite in [("alegacao", 55), ("dados", 80), ("garantia", 65),
                          ("respaldo", 55), ("qualificador", 45),
                          ("refutacao", 65),
                          ("tese_vencida", 55), ("fundamento_do_criterio", 70)]:
        v = str(obj.get(campo, "") or "").strip()
        palavras = v.split()
        if len(palavras) > limite:
            v = " ".join(palavras[:limite])
            invalidos.append(f"{campo}_truncado")
        out[campo] = v

    #: RATIO DECIDENDI = garantia + respaldo. É a definição que o mapeamento de
    #: Toulmin implica: a razão de decidir é a regra de passagem mais a autoridade
    #: que a valida. E é exatamente o que o RAG precisa recuperar para funcionar
    #: como Backing na peça.
    out["ratio_decidendi"] = " ".join(
        x for x in (out.get("garantia", ""), out.get("respaldo", "")) if x).strip()

    #: tese_vencedora = a alegação. Mantido o nome porque o dossiê e as tabelas
    #: do TCC já o citam assim.
    out["tese_vencedora"] = out.get("alegacao", "")

    papel = J.normalizar(str(obj.get("papel_do_acordao", "") or "")).strip()
    out["papel_do_acordao"] = (papel if papel in
                               ("garantia_autonoma", "respaldo", "ambos")
                               else "")
    if not out["papel_do_acordao"]:
        invalidos.append("papel_do_acordao")
    #: Verificação cruzada: o papel afirmado pelo modelo contra a detecção
    #: determinística por matéria. Divergência é sinal de que o modelo inferiu.
    det_papel = J.classificar_papel_do_acordao(reg.get("texto", ""),
                                               out.get("respaldo", ""))
    out["papel_detectado_por_regra"] = det_papel["papel"]
    out["papel_materias"] = det_papel["materias"]
    out["papel_confere_com_regra"] = (
        out["papel_do_acordao"] == det_papel["papel"]
        if out["papel_do_acordao"] else None)

    # Critério de apuração de haveres: o eixo do capítulo 3.1.
    for campo in ("criterio_haveres", "criterio_haveres_rejeitado"):
        v = J.normalizar(str(obj.get(campo, "") or "")).strip().replace(" ", "_")
        if v in ("", "nao_tratou", "nenhum"):
            out[campo] = "" if campo.endswith("rejeitado") else "nao_tratou"
        elif v in CRITERIOS_LLM:
            out[campo] = v
        else:
            # Fora do domínio: cai para a detecção determinística do texto, e
            # registra a divergência em vez de aceitar rótulo inventado.
            out[campo] = ""
            invalidos.append(campo)

    #: Verificação cruzada regra × LLM sobre o critério. Se o LLM afirma um
    #: critério que o regex não encontra no texto, é sinal de alucinação — e é
    #: um número reportável no capítulo 4.2.
    det = set(J.classificar_criterio_haveres(reg.get("texto", "")))
    out["criterio_haveres_detectado_regex"] = sorted(det)
    out["criterio_confere_com_regex"] = (
        out["criterio_haveres"] in det if out["criterio_haveres"] not in ("", "nao_tratou")
        else None)

    dv = obj.get("deveres_violados") or []
    if not isinstance(dv, list):
        dv = [dv]
        invalidos.append("deveres_violados_formato")
    out["deveres_violados"] = [d for d in (str(x).strip() for x in dv) if d in DEVERES_LLM]
    if len(out["deveres_violados"]) < len([x for x in dv if str(x).strip()]):
        invalidos.append("deveres_violados_fora_do_dominio")

    # Derivado, não pedido: era lido do JSON do modelo e o prompt nunca o pedia.
    out["affectio_fundamento"] = "quebra_confianca" in out["deveres_violados"]
    out["trecho_base"] = str(obj.get("trecho_base", "") or "").strip()
    out["grounding"] = verificar_grounding(out["trecho_base"], reg.get("texto", ""))
    out["campos_invalidos"] = invalidos
    # Válido exige a espinha de Toulmin: sem alegação e sem garantia não há
    # argumento nem cotejo possível, e o registro não deve alimentar agrupamento
    # nem peça. Os seis elementos completos são registrados separadamente porque
    # a cobertura do modelo é um resultado do TCC, não um pré-requisito.
    out["toulmin_completo"] = all(out.get(c) for c in J.CAMPOS_TOULMIN)
    out["toulmin_cobertura"] = round(
        sum(1 for c in J.CAMPOS_TOULMIN if out.get(c)) / len(J.CAMPOS_TOULMIN), 3)
    out["tem_refutacao"] = bool(out.get("refutacao"))
    out["valido"] = (bool(out.get("alegacao")) and bool(out.get("garantia"))
                     and "desfecho" not in invalidos)
    return out


def etapa_teses(args) -> None:
    regs, meta = J.carregar_corpus(J.CORPUS_CURADO, camadas=args.camadas)
    log.info("Extraindo teses de %d acórdãos (camadas=%s)", len(regs), args.camadas)

    checkpoint: dict[str, dict] = {}
    if ARQ_TESES.exists() and not args.recomecar:
        checkpoint = {r["id"]: r for r in json.loads(
            ARQ_TESES.read_text(encoding="utf-8")).get("teses", [])}
        log.info("Checkpoint: %d já extraídos", len(checkpoint))

    # Reprocessa o que NÃO ficou válido. A versão anterior excluía dos pendentes
    # qualquer id já presente, inclusive os gravados como "invalido" por falha
    # transitória de rede — petrificando erro de infraestrutura como rótulo.
    pendentes = [r for r in regs if not checkpoint.get(r["id"], {}).get("valido")]
    log.info("Pendentes: %d", len(pendentes))

    # Lote de sanidade: corta a lista de pendentes ANTES de instanciar o
    # cliente, para que o checkpoint e o log reflitam o tamanho real da rodada.
    if getattr(args, "limite", 0):
        pendentes = pendentes[:args.limite]
        log.info("LIMITE ativo: processando %d nesta rodada", len(pendentes))

    cliente = ClienteLLM(provedor=args.provedor, modelo=args.modelo,
                         num_ctx=getattr(args, "num_ctx", 8192))
    for i, reg in enumerate(pendentes, 1):
        trib = J.TRIBUNAIS[J.tribunal_de(reg)]
        prompt = PROMPT_TESE.format(
            tribunal_nome=trib["nome"],
            tribunal_papel=trib["papel"],
            tipos=json.dumps(TIPOS_ACAO, ensure_ascii=False),
            desfechos=json.dumps(DESFECHOS_LLM, ensure_ascii=False),
            criterios=json.dumps(CRITERIOS_LLM, ensure_ascii=False),
            deveres=json.dumps(DEVERES_LLM, ensure_ascii=False),
            texto=montar_texto_llm(reg),
        )
        bruto, origem = cliente.chamar(prompt, max_tokens=1400)
        obj = extrair_json(bruto)
        if obj is None:
            registro = {"id": reg["id"], "numero_processo": reg["numero_processo"],
                        "valido": False,
                        "erro": "erro_api" if origem == "erro_api" else "json_invalido",
                        "modelo": cliente.modelo, "origem": origem}
        else:
            registro = {"id": reg["id"], "numero_processo": reg["numero_processo"],
                        **validar_tese(obj, reg),
                        "modelo": cliente.modelo, "origem": origem}
        checkpoint[reg["id"]] = registro

        if i % 5 == 0 or i == len(pendentes):
            J.salvar_json(ARQ_TESES, {
                "metadados": {
                    "gerado_em": datetime.now().isoformat(timespec="seconds"),
                    "modelo": cliente.modelo, "provedor": cliente.provedor,
                    "temperatura": cliente.temperatura,
                    "prompt_sha256": hashlib.sha256(PROMPT_TESE.encode()).hexdigest()[:16],
                    "n_alvo": len(regs), "n_extraidos": len(checkpoint),
                    "uso": dict(cliente.stats),
                },
                "teses": list(checkpoint.values()),
            })
            log.info("  [%d/%d] %s", i, len(pendentes), dict(cliente.stats))

    validos = [t for t in checkpoint.values() if t.get("valido")]
    literais = [t for t in validos if (t.get("grounding") or {}).get("literal")]
    log.info("TESES: %d válidas / %d (%.0f%%); citação literal em %d (%.0f%%)",
             len(validos), len(checkpoint), 100 * len(validos) / max(len(checkpoint), 1),
             len(literais), 100 * len(literais) / max(len(validos), 1))


# ===========================================================================
# 3. ETAPA TÓPICOS — agrupamento por TESE JURÍDICA
# ===========================================================================

def _embutir(textos: list[str], usar_transformer: bool = True) -> tuple[np.ndarray, str]:
    """
    Embeddings das teses, com cache VALIDADO por hash do conteúdo.

    A validação existe porque o cache anterior conferia apenas NaN, não o
    shape nem o conteúdo: se o corpus mudasse (refiltragem, correção de rótulo),
    o script devolvia embeddings de outro corpus alinhados por posição a textos
    diferentes, e a validação cruzada rodava em cima disso sem erro nenhum.
    """
    assinatura = hashlib.sha256("||".join(textos).encode()).hexdigest()[:16]
    if ARQ_EMBEDDINGS.exists():
        z = np.load(ARQ_EMBEDDINGS, allow_pickle=False)
        if str(z.get("assinatura", "")) == assinatura and z["X"].shape[0] == len(textos):
            log.info("  embeddings do cache (%s)", assinatura)
            return z["X"], str(z["metodo"])

    metodo, X = "", None
    if usar_transformer:
        try:
            from sentence_transformers import SentenceTransformer
            log.info("  carregando %s", MODELO_EMB)
            m = SentenceTransformer(MODELO_EMB)
            X = np.asarray(m.encode(textos, batch_size=16, show_progress_bar=False,
                                    normalize_embeddings=True), dtype=np.float32)
            metodo = MODELO_EMB
        except Exception as e:
            log.warning("  sentence-transformers indisponível (%s) — caindo para TF-IDF", e)

    if X is None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True,
                              max_features=20000)
        X = normalize(vec.fit_transform(textos)).toarray().astype(np.float32)
        metodo = "tfidf_1-2gram"

    np.savez_compressed(ARQ_EMBEDDINGS, X=X, assinatura=assinatura, metodo=metodo)
    return X, metodo


PROMPT_NOMEAR = """Você é um jurista especializado em direito societário. Abaixo estão teses jurídicas extraídas de acórdãos do TJCE que um algoritmo agrupou por semelhança semântica.

Produza um rótulo para o grupo e responda APENAS com JSON:

{{
  "titulo": nome jurídico do tópico, em 3 a 8 palavras, no vocabulário técnico do direito societário (ex.: "Exclusão de sócio por quebra da affectio societatis"),
  "enunciado": a proposição comum ao grupo, redigida como tese aplicável a outros casos, em 1 frase de até 35 palavras,
  "criterio_comum": o que efetivamente une as decisões deste grupo, em até 25 palavras,
  "divergencia_interna": se as teses do grupo apontam para direções diferentes, descreva a tensão em até 25 palavras; "" se são convergentes
}}

TESES DO GRUPO ({n} acórdãos):
{teses}
"""


def _termos_distintivos(textos_grupo: list[str], textos_todos: list[str],
                        top: int = 8, alpha0: float = 500.0) -> list[str]:
    """
    Log-odds-ratio com prior de Dirichlet informativo (Monroe, Colaresi & Quinn,
    2008). Serve de rótulo determinístico quando não há LLM, e de verificação do
    rótulo do LLM quando há.
    """
    tok = lambda t: re.findall(r"[a-zà-ú]{4,}", J.normalizar(t))
    cg, ct = Counter(), Counter()
    for t in textos_grupo:
        cg.update(tok(t))
    for t in textos_todos:
        ct.update(tok(t))
    soma_t, ng = sum(ct.values()) or 1, sum(cg.values()) or 1
    resto = {w: ct[w] - cg.get(w, 0) for w in ct}
    nr = sum(resto.values()) or 1
    z = {}
    for w, c in cg.items():
        if c < 2:
            continue
        aw = alpha0 * ct[w] / soma_t
        lg = np.log((c + aw) / max(ng + alpha0 - c - aw, 1e-9))
        lr = np.log((resto.get(w, 0) + aw) / max(nr + alpha0 - resto.get(w, 0) - aw, 1e-9))
        var = 1.0 / (c + aw) + 1.0 / (resto.get(w, 0) + aw)
        z[w] = (lg - lr) / np.sqrt(var)
    return [w for w, _ in sorted(z.items(), key=lambda kv: -kv[1])[:top]]


def etapa_topicos(args) -> None:
    regs, _ = J.carregar_corpus(J.CORPUS_CURADO, camadas=args.camadas)

    teses_por_id: dict[str, dict] = {}
    if args.sem_llm:
        # `--sem-llm` tem de ser DETERMINÍSTICO. A versão anterior lia o arquivo
        # de teses mesmo assim, então um teses_extraidas.json obsoleto (outro
        # modelo, outro prompt, outro corpus) era reutilizado em silêncio — a
        # mesma "mistura de versões" que o cache por hash existe para evitar.
        if ARQ_TESES.exists():
            log.warning("%s existe, mas --sem-llm foi passado: as teses NÃO serão "
                        "usadas. O agrupamento usará ementa mascarada.",
                        ARQ_TESES.name)
    elif ARQ_TESES.exists():
        for t in json.loads(ARQ_TESES.read_text(encoding="utf-8")).get("teses", []):
            if t.get("valido"):
                teses_por_id[t["id"]] = t

    #: Texto a agrupar. Com tese do LLM: tese + garantia + ratio (nível de
    #: proposição jurídica). Sem LLM: ementa MASCARADA — a máscara é obrigatória
    #: aqui, porque senão pares que terminam em "RECURSO DESPROVIDO"
    #: compartilham n-gramas e sobem no ranking de similaridade só por causa do
    #: desfecho, e o agrupamento fica circular com a variável que se quer explicar.
    itens, textos = [], []
    for r in regs:
        t = teses_por_id.get(r["id"])
        if t:
            # Agrupa pela ESTRUTURA DO ARGUMENTO: alegação + garantia + respaldo
            # + refutação. Os `dados` ficam FORA de propósito — incluir os fatos
            # faz o agrupamento reunir casos do mesmo ramo de atividade em vez de
            # casos da mesma tese. Incluir a REFUTAÇÃO é o que separa dois grupos
            # que sustentam a mesma conclusão por caminhos com limites diferentes,
            # e é justamente essa distinção que a peça usa para fazer distinguish.
            base = " ".join(filter(None, [
                t.get("alegacao", ""), t.get("garantia", ""),
                t.get("respaldo", ""), t.get("refutacao", ""),
            ]))
            fonte = "toulmin_llm"
        else:
            base = J.mascarar_desfecho(r.get("ementa") or r.get("texto", ""))[:2500]
            fonte = "ementa_mascarada"
        if len(base.split()) < 5:
            continue
        itens.append({**r, "_tese": t, "_fonte_agrupamento": fonte})
        textos.append(base)

    if len(itens) < 6:
        log.error("Apenas %d itens agrupáveis — rode --etapa teses primeiro.", len(itens))
        return

    # Taxa base do corpus, para o qualificador de cada tópico ser comparado com a
    # média — 60% num corpus que acolhe 55% não é força, é média.
    y_todos = [r["acolhido"] for r in regs
               if r.get("acolhido") is not None
               and not (isinstance(r["acolhido"], float) and np.isnan(r["acolhido"]))]
    args._taxa_base_corpus = (float(np.mean(y_todos)) if y_todos else None)
    log.info("Taxa base do corpus para calibração do qualificador: %s",
             f"{args._taxa_base_corpus:.1%}" if args._taxa_base_corpus else "n/d")
    log.info("Agrupando %d acórdãos (%s)", len(itens),
             dict(Counter(i["_fonte_agrupamento"] for i in itens)))

    # Auditoria anti-vazamento ANTES de embutir. Duas condições: (1) nenhum
    # texto que entra no cálculo contém vocabulário de desfecho — isso tem de
    # dar zero, e se não der o agrupamento é circular; (2) onde esse vocabulário
    # vive no documento original, que é o que mostra que a máscara por token e o
    # corte da zona decisória concordam. Sem esses dois números, "apliquei
    # máscara" é uma alegação sobre o código, não um resultado.
    auditoria_vaz = J.auditar_vazamento_desfecho(
        textos,
        # A condição de ZONA se mede no acórdão INTEIRO, não na ementa: é o
        # documento longo que tem cauda decisória. Passar a ementa aqui tornava a
        # condição vacuosa, porque o guard de mascarar_zona_decisoria devolve
        # textos curtos intactos.
        [(r.get("texto") or r.get("ementa", "")) for r in itens],
    )
    if not auditoria_vaz["condicao_token_ok"]:
        log.error("VAZAMENTO: %d dos %d textos de agrupamento ainda contêm "
                  "vocabulário de desfecho (índices %s). O agrupamento seria "
                  "circular com a variável explicada — corrigindo a máscara "
                  "antes de prosseguir é obrigatório.",
                  auditoria_vaz["residuo_token"], auditoria_vaz["n_textos"],
                  auditoria_vaz["indices_com_residuo"])
        # Reaplica a máscara em TODOS os textos: os campos vindos do LLM não
        # passavam por ela, e é ali que o resíduo aparece.
        textos = [J.mascarar_desfecho(t) for t in textos]
        auditoria_vaz = J.auditar_vazamento_desfecho(
            textos,
            [(r.get("ementa") or r.get("texto", "")) for r in itens],
        )
        auditoria_vaz["mascara_reaplicada"] = True
        log.info("  após reaplicar a máscara: resíduo = %d",
                 auditoria_vaz["residuo_token"])
    _cz = auditoria_vaz.get("concordancia_zona")
    log.info("Anti-vazamento: resíduo token %d/%d | vocabulário só na cauda "
             "%s/%s (concordância zona %s)",
             auditoria_vaz["residuo_token"], auditoria_vaz["n_textos"],
             auditoria_vaz.get("so_na_cauda"),
             (auditoria_vaz.get("so_na_cauda") or 0) + (auditoria_vaz.get("fora_da_cauda") or 0),
             f"{_cz:.0%}" if isinstance(_cz, float) else "n/d")

    X, metodo_emb = _embutir(textos, usar_transformer=not args.sem_transformer)

    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import silhouette_score
    from sklearn.metrics.pairwise import cosine_similarity

    S = cosine_similarity(X)
    D = np.clip(1.0 - S, 0, 2)
    np.fill_diagonal(D, 0.0)

    # O limiar é buscado em QUANTIS da distribuição real de distâncias, não em
    # valores absolutos. Distância de cosseno tem escala completamente diferente
    # entre TF-IDF esparso (tipicamente 0,85–1,00) e embeddings densos
    # normalizados (0,10–0,60): um intervalo fixo funciona num e produz zero
    # grupos no outro.
    fora_diag = D[np.triu_indices_from(D, 1)]
    candidatos = np.unique(np.quantile(fora_diag, np.arange(0.005, 0.45, 0.005)))
    log.info("  distâncias: mediana %.3f | p1 %.3f | p10 %.3f | p25 %.3f",
             float(np.median(fora_diag)), float(np.quantile(fora_diag, 0.01)),
             float(np.quantile(fora_diag, 0.10)), float(np.quantile(fora_diag, 0.25)))

    # Piso de tamanho de grupo: um agrupamento com 120 grupos de 1 acórdão tem
    # silhueta alta e é inútil para um capítulo de resultados.
    melhor = None
    for limiar in candidatos:
        mod = AgglomerativeClustering(n_clusters=None, distance_threshold=float(limiar),
                                      metric="precomputed", linkage="average")
        lab = mod.fit_predict(D)
        tam = Counter(lab)
        uteis = [c for c, n in tam.items() if n >= args.min_topico]
        cobertura = sum(tam[c] for c in uteis) / len(lab)
        if len(uteis) < 3 or cobertura < 0.55:
            continue
        try:
            sil = silhouette_score(D, lab, metric="precomputed") if len(tam) > 1 else -1
        except ValueError:
            sil = -1
        escore = sil + 0.35 * cobertura - 0.02 * abs(len(uteis) - args.topicos_alvo)
        if melhor is None or escore > melhor["escore"]:
            melhor = {"limiar": float(limiar), "labels": lab, "silhueta": float(sil),
                      "cobertura": float(cobertura), "n_uteis": len(uteis),
                      "escore": float(escore)}

    if melhor is None:
        # Fallback determinístico: número fixo de grupos, dimensionado pelo n.
        # Nunca deixa a etapa devolver zero tópicos em silêncio.
        k = max(3, min(args.topicos_alvo, len(itens) // max(args.min_topico, 1)))
        log.warning("Nenhum limiar produziu ≥3 tópicos com n≥%d — usando "
                    "n_clusters=%d como fallback.", args.min_topico, k)
        lab = AgglomerativeClustering(n_clusters=k, metric="precomputed",
                                      linkage="average").fit_predict(D)
        try:
            sil = float(silhouette_score(D, lab, metric="precomputed"))
        except ValueError:
            sil = float("nan")
        melhor = {"limiar": None, "labels": lab, "silhueta": sil,
                  "cobertura": float(sum(n for n in Counter(lab).values()
                                         if n >= args.min_topico) / len(lab)),
                  "n_uteis": len([1 for n in Counter(lab).values()
                                  if n >= args.min_topico]),
                  "escore": float("nan"), "modo": f"n_clusters={k} (fallback)"}

    labels = melhor["labels"]
    log.info("Seleção: %s | limiar %s | silhueta %.3f | cobertura %.0f%% | "
             "%d tópicos úteis", melhor.get("modo", "limiar_por_quantil"),
             f"{melhor['limiar']:.3f}" if melhor.get("limiar") else "n/a",
             melhor["silhueta"], 100 * melhor["cobertura"], melhor["n_uteis"])
    if melhor["n_uteis"] < 3:
        log.error("Apenas %d tópico(s) com n >= %d. O capítulo de resultados não "
                  "se sustenta com isso: reduza --min-topico, amplie o corpus, ou "
                  "rode --etapa teses para agrupar por tese em vez de ementa.",
                  melhor["n_uteis"], args.min_topico)

    cliente = None
    if not args.sem_llm:
        try:
            cliente = ClienteLLM(provedor=args.provedor, modelo=args.modelo)
        except RuntimeError as e:
            log.warning("Nomeação por LLM desativada: %s", e)

    topicos = []
    grupos = defaultdict(list)
    for idx, c in enumerate(labels):
        grupos[int(c)].append(idx)

    # `topico_id` passa a ser SEQUENCIAL 1..k. O rótulo interno do
    # AgglomerativeClustering vazava para o dossiê ("### Tópico 11" num documento
    # com 9 tópicos) e para as tabelas do TCC.
    seq = 0
    titulos_usados: Counter = Counter()
    for c, idxs in sorted(grupos.items(), key=lambda kv: -len(kv[1])):
        if len(idxs) < args.min_topico:
            continue
        seq += 1
        membros = [itens[i] for i in idxs]

        # Exemplares: os mais CENTRAIS do grupo (maior similaridade média
        # interna). É o acórdão que melhor representa a tese — não o primeiro
        # da lista nem o mais recente.
        sub = S[np.ix_(idxs, idxs)]
        centralidade = sub.mean(axis=1)
        ordem = np.argsort(-centralidade)

        y = np.array([m["acolhido"] for m in membros], dtype=float)
        valido = ~np.isnan(y)
        n_val, k_val = int(valido.sum()), int(np.nansum(y))
        ic = J.ic_wilson(k_val, n_val) if n_val else (float("nan"),) * 2

        relatores = Counter(m["relator_canonico"] for m in membros if m["relator_canonico"])
        camaras = Counter(m["orgao_julgador"] for m in membros if m["orgao_julgador"])
        votacao = Counter((m.get("colegiado") or {}).get("votacao", "")
                          for m in membros if (m.get("colegiado") or {}).get("votacao"))
        disp = Counter(d for m in membros for d in m.get("dispositivos_citados", []))
        # Consolidação AGREGADA: "Súmula 18" e "Súmula 18 TJCE" são a mesma
        # citação e apareciam como duas linhas na tabela do tópico.
        sumulas = J.consolidar_sumulas_agregado(
            Counter(s for m in membros for s in m.get("sumulas_citadas", [])))
        taxo = Counter(t for m in membros for t in m.get("taxonomia", []))

        textos_grupo = [textos[i] for i in idxs]
        distintivos = _termos_distintivos(textos_grupo, textos)

        rotulo = {"titulo": "", "enunciado": "", "criterio_comum": "",
                  "divergencia_interna": ""}
        if cliente is not None:
            amostra = "\n".join(
                f"- {(m['_tese'] or {}).get('tese_vencedora') or m['ementa'][:150]}"
                for m in [membros[i] for i in ordem[:14]]
            )
            bruto, _ = cliente.chamar(
                PROMPT_NOMEAR.format(n=len(membros), teses=amostra), max_tokens=600)
            obj = extrair_json(bruto)
            if obj:
                rotulo.update({k: str(obj.get(k, "") or "")[:300] for k in rotulo})
        if not rotulo["titulo"]:
            # Rótulo determinístico de fallback: taxonomia dominante + termos.
            dominante = taxo.most_common(1)[0][0] if taxo else "tese_nao_rotulada"
            rotulo["titulo"] = dominante.replace("_", " ").title()
            rotulo["criterio_comum"] = ", ".join(distintivos[:5])
            # O nome vem da MATÉRIA (taxonomia), mas o agrupamento pode ter se
            # formado pelo RITO: há grupos cujo vocabulário distintivo é
            # "embargos, omissão, contradição" e que recebiam o título
            # "Dissolução Parcial" — o leitor conclui que ali se discutiu a
            # dissolução, quando o que une o grupo é o recurso usado. Quando os
            # termos distintivos denunciam rito, isso entra no próprio título.
            _RITOS = {
                "embargos de declaração": r"embargos|omissao|contradicao|obscuridade|embargante",
                "agravo interno": r"agravo\s+interno|decisao\s+monocratica",
                "juízo de admissibilidade": r"tempestiv|preparo|desercao|admissibilidade",
                "honorários e custas": r"honorarios|sucumbenc|custas",
                "gratuidade": r"gratuidade|hipossufic",
            }
            _texto_dist = " ".join(distintivos[:8])
            for nome_rito, padrao in _RITOS.items():
                if len(re.findall(padrao, _texto_dist)) >= 2:
                    rotulo["titulo"] = (f"{rotulo['titulo']} (grupo formado pelo "
                                        f"rito: {nome_rito})")
                    rotulo["aviso_rito"] = (
                        f"O que une este grupo é o rito ({nome_rito}), não a tese "
                        f"de mérito: o vocabulário distintivo é processual "
                        f"({', '.join(distintivos[:5])}). A taxa de acolhimento "
                        f"aqui mede o sucesso DESSE recurso, e não a aceitação da "
                        f"tese societária — não use este tópico como paradigma de "
                        f"mérito."
                    )
                    break

        # Os elementos de Toulmin recorrentes no grupo.
        garantias = [(m["_tese"] or {}).get("garantia", "") for m in membros]
        respaldos = [(m["_tese"] or {}).get("respaldo", "") for m in membros]
        refutacoes = [(m["_tese"] or {}).get("refutacao", "") for m in membros]
        alegacoes = [(m["_tese"] or {}).get("alegacao", "") for m in membros]
        vencidas = [(m["_tese"] or {}).get("tese_vencida", "") for m in membros]
        qualificadores = [(m["_tese"] or {}).get("qualificador", "") for m in membros]
        papeis = Counter((m["_tese"] or {}).get("papel_do_acordao", "")
                         for m in membros)
        papeis.pop("", None)
        cobertura_toulmin = [((m["_tese"] or {}).get("toulmin_cobertura") or 0)
                             for m in membros if m["_tese"]]

        #: QUALIFICADOR CALIBRADO DO TÓPICO. É o que a peça vai usar: a força com
        #: que se pode sustentar a tese deste tópico, derivada da taxa de
        #: acolhimento com IC, e não do hábito retórico.

        # Critério de apuração de haveres por tópico: é onde a controvérsia do
        # art. 606 do CPC aparece medida em vez de afirmada.
        crit_adotado = Counter((m["_tese"] or {}).get("criterio_haveres", "")
                               for m in membros)
        crit_adotado.pop("", None)
        crit_adotado.pop("nao_tratou", None)
        crit_rejeitado = Counter((m["_tese"] or {}).get("criterio_haveres_rejeitado", "")
                                 for m in membros)
        crit_rejeitado.pop("", None)
        deveres = Counter(d for m in membros
                          for d in ((m["_tese"] or {}).get("deveres_violados") or []))
        tribunais = Counter(m.get("tribunal") or J.tribunal_de(m) for m in membros)

        qualificador = J.calibrar_qualificador(
            k_val, n_val, taxa_base=args._taxa_base_corpus)

        # Título duplicado ganha discriminador: o fallback determinístico rotula
        # pela taxonomia dominante, então tópicos distintos ficavam homônimos e a
        # tabela do TCC virava ambígua.
        titulos_usados[rotulo["titulo"]] += 1
        if titulos_usados[rotulo["titulo"]] > 1:
            rotulo["titulo"] = (f"{rotulo['titulo']} "
                                f"({distintivos[0] if distintivos else seq})")

        topicos.append({
            "topico_id": seq,
            "rotulo_interno_cluster": int(c),
            "titulo": rotulo["titulo"],
            "enunciado": rotulo["enunciado"],
            "criterio_comum": rotulo["criterio_comum"],
            "divergencia_interna": rotulo["divergencia_interna"],
            "aviso_rito": rotulo.get("aviso_rito", ""),
            "n_acordaos": len(membros),
            "n_com_desfecho_valido": n_val,
            "taxa_acolhimento": (k_val / n_val) if n_val else None,
            "ic95_acolhimento": [round(ic[0], 4), round(ic[1], 4)] if n_val else None,
            "termos_distintivos": distintivos,
            "taxonomia_dominante": taxo.most_common(4),
            "relatores": relatores.most_common(),
            "camaras": camaras.most_common(),
            "votacao": votacao.most_common(),
            "dispositivos_frequentes": disp.most_common(10),
            "sumulas_frequentes": sumulas.most_common(6),
            "coesao_media": float(round(sub[np.triu_indices_from(sub, 1)].mean(), 4))
                            if len(idxs) > 1 else 1.0,
            "garantias": [g for g in garantias if g][:12],
            "respaldos": [r for r in respaldos if r][:10],
            "alegacoes": [a for a in alegacoes if a][:10],
            "refutacoes": [r for r in refutacoes if r][:8],
            "teses_vencidas": [v for v in vencidas if v][:8],
            "qualificadores_enunciados": [q for q in qualificadores if q][:10],
            "papel_do_acordao": papeis.most_common(),
            "cobertura_toulmin_media": (round(float(np.mean(cobertura_toulmin)), 3)
                                        if cobertura_toulmin else None),
            "taxa_com_refutacao": (round(
                float(np.mean([bool((m["_tese"] or {}).get("refutacao"))
                               for m in membros if m["_tese"]])), 3)
                if any(m["_tese"] for m in membros) else None),
            "qualificador_calibrado": qualificador,
            "criterio_haveres_adotado": crit_adotado.most_common(),
            "criterio_haveres_rejeitado": crit_rejeitado.most_common(),
            "deveres_violados": deveres.most_common(),
            "tribunais": tribunais.most_common(),
            # Ordenados por centralidade: o primeiro da lista é o acórdão que
            # melhor representa a tese do grupo — é ele que o dossiê cita como
            # precedente-âncora.
            "membros": [{
                "id": (m := membros[j])["id"], "numero_processo": m["numero_processo"],
                "centralidade": float(round(centralidade[j], 4)),
                "relator": m["relator_canonico"],
                "orgao_julgador": m["orgao_julgador"],
                "data_julgamento": m["data_julgamento"],
                "desfecho": m["desfecho"],
                "votacao": (m.get("colegiado") or {}).get("votacao", ""),
                "tribunal": m.get("tribunal") or J.tribunal_de(m),
                "tese_vencedora": (m["_tese"] or {}).get("tese_vencedora", ""),
                "ratio_decidendi": (m["_tese"] or {}).get("ratio_decidendi", ""),
                "trecho_base": (m["_tese"] or {}).get("trecho_base", ""),
                # Propagado por acórdão: sem isso o dossiê publicava citação
                # alucinada com a mesma tipografia de citação conferida, e a
                # métrica agregada de grounding não ajudava o leitor do dossiê.
                "grounding": (m["_tese"] or {}).get("grounding"),
                # OS SEIS ELEMENTOS DE TOULMIN: é o que o cotejo analítico do
                # 03_peca.py consome campo a campo para fazer o distinguish.
                "toulmin": {c: (m["_tese"] or {}).get(c, "") for c in J.CAMPOS_TOULMIN},
                "papel_do_acordao": (m["_tese"] or {}).get("papel_do_acordao", ""),
                "toulmin_cobertura": (m["_tese"] or {}).get("toulmin_cobertura"),
                "criterio_haveres": (m["_tese"] or {}).get("criterio_haveres", ""),
                "deveres_violados": (m["_tese"] or {}).get("deveres_violados", []),
                "citacao": J.citar_acordao(m),
            } for j in ordem],
        })

    # Acórdãos fora de tópico: reportados, nunca silenciados.
    tam = Counter(labels)
    fora = [itens[i]["numero_processo"] for i, c in enumerate(labels)
            if tam[c] < args.min_topico]

    J.salvar_json(ARQ_TOPICOS, {
        "metadados": {
            "gerado_em": datetime.now().isoformat(timespec="seconds"),
            "n_acordaos_agrupados": len(itens),
            "n_topicos": len(topicos),
            "n_fora_de_topico": len(fora),
            "metodo_embedding": metodo_emb,
            "algoritmo": "AgglomerativeClustering(linkage=average, metric=cosine)",
            # JSON estrito não aceita NaN: consumidor em JS, jq --strict ou R
            # rejeitava o arquivo inteiro.
            "limiar_distancia": (melhor["limiar"]
                                 if melhor.get("limiar") is not None
                                 and np.isfinite(melhor["limiar"]) else None),
            "silhueta": (melhor["silhueta"]
                         if np.isfinite(melhor["silhueta"]) else None),
            "cobertura": melhor["cobertura"],
            "modo_selecao": melhor.get("modo", "limiar_por_quantil"),
            "min_topico": args.min_topico,
            "mascara_desfecho_aplicada": True,
            # Números da auditoria, não a alegação de que ela foi feita.
            "auditoria_vazamento": auditoria_vaz,
            "fonte_agrupamento": dict(Counter(i["_fonte_agrupamento"] for i in itens)),
            "aviso": ("Tópicos são agrupamentos semânticos de teses, não categorias "
                      "dogmáticas oficiais. A taxa de acolhimento por tópico é "
                      "descritiva e vem com IC de Wilson; não é efeito causal do "
                      "tópico sobre o resultado."),
        },
        "acordaos_fora_de_topico": fora,
        "topicos": topicos,
    })
    log.info("TÓPICOS: %d grupos, %d acórdãos, %d fora de tópico",
             len(topicos), len(itens), len(fora))
    for t in topicos:
        tx = t["taxa_acolhimento"]
        log.info("  [%2d] n=%-3d acolhimento=%-5s qualificador=%-18s | %s",
                 t["topico_id"], t["n_acordaos"],
                 f"{tx:.0%}" if tx is not None else " n/d",
                 (t.get("qualificador_calibrado") or {}).get("faixa", "?"),
                 t["titulo"][:52])


# ===========================================================================
# 4. ETAPA JURIMETRIA
# ===========================================================================

def _montar_df(regs: list[dict]) -> pd.DataFrame:
    linhas = []
    for r in regs:
        col = r.get("colegiado") or {}
        linhas.append({
            "id": r["id"],
            "numero_processo": r["numero_processo"],
            "relator": r.get("relator_canonico") or "",
            "camara": r.get("orgao_julgador") or "",
            "comarca": r.get("comarca") or "",
            "classe": J.normalizar_classe(r.get("classe") or ""),
            # Escopo declarado: 4 Câmaras de Direito Privado do TJCE. Corpus
            # gerado antes do saneamento não traz o campo — nesse caso deriva do
            # próprio órgão, para a análise de sensibilidade rodar de todo modo.
            "no_escopo": bool(r.get("orgao_no_escopo",
                                    J.orgao_no_escopo(r.get("orgao_julgador") or ""))),
            "data": pd.to_datetime(r.get("data_julgamento"), format="%d/%m/%Y",
                                   errors="coerce", dayfirst=True),
            "desfecho": r.get("desfecho") or "",
            "acolhido": r.get("acolhido"),
            "votacao": col.get("votacao") or "",
            "unanime": col.get("unanime"),
            "presidente": col.get("presidente") or "",
            # 0 significa "a composição NÃO consta do documento", não "julgou
            # sozinho": o acórdão resumido do e-SAJ traz relator, presidência e
            # votação, mas não a lista de participantes. Guardar None evita que
            # uma média de julgadores por acórdão seja calculada sobre zeros.
            "n_julgadores": (col.get("n_julgadores") or None),
            "camada": (r.get("pertinencia") or {}).get("camada", ""),
            "fonte_texto": r.get("fonte_texto") or "",
            "qualidade_segmentacao": r.get("qualidade_segmentacao") or "",
            "paginas_pdf": r.get("paginas_pdf") or 0,
            "n_dispositivos": len(r.get("dispositivos_citados") or []),
            "taxonomia": ";".join(r.get("taxonomia") or []),
            "duplicata": bool(r.get("duplicata_de")),
        })
    df = pd.DataFrame(linhas)
    df["ano"] = df["data"].dt.year
    df["trimestre"] = df["data"].dt.to_period("Q").astype(str)
    return df


def etapa_jurimetria(args) -> None:
    regs, meta_corpus = J.carregar_corpus(J.CORPUS_CURADO, camadas=args.camadas)
    df = _montar_df(regs)

    # Deduplicação ANTES de qualquer estatística: acórdãos quase idênticos do
    # mesmo litígio (apelação + embargos) violam independência. O script antigo
    # detectava quase-duplicatas e nenhum consumidor usava o resultado.
    n_antes = len(df)
    if not args.manter_duplicatas:
        df = df[~df["duplicata"]].copy()
    log.info("Jurimetria: %d acórdãos (%d duplicatas removidas)", len(df), n_antes - len(df))

    _N_SIM_ATUAL[0] = int(args.n_sim)
    out: dict[str, Any] = {
        "metadados": {
            "gerado_em": datetime.now().isoformat(timespec="seconds"),
            "n_apos_filtro_de_camada": int(n_antes),
            "n_analisado": int(len(df)),
            "duplicatas_removidas": int(n_antes - len(df)),
            "camadas": list(args.camadas),
            "hash_corpus": meta_corpus.get("hash_corpus", ""),
            "fonte_texto": df["fonte_texto"].value_counts().to_dict(),
            "qualidade_segmentacao": df["qualidade_segmentacao"].value_counts().to_dict(),
        }
    }
    pvalores: list[tuple[str, float]] = []

    # ---- descritivo -------------------------------------------------------
    y = df["acolhido"].dropna()
    n, k = len(y), int(y.sum())
    ic = J.ic_wilson(k, n)
    out["global"] = {
        "n_validos": n, "n_acolhidos": k,
        "taxa_acolhimento": round(k / n, 4) if n else None,
        "ic95": [round(ic[0], 4), round(ic[1], 4)],
        "distribuicao_desfecho": df["desfecho"].value_counts().to_dict(),
        "excluidos_do_denominador": int(len(df) - n),
        "nota": ("Denominador exclui 'indeterminado' e 'nao_conhecido': recurso "
                 "não conhecido não tem mérito julgado e não pode entrar numa "
                 "taxa de acolhimento."),
    }
    log.info("Taxa global de acolhimento: %.1f%% [%.1f%%, %.1f%%] (n=%d)",
             100 * k / max(n, 1), 100 * ic[0], 100 * ic[1], n)

    # ---- sensibilidade ao escopo de órgão julgador ------------------------
    # A taxa global roda sobre TODOS os órgãos; o teste por câmara roda só sobre
    # as que atingem n mínimo — na prática, as 4 Câmaras de Direito Privado. A
    # diferença de denominador (387 contra 377 na rodada de 19/08) existia sem
    # nota de rodapé. Aqui ela passa a ser um número reportável: se as duas
    # taxas coincidem, a contaminação de órgão é inócua e isso se AFIRMA em vez
    # de se supor.
    _esc = df[df["no_escopo"]]["acolhido"].dropna()
    _fora = df[~df["no_escopo"]]
    if len(_esc):
        _k, _n = int(_esc.sum()), len(_esc)
        _ic = J.ic_wilson(_k, _n)
        out["escopo_orgao"] = {
            "criterio": "4 Câmaras de Direito Privado do TJCE",
            "n_validos_no_escopo": _n,
            "taxa_no_escopo": round(_k / _n, 4),
            "ic95_no_escopo": [round(_ic[0], 4), round(_ic[1], 4)],
            "taxa_todos_os_orgaos": round(k / n, 4) if n else None,
            "delta_pontos_percentuais": round(100 * (_k / _n - k / n), 2) if n else None,
            "n_registros_fora_do_escopo": int(len(_fora)),
            "orgaos_fora_do_escopo": _fora["camara"].value_counts().to_dict(),
            "nota": ("Câmara de Direito Público é matéria alheia; a Seção de "
                     "Direito Privado julga rescisória e IRDR, que não são "
                     "recursos de mérito; 6ª, 7ª e 8ª Câmara de Direito Privado "
                     "não existem no TJCE e são resíduo de metadado do TJSP. "
                     "A taxa publicada é a de todos os órgãos; esta linha diz "
                     "quanto ela se move quando o escopo é respeitado."),
        }
        log.info("Sensibilidade ao escopo: %.1f%% dentro das 4 Câmaras de "
                 "Direito Privado (n=%d) contra %.1f%% em todos os órgãos "
                 "(n=%d) — delta de %.2f p.p.",
                 100 * _k / _n, _n, 100 * k / max(n, 1), n,
                 100 * (_k / _n - k / max(n, 1)))

    # ---- taxas por grupo, todas com IC ------------------------------------
    out["por_grupo"] = {}
    # `classe` entrou nesta lista porque agora existe: vinha vazia em 100% dos
    # registros e foi recuperada do rodapé do e-SAJ. É a variável de controle mais
    # importante do corpus — apelação, agravo, embargos de declaração e agravo
    # interno têm taxas de acolhimento estruturalmente diferentes, e uma taxa
    # global que os mistura não responde "com que força a tese é acolhida", mas
    # sim "qual a composição de recursos do corpus".
    for coluna, min_n in [("relator", args.min_relator), ("camara", 5),
                          ("classe", 4), ("comarca", 5), ("votacao", 3), ("ano", 5)]:
        base = df[df[coluna].astype(str).str.len() > 0] if df[coluna].dtype == object else df
        tab = J.taxa_por_grupo(base, coluna, "acolhido", min_n=min_n)
        if tab.empty:
            continue
        out["por_grupo"][coluna] = tab.to_dict(orient="records")
        J.salvar_csv(J.DIR_RESULTADOS / f"taxa_por_{coluna}.csv", tab)

        sub = base[[coluna, "acolhido"]].dropna()
        cont = sub.groupby(coluna)["acolhido"].agg(["sum", "count"])
        cont = cont[cont["count"] >= min_n]
        if len(cont) >= 2:
            mc = J.chi2_monte_carlo(cont["sum"].values, cont["count"].values,
                                    n_sim=args.n_sim)
            out["por_grupo"][f"{coluna}_heterogeneidade"] = mc
            pvalores.append((f"heterogeneidade_{coluna}", mc["p_valor"]))
            log.info("  %-9s %2d grupos | X²=%.1f p=%.4f (Monte Carlo)",
                     coluna, len(cont), mc["X2"], mc["p_valor"])

    # ---- encolhimento empirical Bayes por relator -------------------------
    sub = df[["relator", "acolhido"]].dropna()
    sub = sub[sub["relator"].str.len() > 0]
    cont = sub.groupby("relator")["acolhido"].agg(y="sum", n="count").reset_index()
    if len(cont) >= 4:
        alpha, beta, ll, convergiu = J.beta_binomial_eb(cont["y"].values, cont["n"].values)
        kappa = alpha + beta
        cont["taxa_bruta"] = cont["y"] / cont["n"]
        cont["taxa_encolhida"] = [J.taxa_encolhida(r.y, r.n, alpha, beta)
                                  for r in cont.itertuples()]
        ics = [J.ic_posterior(r.y, r.n, alpha, beta) for r in cont.itertuples()]
        cont["cred_inf"] = [a for a, _ in ics]
        cont["cred_sup"] = [b for _, b in ics]
        lrt = J.lrt_heterogeneidade(cont["y"].values, cont["n"].values, ll)
        pvalores.append(("lrt_relator", lrt["p_valor"]))
        out["shrinkage_relator"] = {
            "alpha": round(alpha, 4), "beta": round(beta, 4),
            "kappa": round(kappa, 2), "convergiu": convergiu,
            "media_prior": round(alpha / kappa, 4),
            "dp_entre_relatores": round(
                float(np.sqrt(alpha * beta / (kappa ** 2 * (kappa + 1)))), 4),
            "lrt": lrt,
            "n_relatores": int(len(cont)),
            "tabela": cont.sort_values("taxa_encolhida", ascending=False)
                          .to_dict(orient="records"),
            "nota_metodologica": (
                "Intervalo de credibilidade CONDICIONAL aos hiperparâmetros "
                "estimados — ignora a incerteza em (alpha, beta) e é portanto "
                "mais estreito que o correto. kappa é limitado a 5.000 por "
                "construção: sob homogeneidade verdadeira a verossimilhança "
                "marginal é maximizada com kappa → infinito, e um otimizador sem "
                "limite devolve valores não reprodutíveis entre versões do SciPy."
            ),
        }
        # kappa só é interpretável quando há heterogeneidade detectável. Sob
        # homogeneidade a verossimilhança marginal cresce monotonicamente com
        # kappa, e o valor pontual é artefato do otimizador — não achado.
        if not convergiu or kappa > 500 or lrt["p_valor"] > 0.20:
            out["shrinkage_relator"]["aviso"] = (
                f"kappa = {kappa:.0f} NÃO é interpretável como concentração "
                f"(p_LRT = {lrt['p_valor']:.3f}). Leia o resultado como "
                f"HOMOGENEIDADE entre relatores: o encolhimento puxa todas as "
                f"taxas para a média global, que é exatamente o comportamento "
                f"esperado quando não há diferença real entre gabinetes. Não "
                f"cite o valor de kappa no texto."
            )
        J.salvar_csv(J.DIR_RESULTADOS / "shrinkage_relator.csv", cont)
        log.info("  EB relator: kappa=%.1f p_LRT=%.4f convergiu=%s",
                 kappa, lrt["p_valor"], convergiu)

    # ---- votação: unanimidade × desfecho ----------------------------------
    sub = df[df["votacao"].str.len() > 0][["votacao", "acolhido"]].dropna()
    if len(sub) >= 10:
        tab = J.taxa_por_grupo(sub, "votacao", "acolhido", min_n=3)
        out["unanimidade"] = {
            "tabela": tab.to_dict(orient="records"),
            "proporcao_nao_unanime": round(
                float((df["votacao"].isin(["maioria", "voto_vencido"])).mean()), 4),
            "cobertura_votacao": round(float((df["votacao"].str.len() > 0).mean()), 4),
            "nota": ("Proporção de decisões não unânimes é o indicador clássico de "
                     "divergência colegiada e insumo direto de cabimento recursal. "
                     "Não constava do trabalho anterior, embora o campo existisse."),
        }

    # ---- regressão logística: OR ajustadas --------------------------------
    if args.logit:
        out["logit"] = _ajustar_logit(df, regs, pvalores)

    # ---- controvérsia do critério de apuração de haveres (capítulo 3.1) ---
    if ARQ_TESES.exists():
        out["criterio_haveres"] = _analisar_criterio_haveres(regs, df, pvalores)

    # ---- concordância regra × LLM ----------------------------------------
    if ARQ_TESES.exists():
        teses = json.loads(ARQ_TESES.read_text(encoding="utf-8")).get("teses", [])
        val = {t["id"]: t for t in teses if t.get("valido")}
        # Mesma correção: só registros que entraram na análise (deduplicados).
        ids_an = set(df["id"].astype(str))
        pares = [(r["desfecho"], val[r["id"]]["desfecho_llm"])
                 for r in regs if r["id"] in val and str(r["id"]) in ids_an]
        if len(pares) >= 20:
            regra = [a for a, _ in pares]
            llm = [b for _, b in pares]
            kp = J.kappa_cohen(regra, llm)
            gnd = [t["grounding"] for t in val.values() if t.get("grounding")]
            out["concordancia_regra_llm"] = {
                **kp,
                "acuracia_bruta": round(
                    float(np.mean([a == b for a, b in pares])), 4),
                "matriz": pd.crosstab(pd.Series(regra, name="regra"),
                                      pd.Series(llm, name="llm")).to_dict(),
                "grounding_literal": round(
                    float(np.mean([g["literal"] for g in gnd])), 4) if gnd else None,
                "grounding_sobreposicao_media": round(
                    float(np.mean([g["sobreposicao"] for g in gnd])), 4) if gnd else None,
                "nota": ("grounding_literal é a proporção de citações do LLM que "
                         "existem de fato no acórdão. É a métrica que responde à "
                         "pergunta 'o modelo inventou?' e não era calculada."),
            }
            log.info("  Kappa regra×LLM: %.3f %s | citação literal: %.0f%%",
                     kp["kappa"], kp["ic95"],
                     100 * out["concordancia_regra_llm"]["grounding_literal"]
                     if gnd else 0)

    # ---- correção de multiplicidade sobre TODOS os p-valores --------------
    if pvalores:
        bh = J.benjamini_hochberg([p for _, p in pvalores])
        out["multiplicidade"] = {
            "metodo": "Benjamini-Hochberg (FDR 5%)",
            "testes": [{"teste": nome, "p": round(p, 5),
                        "q": round(bh["q_valores"][i], 5),
                        "rejeitada": bool(bh["rejeitadas"][i])}
                       for i, (nome, p) in enumerate(pvalores)],
            "nota": ("Sem esta correção, com m testes a 5% a chance de ao menos um "
                     "falso positivo é 1-(0,95)^m. O trabalho anterior reportava "
                     "todos os p-valores individualmente."),
        }
        log.info("  BH: %d/%d testes sobrevivem a FDR 5%%",
                 sum(bh["rejeitadas"]), len(pvalores))

    J.salvar_json(ARQ_JURIMETRIA, out)
    _gerar_figuras(df, out)
    log.info("JURIMETRIA salva em %s", ARQ_JURIMETRIA.name)


def _analisar_criterio_haveres(regs: list[dict], df: pd.DataFrame,
                               pvalores: list[tuple[str, float]]) -> dict:
    """
    Mede a controvérsia do art. 606 do CPC em vez de afirmá-la.

    O capítulo 3.1 sustenta que há disputa entre balanço de determinação e fluxo
    de caixa descontado. Uma afirmação dessas precisa de contagem: quantos
    acórdãos adotam cada critério, quantos afastam qual, e se STJ e TJCE divergem
    na proporção. Sem isso o capítulo é resenha de doutrina.

    Também reporta a taxa de acolhimento condicional ao critério — com a ressalva
    de que essa associação NÃO é causal: o critério é escolhido pelo julgador
    depois de decidir o mérito.
    """
    teses = {t["id"]: t for t in json.loads(
        ARQ_TESES.read_text(encoding="utf-8")).get("teses", []) if t.get("valido")}
    # RESPEITA A DEDUPLICAÇÃO. A versão anterior recebia `df` e não o usava,
    # iterando `regs` — o corpus ANTES da remoção de duplicatas. O capítulo do
    # critério de apuração e seu qui-quadrado (que entra na correção global de
    # multiplicidade) rodavam sobre observações não independentes.
    ids_analisados = set(df["id"].astype(str))
    linhas = []
    for r in regs:
        if str(r["id"]) not in ids_analisados:
            continue
        t = teses.get(r["id"])
        if not t:
            continue
        crit = t.get("criterio_haveres") or ""
        if crit in ("", "nao_tratou"):
            continue
        linhas.append({
            "id": r["id"],
            "tribunal": r.get("tribunal") or J.tribunal_de(r),
            "criterio": crit,
            "rejeitado": t.get("criterio_haveres_rejeitado") or "",
            "confere_regex": t.get("criterio_confere_com_regex"),
            "acolhido": r.get("acolhido"),
            "fundamento": t.get("fundamento_do_criterio") or "",
            "citacao": J.citar_acordao(r),
        })
    if not linhas:
        return {"n": 0, "aviso": ("Nenhum acórdão com critério de apuração "
                                  "identificado. Rode --etapa teses; se persistir, "
                                  "o corpus não contém decisões sobre o art. 606 "
                                  "e o capítulo 3.1 precisa de coleta dirigida.")}

    d = pd.DataFrame(linhas)
    J.salvar_csv(J.DIR_RESULTADOS / "criterio_haveres.csv", d)

    out: dict[str, Any] = {
        "n": int(len(d)),
        "distribuicao": d["criterio"].value_counts().to_dict(),
        "distribuicao_por_tribunal": (
            pd.crosstab(d["criterio"], d["tribunal"]).to_dict()),
        "criterios_afastados": d[d["rejeitado"] != ""]["rejeitado"]
                               .value_counts().to_dict(),
        "fundamentos_amostra": [
            {"criterio": r.criterio, "fundamento": r.fundamento, "citacao": r.citacao}
            for r in d[d["fundamento"] != ""].head(12).itertuples()],
    }

    # Fidelidade do rótulo do LLM: proporção em que o critério afirmado é
    # confirmado pelo regex determinístico sobre o texto do acórdão.
    conf = d["confere_regex"].dropna()
    if len(conf):
        out["fidelidade_rotulo_llm"] = {
            "n": int(len(conf)),
            "taxa_confirmada_por_regex": round(float(conf.mean()), 4),
            "nota": ("O LLM afirmou um critério e o regex o encontrou no texto. "
                     "Taxa baixa indica que o modelo está inferindo em vez de ler "
                     "— revise os casos com confere_regex = False."),
        }

    # Taxa de acolhimento por critério, com IC.
    val = d[d["acolhido"].notna()]
    if len(val) >= 8:
        tab = J.taxa_por_grupo(val, "criterio", "acolhido", min_n=3)
        if not tab.empty:
            out["acolhimento_por_criterio"] = tab.to_dict(orient="records")
        cont = val.groupby("criterio")["acolhido"].agg(["sum", "count"])
        cont = cont[cont["count"] >= 3]
        if len(cont) >= 2:
            mc = J.chi2_monte_carlo(cont["sum"].values, cont["count"].values,
                                    n_sim=_N_SIM_ATUAL[0])
            out["heterogeneidade"] = mc
            pvalores.append(("heterogeneidade_criterio_haveres", mc["p_valor"]))

    # Divergência entre tribunais na proporção de cada critério.
    if d["tribunal"].nunique() >= 2:
        from scipy import stats as _st
        tab = pd.crosstab(d["criterio"], d["tribunal"])
        if tab.shape[0] >= 2 and tab.shape[1] >= 2:
            try:
                chi2, p, gl, esp = _st.chi2_contingency(tab)
                out["divergencia_stj_tjce"] = {
                    "tabela": tab.to_dict(),
                    "chi2": round(float(chi2), 3),
                    "p_valor": round(float(p), 5),
                    "graus_liberdade": int(gl),
                    "celulas_esperadas_menores_que_5": int((esp < 5).sum()),
                    "aviso": ("Com célula esperada abaixo de 5 o qui-quadrado "
                              "assintótico não vale; leia como descritivo."
                              if (esp < 5).any() else ""),
                }
                pvalores.append(("divergencia_criterio_por_tribunal", float(p)))
            except ValueError as e:
                out["divergencia_stj_tjce"] = {"erro": str(e)}

    out["nota_metodologica"] = (
        "A associação entre critério adotado e desfecho NÃO é causal: o critério "
        "é escolhido pelo julgador ao redigir, depois de resolvido o mérito. A "
        "leitura defensável é descritiva — qual critério predomina, qual é "
        "afastado e com que fundamento."
    )
    return out


def _ajustar_logit(df: pd.DataFrame, regs: list[dict],
                   pvalores: list[tuple[str, float]]) -> dict:
    """
    Logística com OR, IC e diagnóstico de separação.

    Diferenças em relação ao modelo anterior:
    * Verifica convergência e separação ANTES de reportar OR. O antigo usava
      `fit(disp=0)`, que suprime exatamente os avisos de convergência que
      sinalizariam separação quase completa — com n≈213, 8 dummies e células de
      n≈12, OR na casa dos milhares é resultado esperado, não achado.
    * Preditores que o julgador NÃO escolhe ao redigir. Os dispositivos citados
      (art. 1.022 = embargos rejeitados; art. 85 = sucumbência) são função do
      desfecho, não causa dele; entram apenas como sensibilidade e assim
      declarados.
    * Controla por câmara (dummies, categoria de referência = câmara mais
      frequente, mínimo de 10 acórdãos) e por ano.
    """
    try:
        import statsmodels.api as sm
    except ImportError:
        return {"erro": "statsmodels não instalado"}

    por_id = {r["id"]: r for r in regs}
    base = df[df["acolhido"].notna()].copy()
    if len(base) < 40:
        return {"erro": f"n insuficiente para logística ({len(base)})"}

    taxo_alvo = ["exclusao_falta_grave", "dissolucao_parcial", "quebra_affectio",
                 "apuracao_haveres", "sociedade_de_fato"]
    for t in taxo_alvo:
        base[f"tx_{t}"] = base["id"].map(
            lambda i: int(t in (por_id[i].get("taxonomia") or []))).astype(int)
    base["capital"] = base["comarca"].str.lower().str.contains("fortaleza").astype(int)
    base["unanime_i"] = base["unanime"].fillna(True).astype(int)
    base["ano_c"] = (base["ano"].fillna(base["ano"].median()) - base["ano"].min()).astype(float)

    # DUMMIES DE CÂMARA. A docstring prometia "controla por câmara e por ano" e
    # não havia nenhuma dummy de câmara construída.
    dummies_camara: list[str] = []
    if base["camara"].astype(str).str.len().gt(0).any():
        freq = base["camara"].value_counts()
        # Categoria de referência = a mais frequente; só câmaras com n >= 10.
        for cam in freq[freq >= 10].index[1:]:
            nome = "cam_" + re.sub(r"\W+", "_", J.normalizar(str(cam)))[:28]
            base[nome] = (base["camara"] == cam).astype(int)
            dummies_camara.append(nome)

    binarias = [f"tx_{t}" for t in taxo_alvo] + ["capital", "unanime_i"] + dummies_camara
    continuas = ["ano_c"]
    # Descarta preditor BINÁRIO com célula rara: é a fonte da separação.
    # Variável CONTÍNUA não tem tabela 2x2 — a versão anterior forçava
    # `minimo = 0` para ela e excluía `ano_c` SEMPRE, reportando a exclusão com a
    # causa errada ("célula rara"), e assim o controle temporal nunca entrava.
    diagnostico, mantidas = {}, []
    for c in binarias:
        tab = pd.crosstab(base[c], base["acolhido"])
        minimo = int(tab.values.min()) if tab.shape == (2, 2) else 0
        diagnostico[c] = {"tipo": "binaria", "tabela_2x2": tab.to_dict(),
                          "celula_minima": minimo}
        if tab.shape == (2, 2) and minimo >= 3:
            mantidas.append(c)
        else:
            diagnostico[c]["excluido"] = (
                "sem_variacao" if tab.shape != (2, 2)
                else "celula_rara_risco_de_separacao")
    for c in continuas:
        nun = int(base[c].nunique())
        diagnostico[c] = {"tipo": "continua", "valores_distintos": nun}
        if nun >= 2:
            mantidas.append(c)
        else:
            diagnostico[c]["excluido"] = "sem_variacao"
    if not mantidas:
        return {"erro": "todos os preditores com célula rara", "diagnostico": diagnostico}

    X = sm.add_constant(base[mantidas].astype(float))
    y = base["acolhido"].astype(float)
    try:
        mod = sm.Logit(y, X).fit(disp=1, maxiter=200)
    except Exception as e:
        return {"erro": f"logit não convergiu: {e}", "diagnostico": diagnostico}

    convergiu = bool(getattr(mod, "mle_retvals", {}).get("converged", False))
    ci = mod.conf_int()
    linhas = []
    for var in mantidas:
        p = float(mod.pvalues[var])
        linhas.append({
            "variavel": var,
            "tipo": diagnostico.get(var, {}).get("tipo", ""),
            "coef": round(float(mod.params[var]), 4),
            "odds_ratio": round(float(np.exp(mod.params[var])), 3),
            "or_ic_inf": round(float(np.exp(ci.loc[var, 0])), 3),
            "or_ic_sup": round(float(np.exp(ci.loc[var, 1])), 3),
            "p_valor": round(p, 5),
            "suspeita_separacao": bool(abs(float(mod.params[var])) > 5),
        })
        pvalores.append((f"logit_{var}", p))

    tab = pd.DataFrame(linhas)
    J.salvar_csv(J.DIR_RESULTADOS / "logit_odds_ratio.csv", tab)
    return {
        "n": int(len(base)),
        "taxa_base": round(float(y.mean()), 4),
        "pseudo_r2_mcfadden": round(float(mod.prsquared), 4),
        "convergiu": convergiu,
        "dummies_camara": dummies_camara,
        "categoria_referencia_camara": (
            str(base["camara"].value_counts().index[0])
            if len(base["camara"].value_counts()) else ""),
        "variaveis": linhas,
        "diagnostico_separacao": diagnostico,
        "nota_metodologica": (
            "Modelo ASSOCIATIVO, não causal. Preditores são características do "
            "caso conforme enunciadas na ementa, e a ementa é redigida pelo "
            "próprio julgador depois de decidir — a direção causal não é "
            "identificável neste desenho. OR com IC amplo e célula pequena deve "
            "ser lido como ausência de evidência, não como efeito nulo. "
            "p-valores entram na correção de Benjamini-Hochberg global."
        ),
    }


def _gerar_figuras(df: pd.DataFrame, out: dict) -> None:
    J.configurar_matplotlib()
    import matplotlib.pyplot as plt

    # 1. Distribuição do desfecho.
    vc = df["desfecho"].value_counts()
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(vc.index, vc.values, color=J.COR_AZUL_ESCURO)
    for i, v in enumerate(vc.values):
        ax.text(i, v, f" {v}\n{v / len(df):.0%}", ha="center", va="bottom", fontsize=9)
    ax.set_title("Desfecho dos recursos: quebra do vínculo societário (TJCE)")
    ax.set_ylabel("acórdãos")
    ax.margins(y=0.18)
    fig.savefig(J.DIR_FIGURAS / "desfecho_distribuicao.png")
    plt.close(fig)

    # 2. Funnel plot por relator: taxa bruta contra limites binomiais exatos.
    #    Substitui o ranking ordenado sem incerteza, que era o formato canônico
    #    do ranking espúrio e contradizia o próprio teste de homogeneidade.
    sh = out.get("shrinkage_relator")
    if sh:
        from scipy import stats
        tabela = pd.DataFrame(sh["tabela"])
        p0 = float(out["global"]["taxa_acolhimento"] or 0.5)
        ns = np.arange(1, max(int(tabela["n"].max()) + 2, 6))
        fig, ax = plt.subplots(figsize=(8, 5))
        for nivel, estilo in ((0.95, "--"), (0.998, ":")):
            lo = stats.binom.ppf((1 - nivel) / 2, ns, p0) / ns
            hi = stats.binom.ppf(1 - (1 - nivel) / 2, ns, p0) / ns
            ax.plot(ns, lo, estilo, color=J.COR_CINZA, lw=1)
            ax.plot(ns, hi, estilo, color=J.COR_CINZA, lw=1,
                    label=f"limite {nivel:.1%}")
        ax.axhline(p0, color=J.COR_LARANJA, lw=1.6,
                   label=f"taxa global {p0:.1%}")
        ax.scatter(tabela["n"], tabela["taxa_bruta"], s=48,
                   color=J.COR_AZUL_ESCURO, zorder=5, label="relator")
        ax.set_xlabel("n de acórdãos do relator")
        ax.set_ylabel("taxa de acolhimento (bruta)")
        ax.set_title(f"Funnel plot por relator (p LRT = {sh['lrt']['p_valor']:.3f})")
        ax.legend(fontsize=8)
        fig.savefig(J.DIR_FIGURAS / "funnel_relator.png")
        plt.close(fig)

        # 3. Bruta -> encolhida (haltere).
        t = tabela.sort_values("taxa_encolhida", ascending=True).tail(16)
        fig, ax = plt.subplots(figsize=(8, max(4, 0.36 * len(t))))
        yy = np.arange(len(t))
        ax.hlines(yy, t["taxa_bruta"], t["taxa_encolhida"], color=J.COR_CINZA, lw=1.4)
        ax.scatter(t["taxa_bruta"], yy, color=J.COR_CINZA, s=34, label="bruta")
        ax.scatter(t["taxa_encolhida"], yy, color=J.COR_LARANJA, s=52, label="encolhida")
        ax.hlines(yy, t["cred_inf"], t["cred_sup"], color=J.COR_LARANJA, alpha=0.35, lw=5)
        ax.set_yticks(yy)
        ax.set_yticklabels([f"{r.relator[:30].title()} (n={int(r.n)})"
                            for r in t.itertuples()], fontsize=8)
        ax.axvline(float(out["global"]["taxa_acolhimento"] or 0.5),
                   color=J.COR_AZUL_ESCURO, ls="--", lw=1)
        ax.set_xlabel("taxa de acolhimento")
        ax.set_title("Encolhimento empirical Bayes por relator (barra = IC condicional)")
        ax.legend(fontsize=8, loc="lower right")
        fig.savefig(J.DIR_FIGURAS / "shrinkage_relator.png")
        plt.close(fig)

    # 4. Taxa por câmara, com IC.
    cam = out.get("por_grupo", {}).get("camara")
    if cam:
        t = pd.DataFrame(cam)
        fig, ax = plt.subplots(figsize=(8, max(3, 0.5 * len(t))))
        yy = np.arange(len(t))
        ax.barh(yy, t["taxa"], color=J.COR_AZUL_MEDIO, height=0.6)
        ax.hlines(yy, t["ic_inf"], t["ic_sup"], color=J.COR_LARANJA, lw=2.4)
        ax.set_yticks(yy)
        ax.set_yticklabels([f"{r.camara[:38]} (n={int(r.n)})" for r in t.itertuples()],
                           fontsize=8)
        ax.axvline(float(out["global"]["taxa_acolhimento"] or 0.5),
                   color=J.COR_AZUL_ESCURO, ls="--", lw=1, label="taxa global")
        ax.set_xlabel("taxa de acolhimento (IC 95% de Wilson)")
        ax.set_title("Acolhimento por câmara: o colegiado, não o indivíduo")
        ax.legend(fontsize=8)
        fig.savefig(J.DIR_FIGURAS / "taxa_por_camara.png")
        plt.close(fig)

    # 5. Evolução temporal do DESFECHO (não do volume).
    base = df[df["acolhido"].notna() & df["trimestre"].notna()]
    if len(base) > 20:
        # `k` vem de `sum`, não de `int(taxa * n)`: a multiplicação em ponto
        # flutuante caía abaixo do inteiro em 36 combinações testadas, e o IC de
        # Wilson do trimestre saía calculado para o numerador errado.
        g = base.groupby("trimestre")["acolhido"].agg(taxa="mean", k="sum", n="count")
        g = g[g["n"] >= 3]
        if len(g) >= 3:
            ics = [J.ic_wilson(int(round(r.k)), int(r.n)) for r in g.itertuples()]
            fig, ax = plt.subplots(figsize=(9, 4.2))
            xx = np.arange(len(g))
            ax.plot(xx, g["taxa"], "-o", color=J.COR_AZUL_ESCURO)
            ax.fill_between(xx, [a for a, _ in ics], [b for _, b in ics],
                            color=J.COR_AZUL_CLARO, alpha=0.2, label="IC 95%")
            ax.axhline(float(out["global"]["taxa_acolhimento"] or 0.5),
                       color=J.COR_LARANJA, ls="--", lw=1.2, label="média do período")
            ax.set_xticks(xx)
            ax.set_xticklabels([f"{i}\n(n={int(r)})" for i, r in
                                zip(g.index, g["n"])], fontsize=7)
            ax.set_ylabel("taxa de acolhimento")
            ax.set_title("Evolução trimestral do acolhimento")
            ax.legend(fontsize=8)
            fig.savefig(J.DIR_FIGURAS / "evolucao_temporal.png")
            plt.close(fig)

    # 6. Taxa por tópico de semelhança (forest).
    if ARQ_TOPICOS.exists():
        tops = json.loads(ARQ_TOPICOS.read_text(encoding="utf-8")).get("topicos", [])
        tops = [t for t in tops if t.get("taxa_acolhimento") is not None]
        if tops:
            tops = sorted(tops, key=lambda t: t["taxa_acolhimento"])
            fig, ax = plt.subplots(figsize=(9, max(3.5, 0.62 * len(tops))))
            yy = np.arange(len(tops))
            ax.hlines(yy, [t["ic95_acolhimento"][0] for t in tops],
                      [t["ic95_acolhimento"][1] for t in tops],
                      color=J.COR_AZUL_CLARO, lw=5, alpha=0.65)
            ax.scatter([t["taxa_acolhimento"] for t in tops], yy,
                       color=J.COR_LARANJA, s=70, zorder=5)
            ax.set_yticks(yy)
            ax.set_yticklabels([f"{t['titulo'][:46]}\n(n={t['n_acordaos']})"
                                for t in tops], fontsize=7.5)
            ax.axvline(float(out["global"]["taxa_acolhimento"] or 0.5),
                       color=J.COR_AZUL_ESCURO, ls="--", lw=1.2, label="taxa global")
            ax.set_xlim(-0.02, 1.02)
            ax.set_xlabel("taxa de acolhimento (IC 95% de Wilson)")
            ax.set_title("Acolhimento por tópico de semelhança")
            ax.legend(fontsize=8)
            fig.savefig(J.DIR_FIGURAS / "taxa_por_topico.png")
            plt.close(fig)

    # 6. CADEIA DE REDUÇÃO DO CORPUS. Esta figura era desenhada à mão e o README
    #    a listava como pendência: mostrava 459/426/423 depois de o corpus já ter
    #    mudado, dentro de um capítulo que dizia outra coisa. Uma figura que não
    #    se regenera junto com os números é uma afirmação sem fonte — passa a ser
    #    lida de `01_relatorio_coleta.json`, na mesma rodada que tudo o mais.
    try:
        rel = json.loads((J.DIR_RESULTADOS / "01_relatorio_coleta.json")
                         .read_text(encoding="utf-8"))
        cad = rel.get("cadeia_reducao") or {}
        cont = rel.get("contadores_entrada") or {}
        n_ent = int(cad.get("entrada") or 0)
        n_cur = int(cad.get("saida") or 0)
        n_nuc = int(cont.get("pertinencia_nucleo") or 0)
        n_ana = int(out["metadados"]["n_analisado"])
        dups = int(out["metadados"]["duplicatas_removidas"])
        degraus = [
            ("Coletados no e-SAJ\n(inteiro teor, 2015-2026)", n_ent, ""),
            ("Sobreviveram à triagem\ntemática", n_cur,
             f"− {n_ent - n_cur} descartados por matéria"),
            ("Camada de núcleo", n_nuc, f"− {n_cur - n_nuc} societário amplo"),
            ("Analisados", n_ana, f"− {dups} duplicatas exatas"),
        ]
        fig, ax = plt.subplots(figsize=(7.8, 3.6))
        y = range(len(degraus))[::-1]
        largura = [d[1] for d in degraus]
        ax.barh(list(y), largura, color=J.COR_AZUL_ESCURO, height=0.55)
        for yy, (rot, n, nota) in zip(y, degraus):
            ax.text(n + n_ent * 0.012, yy, f"{n:,}".replace(",", "."),
                    va="center", fontsize=10, fontweight="bold")
            if nota:
                ax.text(n + n_ent * 0.085, yy, nota, va="center", fontsize=7.5,
                        color=J.COR_LARANJA)
        ax.set_yticks(list(y))
        ax.set_yticklabels([d[0] for d in degraus], fontsize=8)
        ax.set_xlim(0, n_ent * 1.42)
        ax.set_xticks([])
        for lado in ("top", "right", "bottom"):
            ax.spines[lado].set_visible(False)
        motivos = [(k.replace("motivo_", "").replace("_", " "), v)
                   for k, v in cont.items() if k.startswith("motivo_")
                   and "nucleo" not in k and "amplo" not in k]
        motivos.sort(key=lambda kv: -kv[1])
        if motivos:
            ax.text(0, -0.85, "Motivos do descarte:   " + "     ".join(
                f"{v} {k}" for k, v in motivos[:4]),
                fontsize=7, color="#555555", transform=ax.get_yaxis_transform())
        ax.set_title("Cadeia de redução do corpus: cada degrau é auditável")
        fig.savefig(J.DIR_FIGURAS / "fluxo_corpus.png")
        plt.close(fig)
    except Exception as exc:                                   # pragma: no cover
        log.warning("Cadeia de redução não gerada: %s", exc)

    log.info("Figuras gravadas em %s", J.DIR_FIGURAS)


# ===========================================================================
# 5. ETAPA DOSSIÊ E TABELAS — os artefatos de escrita do TCC
# ===========================================================================
# Migrados para cá porque o 03 passou a ser o gerador de peça (etapas 1, 2 e 4 da
# matriz metodológica). Dossiê e tabelas são saída da ANÁLISE do corpus, então
# pertencem a este script; a peça é saída do CASO CONCRETO e pertence ao outro.

ARQ_DOSSIE_MD = J.DIR_RESULTADOS / "dossie_quebra_societaria.md"
ARQ_DOSSIE_HTML = J.DIR_RESULTADOS / "dossie_quebra_societaria.html"
DIR_TABELAS = J.DIR_RESULTADOS / "tabelas_latex"

AVISO = (
    "Estimativa estatística por semelhança textual com acórdãos do TJCE. Não é "
    "aconselhamento jurídico nem previsão do comportamento de julgadores: o "
    "desfecho real depende de fatos, provas e circunstâncias que a ementa não "
    "captura, e as taxas aqui reportadas são associativas, não causais."
)


def _carregar_para_dossie(camadas=("nucleo", "amplo")):
    regs, meta_corpus = J.carregar_corpus(J.CORPUS_CURADO, camadas=camadas)
    if not J.TOPICOS_SEMELHANCA.exists():
        raise FileNotFoundError(
            f"{J.TOPICOS_SEMELHANCA} não existe. Rode: --etapa topicos antes.")
    tops = json.loads(J.TOPICOS_SEMELHANCA.read_text(encoding="utf-8"))
    juri = (json.loads(J.JURIMETRIA_JSON.read_text(encoding="utf-8"))
            if J.JURIMETRIA_JSON.exists() else {})
    return regs, meta_corpus, tops, juri


def _pct(x: float | None) -> str:
    return "n/d" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.1%}"


def _ic(par) -> str:
    if not par:
        return ""
    return f"[{par[0]:.1%}; {par[1]:.1%}]"


def _leitura_do_ic(taxa: float | None, ic, taxa_global: float | None) -> str:
    """
    Traduz o intervalo em afirmação defensável.

    É a peça que faltava: o trabalho anterior exibia rankings ordenados por taxa
    bruta como se fossem diferenças substantivas, ao lado de um teste que
    concluía homogeneidade. Aqui a leitura é explícita e conservadora.
    """
    if taxa is None or not ic or taxa_global is None:
        return "Sem desfecho suficiente para leitura estatística."
    lo, hi = ic
    largura = hi - lo
    if lo > taxa_global:
        base = ("Acolhimento **acima** da média do corpus, com o intervalo "
                "inteiramente acima dela.")
    elif hi < taxa_global:
        base = ("Acolhimento **abaixo** da média do corpus, com o intervalo "
                "inteiramente abaixo dela.")
    else:
        base = ("O intervalo **contém** a taxa global: não há evidência de que "
                "este tópico decida diferente do conjunto.")
    if largura > 0.45:
        base += (" O intervalo é largo (n pequeno) — trate como indicativo, não "
                 "como estimativa precisa.")
    return base


# ===========================================================================
# MODO DOSSIÊ
# ===========================================================================

def _bloco_topico(t: dict, taxa_global: float | None, n_exemplares: int) -> str:
    L: list[str] = []
    L.append(f"### Tópico {t['topico_id']} — {t['titulo']}\n")

    if t.get("enunciado"):
        L.append(f"> **Tese comum.** {t['enunciado']}\n")

    # ---- números, sempre com IC -------------------------------------------
    L.append(f"**Jurimetria do tópico.** {t['n_acordaos']} acórdãos "
             f"({t['n_com_desfecho_valido']} com mérito julgado). "
             f"Taxa de acolhimento **{_pct(t.get('taxa_acolhimento'))}** "
             f"{_ic(t.get('ic95_acolhimento'))}. "
             f"Coesão interna do agrupamento: {t.get('coesao_media', 0):.2f}.\n")
    L.append(f"*Leitura:* {_leitura_do_ic(t.get('taxa_acolhimento'), t.get('ic95_acolhimento'), taxa_global)}\n")

    # ---- quem julgou -------------------------------------------------------
    L.append("**Quem julgou.**\n")
    if t.get("tribunais") and len(t["tribunais"]) > 1:
        L.append("- Tribunais: " + "; ".join(
            f"{J.TRIBUNAIS[tr]['sigla']} ({n})" for tr, n in t["tribunais"]
            if tr in J.TRIBUNAIS) + "\n")
    if t.get("camaras"):
        L.append("- Órgãos: " + "; ".join(f"{c} ({n})" for c, n in t["camaras"][:6]) + "\n")
    if t.get("relatores"):
        L.append("- Relatores: " + "; ".join(
            f"{r.title()} ({n})" for r, n in t["relatores"][:8]) + "\n")
    if t.get("votacao"):
        total_v = sum(n for _, n in t["votacao"])
        unan = dict(t["votacao"]).get("unanimidade", 0)
        L.append(f"- Votação: {unan}/{total_v} unânimes"
                 + (f" — " + "; ".join(f"{v} ({n})" for v, n in t["votacao"]
                                       if v != "unanimidade") if len(t["votacao"]) > 1 else "")
                 + "\n")
    L.append("")

    # Aviso de rito ANTES dos pontos de semelhança: se o grupo se formou pelo
    # recurso e não pela tese, isso muda a leitura de tudo o que vem depois.
    if t.get("aviso_rito"):
        L.append(f"> ⚠️ **Atenção.** {t['aviso_rito']}\n")

    # ---- pontos de semelhança resumidos -----------------------------------
    L.append("**Pontos de semelhança.**\n")
    if t.get("criterio_comum"):
        L.append(f"- *Critério que une as decisões:* {t['criterio_comum']}\n")
    if t.get("termos_distintivos"):
        L.append(f"- *Vocabulário distintivo do grupo:* "
                 f"{', '.join(t['termos_distintivos'][:8])}\n")
    if t.get("taxonomia_dominante"):
        L.append("- *Institutos em jogo:* " + "; ".join(
            f"{k.replace('_', ' ')} ({n})" for k, n in t["taxonomia_dominante"]) + "\n")
    if t.get("dispositivos_frequentes"):
        L.append("- *Base normativa recorrente:* " + "; ".join(
            f"{d} ({n})" for d, n in t["dispositivos_frequentes"][:8]) + "\n")
    if t.get("sumulas_frequentes"):
        L.append("- *Súmulas:* " + "; ".join(
            f"{s} ({n})" for s, n in t["sumulas_frequentes"]) + "\n")
    L.append("")

    # ---- critério de apuração de haveres (capítulo 3.1) -------------------
    if t.get("criterio_haveres_adotado"):
        L.append("**Critério de apuração de haveres.**\n")
        L.append("- *Adotado:* " + "; ".join(
            f"{c.replace('_', ' ')} ({n})" for c, n in t["criterio_haveres_adotado"]) + "\n")
        if t.get("criterio_haveres_rejeitado"):
            L.append("- *Afastado:* " + "; ".join(
                f"{c.replace('_', ' ')} ({n})" for c, n in t["criterio_haveres_rejeitado"]) + "\n")
        L.append("")

    # ---- deveres societários reconhecidos violados ------------------------
    if t.get("deveres_violados"):
        L.append("**Deveres societários que o colegiado reconheceu violados.**\n")
        L.append("- " + "; ".join(f"{d.replace('_', ' ')} ({n})"
                                  for d, n in t["deveres_violados"]) + "\n")
        L.append("")

    # ---- os elementos de Toulmin do grupo ---------------------------------
    al = _dedup_frases(t.get("alegacoes", []))[:4]
    if al:
        L.append("**Alegação recorrente (*claim*).**\n")
        L.extend(f"- {x}\n" for x in al)
        L.append("")
    rs = _dedup_frases(t.get("respaldos", []))[:4]
    if rs:
        L.append("**Respaldo invocado (*backing*).**\n")
        L.extend(f"- {x}\n" for x in rs)
        L.append("")
    if t.get("qualificadores_enunciados"):
        qs = _dedup_frases(t["qualificadores_enunciados"])[:4]
        if qs:
            L.append("**Como o próprio colegiado modaliza (*qualifier* enunciado).**\n")
            L.extend(f"- {x}\n" for x in qs)
            L.append("")
    if t.get("papel_do_acordao"):
        L.append("**Papel do acórdão na estrutura do argumento.** " + "; ".join(
            f"{pp.replace('_', ' ')} ({nn})" for pp, nn in t["papel_do_acordao"]) + "\n")
    cob = t.get("cobertura_toulmin_media")
    trf = t.get("taxa_com_refutacao")
    if cob is not None or trf is not None:
        L.append(f"*Cobertura média dos seis elementos: "
                 f"{f'{cob:.0%}' if cob is not None else 'n/d'}; "
                 f"acórdãos com refutação explícita: "
                 f"{f'{trf:.0%}' if trf is not None else 'n/d'}.*\n")

    # ---- contexto para argumentação ---------------------------------------
    # Esta seção vive dos campos de Toulmin extraídos por LLM na etapa `teses`.
    # Sem eles o cabeçalho saía sozinho, e um título seguido de nada lê como
    # falha de geração — não como "esta etapa não foi executada".
    gar = _dedup_frases(t.get("garantias", []))[:5]
    ref = _dedup_frases(t.get("refutacoes", []))[:4]
    venc = _dedup_frases(t.get("teses_vencidas", []))[:4]
    div = t.get("divergencia_interna")
    if not (gar or ref or venc or div):
        L.append("**Contexto para argumentação.** *Indisponível para este tópico: "
                 "depende dos elementos de Toulmin extraídos na etapa `teses` "
                 "(`python 02_analisar.py --etapa teses`), que requer chave de LLM. "
                 "Os pontos de semelhança acima são determinísticos e independem "
                 "dessa etapa.*\n")
    else:
        L.append("**Contexto para argumentação.**\n")
        if gar:
            L.append("*A favor — garantias que o tribunal aceita:*\n")
            L.extend(f"- {g}\n" for g in gar)
        if ref:
            L.append("\n*Limites — ressalvas que o próprio tribunal reconhece:*\n")
            L.extend(f"- {r}\n" for r in ref)
        if venc:
            L.append("\n*Contra — teses que foram rejeitadas neste tópico:*\n")
            L.extend(f"- {v}\n" for v in venc)
        if div:
            L.append(f"\n*Tensão interna ao tópico:* {div}\n")
    L.append("")

    # ---- acórdãos-âncora ---------------------------------------------------
    L.append(f"**Acórdãos que fundaram a conclusão** "
             f"(ordenados por centralidade no tópico):\n")
    for i, m in enumerate(t["membros"][:n_exemplares], 1):
        L.append(f"{i}. {m['citacao']}")
        if m.get("tese_vencedora"):
            L.append(f"   - *Tese:* {m['tese_vencedora']}")
        if m.get("ratio_decidendi"):
            L.append(f"   - *Ratio decidendi:* {m['ratio_decidendi']}")
        tou = m.get("toulmin") or {}
        if tou.get("garantia"):
            L.append(f"   - *Garantia (warrant):* {tou['garantia']}")
        if tou.get("respaldo"):
            L.append(f"   - *Respaldo (backing):* {tou['respaldo']}")
        if tou.get("qualificador"):
            L.append(f"   - *Qualificador enunciado:* {tou['qualificador']}")
        if tou.get("refutacao"):
            L.append(f"   - *Refutação reconhecida:* {tou['refutacao']}")
        if m.get("papel_do_acordao"):
            L.append(f"   - *Papel:* {m['papel_do_acordao'].replace('_', ' ')}")
        if m.get("criterio_haveres") and m["criterio_haveres"] != "nao_tratou":
            L.append(f"   - *Critério de haveres:* "
                     f"{m['criterio_haveres'].replace('_', ' ')}")
        if m.get("trecho_base"):
            gnd = m.get("grounding") or {}
            lit = gnd.get("literal")
            marca = ("" if lit is True
                     else " ⚠ **NÃO CONFERIDO no acórdão — trate como paráfrase**"
                     if lit is False else " *(conferência não disponível)*")
            L.append(f"   - *Trecho citado:* “{m['trecho_base']}”{marca}")
        L.append(f"   - *Desfecho:* {m['desfecho']}"
                 + (f" · votação {m['votacao']}" if m.get("votacao") else "")
                 + f" · centralidade {m['centralidade']:.2f}")
        L.append("")
    restantes = len(t["membros"]) - n_exemplares
    if restantes > 0:
        L.append(f"*Demais {restantes} acórdãos do tópico: "
                 + ", ".join(m["numero_processo"] for m in t["membros"][n_exemplares:])
                 + ".*\n")
    return "\n".join(L)


def _dedup_frases(frases: list[str], limiar: float = 0.7) -> list[str]:
    """Remove paráfrases quase idênticas por sobreposição de tokens."""
    saida: list[str] = []
    for f in frases:
        f = (f or "").strip()
        if len(f.split()) < 4:
            continue
        toks = set(J.normalizar(f).split())
        if any(len(toks & set(J.normalizar(g).split())) / max(len(toks), 1) > limiar
               for g in saida):
            continue
        saida.append(f)
    return saida


def _bloco_auditoria_vazamento(aud: dict | None) -> str:
    """
    Transforma a auditoria anti-vazamento em duas linhas verificáveis do dossiê.

    A diferença entre "apliquei a máscara" e "a máscara foi verificada" é esta
    função: a primeira é uma alegação sobre o código, a segunda é um número que
    a banca pode conferir contra o corpus.
    """
    if not isinstance(aud, dict) or not aud:
        return ""
    n = aud.get("n_textos", 0)
    res = aud.get("residuo_token", 0)
    linhas = [
        f"- **Condição 1 (token)** — textos que entraram no cálculo de "
        f"similaridade ainda contendo vocabulário de desfecho: **{res} de {n}**."
        + ("" if res == 0 else
           f" ⚠️ Resíduo diferente de zero: os índices {aud.get('indices_com_residuo')} "
           f"foram remascarados antes do agrupamento.")
        + (" Máscara reaplicada sobre os campos vindos do LLM."
           if aud.get("mascara_reaplicada") else "")
    ]
    so_cauda, fora = aud.get("so_na_cauda"), aud.get("fora_da_cauda")
    if so_cauda is not None:
        conc = aud.get("concordancia_zona")
        linhas.append(
            f"- **Condição 2 (zona)** — nos {aud.get('n_fonte', 0)} documentos de "
            f"origem, o vocabulário de desfecho aparece **somente na cauda "
            f"(últimos {aud.get('cauda')} caracteres) em {so_cauda}** e **também "
            f"no corpo em {fora}**; sem qualquer ocorrência em "
            f"{aud.get('sem_vocabulario')}"
            + (f" ({aud['curtos_para_zona']} curtos demais para o corte de cauda "
               f"ter sentido, fora da conta)" if aud.get("curtos_para_zona") else "")
            + f". Concordância entre a máscara por "
            f"token e o corte da zona decisória: "
            + (f"**{conc:.0%}**." if isinstance(conc, float) else "n/d.")
            # A leitura muda de sinal conforme o número, e as duas leituras
            # interessam à defesa: concordância alta = duas vias independentes
            # chegando ao mesmo lugar; concordância baixa = a máscara por token
            # está fazendo um trabalho que o corte de cauda NÃO faria.
            + (" Concordância alta significa que cortar a cauda levaria ao mesmo "
               "resultado: duas vias independentes sustentando o controle."
               if isinstance(conc, float) and conc >= 0.5 else
               " Concordância baixa é o achado relevante aqui: o vocabulário de "
               "desfecho **não fica confinado ao dispositivo** — o relatório "
               "recita o resultado da sentença e o voto antecipa a conclusão. "
               "Logo, cortar a cauda seria insuficiente, e é a máscara por token "
               "que efetivamente impede o vazamento."
               if isinstance(conc, float) else "")
        )
    return "".join(f"{l}\n" for l in linhas)


def etapa_dossie(args) -> None:
    regs, meta_corpus, tops, juri = _carregar_para_dossie(tuple(args.camadas))
    topicos = tops.get("topicos", [])
    meta_top = tops.get("metadados", {})
    taxa_global = (juri.get("global") or {}).get("taxa_acolhimento")

    # Numeração AUTOMÁTICA: as seções 6 a 9 são condicionais, e com títulos
    # fixos o sumário do dossiê pulava números (1,2,3,4,5,6,7,10) — que é o que
    # a banca vê primeiro no PDF.
    _sec = [0]

    def secao(titulo: str) -> str:
        _sec[0] += 1
        return f"## {_sec[0]}. {titulo}" + chr(10)

    L: list[str] = []
    L.append("# Dossiê jurimétrico — quebra do vínculo societário\n")
    # A camada tem de aparecer no cabeçalho: o corpus curado tem núcleo + amplo,
    # e a análise roda por padrão só no núcleo. Sem essa informação a seção 1
    # mostra "saída 66" e o cabeçalho "58 acórdãos", e a divergência parece erro.
    _cam = ", ".join(args.camadas)
    L.append(f"*Gerado em {datetime.now():%d/%m/%Y às %H:%M} · "
             f"corpus `{meta_corpus.get('hash_corpus', 's/hash')}` · "
             f"{len(regs)} acórdãos analisados (camada: {_cam}) de "
             f"{meta_corpus.get('n_registros', len(regs))} curados*\n")
    L.append(f"> {AVISO}\n")
    L.append("---\n")

    # ---- sumário metodológico e cadeia de redução -------------------------
    L.append(secao('O corpus'))
    cadeia = meta_corpus.get("cadeia_reducao", {})
    if cadeia:
        L.append("**Cadeia de redução** (auditável, gravada nos metadados do corpus):\n")
        L.append("| etapa | n |")
        L.append("|---|---:|")
        for k, v in cadeia.items():
            L.append(f"| {k.replace('_', ' ')} | {v} |")
        # Último degrau da cadeia: o recorte de camada feito NESTA análise. Sem
        # ele a tabela termina em "saída 66" e o resto do dossiê fala de 58.
        L.append(f"| **analisados (camada: {_cam})** | **{len(regs)}** |")
        L.append("")
        _fora = int(cadeia.get("saida", len(regs))) - len(regs)
        if _fora > 0:
            L.append(f"> Os {_fora} acórdãos da camada `amplo` ficam fora desta "
                     f"análise por decisão de recorte, não por falha de coleta: "
                     f"continuam no corpus curado e podem ser incluídos com "
                     f"`--camadas nucleo amplo`.\n")
    fontes = meta_corpus.get("fonte_texto", {})
    if fontes:
        total = sum(fontes.values())
        # Rótulo preciso: esses contadores são do corpus CURADO (66), não do
        # subconjunto analisado (58) — dizer "analisado" aqui contradiz a linha
        # de cima da própria seção.
        L.append("**Fonte do texto no corpus curado:** " + "; ".join(
            f"{k} — {v} ({v / total:.0%})" for k, v in fontes.items()) + ".\n")
        if fontes.get("pdf", 0) < 0.8 * total:
            L.append("> **Ressalva.** Parte do corpus não usa inteiro teor de PDF. "
                     "Afirmações sobre dispositivo, composição do colegiado e votação "
                     "só são confiáveis nos registros com `fonte_texto = pdf`.\n")

    # Cauda espúria: registro explícito de um problema que alterou o desfecho de
    # 82 dos 128 documentos. Tem de aparecer no dossiê, não só no log.
    _cs = meta_corpus.get("contadores_saida") or {}
    _cortados = _cs.get("cauda_espuria_cortada", 0)
    if _cortados:
        L.append(
            f"**Controle de integridade do texto.** Em **{_cortados}** documentos "
            f"havia, depois do rodapé do e-SAJ que encerra o inteiro teor, um "
            f"bloco adicional de cerca de 480 caracteres no formato “Ante o "
            f"exposto, ACORDAM os Desembargadores integrantes da Nª Câmara… "
            f"Participaram do julgamento…”. Esse bloco **não pertence ao "
            f"documento**: o rodapé imediatamente anterior cita o próprio número "
            f"do processo, e o bloco apresenta traços impossíveis num acórdão real "
            f"— desembargador repetido na lista de participantes "
            f"({_cs.get('cauda_sinal_participante_repetido', 0)} casos), "
            f"provimento “ao apelo” em embargos de declaração e agravos "
            f"({_cs.get('cauda_sinal_provimento_ao_apelo', 0)} casos) e data "
            f"genérica em todos. Como a segmentação toma o ÚLTIMO marcador de "
            f"dispositivo, dele vinham o desfecho, a votação e a composição do "
            f"colegiado. O bloco foi removido antes de qualquer cálculo.\n")
        _ok = _cs.get("coerencia_ementa_ok", 0)
        _div = _cs.get("coerencia_ementa_divergente", 0)
        if _ok + _div:
            L.append(
                f"> **Verificação independente do rótulo.** Nos {_ok + _div} "
                f"acórdãos em que a própria ementa declara o resultado do recurso, "
                f"o desfecho lido no dispositivo coincide com o declarado em "
                f"**{_ok}** e divergem **{_div}** "
                f"(**{_ok / (_ok + _div):.0%}** de concordância). Antes da remoção "
                f"da cauda, essa concordância era de 45%.\n")
        L.append(
            "> **Limitação que decorre disso.** A lista de participantes do "
            "julgamento constava apenas daquele bloco. O acórdão resumido do "
            "e-SAJ traz relator, presidência e votação, mas **não** a composição "
            "completa do colegiado — logo o trabalho não afirma quantos "
            "desembargadores participaram de cada julgamento.\n")

    g = juri.get("global") or {}
    if g:
        L.append(f"**Taxa global de acolhimento:** {_pct(g.get('taxa_acolhimento'))} "
                 f"{_ic(g.get('ic95'))}, sobre {g.get('n_validos')} acórdãos com mérito "
                 f"julgado ({g.get('excluidos_do_denominador')} excluídos do denominador: "
                 f"recurso não conhecido não tem mérito).\n")
        if g.get("distribuicao_desfecho"):
            L.append("| desfecho | n |")
            L.append("|---|---:|")
            for k, v in sorted(g["distribuicao_desfecho"].items(), key=lambda kv: -kv[1]):
                L.append(f"| {k} | {v} |")
            L.append("")

        # A taxa global é uma MÉDIA DE COISAS DIFERENTES. Apelação, agravo e
        # embargos de declaração têm probabilidade de acolhimento
        # estruturalmente distinta, e a composição do corpus determina a média.
        # Publicar a global sem esta decomposição convida a banca a ler como
        # "chance de vencer a tese" o que é, em parte, a proporção de embargos.
        _cl = (juri.get("por_grupo") or {}).get("classe")
        if _cl:
            L.append("**A taxa global é uma média de recursos diferentes.** "
                     "Decomposta por classe processual:\n")
            L.append("| classe | n | acolhimento | IC 95% |")
            L.append("|---|---:|---:|---|")
            _num = {"n", "k", "taxa", "ic_inf", "ic_sup"}
            for r in sorted(_cl, key=lambda x: -x.get("n", 0)):
                # A coluna do rótulo tem o nome da variável agrupada ("classe"),
                # não "grupo": ler uma chave fixa imprimia "?" na tabela.
                _rot = next((str(v) for kk, v in r.items()
                             if kk not in _num and isinstance(v, str)), "?")
                L.append(f"| {_rot} | {r.get('n', 0)} | "
                         f"{_pct(r.get('taxa'))} | "
                         f"{_ic([r.get('ic_inf'), r.get('ic_sup')])} |")
            L.append("")
            _het = (juri.get("por_grupo") or {}).get("classe_heterogeneidade")
            L.append(
                "> **Leitura.** A ordem é a que o processo civil prevê: embargos "
                "de declaração são o recurso de menor acolhimento (não devolvem "
                "o mérito), o agravo fica no meio e a apelação é o mais acolhido. "
                + (f"O teste de heterogeneidade entre classes dá p = "
                   f"{_het['p_valor']:.4f}, que **não** é significativo neste n — "
                   f"a ordenação é descritiva, não um efeito estabelecido. "
                   if _het else "")
                + "O que se pode afirmar é mais simples e mais seguro: **a taxa "
                  "global não mede a força da tese societária**, porque mistura "
                  "recursos com devolutividade diferente. Comparações de tese só "
                  "se fazem dentro da mesma classe.\n")

    # ---- como os tópicos foram formados -----------------------------------
    L.append(secao('Como os tópicos de semelhança foram formados'))
    _sil = meta_top.get("silhueta")
    _lim = meta_top.get("limiar_distancia")
    L.append(
        "- Unidade agrupada: a **estrutura do argumento** de cada acórdão "
        "(alegação + garantia + respaldo + refutação), não a narrativa fática. "
        "Os `dados` ficam fora de propósito: incluí-los faz o agrupamento reunir "
        "casos do mesmo ramo de atividade em vez de casos da mesma tese.\n"
        f"- Representação: `{meta_top.get('metodo_embedding', 'n/d')}`.\n"
        f"- Algoritmo: {meta_top.get('algoritmo', 'n/d')}.\n"
        f"- Seleção: {meta_top.get('modo_selecao', 'n/d')}, "
        f"limiar de distância {f'{_lim:.3f}' if isinstance(_lim, (int, float)) else 'n/d'}, "
        f"silhueta {f'{_sil:.3f}' if isinstance(_sil, (int, float)) else 'n/d'}, "
        f"cobertura {meta_top.get('cobertura', 0):.0%}.\n"
        f"- Máscara anti-vazamento do desfecho aplicada antes de qualquer cálculo "
        f"de similaridade: **{meta_top.get('mascara_desfecho_aplicada')}**. Sem "
        f"ela, acórdãos que terminam em \u201cRECURSO DESPROVIDO\u201d se "
        f"agrupariam pelo desfecho, e não pela tese.\n"
        f"{_bloco_auditoria_vazamento(meta_top.get('auditoria_vazamento'))}"
        f"- Acórdãos fora de tópico (grupo menor que o mínimo de "
        f"{meta_top.get('min_topico', '?')}): "
        f"{meta_top.get('n_fora_de_topico', 0)}. Reportados, não descartados em "
        f"silêncio.\n")
    if meta_top.get("aviso"):
        L.append(f"> {meta_top['aviso']}\n")

    # ---- panorama comparativo ---------------------------------------------
    L.append(secao('Panorama dos tópicos'))
    L.append("| # | tópico | n | acolhimento | IC 95% | órgão predominante |")
    L.append("|---:|---|---:|---:|---|---|")
    for t in sorted(topicos, key=lambda x: -(x.get("taxa_acolhimento") or -1)):
        cam = t["camaras"][0][0] if t.get("camaras") else "—"
        L.append(f"| {t['topico_id']} | {t['titulo']} | {t['n_acordaos']} | "
                 f"{_pct(t.get('taxa_acolhimento'))} | {_ic(t.get('ic95_acolhimento'))} | "
                 f"{cam} |")
    L.append("")

    # ---- os tópicos --------------------------------------------------------
    L.append(secao('Tópicos em detalhe'))
    for t in sorted(topicos, key=lambda x: -x["n_acordaos"]):
        L.append(_bloco_topico(t, taxa_global, args.exemplares))
        L.append("---\n")

    # ---- quem julga: seção própria ----------------------------------------
    sh = juri.get("shrinkage_relator")
    _cam_tab = (juri.get("por_grupo") or {}).get("camara")
    if sh or _cam_tab or juri.get("unanimidade"):
        L.append(secao("Quem julga"))
    if sh:
        L.append(f"**Heterogeneidade entre relatores.** Teste de razão de "
                 f"verossimilhança na fronteira: G² = {sh['lrt']['G2']:.2f}, "
                 f"p = {sh['lrt']['p_valor']:.4f} "
                 f"({sh['n_relatores']} relatores, κ = {sh['kappa']:.1f}).\n")
        if sh["lrt"]["p_valor"] > 0.05:
            L.append("> **Conclusão que precisa constar do texto.** Não há evidência "
                     "de que os relatores decidam de forma diferente entre si: a "
                     "variação observada nas taxas brutas é compatível com flutuação "
                     "amostral. Ranking de relator por taxa bruta, nesse cenário, é "
                     "artefato — motivo pelo qual este dossiê apresenta funnel plot "
                     "e taxas encolhidas, e não ranking ordenado.\n")
        else:
            L.append("> Há evidência de heterogeneidade entre relatores. Ainda assim, "
                     "as taxas devem ser lidas **encolhidas**, com o intervalo de "
                     "credibilidade — a taxa bruta de um relator com n pequeno é "
                     "estimativa ruim.\n")
        if sh.get("aviso"):
            L.append(f"> {sh['aviso']}\n")
        tab = pd.DataFrame(sh["tabela"])
        L.append("| relator | n | taxa bruta | taxa encolhida | IC condicional |")
        L.append("|---|---:|---:|---:|---|")
        for r in tab.head(args.top_relatores).itertuples():
            L.append(f"| {r.relator.title()} | {int(r.n)} | {r.taxa_bruta:.1%} | "
                     f"{r.taxa_encolhida:.1%} | "
                     f"[{r.cred_inf:.1%}; {r.cred_sup:.1%}] |")
        L.append(f"\n*{sh['nota_metodologica']}*\n")

    cam = (juri.get("por_grupo") or {}).get("camara")
    if cam:
        L.append("\n**Por câmara — a unidade colegiada, que é o sujeito real da "
                 "decisão.**\n")
        L.append("| câmara | n | acolhimento | IC 95% |")
        L.append("|---|---:|---:|---|")
        for r in cam:
            L.append(f"| {r['camara']} | {int(r['n'])} | {r['taxa']:.1%} | "
                     f"[{r['ic_inf']:.1%}; {r['ic_sup']:.1%}] |")
        het = (juri.get("por_grupo") or {}).get("camara_heterogeneidade")
        if het:
            L.append(f"\nHeterogeneidade entre câmaras: X² = {het['X2']:.2f}, "
                     f"p = {het['p_valor']:.4f} (Monte Carlo, {het['n_sim']:,} "
                     f"réplicas — não assintótico, porque com essas frequências "
                     f"esperadas o qui-quadrado assintótico não vale).\n")

    unan = juri.get("unanimidade")
    if unan:
        L.append(f"\n**Unanimidade.** {unan['proporcao_nao_unanime']:.1%} das decisões "
                 f"não são unânimes (cobertura do campo: "
                 f"{unan['cobertura_votacao']:.0%} do corpus).\n")
        L.append("| votação | n | acolhimento | IC 95% |")
        L.append("|---|---:|---:|---|")
        for r in unan["tabela"]:
            L.append(f"| {r['votacao']} | {int(r['n'])} | {r['taxa']:.1%} | "
                     f"[{r['ic_inf']:.1%}; {r['ic_sup']:.1%}] |")
        L.append("")

    # ---- modelo e multiplicidade ------------------------------------------
    lg = juri.get("logit")
    if lg and "variaveis" in lg:
        L.append(secao('Razões de chance ajustadas'))
        L.append(f"n = {lg['n']}, taxa base {lg['taxa_base']:.1%}, "
                 f"pseudo-R² de McFadden {lg['pseudo_r2_mcfadden']:.3f}, "
                 f"convergiu: {lg['convergiu']}.\n")
        L.append("| variável | OR | IC 95% | p |")
        L.append("|---|---:|---|---:|")
        for v in lg["variaveis"]:
            alerta = " ⚠" if v["suspeita_separacao"] else ""
            L.append(f"| {v['variavel']} | {v['odds_ratio']:.2f}{alerta} | "
                     f"[{v['or_ic_inf']:.2f}; {v['or_ic_sup']:.2f}] | "
                     f"{v['p_valor']:.4f} |")
        excluidas = [k for k, d in lg.get("diagnostico_separacao", {}).items()
                     if d.get("excluido")]
        if excluidas:
            L.append(f"\n*Preditores excluídos por célula rara (risco de separação "
                     f"quase completa): {', '.join(excluidas)}.*\n")
        L.append(f"\n*{lg['nota_metodologica']}*\n")

    mult = juri.get("multiplicidade")
    if mult:
        L.append(secao('Controle de multiplicidade'))
        L.append(f"{mult['metodo']} sobre {len(mult['testes'])} testes.\n")
        L.append("| teste | p | q | sobrevive a FDR 5% |")
        L.append("|---|---:|---:|:---:|")
        for t in mult["testes"]:
            L.append(f"| {t['teste']} | {t['p']:.4f} | {t['q']:.4f} | "
                     f"{'sim' if t['rejeitada'] else 'não'} |")
        L.append(f"\n*{mult['nota']}*\n")

    ch = juri.get("criterio_haveres")
    if ch and ch.get("n"):
        L.append(secao('A controvérsia do critério de apuração de haveres'))
        L.append(f"{ch['n']} acórdãos decidem sobre critério de apuração "
                 f"(art. 606 do CPC).\n")
        L.append("| critério adotado | n |")
        L.append("|---|---:|")
        for k, v in sorted(ch["distribuicao"].items(), key=lambda kv: -kv[1]):
            L.append(f"| {k.replace('_', ' ')} | {v} |")
        L.append("")
        if ch.get("criterios_afastados"):
            L.append("**Critérios expressamente afastados:** " + "; ".join(
                f"{k.replace('_', ' ')} ({v})"
                for k, v in ch["criterios_afastados"].items()) + ".\n")
        div = ch.get("divergencia_stj_tjce")
        if div and "chi2" in div:
            L.append(f"**STJ versus TJCE.** χ² = {div['chi2']}, "
                     f"p = {div['p_valor']:.4f}, gl = {div['graus_liberdade']}.")
            if div.get("aviso"):
                L.append(f" {div['aviso']}")
            L.append("")
        if ch.get("acolhimento_por_criterio"):
            L.append("| critério | n | acolhimento | IC 95% |")
            L.append("|---|---:|---:|---|")
            for r in ch["acolhimento_por_criterio"]:
                L.append(f"| {r['criterio'].replace('_', ' ')} | {int(r['n'])} | "
                         f"{r['taxa']:.1%} | [{r['ic_inf']:.1%}; {r['ic_sup']:.1%}] |")
            L.append("")
        if ch.get("fidelidade_rotulo_llm"):
            f = ch["fidelidade_rotulo_llm"]
            L.append(f"**Fidelidade do rótulo automático:** em "
                     f"{f['taxa_confirmada_por_regex']:.0%} dos casos o critério que "
                     f"o modelo afirmou é encontrado no texto por regra "
                     f"determinística (n = {f['n']}).\n")
        if ch.get("fundamentos_amostra"):
            L.append("**Fundamentos invocados para a escolha do critério:**\n")
            for f in ch["fundamentos_amostra"][:8]:
                L.append(f"- *{f['criterio'].replace('_', ' ')}:* {f['fundamento']}")
                L.append(f"  - {f['citacao']}")
            L.append("")
        L.append(f"*{ch['nota_metodologica']}*\n")

    conc = juri.get("concordancia_regra_llm")
    if conc:
        L.append(secao('Validação da rotulagem automática'))
        L.append(f"Concordância entre a regra determinística e o anotador LLM: "
                 f"κ de Cohen = **{conc['kappa']:.3f}** "
                 f"[{conc['ic95'][0]:.3f}; {conc['ic95'][1]:.3f}] "
                 f"(n = {conc['n']}), acurácia bruta {conc['acuracia_bruta']:.1%}.\n")
        if conc.get("grounding_literal") is not None:
            L.append(f"**Fidelidade da citação do modelo:** "
                     f"{conc['grounding_literal']:.1%} dos trechos que o LLM "
                     f"apresentou como citação literal existem de fato no acórdão "
                     f"(sobreposição média de 5-gramas: "
                     f"{conc['grounding_sobreposicao_media']:.2f}). "
                     f"É a métrica que responde diretamente “o modelo inventou?”.\n")
        L.append(f"\n*{conc['nota']}*\n")

    # ---- limitações --------------------------------------------------------
    # As figuras existiam em figuras/ e o dossiê nunca as referenciava.
    figs = [
        ("desfecho_distribuicao.png", "Distribuição do desfecho dos recursos"),
        ("taxa_por_topico.png", "Acolhimento por tópico de semelhança, com IC"),
        ("taxa_por_camara.png", "Acolhimento por câmara, com IC de Wilson"),
        ("funnel_relator.png", "Funnel plot por relator"),
        ("shrinkage_relator.png", "Encolhimento empirical Bayes por relator"),
        ("evolucao_temporal.png", "Evolução trimestral do acolhimento"),
    ]
    existentes = [(f, leg) for f, leg in figs if (J.DIR_FIGURAS / f).exists()]
    if existentes:
        L.append(secao("Figuras"))
        L.append("Geradas por `--etapa jurimetria`, em `figuras/`." + chr(10))
        for f, leg in existentes:
            L.append(f"**{leg}**" + chr(10))
            L.append(f"![{leg}](../figuras/{f})" + chr(10))

    L.append(secao("Limitações a declarar na banca"))
    L.append(textwrap.dedent("""\
        1. **Unidade de análise.** Cada acórdão é uma observação. Acórdãos do
           mesmo litígio (apelação e depois embargos de declaração) não são
           independentes; duplicatas exatas de texto foram removidas antes das
           estatísticas, mas a dependência entre decisões conexas do mesmo
           processo permanece não modelada.
        2. **Rotulagem do desfecho.** É automática, por regra sobre o dispositivo
           segmentado, validada contra anotador LLM por κ de Cohen. Não é
           rotulagem humana com padrão-ouro independente.
        3. **Tópicos não são categorias dogmáticas.** São agrupamentos semânticos
           de teses extraídas por modelo de linguagem. O rótulo de cada tópico é
           uma síntese, e a coesão interna está reportada por tópico.
        4. **Associação, não causa.** Nenhuma taxa ou razão de chance aqui é
           efeito causal. As características do caso são lidas da ementa, que é
           redigida pelo julgador depois de decidir — a direção causal não é
           identificável neste desenho.
        5. **n pequeno.** Vários tópicos e relatores têm n abaixo de 15. Todo
           número vem com intervalo; intervalos largos significam ausência de
           evidência, não evidência de ausência de diferença.
        6. **Escopo.** Câmaras de Direito Privado do TJCE, na janela declarada nos
           metadados do corpus. Não generaliza para outros tribunais nem para
           primeira instância.
        """))

    ARQ_DOSSIE_MD.parent.mkdir(parents=True, exist_ok=True)
    ARQ_DOSSIE_MD.write_text("\n".join(L), encoding="utf-8")
    log.info("Dossiê Markdown: %s (%.0f KB)", ARQ_DOSSIE_MD.name,
             ARQ_DOSSIE_MD.stat().st_size / 1024)

    _gerar_html(chr(10).join(L), topicos, meta_corpus)


def _gerar_html(markdown: str, topicos: list[dict], meta: dict) -> None:
    """HTML autocontido na identidade visual, para leitura e impressão."""
    try:
        import markdown as md
        corpo = md.markdown(markdown, extensions=["tables", "fenced_code", "toc"])
    except ImportError:
        corpo = "<pre>" + html.escape(markdown) + "</pre>"

    css = f"""
    :root {{
      --escuro: {J.COR_AZUL_ESCURO}; --laranja: {J.COR_LARANJA};
      --medio: {J.COR_AZUL_MEDIO}; --claro: {J.COR_AZUL_CLARO};
      --cinza: {J.COR_CINZA};
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; background: #F4F6FA; color: var(--medio);
      font: 16px/1.65 -apple-system, "Segoe UI", Roboto, "Helvetica Neue", sans-serif; }}
    .capa {{ background: var(--escuro); color: #fff; padding: 2.6rem 2rem 2.2rem; }}
    .capa .marca {{ display: flex; align-items: center; gap: .6rem;
      font-weight: 700; font-size: 1.35rem; letter-spacing: -.02em; }}
    .capa .seta {{ display: inline-flex; align-items: center; justify-content: center;
      width: 30px; height: 30px; border-radius: 50%; background: var(--laranja);
      color: #fff; font-weight: 800; }}
    .capa .cinza {{ color: #B9C2D0; font-weight: 500; font-size: .8rem;
      letter-spacing: .18em; }}
    .capa h1 {{ margin: 1.4rem 0 .3rem; font-size: 1.95rem; line-height: 1.2; }}
    .capa p {{ margin: 0; color: #C7D0DE; font-size: .95rem; }}
    main {{ max-width: 1020px; margin: -1.4rem auto 3rem; background: #fff;
      padding: 2.4rem 2.6rem 3rem; border-radius: 10px;
      box-shadow: 0 6px 28px rgba(5,36,79,.10); }}
    h2 {{ color: var(--escuro); margin-top: 2.4rem; padding-bottom: .4rem;
      border-bottom: 2px solid #E6E9EF; font-size: 1.4rem; }}
    h3 {{ color: var(--escuro); margin-top: 2rem; font-size: 1.12rem;
      padding-left: .7rem; border-left: 4px solid var(--laranja); }}
    blockquote {{ margin: 1.1rem 0; padding: .85rem 1.1rem; background: #FFF4EE;
      border-left: 4px solid var(--laranja); border-radius: 0 6px 6px 0;
      color: var(--escuro); }}
    table {{ border-collapse: collapse; width: 100%; margin: 1.1rem 0;
      font-size: .88rem; }}
    th {{ background: var(--escuro); color: #fff; text-align: left;
      padding: .55rem .7rem; font-weight: 600; }}
    td {{ padding: .5rem .7rem; border-bottom: 1px solid #EDF0F5; }}
    tr:nth-child(even) td {{ background: #FAFBFD; }}
    ol > li {{ margin-bottom: .9rem; }}
    ol > li > ul {{ margin-top: .35rem; }}
    code {{ background: #F0F3F8; padding: .1rem .35rem; border-radius: 3px;
      font-size: .88em; }}
    em {{ color: var(--claro); }}
    strong {{ color: var(--escuro); }}
    hr {{ border: 0; border-top: 1px solid #E6E9EF; margin: 2.2rem 0; }}
    footer {{ max-width: 1020px; margin: 0 auto 2.5rem; padding: 0 2.6rem;
      color: var(--cinza); font-size: .8rem; text-align: center; }}
    @media print {{ body {{ background: #fff; }}
      main {{ box-shadow: none; margin: 0; padding: 0; }} }}
    """

    doc = f"""<!DOCTYPE html>
<html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dossiê jurimétrico — quebra do vínculo societário no TJCE</title>
<style>{css}</style></head><body>
<div class="capa">
  <div class="marca"><span class="seta">&gt;</span>pwr <span class="cinza">GESTÃO</span></div>
  <h1>Dossiê jurimétrico — quebra do vínculo societário no TJCE</h1>
  <p>{len(topicos)} tópicos de semelhança &middot;
     {meta.get('n_registros', '?')} acórdãos curados &middot;
     corpus <code style="color:#C7D0DE">{meta.get('hash_corpus', 's/hash')}</code> &middot;
     {datetime.now():%d/%m/%Y}</p>
</div>
<main>{corpo}</main>
<footer>pwrgestao.com &nbsp;|&nbsp; TCC — Jurimetria e Direito Societário &nbsp;|&nbsp;
gerado por 02_analisar.py</footer>
</body></html>"""
    ARQ_DOSSIE_HTML.write_text(doc, encoding="utf-8")
    log.info("Dossiê HTML: %s", ARQ_DOSSIE_HTML.name)


# ===========================================================================
# MODO TABELAS — apêndice pronto para o LaTeX
# ===========================================================================

def etapa_tabelas(args) -> None:
    regs, meta, tops, juri = _carregar_para_dossie(tuple(args.camadas))
    DIR_TABELAS.mkdir(parents=True, exist_ok=True)
    if not tops.get("topicos"):
        log.error("Nenhum tópico em %s — as tabelas de tópico não podem ser "
                  "geradas. Rode --etapa topicos com --min-topico compatível "
                  "com o tamanho do corpus.", J.TOPICOS_SEMELHANCA.name)
        return

    # Apêndice A: um acórdão por linha, com tópico e citação. É a tabela que
    # torna cada número do TCC rastreável até a decisão.
    topico_de = {m["id"]: t for t in tops["topicos"] for m in t["membros"]}
    linhas = []
    for r in regs:
        t = topico_de.get(r["id"])
        col = r.get("colegiado") or {}
        linhas.append({
            "processo": r["numero_processo"],
            "data": r.get("data_julgamento", ""),
            "relator": (r.get("relator_canonico") or "").title(),
            "camara": r.get("orgao_julgador", ""),
            "comarca": r.get("comarca", ""),
            "votacao": col.get("votacao", ""),
            "desfecho": r.get("desfecho", ""),
            "topico": t["titulo"] if t else "fora de tópico",
            "topico_id": t["topico_id"] if t else "",
            "camada": (r.get("pertinencia") or {}).get("camada", ""),
            "fonte_texto": r.get("fonte_texto", ""),
            "paginas_pdf": r.get("paginas_pdf", 0),
            "dispositivos": "; ".join(r.get("dispositivos_citados", [])[:6]),
        })
    df = pd.DataFrame(linhas)
    # Ordena por DATA REAL, não pela string dd/mm/aaaa — a tabela de
    # rastreabilidade saía fora de ordem cronológica. E `topico_id` misturava int
    # com "" nos registros fora de tópico, num sort_values de tipo misto.
    df["_dt"] = pd.to_datetime(df["data"], format="%d/%m/%Y", errors="coerce")
    df["_tid"] = pd.to_numeric(df["topico_id"], errors="coerce").fillna(9_999)
    df = df.sort_values(["_tid", "_dt"], na_position="last").drop(columns=["_dt", "_tid"])
    J.salvar_csv(DIR_TABELAS / "apendice_A_corpus.csv", df)

    # Tabela de tópicos.
    tt = pd.DataFrame([{
        "id": t["topico_id"], "topico": t["titulo"], "n": t["n_acordaos"],
        "n_merito": t["n_com_desfecho_valido"],
        "acolhimento": t.get("taxa_acolhimento"),
        "ic_inf": (t.get("ic95_acolhimento") or [None, None])[0],
        "ic_sup": (t.get("ic95_acolhimento") or [None, None])[1],
        "coesao": t.get("coesao_media"),
        "camara_predominante": t["camaras"][0][0] if t.get("camaras") else "",
        "n_relatores": len(t.get("relatores", [])),
        "dispositivo_principal": (t["dispositivos_frequentes"][0][0]
                                  if t.get("dispositivos_frequentes") else ""),
    } for t in tops["topicos"]]).sort_values("n", ascending=False)
    J.salvar_csv(DIR_TABELAS / "tabela_topicos.csv", tt)

    def _tex(df_: pd.DataFrame, nome: str, legenda: str, rotulo: str) -> None:
        corpo = df_.to_latex(index=False, escape=True, float_format="%.3f",
                             longtable=len(df_) > 28, na_rep="—",
                             caption=legenda, label=rotulo)
        (DIR_TABELAS / nome).write_text(corpo, encoding="utf-8")

    _tex(tt, "tabela_topicos.tex",
         "Tópicos de semelhança e taxa de acolhimento (IC 95\\% de Wilson).",
         "tab:topicos")
    if juri.get("shrinkage_relator"):
        sr = pd.DataFrame(juri["shrinkage_relator"]["tabela"])
        sr["relator"] = sr["relator"].str.title()
        _tex(sr[["relator", "n", "taxa_bruta", "taxa_encolhida", "cred_inf", "cred_sup"]],
             "tabela_relatores.tex",
             "Taxa de acolhimento por relator, bruta e encolhida (empirical Bayes "
             "beta-binomial), com intervalo de credibilidade condicional.",
             "tab:relatores")
    if (juri.get("por_grupo") or {}).get("camara"):
        _tex(pd.DataFrame(juri["por_grupo"]["camara"]), "tabela_camaras.tex",
             "Taxa de acolhimento por câmara, com IC 95\\% de Wilson.", "tab:camaras")
    # Tabela por CLASSE PROCESSUAL: é a decomposição que impede a leitura errada
    # da taxa global. Faltava no conjunto de tabelas porque a classe vinha vazia.
    if (juri.get("por_grupo") or {}).get("classe"):
        _tex(pd.DataFrame(juri["por_grupo"]["classe"]), "tabela_classes.tex",
             "Taxa de acolhimento por classe processual, com IC 95\\% de Wilson. "
             "A taxa global do corpus é média ponderada destas linhas e depende "
             "da composição de recursos, não apenas da força da tese.",
             "tab:classes")
    if juri.get("logit", {}).get("variaveis"):
        _tex(pd.DataFrame(juri["logit"]["variaveis"]), "tabela_or.tex",
             "Razões de chance ajustadas de acolhimento (regressão logística).",
             "tab:or")
    _tex(df.head(0).assign(**{}) if df.empty else df.drop(columns=["topico_id"]),
         "apendice_A_corpus.tex",
         "Apêndice A — corpus analisado, com tópico de semelhança atribuído.",
         "tab:apendiceA")

    log.info("Tabelas (.csv e .tex) em %s", DIR_TABELAS)


# ===========================================================================
# CLI
# ===========================================================================

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--etapa", action="append",
                    choices=["teses", "topicos", "jurimetria", "dossie",
                             "tabelas", "tudo"])
    ap.add_argument("--camadas", nargs="+", default=["nucleo"],
                    choices=["nucleo", "amplo"])
    ap.add_argument("--provedor", default="groq", choices=["groq", "ollama"])
    ap.add_argument("--modelo", default=MODELO_LLM)
    ap.add_argument("--sem-llm", action="store_true",
                    help="agrupa sem nomeação por LLM (100%% determinístico)")
    ap.add_argument("--sem-transformer", action="store_true",
                    help="usa TF-IDF em vez de sentence-transformers")
    ap.add_argument("--min-topico", type=int, default=4)
    ap.add_argument("--topicos-alvo", type=int, default=8)
    ap.add_argument("--min-relator", type=int, default=5)
    ap.add_argument("--n-sim", type=int, default=20_000)
    ap.add_argument("--logit", action="store_true", default=True)
    ap.add_argument("--sem-logit", dest="logit", action="store_false")
    ap.add_argument("--manter-duplicatas", action="store_true")
    ap.add_argument("--exemplares", type=int, default=4,
                    help="acórdãos detalhados por tópico no dossiê")
    ap.add_argument("--top-relatores", type=int, default=15)
    ap.add_argument("--recomecar", action="store_true")
    ap.add_argument("--limite", type=int, default=0,
                    help="processa no máximo N acórdãos pendentes nesta rodada "
                         "(0 = sem limite). Serve para o lote de sanidade.")
    ap.add_argument("--num-ctx", type=int, default=8192,
                    help="janela de contexto enviada ao Ollama. O prompt desta "
                         "etapa chega a ~4.200 tokens e a resposta a 1.400.")
    args = ap.parse_args()

    etapas = args.etapa or ["tudo"]
    if "tudo" in etapas:
        etapas = ["teses", "topicos", "jurimetria", "dossie", "tabelas"]
    if args.sem_llm and "teses" in etapas:
        log.warning("--sem-llm: etapa 'teses' pulada; o agrupamento usará "
                    "ementa mascarada em vez de tese extraída.")
        etapas = [e for e in etapas if e != "teses"]

    t0 = time.time()
    for e in etapas:
        log.info("### ETAPA: %s", e.upper())
        {"teses": etapa_teses, "topicos": etapa_topicos,
         "jurimetria": etapa_jurimetria, "dossie": etapa_dossie,
         "tabelas": etapa_tabelas}[e](args)
    log.info("Tempo total: %.1f min", (time.time() - t0) / 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
