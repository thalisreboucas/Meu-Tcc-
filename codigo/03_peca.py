#!/usr/bin/env python3
"""
03_peca.py — Do caso concreto à peça: etapas 1, 2 e 4 da matriz metodológica.

Enquanto 01 e 02 tratam do CORPUS (precedentes), este script trata do CASO. É a
metade do projeto que o pipeline anterior não tinha: ele só ingeria acórdãos.

MAPA COM A MATRIZ METODOLÓGICA DO PROJETO
-----------------------------------------
| Etapa da matriz              | Aqui                                          |
|------------------------------|-----------------------------------------------|
| 1. Prova da ruptura          | --modo fatos     (anonimização + NER + linha do tempo + Toulmin do caso) |
| 2. Análise do contrato       | --modo clausulas (parsing e classificação de cláusulas) |
| 3. Precedentes do tribunal   | --modo paradigma (RAG sobre o corpus de 02)   |
| 4. Redação consolidada       | --modo direito   (cotejo analítico + seção DO DIREITO) |

PRINCÍPIOS QUE ESTE SCRIPT NÃO NEGOCIA
--------------------------------------
1. **Anonimização antes de qualquer chamada de API.** Documento de cliente não
   sai da máquina em claro. Se o modelo de NER não estiver instalado, o script
   FALHA — não segue com aviso. Foi a degradação silenciosa que fez a v1 declarar
   anonimização e entregar zero nomes anonimizados em 622 acórdãos.

2. **Cotejo analítico é junção verificável, não redação livre.** Acórdão e caso
   são descritos na mesma estrutura de Toulmin, e a grade de comparação marca
   explicitamente quando um campo falta em um dos lados. Peça que afirma cotejo
   sobre campo ausente é o vício que o art. 489, §1º, VI do CPC pretende coibir.

3. **Nada de precedente inventado.** Todo processo citado na saída é verificado
   contra o conjunto recuperado, e a taxa de citação espúria é reportada.

4. **Human-in-the-loop com checklist, não com aviso genérico.** A saída inclui
   uma lista de conferência item a item, com o que o pipeline não pode validar.

USO
---
  # 1. Prepare a pasta do caso (uma vez):
  python 03_peca.py --modo init --caso-id alpha-2026

  #    Coloque em dados/casos/alpha-2026/:
  #      contrato_social.txt      (ou .pdf, .docx)
  #      acordo_socios.txt        (opcional)
  #      relato_fatico.txt        (a narrativa do impasse)
  #      atas/, emails/, balancos/  (opcional, qualquer .txt/.pdf/.docx)

  python 03_peca.py --modo fatos     --caso-id alpha-2026
  python 03_peca.py --modo clausulas --caso-id alpha-2026
  python 03_peca.py --modo paradigma --caso-id alpha-2026
  python 03_peca.py --modo direito   --caso-id alpha-2026
  python 03_peca.py --modo tudo      --caso-id alpha-2026

  # Consulta rápida sem montar pasta de caso:
  python 03_peca.py --modo consulta --caso "descrição do conflito"
"""

from __future__ import annotations

import argparse
import json
import re
import textwrap
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

import jurimetria as J

log = J.logger("03_peca")

DIR_CASOS = J.DIR_DADOS / "casos"
DIR_CONSULTAS = J.DIR_RESULTADOS / "consultas"

AVISO = (
    "Estimativa estatística por semelhança textual com acórdãos reais. Não é "
    "aconselhamento jurídico nem previsão do comportamento de julgadores: o "
    "desfecho real depende de fatos, provas e circunstâncias que a ementa não "
    "captura, e as taxas aqui reportadas são associativas, não causais."
)

#: Nomes de arquivo reconhecidos. Qualquer outro .txt/.pdf/.docx na pasta entra
#: como prova documental genérica — nada é ignorado em silêncio.
ARQUIVOS_CASO = {
    "contrato_social": r"contrato[\s_-]*social|estatuto",
    "acordo_socios": r"acordo[\s_-]*(?:de[\s_-]*)?(?:s[óo]cios|cotistas|acionistas)",
    "relato_fatico": r"relato|fatos|narrativa|hist[óo]rico|impasse",
    "ata": r"\batas?\b|assembl|reuni[ãa]o",
    "email": r"e-?mail|mensage|whats",
    "balanco": r"balan[çc]o|demonstra|dre\b|contab",
    "notificacao": r"notifica|interpela",
}


# ===========================================================================
# INFRAESTRUTURA DO CASO
# ===========================================================================

def _pasta_caso(caso_id: str) -> Path:
    return DIR_CASOS / re.sub(r"[^\w-]", "_", caso_id)


def _arq(caso_id: str, nome: str) -> Path:
    return _pasta_caso(caso_id) / "_saida" / nome


def modo_init(args) -> None:
    p = _pasta_caso(args.caso_id)
    for sub in ("", "atas", "emails", "balancos", "_saida"):
        (p / sub).mkdir(parents=True, exist_ok=True)
    leia = p / "LEIA-ME.md"
    leia.write_text(textwrap.dedent(f"""\
        # Caso `{args.caso_id}`

        Coloque os documentos nesta pasta. Formatos aceitos: `.txt`, `.md`,
        `.pdf`, `.docx`.

        | arquivo | o que é | obrigatório |
        |---|---|---|
        | `contrato_social.*` | contrato social ou estatuto vigente | para o modo clausulas |
        | `acordo_socios.*` | acordo de sócios/cotistas/acionistas | opcional |
        | `relato_fatico.*` | a narrativa do impasse, em prosa, com datas | para o modo fatos |
        | `atas/` | atas de assembleia e reunião | opcional |
        | `emails/` | mensagens, e-mails, prints de conversa | opcional |
        | `balancos/` | balanços, DRE, demonstrações | opcional |
        | `notificacao_*` | notificações e interpelações | opcional |

        ## Sobre o sigilo

        Todo documento é **anonimizado antes de qualquer chamada de API**. Nomes,
        razões sociais, CNPJ, CPF, e-mails, telefones e valores monetários são
        substituídos por pseudônimos estáveis; a ordem de grandeza dos valores é
        preservada (`[VALOR_ORDEM_7]` = casa dos milhões), porque é ela que
        sustenta o pedido.

        Números de processo, artigos de lei e súmulas **nunca** são mascarados —
        são o insumo do cotejo analítico.

        O mapa pseudônimo → original fica só em `_saida/mapa_anonimizacao.json`,
        na sua máquina. **Não versione essa pasta** e não a envie a ninguém.

        ## Saídas

        Tudo em `_saida/`: `fatos.json`, `clausulas.json`, `paradigma.json`,
        `DO_DIREITO.md`, `CHECKLIST_REVISAO.md`.
        """), encoding="utf-8")

    gitignore = p / ".gitignore"
    gitignore.write_text("*\n!.gitignore\n!LEIA-ME.md\n", encoding="utf-8")
    log.info("Pasta do caso criada: %s", p)
    log.info("Leia %s e coloque os documentos lá.", leia.name)


def _ler_documento(caminho: Path) -> str:
    """Extrai texto de .txt/.md, .pdf e .docx. Falha explicitamente no resto."""
    suf = caminho.suffix.lower()
    if suf in (".txt", ".md"):
        for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
            try:
                return caminho.read_text(encoding=enc)
            except UnicodeDecodeError:
                continue
        raise RuntimeError(f"não consegui decodificar {caminho.name}")
    if suf == ".pdf":
        import pdfplumber
        with pdfplumber.open(caminho) as pdf:
            return "\n".join(f"[PÁG {i}]\n{(p.extract_text() or '')}"
                             for i, p in enumerate(pdf.pages, 1))
    if suf == ".docx":
        try:
            from docx import Document
        except ImportError as e:
            raise RuntimeError("pip install python-docx para ler .docx") from e
        doc = Document(str(caminho))
        partes = [p.text for p in doc.paragraphs]
        for tb in doc.tables:
            for linha in tb.rows:
                partes.append(" | ".join(c.text.strip() for c in linha.cells))
        return "\n".join(partes)
    raise RuntimeError(f"formato não suportado: {caminho.name} "
                       f"(use .txt, .md, .pdf ou .docx)")


def _classificar_arquivo(nome: str) -> str:
    n = J.normalizar(nome)
    for tipo, rx in ARQUIVOS_CASO.items():
        if re.search(rx, n, re.I):
            return tipo
    return "documento_generico"


def carregar_e_anonimizar(caso_id: str, args) -> dict:
    """
    Lê todos os documentos do caso e anonimiza ANTES de qualquer coisa.

    Devolve {tipo: [{arquivo, texto, relatorio_anon}]} mais o mapa de
    pseudônimos e a auditoria consolidada.
    """
    pasta = _pasta_caso(caso_id)
    if not pasta.exists():
        raise FileNotFoundError(
            f"Pasta do caso não existe: {pasta}\n"
            f"Rode primeiro: python 03_peca.py --modo init --caso-id {caso_id}")

    anon = J.Anonimizador(
        exigir_ner=not args.permitir_sem_anonimizar,
        mascarar_valores=not args.manter_valores,
        mascarar_razao_social=True,
    ).preparar()
    # REAPROVEITA o mapa da etapa anterior: os pseudônimos têm de ser os MESMOS
    # em fatos.json, clausulas.json e na minuta. Cada etapa criava um
    # anonimizador novo, e quando o usuário acrescentava um documento entre as
    # etapas a numeração deslizava — 11 entidades com rótulo diferente no teste.
    mapa_p = _arq(caso_id, "mapa_anonimizacao.json")
    if mapa_p.exists():
        try:
            anterior = json.loads(mapa_p.read_text(encoding="utf-8"))
            anon.carregar_mapa(anterior.get("mapa", {}))
            log.info("Mapa de pseudônimos reaproveitado: %d entidades já rotuladas",
                     len(anterior.get("mapa", {})))
        except (json.JSONDecodeError, OSError) as e:
            log.warning("Mapa anterior ilegível (%s) — os pseudônimos podem "
                        "divergir das etapas já executadas. Rode --modo fatos de "
                        "novo para reconstruir tudo com numeração consistente.", e)
    if args.permitir_sem_anonimizar:
        log.warning("=" * 68)
        log.warning("ANONIMIZAÇÃO DE NOMES DESATIVADA (--permitir-sem-anonimizar).")
        log.warning("Nomes de pessoas e organizações irão em claro para a API.")
        log.warning("NÃO use este modo com documento de cliente real.")
        log.warning("=" * 68)

    docs: dict[str, list[dict]] = {}
    arquivos = [p for p in pasta.rglob("*")
                if p.is_file()
                and p.suffix.lower() in (".txt", ".md", ".pdf", ".docx")
                and "_saida" not in p.parts
                and p.name != "LEIA-ME.md"]
    if not arquivos:
        raise FileNotFoundError(
            f"Nenhum documento em {pasta}. Aceito: .txt, .md, .pdf, .docx")

    for caminho in sorted(arquivos):
        try:
            bruto = _ler_documento(caminho)
        except RuntimeError as e:
            log.warning("  pulei %s: %s", caminho.name, e)
            continue
        limpo = J.limpar_texto(bruto)
        if len(limpo) < 40:
            log.warning("  %s tem %d caracteres úteis — provavelmente escaneado "
                        "sem OCR. Converta antes de usar.", caminho.name, len(limpo))
        anonimo, rel = anon.anonimizar(limpo)
        tipo = _classificar_arquivo(caminho.name if caminho.parent == pasta
                                    else caminho.parent.name)
        docs.setdefault(tipo, []).append({
            "arquivo": str(caminho.relative_to(pasta)),
            "texto": anonimo,
            "chars_originais": len(limpo),
            "anonimizacao": rel,
        })
        log.info("  %-28s %-22s %5d chars  %s",
                 caminho.name, tipo, len(anonimo), rel["por_categoria"])

    todo_texto = "\n\n".join(d["texto"] for lista in docs.values() for d in lista)
    auditoria = anon.auditar(todo_texto)
    if not auditoria["limpo"]:
        log.error("AUDITORIA DE ANONIMIZAÇÃO ENCONTROU RESÍDUO: %s",
                  auditoria["residuos"])
        if not args.permitir_sem_anonimizar:
            raise RuntimeError(
                f"Identificadores sobreviveram à anonimização: {auditoria['residuos']}\n"
                f"Isso não deve acontecer — abra uma issue com o padrão que passou. "
                f"Para prosseguir assumindo o risco: --permitir-sem-anonimizar."
            )
    if auditoria.get("revisar_manualmente"):
        log.warning("Revisar à mão: %d sequências de 10-11 dígitos sem formatação "
                    "(podem ser telefone). Amostra: %s",
                    auditoria["revisar_manualmente"]["n"],
                    auditoria["revisar_manualmente"]["blocos_numericos_nus"][:5])

    saida = _arq(caso_id, "mapa_anonimizacao.json")
    saida.parent.mkdir(parents=True, exist_ok=True)
    J.salvar_json(saida, {
        "AVISO": ("Este arquivo liga pseudônimo a dado real. NÃO versione, NÃO "
                  "compartilhe, NÃO envie a nenhuma API."),
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "mapa": anon.exportar_mapa(),
        "auditoria": auditoria,
    })
    log.info("Mapa de pseudônimos (LOCAL, não versionar): %s", saida.name)
    return {"documentos": docs, "auditoria": auditoria, "anonimizador": anon}


# ===========================================================================
# ETAPA 1 DA MATRIZ — PROVA DA RUPTURA
# ===========================================================================

PROMPT_FATOS = """Você é um advogado especialista em Direito Societário e em teoria da argumentação jurídica, instruindo uma ação de dissolução parcial de sociedade com exclusão de sócio.

Os documentos abaixo estão ANONIMIZADOS: pessoas e empresas aparecem como [PESSOA_1], [ORGANIZACAO_2], [RAZAO_SOCIAL_1]; valores como [VALOR_ORDEM_7], onde o número é a quantidade de dígitos do valor original. Use os pseudônimos exatamente como estão. NÃO tente adivinhar os nomes reais.

Estruture o caso segundo o MODELO ARGUMENTATIVO DE TOULMIN e responda APENAS com um objeto JSON válido.

{{
  "alegacao": a conclusão que se pretende do juízo (claim), redigida como pedido juridicamente qualificado. Máximo 40 palavras.
  "dados": os fatos e as provas que sustentam a alegação (data/grounds), em ordem lógica, sem valoração e sem adjetivos. Máximo 130 palavras.
  "garantia": a regra que autoriza passar destes fatos a esta conclusão (warrant) — dispositivo do Código Civil ou do CPC, e/ou cláusula do instrumento societário. Máximo 45 palavras.
  "respaldo": a autoridade que valida a garantia (backing) — o dispositivo legal e, se houver no material, o precedente. Máximo 35 palavras.
  "qualificador": "" — NÃO preencha. O grau de força será calibrado pela taxa empírica dos precedentes semelhantes, não afirmado aqui.
  "refutacao": a defesa que a parte contrária pode legitimamente opor, e que a peça precisa antecipar. Seja adversarial: escreva a melhor versão do argumento do outro lado, não uma versão fraca. Máximo 45 palavras.

  "deveres_violados": lista dos deveres societários violados, apenas entre estas opções: {deveres}. Lista vazia se os documentos não permitirem afirmar nenhum.

  "atos_de_gestao": lista de objetos, um por ato concreto que compromete a continuidade da sociedade, em ordem cronológica. São os DADOS de Toulmin em forma tabular:
     {{"data": "AAAA-MM-DD ou AAAA-MM ou vazio",
       "ato": descrição objetiva do ato, máximo 25 palavras,
       "autor": pseudônimo do responsável, exatamente como aparece nos documentos, ou "" se os documentos não permitirem atribuir,
       "dever_violado": um dos deveres da lista acima, ou "",
       "prova": qual documento demonstra o ato, citando o nome do arquivo,
       "trecho": citação LITERAL de 8 a 20 palavras do documento que comprova o ato}}

  "pontos_fracos": fragilidades da pretensão que um advogado diligente identificaria nos próprios documentos — falta de prova, ato equívoco, decurso de prazo, conduta da própria parte. Máximo 5 itens de 25 palavras.
  "provas_faltantes": o que precisaria ser produzido para robustecer a tese. Máximo 5 itens de 20 palavras.
}}

Regras absolutas:
- NÃO invente fato, data, valor, cláusula ou documento que não esteja no material fornecido.
- Se os documentos não permitirem atribuir um ato a alguém, deixe "autor" vazio. Atribuição errada de conduta numa petição é acusação indevida.
- "trecho" tem de ser cópia literal. Não reescreva, não corrija, não abrevie.
- Se o material for insuficiente para um campo, use "" ou lista vazia. Insuficiência declarada vale mais que preenchimento inventado.
- Deixe "qualificador" vazio. Modalizar sem base empírica é o vício que este pipeline existe para evitar.

DOCUMENTOS DO CASO:
{documentos}
"""


def modo_fatos(args) -> None:
    dados = carregar_e_anonimizar(args.caso_id, args)
    docs = dados["documentos"]

    # Linha do tempo determinística, do relato e de tudo o mais. Roda ANTES do
    # LLM e é o controle: se o modelo alegar um ato numa data que não aparece
    # aqui, é sinal de invenção.
    corpus_caso = "\n\n".join(
        f"### {d['arquivo']}\n{d['texto']}" for lista in docs.values() for d in lista)
    linha_det = J.extrair_linha_do_tempo(corpus_caso)
    deveres_det = J.classificar_deveres_violados(corpus_caso)
    log.info("Linha do tempo determinística: %d eventos datados", len(linha_det))
    log.info("Deveres detectados por regra: %s", deveres_det or "nenhum")

    toulmin_caso, extra = J.toulmin_vazio(), {}
    if not args.sem_llm:
        cliente = _cliente(args)
        if cliente:
            # Orçamento de contexto: relato e contrato são prioritários; atas,
            # e-mails e balanços preenchem o resto. Truncar pelo início
            # descartaria justamente o relato.
            partes, orcamento = [], args.orcamento_contexto
            for tipo in ("relato_fatico", "notificacao", "ata", "email",
                         "balanco", "documento_generico"):
                for d in docs.get(tipo, []):
                    fatia = d["texto"][: max(orcamento, 0)]
                    if not fatia:
                        continue
                    partes.append(f"### [{tipo}] {d['arquivo']}\n{fatia}")
                    orcamento -= len(fatia)
                if orcamento <= 0:
                    break
            if orcamento > 0:
                for d in docs.get("contrato_social", []) + docs.get("acordo_socios", []):
                    fatia = d["texto"][: max(orcamento, 0)]
                    if fatia:
                        partes.append(f"### [contrato] {d['arquivo']}\n{fatia}")
                        orcamento -= len(fatia)

            bruto, origem = cliente.chamar(PROMPT_FATOS.format(
                deveres=json.dumps(list(J.DEVERES_SOCIETARIOS), ensure_ascii=False),
                documentos="\n\n".join(partes),
            ), max_tokens=2600)
            obj = _json(bruto)
            if obj is None:
                log.error("LLM não devolveu JSON válido (origem=%s). Seguindo com "
                          "a extração determinística.", origem)
            else:
                for c in J.CAMPOS_TOULMIN:
                    toulmin_caso[c] = str(obj.get(c, "") or "").strip()
                # O qualificador NÃO vem do modelo: é calibrado em --modo
                # paradigma, contra a taxa empírica dos precedentes semelhantes.
                toulmin_caso["qualificador"] = ""
                extra = {
                    "deveres_violados_llm": [
                        d for d in (obj.get("deveres_violados") or [])
                        if d in J.DEVERES_SOCIETARIOS],
                    "atos_de_gestao": obj.get("atos_de_gestao") or [],
                    "pontos_fracos": obj.get("pontos_fracos") or [],
                    "provas_faltantes": obj.get("provas_faltantes") or [],
                }

    # VERIFICAÇÃO DE GROUNDING de cada ato alegado. É o que separa uma linha do
    # tempo instruída de uma narrativa gerada.
    atos = extra.get("atos_de_gestao") or []
    for ato in atos:
        ato["grounding"] = J.verificar_grounding_texto(
            str(ato.get("trecho", "")), corpus_caso)
        d = str(ato.get("data", "") or "")
        ato["data_confere_com_documento"] = (
            any(e["data"].startswith(d) or d.startswith(e["data"])
                for e in linha_det) if d else None)
    verif = [a for a in atos if a.get("grounding", {}).get("literal")]
    if atos:
        log.info("Atos de gestão alegados: %d; com citação literal conferida: %d "
                 "(%.0f%%)", len(atos), len(verif), 100 * len(verif) / len(atos))
        nao_conferem = [a for a in atos if a.get("data_confere_com_documento") is False]
        if nao_conferem:
            log.warning("%d ato(s) com data que NÃO aparece nos documentos: %s",
                        len(nao_conferem), [a.get("data") for a in nao_conferem])

    saida = {
        "caso_id": args.caso_id,
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "documentos_lidos": {k: [d["arquivo"] for d in v] for k, v in docs.items()},
        "anonimizacao": {
            "auditoria": dados["auditoria"],
            "por_arquivo": {d["arquivo"]: d["anonimizacao"]
                            for lista in docs.values() for d in lista},
        },
        "toulmin_caso": toulmin_caso,
        "cobertura_toulmin": round(
            sum(1 for c in J.CAMPOS_TOULMIN
                if toulmin_caso.get(c) and c != "qualificador")
            / (len(J.CAMPOS_TOULMIN) - 1), 3),
        "deveres_detectados_por_regra": deveres_det,
        "deveres_alegados_pelo_llm": extra.get("deveres_violados_llm", []),
        "linha_do_tempo_deterministica": linha_det,
        "atos_de_gestao_alegados": atos,
        "pontos_fracos": extra.get("pontos_fracos", []),
        "provas_faltantes": extra.get("provas_faltantes", []),
        "nota": ("linha_do_tempo_deterministica vem de regex sobre os documentos e "
                 "é o controle. atos_de_gestao_alegados vem do modelo e cada item "
                 "traz grounding e conferência de data. Divergência entre os dois "
                 "é exatamente o que a revisão humana precisa olhar."),
    }
    J.salvar_json(_arq(args.caso_id, "fatos.json"), saida)
    # Guarda o corpus JÁ ANONIMIZADO para que --modo direito reverifique o
    # grounding de cada ato sem reprocessar os documentos originais. É seguro
    # gravar: nada aqui está em claro.
    # Grava o corpus anonimizado COM assinatura, para que --modo direito saiba se
    # está reverificando o grounding contra os mesmos documentos. Sem isso, um
    # arquivo de outra execução (ou de outro caso) transformava o verificador
    # anti-invenção em validador de invenção: o ato fabricado passava e o genuíno
    # era reprovado.
    assinatura = J.hash_texto(corpus_caso, n_chars=200_000)
    saida["assinatura_corpus_caso"] = assinatura
    saida["caso_id"] = args.caso_id
    J.salvar_json(_arq(args.caso_id, "fatos.json"), saida)
    _arq(args.caso_id, "corpus_caso_anonimizado.txt").write_text(
        f"# caso_id: {args.caso_id}\n# assinatura: {assinatura}\n" + corpus_caso,
        encoding="utf-8")
    log.info("Fatos: %s", _arq(args.caso_id, "fatos.json"))


# ===========================================================================
# ETAPA 2 DA MATRIZ — ANÁLISE DO CONTRATO E DO ACORDO
# ===========================================================================

PROMPT_CLAUSULAS = """Você é um advogado especialista em Direito Societário analisando o instrumento societário abaixo, já ANONIMIZADO (pseudônimos como [RAZAO_SOCIAL_1], [PESSOA_2], [VALOR_ORDEM_6] — use-os como estão).

Para a cláusula abaixo, responda APENAS com JSON:

{{
  "resumo": o que a cláusula estabelece, em linguagem direta. Máximo 35 palavras.
  "efeito_no_litigio": como esta cláusula favorece ou prejudica a pretensão de dissolução parcial com exclusão de sócio e apuração de haveres. Máximo 40 palavras.
  "posicao": uma destas opções exatas: ["favorece", "prejudica", "neutra", "ambigua"],
  "exige_procedimento": se a cláusula impõe procedimento prévio (notificação, reunião, quórum, mediação, arbitragem), descreva-o. "" se não impõe. Máximo 35 palavras.
  "risco": o risco concreto que esta cláusula cria para a estratégia. "" se não cria. Máximo 30 palavras.
  "citacao_literal": trecho LITERAL de 10 a 25 palavras da cláusula que sustenta o resumo.
}}

Não invente conteúdo que não esteja na cláusula. Se o texto for truncado ou ilegível, diga isso em "resumo".

TIPO(S) DETECTADO(S) POR REGRA: {tipos}

CLÁUSULA {rotulo}:
{texto}
"""


def modo_clausulas(args) -> None:
    dados = carregar_e_anonimizar(args.caso_id, args)
    docs = dados["documentos"]
    instrumentos = docs.get("contrato_social", []) + docs.get("acordo_socios", [])
    if not instrumentos:
        raise FileNotFoundError(
            "Nenhum contrato social ou acordo de sócios encontrado. Nomeie o "
            "arquivo contendo 'contrato_social' ou 'acordo_socios'.")

    cliente = None if args.sem_llm else _cliente(args)
    todas: list[dict] = []
    for inst in instrumentos:
        clausulas = J.parse_clausulas(inst["texto"])
        log.info("%s: %d cláusulas", inst["arquivo"], len(clausulas))
        inferidas = sum(1 for c in clausulas if c.get("numeracao_inferida"))
        if inferidas:
            log.warning("  %d sem numeração reconhecível — segmentadas por "
                        "parágrafo. Confira se a divisão faz sentido.", inferidas)

        for c in clausulas:
            registro = {
                "instrumento": inst["arquivo"],
                "rotulo": c["rotulo"],
                "tipos_por_regra": c["tipos"],
                "criterios_haveres": c["criterios_haveres"],
                "numeracao_inferida": c.get("numeracao_inferida", False),
                "texto": c["texto"],
            }
            # Só manda ao LLM cláusula RELEVANTE ao litígio, ou cláusula que a
            # regra não classificou (é onde a leitura humana mais rende). Mandar
            # todas custaria tokens sem retorno — um contrato social tem
            # cláusulas de sede, objeto e exercício social que não movem nada.
            relevante = bool(c["tipos"]) or not c["tipos"] and len(c["texto"]) > 300
            if cliente and relevante:
                bruto, _ = cliente.chamar(PROMPT_CLAUSULAS.format(
                    tipos=", ".join(c["tipos"]) or "nenhum",
                    rotulo=c["rotulo"], texto=c["texto"][:4000],
                ), max_tokens=700)
                obj = _json(bruto)
                if obj:
                    registro["analise"] = {
                        "resumo": str(obj.get("resumo", ""))[:400],
                        "efeito_no_litigio": str(obj.get("efeito_no_litigio", ""))[:400],
                        "posicao": (str(obj.get("posicao", "")).lower()
                                    if str(obj.get("posicao", "")).lower() in
                                    ("favorece", "prejudica", "neutra", "ambigua")
                                    else "ambigua"),
                        "exige_procedimento": str(obj.get("exige_procedimento", ""))[:400],
                        "risco": str(obj.get("risco", ""))[:300],
                        "citacao_literal": str(obj.get("citacao_literal", ""))[:400],
                    }
                    registro["analise"]["grounding"] = J.verificar_grounding_texto(
                        registro["analise"]["citacao_literal"], c["texto"])
            todas.append(registro)

    por_tipo = Counter(t for c in todas for t in c["tipos_por_regra"])
    posicoes = Counter((c.get("analise") or {}).get("posicao", "")
                       for c in todas if c.get("analise"))
    posicoes.pop("", None)

    # Ausências relevantes: cláusula que NÃO existe também é argumento. Se o
    # contrato não prevê critério de apuração, incide o art. 606 do CPC — e isso
    # muda a tese.
    ausentes = [t for t in ("apuracao_haveres", "exclusao_socio", "deadlock",
                            "retirada", "foro_arbitragem")
                if not por_tipo.get(t)]

    saida = {
        "caso_id": args.caso_id,
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "instrumentos": [i["arquivo"] for i in instrumentos],
        "n_clausulas": len(todas),
        "por_tipo": dict(por_tipo),
        "posicoes": dict(posicoes),
        "clausulas_ausentes": ausentes,
        "efeito_das_ausencias": {
            "apuracao_haveres": ("Sem cláusula de critério, incide o art. 606 do "
                                 "CPC: balanço de determinação. É a tese mais "
                                 "favorável a quem sai."),
            "exclusao_socio": ("Sem previsão de exclusão extrajudicial, o caminho "
                               "é o art. 1.030 do CC — exclusão judicial, com "
                               "contraditório."),
            "deadlock": ("Sem mecanismo de desempate, o impasse tende a sustentar "
                         "a dissolução por inexequibilidade do fim social."),
            "retirada": ("Sem cláusula de retirada, aplica-se o art. 1.029 do CC."),
            "foro_arbitragem": ("Sem cláusula compromissória, a via é judicial — "
                                "não há risco de extinção por convenção de "
                                "arbitragem."),
        },
        "clausulas": todas,
    }
    J.salvar_json(_arq(args.caso_id, "clausulas.json"), saida)
    log.info("Cláusulas por tipo: %s", dict(por_tipo))
    if ausentes:
        log.info("Cláusulas AUSENTES (e isso é argumento): %s", ausentes)
    log.info("Cláusulas: %s", _arq(args.caso_id, "clausulas.json"))


# ===========================================================================
# ETAPA 3 DA MATRIZ — RECUPERAÇÃO DO PARADIGMA
# ===========================================================================

def _indice_corpus(camadas: tuple[str, ...]):
    regs, meta = J.carregar_corpus(J.CORPUS_CURADO, camadas=list(camadas))
    if not regs:
        raise RuntimeError(
            f"Corpus vazio em {J.CORPUS_CURADO} para as camadas {camadas}. "
            f"Rode 01_coletar.py e 02_analisar.py primeiro.")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    # Máscara de desfecho: o caso do usuário não tem desfecho, então casar pelo
    # vocabulário do dispositivo é ruído puro — e enviesaria a recuperação para
    # acórdãos que apenas terminam do mesmo jeito.
    docs = [J.mascarar_desfecho(r.get("ementa") or r.get("texto", ""))[:8000]
            for r in regs]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)
    X = normalize(vec.fit_transform(docs))
    return regs, meta, vec, X


def _recuperar(consulta: str, regs, vec, X, k: int, tribunal: str | None = None):
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.preprocessing import normalize
    q = normalize(vec.transform([J.mascarar_desfecho(consulta)]))
    sims = cosine_similarity(q, X).ravel()
    ordem = np.argsort(-sims)
    saida = []
    for i in ordem:
        r = regs[i]
        if tribunal and (r.get("tribunal") or J.tribunal_de(r)) != tribunal:
            continue
        saida.append({**r, "_sim": float(sims[i])})
        if len(saida) >= k:
            break
    return saida


def _estat(vizinhos: list[dict]) -> dict:
    """
    Estatística empírica dos vizinhos recuperados.

    No nível do módulo porque `--modo consulta` e `--modo paradigma` TÊM de
    produzir o mesmo número para a mesma pergunta. Eram duas implementações, com
    tratamento diferente de n=0 e de NaN.
    """
    y = [v["acolhido"] for v in vizinhos
         if v.get("acolhido") is not None
         and not (isinstance(v["acolhido"], float) and np.isnan(v["acolhido"]))]
    n, kk = len(y), int(sum(y))
    if n == 0:
        return {"n": 0, "acolhidos": 0, "taxa": None, "ic95": None,
                "previsao": "indeterminado (nenhum vizinho com desfecho "
                            "identificável)"}
    ic = J.ic_wilson(kk, n)
    if ic[0] > 0.5:
        prev = "acolhimento (total ou parcial)"
    elif ic[1] < 0.5:
        prev = "desprovimento"
    else:
        prev = "indefinido (o intervalo cruza 50%)"
    return {"n": n, "acolhidos": kk, "taxa": round(kk / n, 4),
            "ic95": [round(ic[0], 4), round(ic[1], 4)], "previsao": prev,
            "largura_ic": round(ic[1] - ic[0], 4)}


def modo_paradigma(args) -> None:
    fatos_p = _arq(args.caso_id, "fatos.json")
    if not fatos_p.exists():
        raise FileNotFoundError(f"Rode --modo fatos antes: {fatos_p.name} não existe")
    fatos = json.loads(fatos_p.read_text(encoding="utf-8"))
    toulmin = fatos.get("toulmin_caso") or {}

    # A consulta é a ESTRUTURA DO ARGUMENTO do caso, não o relato bruto: buscar
    # pela narrativa recupera casos do mesmo ramo de atividade; buscar pela
    # alegação, pela garantia e pela refutação recupera casos da mesma tese.
    consulta = " ".join(filter(None, [
        toulmin.get("alegacao", ""), toulmin.get("garantia", ""),
        toulmin.get("respaldo", ""), toulmin.get("refutacao", ""),
        " ".join(fatos.get("deveres_detectados_por_regra", [])),
        " ".join(fatos.get("deveres_alegados_pelo_llm", [])),
    ])).strip()
    if len(consulta.split()) < 6:
        consulta = (toulmin.get("dados", "") or "")[:2000]
    if len(consulta.split()) < 6:
        raise RuntimeError("Toulmin do caso vazio. Rode --modo fatos com LLM habilitado.")

    regs, meta, vec, X = _indice_corpus(tuple(args.camadas))
    tops = (json.loads(J.TOPICOS_SEMELHANCA.read_text(encoding="utf-8"))
            if J.TOPICOS_SEMELHANCA.exists() else {"topicos": []})
    topico_de = {m["id"]: t for t in tops["topicos"] for m in t["membros"]}
    juri = (json.loads(J.JURIMETRIA_JSON.read_text(encoding="utf-8"))
            if J.JURIMETRIA_JSON.exists() else {})
    taxa_base = (juri.get("global") or {}).get("taxa_acolhimento")

    # Recupera separadamente por tribunal: o STJ dá a TESE, o TJCE dá a
    # APLICAÇÃO. Uma peça precisa dos dois, e um ranking único misturado
    # frequentemente devolve só um deles.
    geral = _recuperar(consulta, regs, vec, X, args.k)
    do_stj = _recuperar(consulta, regs, vec, X, args.k_stj, tribunal="stj")
    do_tjce = _recuperar(consulta, regs, vec, X, args.k, tribunal="tjce")

    def _serializar(vizinhos):
        out = []
        for v in vizinhos:
            t = topico_de.get(v["id"])
            out.append({
                "numero_processo": v["numero_processo"],
                "tribunal": v.get("tribunal") or J.tribunal_de(v),
                "similaridade": round(v["_sim"], 4),
                "citacao": J.citar_acordao(v),
                "desfecho": v.get("desfecho", ""),
                "relator": v.get("relator_canonico", ""),
                "orgao_julgador": v.get("orgao_julgador", ""),
                "data_julgamento": v.get("data_julgamento", ""),
                "votacao": (v.get("colegiado") or {}).get("votacao", ""),
                "dispositivos_citados": v.get("dispositivos_citados", [])[:10],
                "criterios_haveres": v.get("criterios_haveres", []),
                "ementa": (v.get("ementa") or "")[:1500],
                "dispositivo": (v.get("dispositivo") or "")[:1200],
                "topico": t["titulo"] if t else "",
                "topico_taxa": t.get("taxa_acolhimento") if t else None,
                "toulmin": (next((m["toulmin"] for m in t["membros"]
                                  if m["id"] == v["id"] and m.get("toulmin")), None)
                            if t else None),
                "papel_do_acordao": (next(
                    (m.get("papel_do_acordao") for m in t["membros"]
                     if m["id"] == v["id"]), "") if t else ""),
                "qualificador_do_topico": (
                    (t.get("qualificador_calibrado") or {}).get("faixa") if t else None),
                "tese_vencedora": (next((m.get("tese_vencedora") for m in t["membros"]
                                         if m["id"] == v["id"]), "") if t else ""),
            })
        return out

    # ---- PRECEDENTES ADVERSOS ------------------------------------------
    # Recuperação deliberada do que joga CONTRA: entre os vizinhos semânticos, os
    # que foram desprovidos. São exatamente os que a parte contrária vai citar, e
    # é sobre eles que a Refutação de Toulmin precisa operar o distinguish.
    # Nenhum RAG jurídico costuma fazer isso — recuperam-se sempre os favoráveis,
    # o que produz peça confiante e vulnerável.
    adversos = [v for v in _recuperar(consulta, regs, vec, X, args.k * 3)
                if v.get("desfecho") == "desprovido"][: args.k_adversos]
    log.info("Precedentes adversos recuperados: %d", len(adversos))

    # ---- QUALIFICADOR CALIBRADO ----------------------------------------
    est_geral = _estat(geral)
    qualificador = J.calibrar_qualificador(
        est_geral.get("acolhidos", 0), est_geral.get("n", 0), taxa_base=taxa_base)
    log.info("Qualificador calibrado: %s — %s",
             qualificador["faixa"], qualificador["justificativa"])
    if qualificador.get("alerta_overclaim"):
        log.warning("%s", qualificador["alerta_overclaim"])

    saida = {
        "caso_id": args.caso_id,
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "consulta_usada": consulta,
        "hash_corpus": meta.get("hash_corpus", ""),
        "taxa_base_do_corpus": taxa_base,
        "qualificador_calibrado": qualificador,
        "paradigmas_adversos": _serializar(adversos),
        "estatistica_vizinhos": est_geral,
        "estatistica_tjce": _estat(do_tjce),
        "topicos_dos_vizinhos": Counter(
            topico_de[v["id"]]["titulo"] for v in geral if v["id"] in topico_de
        ).most_common(),
        "paradigmas_stj": _serializar(do_stj),
        "paradigmas_tjce": _serializar(do_tjce),
        "nota": ("Recuperação separada por tribunal de propósito: o STJ fornece a "
                 "tese sobre critério de apuração, o TJCE fornece a aplicação ao "
                 "caso local. Um ranking único costuma devolver só um dos dois."),
        "aviso": AVISO,
    }
    J.salvar_json(_arq(args.caso_id, "paradigma.json"), saida)

    est = est_geral
    log.info("Vizinhos: %d | mérito julgado: %d | taxa: %s | previsão: %s",
             len(geral), est["n"],
             f"{est['taxa']:.1%}" if est["taxa"] is not None else "n/d",
             est["previsao"])
    if taxa_base is not None:
        log.info("Taxa base do corpus: %.1f%%  <- compare sempre", taxa_base * 100)
    if est.get("largura_ic", 0) > 0.35:
        log.warning("IC com largura %.0f%% — com esse n a estimativa é indicativa, "
                    "não informativa. Aumente --k.", 100 * est["largura_ic"])
    if not do_stj:
        log.warning("Nenhum paradigma do STJ recuperado. O cotejo do capítulo 3.1 "
                    "depende disso — rode: python 01_coletar.py --etapa stj")
    log.info("Paradigmas: %s", _arq(args.caso_id, "paradigma.json"))


# ===========================================================================
# REFUTAÇÃO ADVERSARIAL — o Rebuttal de Toulmin, gerado por quem quer perder
# ===========================================================================

#: Por que isto é um passo SEPARADO e não uma instrução dentro do prompt da peça:
#: pedir ao mesmo modelo que sustente a tese e a refute na mesma chamada produz
#: refutação de palha. O modelo já está condicionado a defender, e a "defesa
#: provável" que ele escreve é a versão mais fácil de derrubar.
#:
#: Aqui a chamada é adversarial de verdade: o modelo recebe o papel de advogado
#: da parte contrária, tem acesso aos PRECEDENTES ADVERSOS recuperados
#: deliberadamente, e é instruído a atacar. Só depois, no --modo direito, a peça
#: responde ao que foi produzido.
PROMPT_REFUTACAO = """Você é o advogado do SÓCIO RÉU em uma ação de dissolução parcial de sociedade com pedido de exclusão por justa causa. Sua função é destruir a pretensão do autor.

Os documentos estão ANONIMIZADOS ([PESSOA_1], [RAZAO_SOCIAL_2], [VALOR_ORDEM_7]) — use os pseudônimos como estão.

Você tem acesso aos MESMOS documentos que o autor e aos precedentes em que pretensões semelhantes FORAM REJEITADAS. Use-os.

Responda APENAS com JSON:

{{
  "teses_de_defesa": lista de objetos, da mais forte para a mais fraca, no máximo 6:
     {{"tese": o argumento de defesa, em até 35 palavras,
       "tipo": uma destas opções exatas: ["ausencia_de_prova", "fato_atipico", "conduta_do_autor", "vicio_procedimental", "prescricao_decadencia", "clausula_contratual", "precedente_contrario", "ilegitimidade", "quantificacao_indevida"],
       "ancoragem": o que no material sustenta esta defesa — documento, cláusula ou precedente, citando pelo nome ou número,
       "forca": uma destas opções exatas: ["alta", "media", "baixa"],
       "como_o_autor_pode_responder": a melhor resposta que o autor teria, em até 30 palavras, ou "" se você considera a defesa irrespondível}}

  "lacunas_probatorias": o que falta ao autor provar e que você exploraria. Máximo 5 itens de 25 palavras.
  "precedentes_favoraveis_a_defesa": lista dos números de processo, entre os fornecidos, que favorecem a defesa, com uma frase dizendo por quê.
  "ataque_ao_qualificador": se o autor afirmar que a exclusão é imperativa ou inequívoca, com que base empírica ou jurídica você contestaria essa força? Máximo 35 palavras.
  "melhor_estrategia_da_defesa": em uma frase, o caminho de menor resistência para o réu.
}}

Regras:
- Seja adversarial de verdade. Uma defesa fraca não serve a ninguém: se você escrever argumentos fáceis de derrubar, a peça do autor sairá vulnerável ao argumento real.
- Não invente documento, cláusula ou precedente que não esteja no material.
- Cite apenas os precedentes fornecidos, pelo número.

=== ALEGAÇÃO DO AUTOR (claim) ===
{alegacao}

=== DADOS E PROVAS DO AUTOR (data) ===
{dados}

=== GARANTIA E RESPALDO INVOCADOS (warrant + backing) ===
{garantia}
{respaldo}

=== ATOS ALEGADOS, COM A PROVA QUE O AUTOR INDICA ===
{atos}

=== CLÁUSULAS DO INSTRUMENTO SOCIETÁRIO ===
{clausulas}

=== PRECEDENTES EM QUE PRETENSÕES SEMELHANTES FORAM REJEITADAS ===
{adversos}

=== FRAGILIDADES QUE O PRÓPRIO AUTOR RECONHECEU ===
{fracos}
"""


def modo_refutacao(args) -> None:
    """
    Gera a Refutação de Toulmin em chamada adversarial separada.

    Roda depois de --modo paradigma (precisa dos precedentes adversos) e antes de
    --modo direito (que responde ao que sai daqui).
    """
    fp, pp = _arq(args.caso_id, "fatos.json"), _arq(args.caso_id, "paradigma.json")
    faltando = [x.name for x in (fp, pp) if not x.exists()]
    if faltando:
        raise FileNotFoundError(f"Faltam etapas anteriores: {faltando}")
    fatos = json.loads(fp.read_text(encoding="utf-8"))
    paradigma = json.loads(pp.read_text(encoding="utf-8"))
    cp = _arq(args.caso_id, "clausulas.json")
    clausulas = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else {}
    toulmin = fatos.get("toulmin_caso") or {}

    adversos = paradigma.get("paradigmas_adversos", [])
    if not adversos:
        log.warning("Nenhum precedente adverso recuperado. A refutação sairá sem "
                    "ancoragem jurisprudencial — e é justamente a ancoragem que "
                    "torna a defesa antecipada crível.")

    resultado = {"caso_id": args.caso_id,
                 "gerado_em": datetime.now().isoformat(timespec="seconds"),
                 "teses_de_defesa": [], "lacunas_probatorias": [],
                 "precedentes_favoraveis_a_defesa": [],
                 "ataque_ao_qualificador": "",
                 "melhor_estrategia_da_defesa": ""}

    if not args.sem_llm:
        cliente = _cliente(args)
        if cliente:
            texto_adv = "\n\n".join(
                f"--- {a['citacao']}\n"
                f"similaridade {a['similaridade']:.3f} | desfecho: {a['desfecho']}\n"
                f"tese: {a.get('tese_vencedora', '')}\n"
                f"garantia: {(a.get('toulmin') or {}).get('garantia', '')}\n"
                f"refutação reconhecida: {(a.get('toulmin') or {}).get('refutacao', '')}\n"
                f"ementa: {(a.get('ementa') or '')[:900]}"
                for a in adversos) or "Nenhum precedente adverso fornecido."
            texto_cls = "\n".join(
                f"[Cláusula {c['rotulo']}] {', '.join(c['tipos_por_regra'])}: "
                f"{c['texto'][:600]}"
                for c in clausulas.get("clausulas", [])
                if c.get("tipos_por_regra")) or "Nenhuma cláusula fornecida."

            bruto, _ = cliente.chamar(PROMPT_REFUTACAO.format(
                alegacao=toulmin.get("alegacao", ""),
                dados=toulmin.get("dados", ""),
                garantia=toulmin.get("garantia", ""),
                respaldo=toulmin.get("respaldo", ""),
                atos=json.dumps(fatos.get("atos_de_gestao_alegados", []),
                                ensure_ascii=False, indent=2)[:5000],
                clausulas=texto_cls,
                adversos=texto_adv,
                fracos=json.dumps(fatos.get("pontos_fracos", []), ensure_ascii=False),
            ), max_tokens=2200)
            obj = _json(bruto)
            if obj:
                tipos_ok = {"ausencia_de_prova", "fato_atipico", "conduta_do_autor",
                            "vicio_procedimental", "prescricao_decadencia",
                            "clausula_contratual", "precedente_contrario",
                            "ilegitimidade", "quantificacao_indevida"}
                teses = []
                for t in (obj.get("teses_de_defesa") or []):
                    if not isinstance(t, dict) or not str(t.get("tese", "")).strip():
                        continue
                    tipo_bruto = J.normalizar(str(t.get("tipo", ""))).strip().replace(" ", "_")
                    forca_bruta = J.normalizar(str(t.get("forca", ""))).strip()
                    teses.append({
                        "tese": str(t.get("tese", ""))[:400],
                        # `tipo` agora é normalizado antes de validar: "AUSENCIA_DE_PROVA"
                        # em caixa alta caía em "outro".
                        "tipo": tipo_bruto if tipo_bruto in tipos_ok else "outro",
                        "tipo_fora_do_dominio": tipo_bruto not in tipos_ok,
                        "ancoragem": str(t.get("ancoragem", ""))[:300],
                        # Força inválida vai para "alta", não "media": rebaixar ao
                        # meio da escala é escolha silenciosa e NÃO conservadora —
                        # subestima o risco que o revisor precisa avaliar.
                        "forca": (forca_bruta
                                  if forca_bruta in ("alta", "media", "baixa")
                                  else "alta"),
                        "forca_fora_do_dominio":
                            forca_bruta not in ("alta", "media", "baixa"),
                        "como_o_autor_pode_responder":
                            str(t.get("como_o_autor_pode_responder", "") or "")[:400],
                        # Distingue AUSÊNCIA DE CAMPO de campo presente e vazio. A
                        # versão anterior concluía "a defesa considera
                        # irrespondível" quando o modelo simplesmente omitia a
                        # chave — e esse é o bloqueador mais grave do checklist
                        # ("reveja a viabilidade antes de ajuizar").
                        "irrespondivel_segundo_a_defesa": (
                            "como_o_autor_pode_responder" in t
                            and not str(t.get("como_o_autor_pode_responder") or "").strip()),
                        "campo_resposta_ausente":
                            "como_o_autor_pode_responder" not in t,
                    })
                resultado.update({
                    "teses_de_defesa": teses,
                    "lacunas_probatorias": [str(x)[:300] for x in
                                            (obj.get("lacunas_probatorias") or [])
                                            if x is not None and str(x).strip()
                                            and str(x).strip().lower() != "none"][:8],
                    "precedentes_favoraveis_a_defesa":
                        obj.get("precedentes_favoraveis_a_defesa") or [],
                    "ataque_ao_qualificador": str(
                        obj.get("ataque_ao_qualificador", ""))[:500],
                    "melhor_estrategia_da_defesa": str(
                        obj.get("melhor_estrategia_da_defesa", ""))[:500],
                })

    # Verificação de citação: a defesa também não pode inventar precedente.
    universo = ([a["numero_processo"] for a in adversos]
                + [p["numero_processo"] for p in (paradigma.get("paradigmas_stj", [])
                                                 + paradigma.get("paradigmas_tjce", []))])
    resultado["verificacao_citacao"] = verificar_citacoes(
        json.dumps(resultado, ensure_ascii=False), universo)
    espurias = resultado["verificacao_citacao"]["citacoes_espurias"]

    fortes = [t for t in resultado["teses_de_defesa"] if t.get("forca") == "alta"]
    irrespondiveis = [t for t in resultado["teses_de_defesa"]
                      if t.get("irrespondivel_segundo_a_defesa")]
    resultado["resumo"] = {
        "n_teses": len(resultado["teses_de_defesa"]),
        "n_forca_alta": len(fortes),
        "n_sem_resposta_do_autor": len(irrespondiveis),
        "tipos": dict(Counter(t["tipo"] for t in resultado["teses_de_defesa"])),
    }

    J.salvar_json(_arq(args.caso_id, "refutacao.json"), resultado)
    log.info("Teses de defesa: %d (%d de força alta, %d sem resposta do autor)",
             len(resultado["teses_de_defesa"]), len(fortes), len(irrespondiveis))
    for t in fortes:
        log.warning("  DEFESA FORTE [%s]: %s", t.get("tipo", "?"),
                    str(t.get("tese", ""))[:110])
    if irrespondiveis:
        log.warning("  %d tese(s) que a própria simulação considerou irrespondível "
                    "— reveja a viabilidade antes de ajuizar.", len(irrespondiveis))
    if espurias:
        log.error("  Precedente inventado na refutação: %s", sorted(espurias))
    log.info("Refutação: %s", _arq(args.caso_id, "refutacao.json"))


# ===========================================================================
# ETAPA 4 DA MATRIZ — REDAÇÃO DA SEÇÃO "DO DIREITO"
# ===========================================================================

#: PROMPT MESTRE DE TOULMIN. Três diferenças em relação à versão do projeto:
#:
#: 1. O QUALIFICADOR VEM CALIBRADO, não asserido. A versão original mandava
#:    concluir que as medidas são "imperativas" independentemente da evidência.
#:    Aqui o prompt recebe a faixa derivada da taxa de acolhimento dos
#:    precedentes semelhantes, com as expressões admitidas e as VEDADAS. Se os
#:    dados sustentam "há fundamento para", o modelo não pode escrever
#:    "inequivocamente" — e a auditoria posterior confere.
#:
#: 2. A REFUTAÇÃO JÁ VEM PRONTA, produzida adversarialmente em chamada separada.
#:    O modelo não precisa imaginar a defesa do réu: ele responde a uma defesa que
#:    outro agente construiu com acesso aos precedentes contrários.
#:
#: 3. EXIGE UM MAPA ESTRUTURAL além do texto fluido. A diretriz de não usar os
#:    rótulos "Data/Warrant" no texto final é correta para uma peça, mas se os
#:    rótulos desaparecem ninguém confere se a Refutação foi enfrentada. O mapa
#:    resolve: peça limpa, estrutura auditável.
PROMPT_DIREITO = """Atue como especialista em Processo Civil, Direito Societário e Teoria da Argumentação Jurídica.

Redija o tópico "DO DIREITO" de uma Ação de Dissolução Parcial de Sociedade cumulada com Exclusão de Sócio por Justa Causa e Apuração de Haveres, aplicando rigorosamente o MODELO ARGUMENTATIVO DE TOULMIN.

Os documentos estão ANONIMIZADOS: use os pseudônimos exatamente como aparecem ([PESSOA_1], [RAZAO_SOCIAL_2], [VALOR_ORDEM_7]). NÃO substitua por nomes reais nem invente nomes. NÃO escreva valores em reais.

ESTRUTURA LÓGICA OBRIGATÓRIA (Toulmin), na ordem forense:

1. DADOS (Data) — os fatos provados que demonstram a quebra da affectio societatis e o ato de justa causa, na sequência cronológica, indicando para cada ato o documento que o comprova.

2. GARANTIA (Warrant) — a regra que autoriza passar destes fatos à exclusão: o dispositivo do Código Civil e a cláusula contratual violada, explicitando a conexão. Se o instrumento societário NÃO contiver cláusula sobre o ponto, diga isso e extraia a consequência (aplicação da regra legal supletiva).

3. APOIO (Backing) — a ratio decidendi dos acórdãos fornecidos, demonstrando como o entendimento colegiado valida a Garantia. Destaque a tese jurisprudencial em **negrito**. Cite número do processo, relator e órgão julgador. Onde a grade de cotejo indicar que um elemento falta em um dos lados, NÃO finja aderência: diga que a comparação é parcial e em que medida.
   ATENÇÃO: quando o acórdão estiver marcado como "garantia_autonoma", ele não apenas apoia a regra legal — ele É a regra de passagem, porque a lei não resolve a questão. Nesse caso, trate-o como Garantia e não como mero reforço de autoridade.

4. REFUTAÇÃO (Rebuttal) — enfrente, uma a uma, as teses de defesa fornecidas abaixo, começando pelas de força alta. Para cada uma: enuncie a objeção com honestidade, faça o distinguish do precedente que a defesa invocaria, e responda. Se uma tese de defesa não puder ser respondida com o material disponível, NÃO a esconda: registre-a como ponto a ser enfrentado em prova.

5. QUALIFICADOR E ALEGAÇÃO (Qualifier & Claim) — conclua com o pedido, modalizado EXATAMENTE na força que a evidência empírica autoriza.

=== MODALIZAÇÃO OBRIGATÓRIA (calibrada pelos precedentes, não negociável) ===
Faixa autorizada: {faixa}
Base: {justificativa_qualificador}
{alerta_qualificador}
EXPRESSÕES QUE VOCÊ PODE USAR: {expressoes_admitidas}
EXPRESSÕES PROIBIDAS NESTA PEÇA: {expressoes_vedadas}
Não use nenhum advérbio de certeza que não esteja na lista autorizada. Afirmar força que os precedentes não sustentam enfraquece a peça em contestação e viola o dever de boa-fé processual.

DIRETRIZES DE REDAÇÃO:
- Texto fluido de petição. NÃO escreva os rótulos "Dados", "Garantia", "Backing" no corpo do texto.
- Tom técnico e persuasivo, alinhado ao dever de fundamentação do art. 489 do CPC.
- NÃO invente cláusula, valor, data, precedente ou dispositivo que não esteja no material.
- Todo precedente citado tem de estar entre os fornecidos. Nenhum de memória.
- Onde faltar prova, escreva a alegação de forma condicional e sinalize com "[PROVA A PRODUZIR: ...]".

FORMATO DA SAÍDA — exatamente estas duas partes, nesta ordem:

===TEXTO===
(o tópico DO DIREITO em texto fluido, com subtítulos forenses livres)

===MAPA===
(uma linha por parágrafo do texto acima, no formato:
P<n> | <elemento de Toulmin: dados|garantia|respaldo|refutacao|qualificador|alegacao> | <o que o parágrafo faz, em até 12 palavras>)

O mapa existe para conferência estrutural e não vai na petição. Ele deve cobrir todos os parágrafos e demonstrar que os cinco blocos foram enfrentados.

=== ALEGAÇÃO PRETENDIDA (claim) ===
{alegacao}

=== DADOS E PROVAS (data) ===
{dados}

=== ATOS DE GESTÃO COM PROVA ===
{atos}

=== GARANTIA E RESPALDO INVOCADOS (warrant + backing) ===
{garantia}
{respaldo}

=== CLÁUSULAS DO INSTRUMENTO SOCIETÁRIO ===
{clausulas}

=== CLÁUSULAS AUSENTES E SUAS CONSEQUÊNCIAS ===
{ausentes}

=== ACÓRDÃOS-PARADIGMA E GRADE DE COTEJO (Toulmin, elemento a elemento) ===
{paradigmas}

=== TESES DE DEFESA A ENFRENTAR (produzidas adversarialmente) ===
{defesa}

=== FRAGILIDADES QUE O PRÓPRIO CASO APRESENTA ===
{fracos}

=== BASE ESTATÍSTICA (calculada fora do modelo — não recalcule, não cite números) ===
{estatistica}
"""


def _separar_texto_e_mapa(bruto: str) -> tuple[str, list[dict]]:
    """
    Separa o texto da peça do mapa estrutural.

    Tolerante: se o modelo não emitir o delimitador, devolve tudo como texto e o
    mapa vazio — e a ausência do mapa vira item do checklist em vez de erro
    silencioso.
    """
    if not bruto:
        return "", []
    m = re.search(r"===\s*MAPA\s*===", bruto, re.I)
    if not m:
        texto = re.sub(r"^\s*===\s*TEXTO\s*===\s*", "", bruto, flags=re.I)
        return texto.strip(), []
    texto = re.sub(r"^\s*===\s*TEXTO\s*===\s*", "", bruto[:m.start()], flags=re.I)
    mapa = []
    for linha in bruto[m.end():].strip().splitlines():
        partes = [x.strip() for x in linha.split("|")]
        if len(partes) < 2 or not re.match(r"P?\d+", partes[0]):
            continue
        elemento = J.normalizar(partes[1]).strip()
        # aceita o nome em português ou em inglês
        traducao = {"data": "dados", "grounds": "dados", "warrant": "garantia",
                    "backing": "respaldo", "rebuttal": "refutacao",
                    "qualifier": "qualificador", "claim": "alegacao"}
        elemento = traducao.get(elemento, elemento)
        mapa.append({
            "paragrafo": partes[0],
            "elemento": elemento if elemento in J.CAMPOS_TOULMIN else "indefinido",
            "funcao": partes[2] if len(partes) > 2 else "",
        })
    return texto.strip(), mapa


def modo_direito(args) -> None:
    fp, cp, pp = (_arq(args.caso_id, "fatos.json"),
                  _arq(args.caso_id, "clausulas.json"),
                  _arq(args.caso_id, "paradigma.json"))
    faltando = [p.name for p in (fp, pp) if not p.exists()]
    if faltando:
        raise FileNotFoundError(f"Faltam etapas anteriores: {faltando}. Rode --modo tudo.")
    fatos = json.loads(fp.read_text(encoding="utf-8"))
    clausulas = json.loads(cp.read_text(encoding="utf-8")) if cp.exists() else {}
    paradigma = json.loads(pp.read_text(encoding="utf-8"))

    toulmin_caso = fatos.get("toulmin_caso") or {}
    rp = _arq(args.caso_id, "refutacao.json")
    refutacao = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
    if not rp.exists():
        log.warning("refutacao.json não existe — a peça sairá sem enfrentar a "
                    "defesa provável, que é o elemento Rebuttal de Toulmin. "
                    "Rode --modo refutacao antes.")

    # O QUALIFICADOR vem calibrado da etapa paradigma. Se faltar, a peça é
    # redigida na faixa mais conservadora — nunca na mais forte.
    qualificador = paradigma.get("qualificador_calibrado") or J.calibrar_qualificador(
        0, 0, taxa_base=paradigma.get("taxa_base_do_corpus"))
    toulmin_caso["qualificador"] = "; ".join(
        qualificador.get("expressoes_admitidas", [])[:2])
    log.info("Modalização autorizada: %s", qualificador.get("faixa"))

    # Reverifica grounding e data de cada ato ainda não conferido. Distinguir
    # "conferida e falhou" de "nunca conferida" é essencial: o checklist manda
    # ações diferentes para cada caso, e tratar as duas como a mesma coisa produz
    # bloqueador falso — que treina o revisor a ignorar a lista.
    corpus_p = _arq(args.caso_id, "corpus_caso_anonimizado.txt")
    corpus_caso = corpus_p.read_text(encoding="utf-8") if corpus_p.exists() else ""
    # Confere a PROVENIÊNCIA do corpus antes de usá-lo como padrão de verdade.
    esperada = fatos.get("assinatura_corpus_caso")
    mp = re.search(r"^# assinatura: (\S+)", corpus_caso, re.M)
    mc = re.search(r"^# caso_id: (\S+)", corpus_caso, re.M)
    corpus_confiavel = bool(esperada and mp and mp.group(1) == esperada
                            and mc and mc.group(1) == args.caso_id)
    if corpus_caso and not corpus_confiavel:
        motivos = []
        if not mp or mp.group(1) != esperada:
            motivos.append(f"assinatura esperada {esperada}, encontrada "
                           f"{mp.group(1) if mp else 'ausente'}")
        if not mc or mc.group(1) != args.caso_id:
            motivos.append(f"caso_id esperado {args.caso_id}, encontrado "
                           f"{mc.group(1) if mc else 'ausente'}")
        log.error("corpus_caso_anonimizado.txt NÃO corresponde a fatos.json (%s). "
                  "O grounding NÃO será reverificado contra ele — rode --modo "
                  "fatos de novo.", "; ".join(motivos))
        corpus_caso = ""
    datas_doc = [e["data"] for e in fatos.get("linha_do_tempo_deterministica", [])]
    for ato in fatos.get("atos_de_gestao_alegados", []):
        if not str(ato.get("trecho", "") or "").strip():
            # Ausência de citação NÃO é invenção: são coisas diferentes para o
            # revisor, e o checklist manda ações diferentes.
            ato["grounding"] = {"literal": None, "sobreposicao": None,
                                "motivo": "sem_trecho_informado"}
        elif not (ato.get("grounding") or {}).get("motivo"):
            ato["grounding"] = (
                J.verificar_grounding_texto(str(ato.get("trecho", "")), corpus_caso)
                if corpus_caso
                else {"literal": None, "sobreposicao": None,
                      "motivo": "nao_verificado_corpus_ausente"})
        if ato.get("data_confere_com_documento") is None:
            dd = str(ato.get("data", "") or "")
            ato["data_confere_com_documento"] = (
                any(x.startswith(dd) or dd.startswith(x) for x in datas_doc)
                if dd and datas_doc else None)
    if not corpus_p.exists():
        log.warning("%s não existe — o grounding dos atos não pôde ser "
                    "reverificado. Rode --modo fatos novamente.", corpus_p.name)

    todos_paradigmas = (paradigma.get("paradigmas_stj", [])
                        + paradigma.get("paradigmas_tjce", []))[: args.paradigmas]

    # GRADE DE COTEJO campo a campo, montada em código. É o núcleo do art. 489,
    # §1º, VI: a comparação é uma junção verificável, e o estado de cada campo
    # (ambos_preenchidos / falta_no_caso / falta_no_acordao) vai para o prompt.
    grades = []
    for p in todos_paradigmas:
        # COTEJO SOBRE OS SEIS ELEMENTOS DE TOULMIN. O campo que mais importa é a
        # refutação: comparar a exceção que o precedente reconheceu com o caso É
        # a operação de distinguish do art. 489, §1º, VI — e num cotejo por FIRAC
        # ela não tem campo próprio.
        grade = J.cotejo_toulmin(p.get("toulmin") or {}, toulmin_caso)
        cobertura = sum(1 for g in grade if g["estado"] == "ambos_preenchidos") / len(grade)
        tem_distinguish = any(g["campo"] == "refutacao"
                              and g["estado"] == "ambos_preenchidos" for g in grade)
        grades.append({
            "numero_processo": p["numero_processo"],
            "tribunal": p["tribunal"],
            "citacao": p["citacao"],
            "similaridade": p["similaridade"],
            "tese_vencedora": p.get("tese_vencedora", ""),
            "desfecho": p["desfecho"],
            "papel_do_acordao": p.get("papel_do_acordao", ""),
            "criterios_haveres": p.get("criterios_haveres", []),
            "cobertura_do_cotejo": round(cobertura, 3),
            "distinguish_possivel": tem_distinguish,
            "grade": grade,
        })
    grades.sort(key=lambda g: -g["cobertura_do_cotejo"])
    if grades:
        log.info("Cobertura do cotejo: melhor %.0f%%, pior %.0f%%",
                 100 * grades[0]["cobertura_do_cotejo"],
                 100 * grades[-1]["cobertura_do_cotejo"])
        parciais = [g for g in grades if g["cobertura_do_cotejo"] < 0.6]
        if parciais:
            log.warning("%d paradigma(s) com cobertura abaixo de 60%% — o cotejo "
                        "com eles é parcial e a peça precisa dizer isso.",
                        len(parciais))

    cls_rel = [c for c in clausulas.get("clausulas", []) if c.get("tipos_por_regra")]
    texto_clausulas = "\n\n".join(
        f"[Cláusula {c['rotulo']}] tipos: {', '.join(c['tipos_por_regra'])}\n"
        f"posição: {(c.get('analise') or {}).get('posicao', 'não analisada')}\n"
        f"resumo: {(c.get('analise') or {}).get('resumo', '')}\n"
        f"efeito: {(c.get('analise') or {}).get('efeito_no_litigio', '')}\n"
        f"risco: {(c.get('analise') or {}).get('risco', '')}\n"
        f"texto: {c['texto'][:1400]}"
        for c in cls_rel[: args.clausulas_no_prompt]) or "Nenhuma cláusula fornecida."

    texto_paradigmas = "\n\n".join(
        f"--- {g['citacao']}\n"
        f"similaridade com o caso: {g['similaridade']:.3f} | "
        f"desfecho: {g['desfecho']} | "
        f"cobertura do cotejo: {g['cobertura_do_cotejo']:.0%}\n"
        f"tese: {g['tese_vencedora']}\n"
        f"papel do acórdão: {g.get('papel_do_acordao') or 'não classificado'}"
        f"{'  <- É A GARANTIA, não mero respaldo' if g.get('papel_do_acordao') == 'garantia_autonoma' else ''}\n"
        f"distinguish possível: {'sim' if g.get('distinguish_possivel') else 'NÃO (falta a refutação de um dos lados)'}\n"
        f"critério de haveres: {', '.join(g['criterios_haveres']) or 'não trata'}\n"
        + "\n".join(f"  [{x['campo']}] ({x['estado']})\n"
                    f"    acórdão: {x['acordao'] or '—'}\n"
                    f"    caso:    {x['caso'] or '—'}" for x in g["grade"])
        for g in grades) or "Nenhum paradigma recuperado."

    est = paradigma.get("estatistica_vizinhos", {})
    texto_est = (
        f"vizinhos com mérito julgado: {est.get('n', 0)}\n"
        f"taxa de acolhimento entre vizinhos: "
        f"{est.get('taxa') if est.get('taxa') is not None else 'n/d'}\n"
        f"IC 95%: {est.get('ic95')}\n"
        f"taxa base do corpus: {paradigma.get('taxa_base_do_corpus')}\n"
        f"previsão empírica: {est.get('previsao')}\n"
        f"NÃO apresente esses números como probabilidade de êxito da ação."
    )

    texto_secao, mapa_estrutural = "", []
    if not args.sem_llm:
        cliente = _cliente(args)
        if cliente:
            texto_defesa = "\n".join(
                f"[{str(t.get('forca', 'media')).upper()} | {t.get('tipo', 'outro')}] "
                f"{t.get('tese', '')}\n"
                f"   ancoragem: {t.get('ancoragem', '')}\n"
                + "   resposta que a própria defesa antevê: "
                + (str(t.get("como_o_autor_pode_responder") or "").strip()
                   or "NENHUMA — a defesa a considera irrespondível")
                for t in refutacao.get("teses_de_defesa", [])
            ) or "Nenhuma tese de defesa foi produzida. Rode --modo refutacao."
            if refutacao.get("ataque_ao_qualificador"):
                texto_defesa += (f"\n\nATAQUE À FORÇA DA ALEGAÇÃO: "
                                 f"{refutacao['ataque_ao_qualificador']}")

            prompt = PROMPT_DIREITO.format(
                faixa=qualificador.get("faixa", "sem_base_empirica"),
                justificativa_qualificador=qualificador.get("justificativa", ""),
                alerta_qualificador=(f"ALERTA: {qualificador['alerta_overclaim']}"
                                     if qualificador.get("alerta_overclaim") else ""),
                expressoes_admitidas="; ".join(
                    qualificador.get("expressoes_admitidas", [])),
                expressoes_vedadas="; ".join(
                    qualificador.get("expressoes_vedadas", [])) or "nenhuma",
                alegacao=toulmin_caso.get("alegacao", ""),
                dados=toulmin_caso.get("dados", ""),
                garantia=toulmin_caso.get("garantia", ""),
                respaldo=toulmin_caso.get("respaldo", ""),
                atos=json.dumps(fatos.get("atos_de_gestao_alegados", []),
                                ensure_ascii=False, indent=2)[:6000],
                fracos=json.dumps(fatos.get("pontos_fracos", []), ensure_ascii=False),
                clausulas=texto_clausulas,
                ausentes=json.dumps(
                    {a: clausulas.get("efeito_das_ausencias", {}).get(a, "")
                     for a in clausulas.get("clausulas_ausentes", [])},
                    ensure_ascii=False, indent=2),
                paradigmas=texto_paradigmas,
                defesa=texto_defesa,
                estatistica=texto_est,
            )
            bruto, origem = cliente.chamar(prompt, max_tokens=4600,
                                           json_estrito=False)
            texto_secao, mapa_estrutural = _separar_texto_e_mapa(bruto)
            log.info("Seção gerada (%s): %d caracteres, mapa com %d parágrafos",
                     origem, len(texto_secao), len(mapa_estrutural))

    # VERIFICAÇÃO DE CITAÇÃO. Todo processo mencionado tem de estar entre os
    # fornecidos. Simples de fazer, nunca foi feito na v1, e é a métrica que
    # responde à pergunta que a banca faz primeiro.
    # UNIVERSO COMPLETO do que foi ao prompt: paradigmas do cotejo MAIS os
    # adversos, cujos números vão no bloco de teses de defesa. Sem os adversos, um
    # precedente corretamente citado era acusado de alucinação.
    universo = ([g["numero_processo"] for g in grades]
                + [a["numero_processo"] for a in paradigma.get("paradigmas_adversos", [])]
                + [p["numero_processo"] for p in (paradigma.get("paradigmas_stj", [])
                                                 + paradigma.get("paradigmas_tjce", []))])
    verificacao = verificar_citacoes(texto_secao, universo)
    verificacao["paradigmas_fornecidos"] = sorted(set(universo))
    espurias = verificacao["citacoes_espurias"]
    if espurias:
        log.error("ALUCINAÇÃO DETECTADA: %d precedente(s) citado(s) que não estão "
                  "entre os fornecidos: %s", len(espurias), espurias)
    elif verificacao["n_citados"]:
        log.info("Verificação de citação: %d processos citados, nenhum espúrio.",
                 verificacao["n_citados"])
    else:
        log.warning("A minuta não cita nenhum processo — o cotejo analítico do "
                    "art. 489, §1º, VI exige identificar o precedente.")

    # Valores monetários em claro na saída: seria vazamento do que a
    # anonimização protegeu.
    vazou_valor = re.findall(r"R\$\s*\d[\d.,]*", texto_secao)
    if vazou_valor:
        log.error("A seção gerada traz valor monetário em claro (%s). O modelo "
                  "reconstruiu o que a anonimização mascarou — revise antes de usar.",
                  vazou_valor[:3])

    # ---- AUDITORIA DO QUALIFICADOR -------------------------------------
    # Fecha o ciclo: calibrou, o modelo redigiu, agora se confere se obedeceu.
    # Sem esta conferência a calibração é decoração de prompt.
    auditoria_modal = J.auditar_qualificador(texto_secao, qualificador)
    if auditoria_modal["overclaim"]:
        log.error("OVERCLAIM: %s", auditoria_modal["mensagem"])
    else:
        log.info("Modalização compatível com a evidência (faixa %s).",
                 qualificador.get("faixa"))

    # ---- COBERTURA DOS ELEMENTOS DE TOULMIN ----------------------------
    elementos_no_mapa = {m["elemento"] for m in mapa_estrutural}
    faltando_elem = [c for c in J.CAMPOS_TOULMIN if c not in elementos_no_mapa]
    if mapa_estrutural and faltando_elem:
        log.warning("A peça não cobre %d elemento(s) de Toulmin: %s",
                    len(faltando_elem), faltando_elem)
    elif not mapa_estrutural and texto_secao:
        log.warning("O modelo não emitiu o mapa estrutural — a cobertura dos seis "
                    "elementos não pôde ser verificada.")

    # A refutação é o elemento que o modelo mais tende a pular.
    n_defesas = len(refutacao.get("teses_de_defesa", []))
    enfrentadas = sum(1 for t in refutacao.get("teses_de_defesa", [])
                      if t["tese"][:40].lower() in texto_secao.lower()
                      or any(w in texto_secao.lower()
                             for w in J.normalizar(t["tese"]).split()[:4]
                             if len(w) > 6))
    if n_defesas:
        log.info("Teses de defesa aparentemente enfrentadas: %d de %d",
                 enfrentadas, n_defesas)

    _escrever_peca(args.caso_id, texto_secao, toulmin_caso, fatos, clausulas,
                   paradigma, grades, verificacao, vazou_valor,
                   refutacao, qualificador, auditoria_modal, mapa_estrutural,
                   faltando_elem)


def _escrever_peca(caso_id, texto_secao, toulmin_caso, fatos, clausulas,
                   paradigma, grades, verificacao, vazou_valor,
                   refutacao=None, qualificador=None, auditoria_modal=None,
                   mapa_estrutural=None, faltando_elem=None) -> None:
    refutacao = refutacao or {}
    qualificador = qualificador or {}
    auditoria_modal = auditoria_modal or {}
    mapa_estrutural = mapa_estrutural or []
    faltando_elem = faltando_elem or []
    L: list[str] = []
    L.append("# DO DIREITO\n")
    L.append(f"*Gerado em {datetime.now():%d/%m/%Y às %H:%M} · caso "
             f"`{caso_id}` · corpus `{paradigma.get('hash_corpus', 's/hash')}`*\n")
    L.append("> **MINUTA GERADA POR PIPELINE ASSISTIDO. NÃO PROTOCOLE SEM "
             "REVISÃO INTEGRAL.** " + AVISO + "\n")
    L.append("> Os nomes aparecem como pseudônimos ([PESSOA_1], "
             "[RAZAO_SOCIAL_1], [VALOR_ORDEM_n]). Substitua pelos dados reais "
             "usando `_saida/mapa_anonimizacao.json`, que fica só na sua "
             "máquina, **na última etapa da revisão**.\n")
    L.append("---\n")
    L.append(texto_secao if texto_secao else
             "*(Seção não gerada — rode sem `--sem-llm`.)*")
    L.append("\n\n---\n")

    # ---- Qualificador: o número que autoriza a força do texto ----------
    if qualificador:
        L.append("## Anexo 0 — Modalização calibrada (Qualifier de Toulmin)\n")
        L.append(f"**Faixa autorizada pela evidência: `{qualificador.get('faixa')}`**\n")
        L.append(f"{qualificador.get('justificativa', '')}\n")
        if qualificador.get("comparacao_com_base"):
            L.append(f"{qualificador['comparacao_com_base']}\n")
        if qualificador.get("alerta_overclaim"):
            L.append(f"> **{qualificador['alerta_overclaim']}**\n")
        L.append("| | |")
        L.append("|---|---|")
        L.append(f"| precedentes semelhantes com mérito julgado | {qualificador.get('n')} |")
        L.append(f"| acolheram a tese | {qualificador.get('k')} |")
        if qualificador.get("ic95"):
            L.append(f"| taxa | {qualificador['taxa']:.1%} "
                     f"[{qualificador['ic95'][0]:.1%}; {qualificador['ic95'][1]:.1%}] |")
        L.append(f"| expressões autorizadas | {'; '.join(qualificador.get('expressoes_admitidas', []))} |")
        if qualificador.get("expressoes_vedadas"):
            L.append(f"| expressões vedadas | {'; '.join(qualificador['expressoes_vedadas'][:6])} |")
        L.append("")
        if auditoria_modal.get("overclaim"):
            L.append(f"> **A minuta desobedeceu à calibração.** "
                     f"{auditoria_modal['mensagem']}\n")
        L.append("*Este anexo é a articulação entre a jurimetria e a teoria da "
                 "argumentação: o qualificador de Toulmin, que a literatura deixa "
                 "impressionista, é aqui derivado da taxa empírica de acolhimento "
                 "dos precedentes semelhantes. Governa o limite inferior do "
                 "intervalo, não a taxa pontual — afirmar força exige que o pior "
                 "cenário compatível com os dados ainda a sustente.*\n")

    # ---- Mapa estrutural: os seis elementos foram cobertos? ------------
    if mapa_estrutural:
        L.append("## Anexo I — Mapa estrutural de Toulmin\n")
        L.append("Não vai na petição. Existe para conferir que os seis elementos "
                 "foram enfrentados, já que o texto final não traz os rótulos.\n")
        L.append("| parágrafo | elemento | função |")
        L.append("|---|---|---|")
        for m in mapa_estrutural:
            L.append(f"| {m['paragrafo']} | {m['elemento']} | {m['funcao'][:90]} |")
        L.append("")
        cobertos = {m["elemento"] for m in mapa_estrutural}
        L.append("| elemento de Toulmin | coberto |")
        L.append("|---|:---:|")
        for c, d in J.CAMPOS_TOULMIN.items():
            L.append(f"| **{c}** — {d} | {'sim' if c in cobertos else '**NÃO**'} |")
        L.append("")

    L.append("## Anexo II — Grade do cotejo analítico (Toulmin)\n")
    L.append("A tabela torna o cotejo verificável elemento a elemento, como exige "
             "o art. 489, §1º, VI do CPC. A linha da **refutação** é a mais "
             "importante: comparar a exceção que o precedente reconheceu com o "
             "caso é literalmente a operação de *distinguish*. Onde o estado não é "
             "`ambos_preenchidos`, a comparação é parcial e a peça precisa "
             "declarar isso.\n")
    for g in grades:
        L.append(f"### {g['citacao']}\n")
        L.append(f"Similaridade {g['similaridade']:.3f} · desfecho "
                 f"{g['desfecho']} · cobertura do cotejo "
                 f"**{g['cobertura_do_cotejo']:.0%}** · papel: "
                 f"`{g.get('papel_do_acordao') or 'não classificado'}`"
                 + ("" if g.get("distinguish_possivel")
                    else " · **distinguish impossível: falta a refutação de um dos lados**")
                 + "\n")
        if g["tese_vencedora"]:
            L.append(f"> {g['tese_vencedora']}\n")
        L.append("| elemento | acórdão | caso concreto | estado | operação |")
        L.append("|---|---|---|---|---|")
        for x in g["grade"]:
            destaque = "**" if x["campo"] == "refutacao" else ""
            L.append(f"| {destaque}{x['campo']}{destaque} | "
                     f"{(x['acordao'] or '—')[:170]} | "
                     f"{(x['caso'] or '—')[:170]} | {x['estado']} | "
                     f"{x.get('operacao', '')[:70]} |")
        L.append("")

    L.append("## Anexo III — Linha do tempo com prova (os Dados de Toulmin)\n")
    atos = fatos.get("atos_de_gestao_alegados", [])
    if atos:
        L.append("| data | ato | responsável | dever violado | prova | citação conferida |")
        L.append("|---|---|---|---|---|:---:|")
        for a in atos:
            gnd = a.get("grounding") or {}
            lit = gnd.get("literal")
            marca = ("sim" if lit is True
                     else "*não verificada*" if lit is None
                     else "**NÃO**")
            dt = a.get("data") or "—"
            if a.get("data_confere_com_documento") is False:
                dt += " ⚠"
            elif a.get("data_confere_com_documento") is None and a.get("data"):
                dt += " (não verificada)"
            L.append(f"| {dt} | {str(a.get('ato', ''))[:120]} | "
                     f"{a.get('autor') or '*não atribuído*'} | "
                     f"{(a.get('dever_violado') or '—').replace('_', ' ')} | "
                     f"{str(a.get('prova', ''))[:60]} | {marca} |")
        L.append("\n*⚠ na data = a data alegada NÃO aparece na extração "
                 "determinística dos documentos: o modelo pode tê-la inventado.*")
        L.append("*Citação conferida = **NÃO** significa que o trecho apresentado "
                 "como literal não existe no documento — trate como invenção até "
                 "provar o contrário. \"não verificada\" significa que a "
                 "conferência não rodou, e não que passou.*\n")
    else:
        L.append("*Nenhum ato de gestão foi extraído com prova.*\n")

    det = fatos.get("linha_do_tempo_deterministica", [])
    if det:
        L.append(f"### Eventos datados encontrados por regra ({len(det)})\n")
        L.append("Controle independente do modelo. Evento datado aqui que não "
                 "aparece na tabela acima pode ser omissão relevante.\n")
        L.append("| data | deveres sugeridos pelo período | trecho |")
        L.append("|---|---|---|")
        for e in det[:40]:
            L.append(f"| {e['data']} | "
                     f"{', '.join(d.replace('_', ' ') for d in e['deveres_sugeridos']) or '—'} | "
                     f"{e['trecho'][:150]} |")
        L.append("")

    # ---- Refutação adversarial ----------------------------------------
    if refutacao.get("teses_de_defesa"):
        L.append("## Anexo IV — Defesa provável (Rebuttal produzido "
                 "adversarialmente)\n")
        L.append("Produzido em chamada separada, com o modelo no papel de "
                 "advogado do réu e com acesso aos precedentes em que pretensões "
                 "semelhantes foram rejeitadas. Pedir ao mesmo modelo que "
                 "sustente e refute na mesma chamada produz refutação de palha.\n")
        if refutacao.get("melhor_estrategia_da_defesa"):
            L.append(f"> **Caminho de menor resistência para o réu:** "
                     f"{refutacao['melhor_estrategia_da_defesa']}\n")
        L.append("| força | tipo | tese de defesa | ancoragem | resposta do autor |")
        L.append("|---|---|---|---|---|")
        for t in refutacao["teses_de_defesa"]:
            resp = (t.get("como_o_autor_pode_responder")
                    or ("*campo ausente na resposta do modelo*"
                        if t.get("campo_resposta_ausente")
                        else "**a defesa a considera irrespondível**"))
            L.append(f"| {t.get('forca', '?')} | "
                     f"{str(t.get('tipo', '?')).replace('_', ' ')} | "
                     f"{str(t.get('tese', ''))[:170]} | "
                     f"{str(t.get('ancoragem', ''))[:110]} | {resp[:150]} |")
        L.append("")
        if refutacao.get("ataque_ao_qualificador"):
            L.append(f"**Ataque à força da alegação:** "
                     f"{refutacao['ataque_ao_qualificador']}\n")
        if refutacao.get("lacunas_probatorias"):
            L.append("**Lacunas probatórias que a defesa exploraria:**\n")
            L.extend(f"- {x}\n" for x in refutacao["lacunas_probatorias"])
        adv = paradigma.get("paradigmas_adversos", [])
        if adv:
            L.append(f"\n**Precedentes desfavoráveis recuperados "
                     f"deliberadamente ({len(adv)}):**\n")
            for a in adv:
                L.append(f"- {a['citacao']} — desfecho: {a['desfecho']}")
            L.append("")

    if clausulas.get("clausulas"):
        L.append("## Anexo V — Cláusulas do instrumento societário\n")
        L.append("| cláusula | tipos | posição | efeito no litígio | risco |")
        L.append("|---|---|---|---|---|")
        for c in clausulas["clausulas"]:
            an = c.get("analise") or {}
            if not c.get("tipos_por_regra") and not an:
                continue
            L.append(f"| {c['rotulo']} | "
                     f"{', '.join(t.replace('_', ' ') for t in c['tipos_por_regra']) or '—'} | "
                     f"{an.get('posicao', '—')} | "
                     f"{an.get('efeito_no_litigio', '—')[:150]} | "
                     f"{an.get('risco', '—')[:110]} |")
        L.append("")
        if clausulas.get("clausulas_ausentes"):
            L.append("### Cláusulas ausentes — e por que isso é argumento\n")
            for a in clausulas["clausulas_ausentes"]:
                efeito = clausulas.get("efeito_das_ausencias", {}).get(a, "")
                L.append(f"- **{a.replace('_', ' ')}:** {efeito}")
            L.append("")

    # ---- CHECKLIST DE REVISÃO HUMANA (capítulo 4.2) -----------------------
    C: list[str] = []
    C.append("# Checklist de revisão humana\n")
    C.append(f"*Caso `{caso_id}` · {datetime.now():%d/%m/%Y %H:%M}*\n")
    C.append("O pipeline **não pode** validar os itens abaixo. Marque um a um "
             "antes de protocolar. Esta lista é o operacional do que o capítulo "
             "4.2 chama de *human-in-the-loop* — sem ela, a expressão é retórica.\n")

    C.append("## Bloqueadores\n")
    bloq = []
    if verificacao["citacoes_espurias"]:
        bloq.append(f"**Precedente inventado.** A minuta cita "
                    f"{len(verificacao['citacoes_espurias'])} processo(s) que não "
                    f"estão entre os fornecidos: "
                    f"{', '.join(verificacao['citacoes_espurias'])}. Remova ou "
                    f"substitua antes de qualquer outra revisão.")
    if vazou_valor:
        bloq.append(f"**Valor monetário em claro.** A minuta traz "
                    f"{', '.join(vazou_valor[:5])}. O modelo reconstruiu o que a "
                    f"anonimização mascarou. Confira se o valor está correto — e "
                    f"se veio do documento ou foi inventado.")
    falharam = [a for a in atos if (a.get("grounding") or {}).get("literal") is False]
    if falharam:
        bloq.append(f"**{len(falharam)} ato(s) com citação que NÃO existe no "
                    f"documento:** "
                    f"{[str(a.get('ato', ''))[:45] for a in falharam]}. O trecho "
                    f"foi apresentado como literal e não foi localizado — trate "
                    f"como invenção do modelo até conferir no original.")
    nao_verificados = [a for a in atos
                       if (a.get("grounding") or {}).get("literal") is None]
    if nao_verificados:
        bloq.append(f"**{len(nao_verificados)} ato(s) cuja citação não pôde ser "
                    f"verificada.** Não é aprovação: a conferência não rodou. "
                    f"Rode --modo fatos de novo para gerar "
                    f"corpus_caso_anonimizado.txt.")
    datas_ruins = [a for a in atos if a.get("data_confere_com_documento") is False]
    if datas_ruins:
        bloq.append(f"**{len(datas_ruins)} data(s) que não aparecem nos "
                    f"documentos:** {[a.get('data') for a in datas_ruins]}.")
    parciais = [g for g in grades if g["cobertura_do_cotejo"] < 0.6]
    if parciais:
        bloq.append(f"**{len(parciais)} paradigma(s) com cotejo parcial** "
                    f"(cobertura < 60%). Verifique se a minuta declarou a "
                    f"parcialidade ou se afirmou aderência que a grade não sustenta.")
    if auditoria_modal.get("overclaim"):
        bloq.append(f"**Modalização acima do que os dados sustentam.** "
                    f"{auditoria_modal['mensagem']}")
    if faltando_elem and texto_secao and mapa_estrutural:
        bloq.append(f"**A peça não cobre {len(faltando_elem)} elemento(s) de "
                    f"Toulmin:** {faltando_elem}. Sem refutação, a peça não "
                    f"antecipa a defesa; sem qualificador, afirma força sem "
                    f"declarar o grau.")
    if not texto_secao:
        bloq.append("**Nenhuma seção foi gerada.** A minuta está vazia — rode sem "
                    "`--sem-llm`, ou verifique se a chamada de API falhou.")
    elif not mapa_estrutural:
        bloq.append("**O modelo não emitiu o mapa estrutural.** A cobertura dos "
                    "seis elementos não pôde ser verificada — confira à mão se "
                    "os cinco blocos estão no texto.")
    sem_distinguish = [g for g in grades if not g.get("distinguish_possivel")]
    if grades and len(sem_distinguish) == len(grades):
        bloq.append("**Nenhum paradigma permite distinguish**: falta a refutação "
                    "em todos os acórdãos recuperados ou no caso. A operação "
                    "central do art. 489, §1º, VI não pôde ser executada.")
    irresp = [t for t in refutacao.get("teses_de_defesa", [])
              if t.get("irrespondivel_segundo_a_defesa")]
    if irresp:
        bloq.append(f"**{len(irresp)} tese(s) de defesa que a própria simulação "
                    f"adversarial considerou irrespondível:** "
                    f"{[t['tese'][:60] for t in irresp]}. Reveja a viabilidade "
                    f"antes de ajuizar.")
    # A chave é `citacoes_espurias` (nome devolvido por `verificar_citacoes`).
    # `espurias` não existe, e o bloqueador ficava MORTO: o log avisava, e o
    # checklist — que é o artefato que o revisor lê — não.
    _esp_ref = (refutacao.get("verificacao_citacao") or {}).get("citacoes_espurias")
    if _esp_ref:
        bloq.append(f"**A refutação citou precedente inexistente:** {_esp_ref}.")
    aud = (fatos.get("anonimizacao") or {}).get("auditoria") or {}
    if aud.get("revisar_manualmente"):
        bloq.append(f"**{aud['revisar_manualmente']['n']} sequência(s) numérica(s) "
                    f"não formatadas** nos documentos, possivelmente telefone. "
                    f"Não foram mascaradas automaticamente para não destruir "
                    f"número de processo. Confira.")
    C.extend(f"- [ ] {b}\n" for b in bloq) if bloq else C.append(
        "- Nenhum bloqueador automático detectado. Isso **não** significa que a "
        "minuta está correta — significa que os testes automáticos passaram.\n")

    C.append("\n## Conferência dos elementos de Toulmin\n")
    for c, d in J.CAMPOS_TOULMIN.items():
        C.append(f"- [ ] **{c}** ({d}) está presente e é sustentado pelo material.\n")
    C.append(f"- [ ] A modalização usada no texto está na faixa "
             f"`{qualificador.get('faixa', '?')}` e não a excede.\n")
    C.append("- [ ] Cada tese de defesa do Anexo IV foi enfrentada no texto, e "
             "não apenas mencionada.\n")
    C.append("- [ ] O distinguish foi feito sobre a refutação real do precedente, "
             "não sobre uma versão enfraquecida dela.\n")

    C.append("\n## Conferência jurídica obrigatória\n")
    for item in [
        "Cada cláusula citada na minuta existe no instrumento, com o rótulo correto.",
        "Cada dispositivo legal citado está vigente e diz o que a minuta afirma.",
        "A tese de cada paradigma foi lida no acórdão inteiro, não só na ementa.",
        "Nenhum paradigma citado foi superado, distinguido ou está em julgamento "
        "de repetitivo.",
        "A imputação de conduta a cada sócio tem prova documental — não inferência.",
        "O procedimento prévio que o contrato exige (notificação, reunião, quórum, "
        "mediação) foi cumprido, ou a peça justifica a dispensa.",
        "Não há cláusula compromissória de arbitragem que exclua a via judicial.",
        "A data-base da apuração está fundamentada no art. 605 do CPC e coerente "
        "com os fatos.",
        "O critério de apuração pedido é compatível com o contrato e com o "
        "paradigma invocado.",
        "Os valores foram substituídos pelos reais e reconferidos no documento "
        "contábil de origem.",
        "Todos os pseudônimos foram substituídos pelos nomes reais.",
        "A prescrição e a decadência foram verificadas.",
        "A competência e o valor da causa estão corretos.",
    ]:
        C.append(f"- [ ] {item}\n")

    if fatos.get("pontos_fracos"):
        C.append("\n## Fragilidades que o próprio pipeline apontou\n")
        C.extend(f"- [ ] {f}\n" for f in fatos["pontos_fracos"])
    if fatos.get("provas_faltantes"):
        C.append("\n## Provas a produzir\n")
        C.extend(f"- [ ] {f}\n" for f in fatos["provas_faltantes"])

    C.append("\n## Rastreabilidade\n")
    C.append(f"- corpus: `{paradigma.get('hash_corpus', 's/hash')}`\n")
    C.append(f"- consulta usada na recuperação: `{paradigma.get('consulta_usada', '')[:300]}`\n")
    _tcf = verificacao.get("taxa_citacao_fiel")
    C.append(f"- taxa de citação fiel: "
             f"{f'{_tcf:.0%}' if _tcf is not None else 'n/a (nenhum processo citado)'}"
             + chr(10))
    C.append(f"- faixa de modalização: `{qualificador.get('faixa', '?')}` "
             f"(n={qualificador.get('n')}, k={qualificador.get('k')})\n")
    C.append(f"- teses de defesa simuladas: "
             f"{len(refutacao.get('teses_de_defesa', []))}\n")
    C.append(f"- paradigmas fornecidos ao modelo: "
             f"{', '.join(verificacao['paradigmas_fornecidos'])}\n")

    _arq(caso_id, "DO_DIREITO.md").write_text("\n".join(L), encoding="utf-8")
    _arq(caso_id, "CHECKLIST_REVISAO.md").write_text("\n".join(C), encoding="utf-8")
    J.salvar_json(_arq(caso_id, "cotejo.json"), {
        "caso_id": caso_id, "grades": grades, "verificacao_citacao": verificacao,
        "valores_em_claro": vazou_valor,
        "qualificador_calibrado": qualificador,
        "auditoria_modalizacao": auditoria_modal,
        "mapa_estrutural": mapa_estrutural,
        "elementos_toulmin_faltando": faltando_elem,
    })
    log.info("Minuta:    %s", _arq(caso_id, "DO_DIREITO.md"))
    log.info("Checklist: %s", _arq(caso_id, "CHECKLIST_REVISAO.md"))
    if bloq:
        log.warning("%d BLOQUEADOR(ES) no checklist — leia antes de usar a minuta.",
                    len(bloq))


# ===========================================================================
# MODO CONSULTA — caso concreto contra o corpus
# ===========================================================================

def modo_consulta(args) -> None:
    if not args.caso:
        log.error("Use --caso 'descrição do caso concreto'")
        return
    tops = (json.loads(J.TOPICOS_SEMELHANCA.read_text(encoding="utf-8"))
            if J.TOPICOS_SEMELHANCA.exists() else {"topicos": []})
    juri = (json.loads(J.JURIMETRIA_JSON.read_text(encoding="utf-8"))
            if J.JURIMETRIA_JSON.exists() else {})

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    from sklearn.preprocessing import normalize

    # Similaridade sobre texto MASCARADO: o caso do usuário não tem desfecho,
    # então casar pelo vocabulário do desfecho é ruído puro.
    # MESMA rota do --modo paradigma: `_indice_corpus` ajusta o vetorizador só
    # nos documentos (a consulta não entra no IDF) e a consulta TAMBÉM é
    # mascarada. Antes eram duas implementações, e a mesma pergunta dava números
    # diferentes em cada modo.
    regs, meta, vec, X = _indice_corpus(tuple(args.camadas))
    vizinhos = _recuperar(args.caso, regs, vec, X, args.k)
    if vizinhos and vizinhos[0]["_sim"] < 0.05:
        log.warning("Similaridade máxima de apenas %.3f: a consulta pode não ter "
                    "relação com o corpus. Os números abaixo são de vizinhos "
                    "fracos e não devem ser lidos como estimativa.",
                    vizinhos[0]["_sim"])
    est = _estat(vizinhos)          # mesma função do --modo paradigma
    n_val, k_val = est["n"], est["acolhidos"]
    taxa_global = (juri.get("global") or {}).get("taxa_acolhimento")

    previsao = est["previsao"]
    ic = tuple(est["ic95"]) if est.get("ic95") else (float("nan"), float("nan"))

    topico_de = {m["id"]: t for t in tops["topicos"] for m in t["membros"]}
    topicos_viz = Counter(topico_de[v["id"]]["titulo"] for v in vizinhos
                          if v["id"] in topico_de)

    print("\n" + "=" * 74)
    print("AVISO:", textwrap.fill(AVISO, 70, subsequent_indent="       "))
    print("=" * 74)
    print(f"\nCASO: {textwrap.fill(args.caso, 70)}\n")
    print(f"ESTIMATIVA EMPÍRICA (calculada fora do modelo de linguagem)")
    print(f"  vizinhos analisados      : {len(vizinhos)} (k={args.k})")
    print(f"  com mérito julgado       : {n_val}")
    print(f"  acolhidos                : {k_val}")
    if n_val:
        print(f"  taxa entre os vizinhos   : {k_val / n_val:.1%} "
              f"[{ic[0]:.1%}; {ic[1]:.1%}]")
    if taxa_global is not None:
        print(f"  taxa base do corpus      : {taxa_global:.1%}  <- compare sempre")
    print(f"  previsão                 : {previsao}")
    if n_val and n_val < 10:
        print(f"  ATENÇÃO: com n={n_val} o intervalo tem largura "
              f"{ic[1] - ic[0]:.0%} — praticamente não informativo.")
    if topicos_viz:
        print(f"\n  tópicos dos vizinhos:")
        for t, c in topicos_viz.most_common():
            print(f"    - {t} ({c})")

    print(f"\nPRECEDENTES RECUPERADOS\n")
    for i, v in enumerate(vizinhos, 1):
        print(f"[{i}] similaridade {v['_sim']:.3f}")
        print(f"    {J.citar_acordao(v)}")
        print(f"    Desfecho: {v['desfecho']}")
        if v.get("dispositivos_citados"):
            print(f"    Dispositivos: {'; '.join(v['dispositivos_citados'][:6])}")
        if v.get("ementa"):
            print(f"    {textwrap.fill(v['ementa'][:300], 68, initial_indent='    ', subsequent_indent='    ').strip()}")
        print()

    resposta_llm, conflito = "", None
    if not args.sem_llm:
        cliente = _cliente(args)
        if cliente:
            precedentes = "\n".join(
                f"- {J.citar_acordao(v)}\n  Desfecho: {v['desfecho']}\n"
                f"  Ementa: {(v.get('ementa') or '')[:700]}"
                for v in vizinhos)
            prompt = f"""Você é um analista jurimétrico. Com base EXCLUSIVAMENTE nos precedentes abaixo (acórdãos reais do TJCE), analise o caso do usuário.

Responda em português, nesta estrutura:
1. DESFECHO MAIS PROVÁVEL — e por quê, à luz dos precedentes.
2. FUNDAMENTOS QUE O TRIBUNAL TENDE A USAR.
3. BASE LEGAL RECORRENTE nos precedentes citados.
4. LINHA DE ARGUMENTAÇÃO com melhor chance.
5. RISCOS — o que, nos precedentes, derrubou pretensões semelhantes.

Cite SEMPRE o número do processo do acórdão que fundamenta cada ponto.
Não invente precedentes: use apenas os fornecidos.
A estimativa estatística independente aponta: {previsao} (taxa entre vizinhos: {f'{k_val / n_val:.1%}' if n_val else 'n/d'}). Se sua leitura divergir dela, diga isso explicitamente.

CASO DO USUÁRIO:
{args.caso}

PRECEDENTES:
{precedentes}
"""
            resposta_llm, _ = cliente.chamar(prompt, max_tokens=1800,
                                             json_estrito=False)
            print("ANÁLISE ASSISTIDA\n")
            print(textwrap.fill(resposta_llm, 74) if resposta_llm
                  else "(modelo não respondeu)")

            # VERIFICAÇÃO DE CITAÇÃO: nenhum processo citado pode estar fora do
            # conjunto recuperado. Trivial de fazer e nunca foi feito.
            citados = set(re.findall(r"\d{7}-\d{2}\.\d{4}\.\d\.\d{2}\.\d{4}",
                                     resposta_llm))
            validos = {v["numero_processo"] for v in vizinhos}
            espurias = citados - validos
            conflito = {
                "processos_citados": sorted(citados),
                "citacoes_espurias": sorted(espurias),
                "taxa_citacao_fiel": round(
                    len(citados & validos) / max(len(citados), 1), 3),
            }
            _tf = conflito.get("taxa_citacao_fiel")
            print(f"\nVERIFICAÇÃO DE CITAÇÃO: {conflito['n_citados']} processos "
                  f"citados, {len(conflito['citacoes_espurias'])} fora do conjunto "
                  f"recuperado"
                  + (f" (fidelidade {_tf:.0%})." if _tf is not None
                     else " (nenhum processo citado)."))
            if espurias:
                print(f"  ALUCINAÇÃO DETECTADA: {', '.join(sorted(espurias))}")
            if resposta_llm and n_val:
                diz_provido = bool(re.search(r"\bprovido|acolhi", resposta_llm[:900], re.I))
                if diz_provido != (previsao.startswith("acolhimento")):
                    print("  DIVERGÊNCIA: a leitura do modelo não coincide com a "
                          "estimativa empírica. Prefira a estimativa empírica.")

    print("\n" + "=" * 74)
    print("AVISO:", textwrap.fill(AVISO, 70, subsequent_indent="       "))
    print("=" * 74 + "\n")

    DIR_CONSULTAS.mkdir(parents=True, exist_ok=True)
    J.salvar_json(DIR_CONSULTAS / f"consulta_{datetime.now():%Y%m%d_%H%M%S}.json", {
        "caso": args.caso,
        "parametros": {"k": args.k, "modelo": args.modelo, "provedor": args.provedor},
        "hash_corpus": meta.get("hash_corpus", ""),
        "estimativa": {"n_vizinhos": len(vizinhos), "n_merito": n_val,
                       "acolhidos": k_val,
                       "taxa": (k_val / n_val) if n_val else None,
                       "ic95": [ic[0], ic[1]] if n_val else None,
                       "taxa_base_corpus": taxa_global, "previsao": previsao},
        "topicos_dos_vizinhos": topicos_viz.most_common(),
        "precedentes": [{"numero_processo": v["numero_processo"],
                         "similaridade": v["_sim"], "desfecho": v["desfecho"],
                         "relator": v.get("relator_canonico", ""),
                         "camara": v.get("orgao_julgador", ""),
                         "data": v.get("data_julgamento", ""),
                         "citacao": J.citar_acordao(v)} for v in vizinhos],
        "resposta_llm": resposta_llm,
        "verificacao_citacao": conflito,
        "aviso": AVISO,
    })


# ===========================================================================
# VERIFICAÇÃO DE CITAÇÃO — uma implementação só, para os três modos
# ===========================================================================

#: Número CNJ e classe recursal do STJ, nas duas grafias.
_RX_CITACAO = re.compile(
    r"\d{7}-\d{2}\.\d{4}\.\d\.\d{2}\.\d{4}"
    r"|(?:AgInt|AgRg|EDcl|EREsp)?\s*(?:no|em)?\s*"
    r"(?:A?R?E?Sp|REsp|RE|HC|RHC|MS|CC)\s*n?[ºo°.]?\s*[\d.]{4,}",
    re.I,
)


def _chave_citacao(bruto: str) -> str:
    """
    Forma canônica de um número de processo para COMPARAÇÃO.

    Existe porque a comparação anterior era por substring com `in`, e isso tinha
    dois defeitos fatais: (i) um único registro com `numero_processo` vazio fazia
    `"" in c` ser sempre verdadeiro e ANULAVA a verificação inteira, zerando a
    taxa de citação espúria; (ii) o regex de captura era sensível à caixa, então
    "REsp 1.877.331" escrito pelo modelo nunca casava com "RESP 1877331"
    armazenado, e todo precedente do STJ legitimamente citado era acusado de
    alucinação.
    """
    return re.sub(r"[^0-9a-z]", "", J.normalizar(bruto or ""))


def verificar_citacoes(texto: str, universo: list[str]) -> dict:
    """
    Confere se todo processo citado em `texto` pertence a `universo`.

    `universo` deve conter TODOS os processos que foram ao prompt — incluindo os
    precedentes adversos, que iam no bloco de teses de defesa e não entravam na
    lista de válidos, gerando falso alarme de alucinação.
    """
    validos = {_chave_citacao(x) for x in universo if _chave_citacao(x)}
    citados_bruto = {m.group(0).strip() for m in _RX_CITACAO.finditer(texto or "")}
    citados, espurias = {}, []
    for bruto in citados_bruto:
        chave = _chave_citacao(bruto)
        if not chave or len(chave) < 6:
            continue
        citados[bruto] = chave
        # Casamento por SUFIXO/PREFIXO canônico: cobre "REsp 1877331" contra
        # "AgInt no REsp 1877331" sem o furo do substring vazio.
        if not any(chave == v or chave.endswith(v) or v.endswith(chave)
                   for v in validos):
            espurias.append(bruto)
    n = len(citados)
    return {
        "processos_citados": sorted(citados),
        "citacoes_espurias": sorted(espurias),
        # None quando nada foi citado: 0% é o pior caso possível, e zero citações
        # é o melhor. Reportar 0% treinava o revisor a ignorar a métrica.
        "taxa_citacao_fiel": (None if n == 0
                              else round((n - len(espurias)) / n, 3)),
        "n_citados": n,
        "universo_fornecido": sorted(universo),
    }


# ===========================================================================
# AUXILIARES
# ===========================================================================

def _analisar_modulo():
    """Importa 02_analisar.py, cujo nome começa com dígito e não é importável."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "analisar", Path(__file__).resolve().parent / "02_analisar.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cliente(args):
    try:
        return _analisar_modulo().ClienteLLM(provedor=args.provedor,
                                             modelo=args.modelo)
    except RuntimeError as e:
        log.error("LLM indisponível: %s", e)
        return None


def _json(bruto: str):
    return _analisar_modulo().extrair_json(bruto)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modo", action="append",
                    choices=["init", "fatos", "clausulas", "paradigma",
                             "refutacao", "direito", "consulta", "tudo"])
    ap.add_argument("--caso-id", default="", help="nome da pasta em dados/casos/")
    ap.add_argument("--caso", help="texto livre do caso (modo consulta)")
    ap.add_argument("--camadas", nargs="+", default=["nucleo", "amplo"],
                    choices=["nucleo", "amplo"])
    ap.add_argument("--k", type=int, default=12,
                    help="vizinhos recuperados; abaixo de 10 o IC fica largo demais")
    ap.add_argument("--k-stj", type=int, default=5)
    ap.add_argument("--k-adversos", type=int, default=5,
                    help="precedentes desfavoráveis recuperados de propósito, "
                         "para a Refutação operar o distinguish")
    ap.add_argument("--paradigmas", type=int, default=5,
                    help="paradigmas levados ao cotejo analítico")
    ap.add_argument("--clausulas-no-prompt", type=int, default=12)
    ap.add_argument("--orcamento-contexto", type=int, default=22_000,
                    help="caracteres de documento enviados ao LLM no modo fatos")
    ap.add_argument("--provedor", default="groq", choices=["groq", "ollama"])
    ap.add_argument("--modelo", default="llama-3.3-70b-versatile")
    ap.add_argument("--sem-llm", action="store_true")
    ap.add_argument("--permitir-sem-anonimizar", action="store_true",
                    help="NÃO use com documento de cliente real")
    ap.add_argument("--manter-valores", action="store_true",
                    help="não mascara valores monetários (segredo de negócio)")
    args = ap.parse_args()

    modos = args.modo or (["consulta"] if args.caso else ["tudo"])
    if "tudo" in modos:
        modos = ["fatos", "clausulas", "paradigma", "refutacao", "direito"]
    if any(m != "consulta" for m in modos) and not args.caso_id:
        log.error("--caso-id é obrigatório fora do modo consulta. "
                  "Comece com: python 03_peca.py --modo init --caso-id meu-caso")
        return 2

    # Código de saída REFLETE falha. A versão anterior devolvia 0 mesmo com três
    # etapas erradas, e nenhum script de reprodução detectava o problema.
    falhas = 0
    for m in modos:
        log.info("### MODO: %s", m.upper())
        try:
            {"init": modo_init, "fatos": modo_fatos, "clausulas": modo_clausulas,
             "paradigma": modo_paradigma, "refutacao": modo_refutacao,
             "direito": modo_direito, "consulta": modo_consulta}[m](args)
        except (FileNotFoundError, RuntimeError, ValueError) as e:
            log.error("MODO %s falhou: %s", m.upper(), e)
            falhas += 1
    if falhas:
        log.error("%d modo(s) falharam. Não use os artefatos desta execução.", falhas)
    return 1 if falhas else 0


if __name__ == "__main__":
    raise SystemExit(main())
