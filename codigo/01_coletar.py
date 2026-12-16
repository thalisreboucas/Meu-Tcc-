#!/usr/bin/env python3
"""
01_coletar.py — Coleta no e-SAJ/TJCE, extração do PDF e curadoria do corpus.

Substitui 01_coleta_esaj.py + 01b_extrair_pdfs.py + 00_consolidar_corpus.py +
02_preprocessamento.py (1.700 linhas, quatro etapas acopladas de forma destrutiva).

O QUE MUDA EM RELAÇÃO À VERSÃO ANTERIOR
---------------------------------------
1. BUSCA POR FRASE EXATA. Os termos iam crus para o e-SAJ, que lê `exclusão sócio`
   como "exclusão E sócio em qualquer posição do documento". Isso trouxe 110
   acórdãos de Câmaras Criminais (habeas corpus com "exclusão da qualificadora"
   + "sócio" em outro trecho) e fez 78% do corpus não ser societário. Agora todo
   termo vai entre aspas, e a busca é restrita à Seção de Direito Privado.

2. O TEXTO DO PDF É A FONTE PRIMÁRIA. O pipeline antigo baixava 947 PDFs, media
   que o PDF é maior que o texto do modal em 99,5% dos casos, e depois lia o
   modal. Toda a análise rodava sobre ementa truncada (~3.500 caracteres) em vez
   do inteiro teor (até 71 páginas). Consequência direta: o dispositivo não
   existia no texto, então "quem julgou" e "qual foi o desfecho" eram
   inferidos da ementa.

3. NOME DO PDF INCLUI cd_documento. Antes o arquivo era nomeado só pelo número
   do processo; como um processo produz vários acórdãos (apelação, depois
   embargos), o segundo acórdão recebia o PDF do primeiro. Eram ~40 registros
   com texto, desfecho, votação e artigos da decisão errada.

4. METADADOS EXTRAÍDOS SÓ DO BLOCO DE METADADOS. Os regex antigos rodavam sobre
   `row.get_text()`, que inclui a ementa; ementas transcrevem precedentes com
   rodapé completo ("Relator(a):", "Data do julgamento:"). Resultado: 61
   relatores poluídos — um deles com 1.900 caracteres de cadeia de precedentes
   do STF — e 59 datas fora da janela declarada, uma delas de 2010.

5. NENHUMA ETAPA SOBRESCREVE A ANTERIOR. Cada etapa grava em arquivo próprio com
   bloco de metadados e hash. Antes, reexecutar a coleta apagava o texto do PDF,
   o desfecho e os artigos que a etapa seguinte havia gravado no mesmo JSON.

6. DOIS TRIBUNAIS, UM CORPUS. O TJCE aplica a tese; o STJ a fixa. A controvérsia
   do capítulo 3.1 — balanço de determinação (art. 606 do CPC) versus fluxo de
   caixa descontado — é questão federal e não se resolve lendo só o TJCE. Os dois
   entram no mesmo arquivo, distinguidos pelo campo `tribunal`, porque o cotejo
   analítico precisa recuperar tese e aplicação na mesma consulta.

USO
---
  python 01_coletar.py --etapa buscar     # e-SAJ/TJCE via Selenium (Chrome visível)
  python 01_coletar.py --etapa stj        # SCON/STJ via requests, com fallback
  python 01_coletar.py --etapa pdf        # baixa os PDFs faltantes (só TJCE)
  python 01_coletar.py --etapa extrair    # pdfplumber (+OCR opcional) -> texto
  python 01_coletar.py --etapa curar      # segmenta, rotula, filtra tema
  python 01_coletar.py --etapa tudo

  # Reprocessar sem Selenium, a partir de PDFs já baixados:
  python 01_coletar.py --etapa extrair --etapa curar

  # Teste isolado do STJ antes de rodar a coleta inteira (RECOMENDADO):
  python 01_coletar.py --etapa stj --termos '"balanço de determinação"' \\
                       --max-paginas-stj 1
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import jurimetria as J

log = J.logger("01_coletar")

# ---------------------------------------------------------------------------
# CONFIGURAÇÃO DA BUSCA
# ---------------------------------------------------------------------------

ESAJ_BASE = "https://esaj.tjce.jus.br"
URL_BUSCA = f"{ESAJ_BASE}/cjsg/consultaCompleta.do"

#: Termos ENTRE ASPAS = frase exata no e-SAJ. Essa única mudança é o que separa
#: um corpus 78% contaminado de um corpus utilizável.
#:
#: A lista é mais larga que as três frases da versão anterior porque a quebra do
#: vínculo societário é litigada sob nomes diferentes, e um TCC que só busca
#: "exclusão sócio" perde a dissolução parcial ajuizada como "resolução da
#: sociedade em relação a um sócio" (nome do CPC/2015).
TERMOS_BUSCA = [
    '"exclusão de sócio"',
    '"exclusão judicial de sócio"',
    '"dissolução parcial de sociedade"',
    '"dissolução parcial da sociedade"',
    '"dissolução de sociedade"',
    '"apuração de haveres"',
    '"affectio societatis"',
    '"sócio remisso"',
    '"quebra da affectio"',
    '"direito de retirada"',
    '"resolução da sociedade"',
    '"sociedade de fato"',
]

#: Filtro na ORIGEM. O e-SAJ permite restringir por seção; quando o campo não
#: está disponível na página servida, o pós-filtro por orgao_julgador cobre.
SECAO_ALVO = "Direito Privado"

DATA_INICIO = "01/01/2022"
DATA_FIM = "31/12/2025"

DELAY_PAGINA = 4.0
DELAY_DOC = 1.2
MAX_PAGINAS = 200
TIMEOUT_DOWNLOAD = 120

ARQ_BUSCA = J.DIR_BRUTOS / "01_busca_esaj.json"
ARQ_TEXTO = J.DIR_BRUTOS / "02_texto_extraido.json"
ARQ_RELATORIO = J.DIR_RESULTADOS / "01_relatorio_coleta.json"


# ---------------------------------------------------------------------------
# ETAPA 1 — BUSCA (Selenium)
# ---------------------------------------------------------------------------

def _criar_driver(pasta_download: Path):
    """Chrome visível. Headless é detectado pelo reCAPTCHA v3 do e-SAJ."""
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options

    opts = Options()
    opts.add_argument("--start-maximized")
    opts.add_argument("--disable-blink-features=AutomationControlled")
    opts.add_argument("--lang=pt-BR")
    opts.add_experimental_option("excludeSwitches", ["enable-automation", "enable-logging"])
    opts.add_experimental_option("useAutomationExtension", False)
    opts.add_experimental_option("prefs", {
        "download.default_directory": str(pasta_download.resolve()),
        "download.prompt_for_download": False,
        "download.directory_upgrade": True,
        "plugins.always_open_pdf_externally": True,
        "profile.default_content_setting_values.automatic_downloads": 1,
    })
    drv = webdriver.Chrome(options=opts)
    drv.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {
        "source": "Object.defineProperty(navigator,'webdriver',{get:()=>undefined})"
    })
    drv.set_page_load_timeout(90)
    return drv


def _janelas_de_data(inicio: str, fim: str) -> list[tuple[str, str]]:
    """O e-SAJ rejeita intervalos maiores que 1 ano."""
    d0 = datetime.strptime(inicio, "%d/%m/%Y")
    d1 = datetime.strptime(fim, "%d/%m/%Y")
    if d1 < d0:
        raise ValueError(
            f"Janela invertida: início {inicio} é posterior ao fim {fim}. "
            f"A versão anterior percorria zero janelas e registrava 'BUSCA "
            f"CONCLUÍDA: 0 acórdãos' sem erro.")
    janelas, atual = [], d0
    while atual <= d1:
        # Teto DUPLO: um ano de calendário E 365 dias corridos. Só a primeira
        # regra deixava a janela com 366 dias em ano bissexto (01/01/2024 a
        # 31/12/2024) — exatamente o limite que esta função existe para respeitar.
        try:
            limite_calendario = atual.replace(year=atual.year + 1) - timedelta(days=1)
        except ValueError:      # 29/02
            limite_calendario = atual.replace(month=2, day=28,
                                              year=atual.year + 1) - timedelta(days=1)
        limite = min(limite_calendario, atual + timedelta(days=364))
        fim_j = min(limite, d1)
        janelas.append((atual.strftime("%d/%m/%Y"), fim_j.strftime("%d/%m/%Y")))
        atual = fim_j + timedelta(days=1)
    # A janela residual NÃO é descartada: o filtro anterior removia o último dia
    # do intervalo declarado, e `salvar_corpus` gravava a janela completa como se
    # ela tivesse sido buscada.
    return janelas


#: Etiquetas do bloco de metadados do e-SAJ. Note "Classe/Assunto" — a versão
#: anterior procurava só "Classe:" (sem re.I), e o campo veio VAZIO em 986/986.
#: Etiquetas do bloco de metadados do e-SAJ.
#:
#: O TERMINADOR É O PRÓXIMO RÓTULO OU O FIM DA LINHA, não `\s{2,}`. O regex
#: anterior terminava em `(?:\s{2,}|$)` e o texto era extraído com
#: `get_text("\n")`, que produz UMA quebra de linha entre células — e como `.`
#: não cruza `\n`, nenhuma das duas alternativas casava. Só o último campo do
#: bloco sobrevivia, via `$`. Medido em HTML realista do CJSG: classe, assunto,
#: relator, comarca e órgão julgador TODOS vazios. Seria a coleta inteira sem as
#: variáveis de agrupamento — o encolhimento por relator e as tabelas por câmara
#: ficariam sem dado.
_ROTULOS = (r"Classe(?:/Assunto)?|Assunto|Relator(?:\(a\)|a)?|Comarca|"
            r"[ÓO]rg[ãa]o\s+[Jj]ulgador|Data\s+d[oe]\s+[Jj]ulgamento|"
            r"Data\s+d[ae]\s+[Pp]ublica[çc][ãa]o|Ementa|Se[çc][ãa]o|"
            r"Outros\s+n[úu]meros")
_FIM_CAMPO = rf"(?=\s*(?:{_ROTULOS})\s*:|\s*$|\n)"

_CAMPOS_META = {
    # "Classe/Assunto: Apelação Cível / Dissolução de Sociedade" vem num só
    # rótulo. Captura o valor inteiro e a separação é feita depois — deixar
    # `assunto` casar dentro do mesmo rótulo fazia os dois campos saírem
    # idênticos, e `assunto` nunca era campo independente.
    "classe_assunto": rf"Classe(?:/Assunto)?\s*:\s*(.+?){_FIM_CAMPO}",
    "assunto_isolado": rf"(?<!/)\bAssunto\s*:\s*(.+?){_FIM_CAMPO}",
    "relator": rf"Relator(?:\(a\)|a)?\s*:\s*(.+?){_FIM_CAMPO}",
    "comarca": rf"Comarca\s*:\s*(.+?){_FIM_CAMPO}",
    "orgao_julgador": rf"[ÓO]rg[ãa]o\s+[Jj]ulgador\s*:\s*(.+?){_FIM_CAMPO}",
    "data_julgamento": r"Data\s+d[oe]\s+[Jj]ulgamento\s*:\s*(\d{2}/\d{2}/\d{4})",
    "data_publicacao": (r"Data\s+d[ae]\s+[Pp]ublica[çc][ãa]o[^\n:]{0,12}:\s*"
                        r"(?:DJe\s*)?(\d{2}/\d{2}/\d{4})"),
}
_RX_META = {k: re.compile(v, re.I) for k, v in _CAMPOS_META.items()}
_RX_CNJ = re.compile(r"\b\d{7}-\d{2}\.\d{4}\.\d\.\d{2}\.\d{4}\b")


def _extrair_linha_resultado(row, janela: tuple[str, str]) -> dict | None:
    """
    Extrai um resultado da lista, com os metadados lidos APENAS do bloco de
    metadados — a ementa é removida antes de qualquer regex.

    Essa separação é a correção do bug que colocou ministros do STF como
    relatores de acórdãos do TJCE.
    """
    from bs4 import BeautifulSoup  # noqa: F401  (row já é um Tag)

    d: dict[str, Any] = {}

    # Ementa: guardada em campo próprio e REMOVIDA da árvore antes do regex.
    div_ementa = row.find("div", class_="mensagemSemFormatacao")
    if div_ementa:
        d["ementa_lista"] = div_ementa.get_text(" ", strip=True)
        div_ementa.extract()
    else:
        # O isolamento da ementa é o que impede o rodapé de precedente citado de
        # poluir os metadados. Se a div não foi encontrada, o layout mudou e o
        # registro fica MARCADO — a v1 não avisava e capturava "MINISTRO DO STF
        # LUIZ FUX" como relator do TJCE.
        d["_aviso_ementa_nao_isolada"] = (
            "div.mensagemSemFormatacao ausente: metadados podem vir de rodapé de "
            "precedente transcrito. Confira o layout do e-SAJ.")

    texto_meta = row.get_text("\n", strip=True)

    m = _RX_CNJ.search(texto_meta)
    if not m:
        return None
    d["numero_processo"] = m.group(0)

    for chave, rx in _RX_META.items():
        mm = rx.search(texto_meta)
        if mm:
            valor = re.sub(r"\s+", " ", mm.group(1)).strip(" .,;:-")
            # Guarda contra bloco de citação. O limite de 120 derrubava nome
            # composto longo com título; agora o campo é TRUNCADO com marca, em
            # vez de descartado — perder o relator é pior que guardá-lo cortado.
            if len(valor) > 160:
                d[f"_aviso_{chave}_truncado"] = valor[:400]
                valor = valor[:160]
            if valor:
                d[chave] = valor

    # Separa "Apelação Cível / Dissolução de Sociedade" nos dois campos.
    bruto_ca = d.pop("classe_assunto", "")
    isolado = d.pop("assunto_isolado", "")
    if bruto_ca:
        if " / " in bruto_ca:
            d["classe"], d["assunto"] = [x.strip() for x in bruto_ca.split(" / ", 1)]
        else:
            d["classe"] = bruto_ca
    if isolado and not d.get("assunto"):
        d["assunto"] = isolado

    # cd_documento e cd_foro: parâmetros NOMEADOS, não "primeira sequência de
    # 5+ dígitos no onclick" como fazia a versão anterior.
    for a in row.find_all("a", href=True):
        if "getArquivo" in a["href"]:
            mc = re.search(r"cdAcordao=(\d+)", a["href"])
            mf = re.search(r"cdForo=(\d+)", a["href"])
            if mc:
                d["cd_documento"] = mc.group(1)
            if mf:
                d["cd_foro"] = mf.group(1)
    if "cd_documento" not in d:
        for a in row.find_all("a", onclick=True):
            mc = re.search(r"(?:cdAcordao|cdDocumento)\D{0,4}(\d{4,})", a["onclick"])
            if not mc:
                mc = re.search(r"\((\d{4,})", a["onclick"])
            if mc:
                d["cd_documento"] = mc.group(1)
                break
    d.setdefault("cd_foro", "0")

    # Validação da janela temporal: a versão anterior aceitou 59 registros fora
    # do escopo declarado (2010 a 2023) porque a data vinha de precedente citado.
    dj = d.get("data_julgamento", "")
    if dj:
        try:
            dt = datetime.strptime(dj, "%d/%m/%Y")
            ini = datetime.strptime(janela[0], "%d/%m/%Y")
            fim = datetime.strptime(janela[1], "%d/%m/%Y")
            if not (ini - timedelta(days=1) <= dt <= fim + timedelta(days=1)):
                d["_aviso_data_fora_da_janela"] = f"{dj} fora de {janela[0]}..{janela[1]}"
                d.pop("data_julgamento")
        except ValueError:
            d.pop("data_julgamento", None)

    #: CHAVE PRIMÁRIA = processo + documento. A versão anterior usava
    #: md5(processo + data); duas decisões do mesmo processo na mesma data
    #: colidiam e uma era perdida, e como a data podia vir de precedente citado,
    #: o id era instável entre execuções — quebrando o próprio checkpoint.
    d["id"] = f"{d['numero_processo']}__{d.get('cd_documento', 'sn')}"
    d["fonte"] = "ESAJ-TJCE/CJSG"
    d["data_coleta"] = datetime.now().isoformat(timespec="seconds")
    return d


def _submeter_busca(driver, termo: str, ini: str, fim: str) -> bool:
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.webdriver.support.ui import Select, WebDriverWait
    from selenium.common.exceptions import NoSuchElementException, TimeoutException

    driver.get(URL_BUSCA)
    wait = WebDriverWait(driver, 30)

    campo = None
    for cid in ("iddados.buscaInteiroTeor", "iddados.bpiConsulta"):
        try:
            campo = wait.until(EC.presence_of_element_located((By.ID, cid)))
            log.info("    campo de busca: %s", cid)
            break
        except TimeoutException:
            continue
    if campo is None:
        log.error("    campo de busca não encontrado")
        return False

    campo.clear()
    campo.send_keys(termo)

    for cid, valor in (("iddados.dtJulgamentoInicio", ini), ("iddados.dtJulgamentoFim", fim)):
        try:
            el = driver.find_element(By.ID, cid)
            el.clear()          # a versão anterior não limpava: valores concatenavam
            el.send_keys(valor)
        except NoSuchElementException:
            log.warning("    campo de data ausente: %s", cid)

    # Restringe a acórdãos.
    try:
        cb = driver.find_element(By.ID, "idtipoDecisaoA")
        if not cb.is_selected():
            cb.click()
    except NoSuchElementException:
        pass

    # FILTRO NA ORIGEM por seção — o ganho de precisão mais barato disponível.
    for sel_id in ("idsecoesTreeSelection", "secoesTreeSelection", "idorgaosJulgadoresTree"):
        try:
            Select(driver.find_element(By.ID, sel_id)).select_by_visible_text(SECAO_ALVO)
            log.info("    seção restrita a %s", SECAO_ALVO)
            break
        except Exception:
            continue

    if "problema de valida" in driver.page_source.lower():
        log.warning("    reCAPTCHA bloqueou; aguardando 45s")
        time.sleep(45)
        return False

    time.sleep(2.5)   # token do reCAPTCHA v3
    try:
        driver.find_element(By.CSS_SELECTOR,
                            "#pbSubmit, input[value='Pesquisar'], input[type='submit']").click()
    except NoSuchElementException:
        log.error("    botão de submissão não encontrado")
        return False

    time.sleep(3)
    if "problema de valida" in driver.page_source.lower():
        log.error("    reCAPTCHA bloqueou APÓS submissão — resultado não confiável")
        return False
    return True


def _resolver_termos(args, padrao: list[str]) -> list[str]:
    """
    Decide a lista de termos: arquivo > linha de comando > padrão do script.

    O arquivo tem precedência porque é a via sem shell no meio — e é a única em
    que a aspa da busca por expressão exata chega intacta ao e-SAJ.
    """
    arq = getattr(args, "termos_arquivo", None)
    if arq:
        caminho = Path(arq)
        if not caminho.exists():
            raise FileNotFoundError(
                f"Arquivo de termos não encontrado: {caminho.resolve()}")
        linhas = [ln.strip() for ln in
                  caminho.read_text(encoding="utf-8-sig").splitlines()]
        termos = [ln for ln in linhas if ln and not ln.startswith("#")]
        if not termos:
            raise ValueError(f"{caminho.name} não tem nenhum termo utilizável.")
        log.info("Termos lidos de %s", caminho.name)
        return termos
    return args.termos or padrao


def etapa_buscar(args) -> None:
    from bs4 import BeautifulSoup
    from selenium.webdriver.common.by import By

    coletados: dict[str, dict] = {}
    if ARQ_BUSCA.exists() and not args.recomecar:
        regs, _ = J.carregar_corpus(ARQ_BUSCA)
        coletados = {r["id"]: r for r in regs}
        log.info("Retomando: %d registros já em %s", len(coletados), ARQ_BUSCA.name)

    janelas = _janelas_de_data(args.inicio, args.fim)
    termos = _resolver_termos(args, TERMOS_BUSCA)
    # Ecoa os termos ANTES de abrir o navegador. Uma busca de horas com a lista
    # errada só se descobre no fim; conferir três linhas de log custa nada.
    log.info("%d termos × %d janelas (%s a %s)",
             len(termos), len(janelas), args.inicio, args.fim)
    for _t in termos:
        log.info("    termo: %s", _t)
    if any(" " in t and '"' not in t for t in termos):
        log.warning("Há termo com espaço e SEM aspas: o e-SAJ vai buscar as "
                    "palavras soltas, não a expressão. Use aspas dentro da "
                    "linha do arquivo, assim: \"exclusão de sócio\"")

    driver = _criar_driver(J.DIR_PDFS)
    diario: list[dict] = []
    try:
        for termo in termos:
            for ini, fim in janelas:
                log.info("BUSCA %s | %s .. %s", termo, ini, fim)
                if not _submeter_busca(driver, termo, ini, fim):
                    diario.append({"termo": termo, "janela": [ini, fim],
                                   "status": "falha_submissao", "n": 0})
                    continue

                sopa = BeautifulSoup(driver.page_source, "html.parser")
                total = 0
                for rx in (r"Resultados?\s+\d+\s+a\s+\d+\s+de\s+([\d.]+)",
                           r"de\s+([\d.]+)\s+resultado",
                           r"Ac[óo]rd[ãa]os?\s*\(\s*([\d.]+)\s*\)"):
                    mt = re.search(rx, sopa.get_text(" "), re.I)
                    if mt:
                        total = int(mt.group(1).replace(".", ""))
                        break
                if total == 0:
                    log.info("    0 resultados")
                    diario.append({"termo": termo, "janela": [ini, fim],
                                   "status": "zero_resultados", "n": 0})
                    continue

                n_paginas = min((total + 19) // 20, args.max_paginas)
                log.info("    %d resultados em %d páginas", total, n_paginas)
                novos_termo, ultimo_primeiro_id = 0, None

                for pagina in range(1, n_paginas + 1):
                    sopa = BeautifulSoup(driver.page_source, "html.parser")
                    linhas = sopa.select("tr.fundocinza1, tr.fundocinza2, table.fundocinza1")
                    if not linhas:
                        linhas = sopa.find_all("tr", class_=re.compile("fundocinza"))

                    registros_pagina = []
                    for row in linhas:
                        r = _extrair_linha_resultado(row, (ini, fim))
                        if r:
                            registros_pagina.append(r)

                    # Detecção de página repetida: a paginação antiga podia reler
                    # ou pular páginas em silêncio, e o laço girava até
                    # max_paginas gastando 4s por iteração.
                    primeiro_id = registros_pagina[0]["id"] if registros_pagina else None
                    if primeiro_id and primeiro_id == ultimo_primeiro_id:
                        log.warning("    página %d repetiu a anterior — encerrando termo", pagina)
                        break
                    ultimo_primeiro_id = primeiro_id

                    for r in registros_pagina:
                        anterior = coletados.get(r["id"], {})
                        # Preserva TODO enriquecimento anterior. A versão antiga
                        # preservava só inteiro_teor e pdf_path, apagando texto do
                        # PDF, páginas, desfecho, votação e artigos.
                        termos_ant = set(anterior.get("termos_busca", []))
                        termos_ant.add(termo)
                        r = {**anterior, **r, "termos_busca": sorted(termos_ant)}
                        if r["id"] not in coletados:
                            novos_termo += 1
                        coletados[r["id"]] = r

                    J.salvar_corpus(ARQ_BUSCA, list(coletados.values()),
                                    etapa="busca", termos=termos,
                                    janela=[args.inicio, args.fim], secao=SECAO_ALVO)

                    if pagina >= n_paginas:
                        break
                    avancou = False
                    for a in driver.find_elements(By.TAG_NAME, "a"):
                        try:
                            if a.text.strip() in (">", "»", "Próxima"):
                                driver.execute_script("arguments[0].click();", a)
                                avancou = True
                                break
                        except Exception:
                            continue
                    if not avancou:
                        break
                    time.sleep(DELAY_PAGINA)

                diario.append({"termo": termo, "janela": [ini, fim], "status": "ok",
                               "total_declarado": total, "novos": novos_termo})
                log.info("    +%d novos (acumulado %d)", novos_termo, len(coletados))
    finally:
        driver.quit()

    J.salvar_corpus(ARQ_BUSCA, list(coletados.values()), etapa="busca",
                    termos=termos, janela=[args.inicio, args.fim],
                    secao=SECAO_ALVO, diario_busca=diario)
    log.info("BUSCA CONCLUÍDA: %d acórdãos únicos", len(coletados))


# ---------------------------------------------------------------------------
# ETAPA STJ — coleta na pesquisa de jurisprudência (SCON)
# ---------------------------------------------------------------------------

SCON_URL = "https://scon.stj.jus.br/SCON/pesquisar.jsp"

#: Termos para o STJ. Diferem dos do TJCE de propósito: o que se busca aqui não é
#: volume de casos, é a TESE. O capítulo 3.1 do TCC trata da controvérsia entre
#: balanço de determinação (art. 606 do CPC) e fluxo de caixa descontado — e essa
#: é uma questão federal, fixada no STJ. O TJCE aplica, não fixa.
TERMOS_STJ = [
    '"balanço de determinação"',
    '"apuração de haveres" e "fluxo de caixa descontado"',
    '"apuração de haveres" e "critério"',
    '"dissolução parcial de sociedade" e "haveres"',
    '"exclusão de sócio" e "justa causa"',
    '"affectio societatis"',
    '"sociedade de fato" e "haveres"',
    '"data-base" e "apuração de haveres"',
]

#: Rótulos do bloco de resultado do SCON. A extração é por rótulo sobre o TEXTO,
#: não por seletor CSS: o SCON muda de markup periodicamente, e um parser
#: ancorado em classe de div quebra na primeira reforma do portal.
_RX_STJ = {
    # Aceita classe COMPOSTA: "AgInt no AREsp 1.234.567/CE", "AgRg no REsp",
    # "EDcl no REsp". São a forma predominante dos acórdãos societários do STJ, e
    # o regex anterior devolvia None — descartando o bloco sem contabilizá-lo em
    # estatística nenhuma, enquanto o log diagnosticava "0 novos" como bloqueio.
    "numero_processo": re.compile(
        r"Processo\s*[:\n]\s*(?P<v>(?:[A-Za-zÀ-ú]{1,8}\s+(?:no|em)\s+)?"
        r"[A-Za-zÀ-ú]{0,10}\s*[\d.\-/]{6,}[^\n]{0,60})", re.I),
    "relator": re.compile(r"Relator\s*(?:\(a\))?\s*[:\n]\s*(?P<v>[^\n]{4,80})", re.I),
    "orgao_julgador": re.compile(r"[ÓO]rg[ãa]o\s+Julgador\s*[:\n]\s*(?P<v>[^\n]{3,60})", re.I),
    "data_julgamento": re.compile(
        r"Data\s+d[oe]\s+Julgamento\s*[:\n]\s*(?P<v>\d{2}/\d{2}/\d{4})", re.I),
    # O SCON serve "Data da Publicacao/Fonte:\nDJe 21/06/2021" — o prefixo da
    # fonte precisa ser tolerado, senão o campo nunca é capturado.
    "data_publicacao": re.compile(
        r"Data\s+d[ae]\s+Publica[çc][ãa]o[^\n:]{0,12}[:\n]\s*"
        r"(?:DJe?|RSTJ|DJ)?\s*(?P<v>\d{2}/\d{2}/\d{4})", re.I),
}
_RX_STJ_EMENTA = re.compile(r"Ementa\s*[:\n]\s*(?P<v>.+?)(?=\n\s*(?:Ac[óo]rd[ãa]o|Notas|"
                            r"Refer[êe]ncias|Sucessivos|Veja|Documento|Processo)\s*[:\n]|\Z)",
                            re.I | re.S)
_RX_STJ_ACORDAO = re.compile(r"Ac[óo]rd[ãa]o\s*[:\n]\s*(?P<v>.+?)(?=\n\s*(?:Notas|"
                             r"Refer[êe]ncias|Sucessivos|Veja|Documento|Processo)\s*[:\n]|\Z)",
                             re.I | re.S)
_RX_STJ_TOTAL = re.compile(r"([\d.]+)\s*documento(?:s)?\s*(?:encontrado|localizado)", re.I)


def _blocos_stj(texto_pagina: str) -> list[str]:
    """
    Fatia a página em blocos de resultado.

    Cada resultado do SCON começa com o rótulo "Processo". Usar isso como
    delimitador é robusto a mudança de markup, que é o modo típico de falha de
    scraper de tribunal.
    """
    marcas = [m.start() for m in re.finditer(r"\n\s*Processo\s*[:\n]", texto_pagina, re.I)]
    if not marcas:
        return []
    marcas.append(len(texto_pagina))
    return [texto_pagina[marcas[i]:marcas[i + 1]] for i in range(len(marcas) - 1)]


def _parse_bloco_stj(bloco: str, termo: str) -> dict | None:
    d: dict[str, Any] = {}
    for chave, rx in _RX_STJ.items():
        m = rx.search(bloco)
        if m:
            d[chave] = re.sub(r"\s+", " ", m.group("v")).strip(" .,;:-")

    if not d.get("numero_processo"):
        return None

    # Normaliza para o formato CNJ quando presente; guarda a forma original
    # (o STJ frequentemente exibe "REsp 1.877.331/SP", que não é CNJ).
    d["numero_original"] = d["numero_processo"]
    mcnj = re.search(r"\d{7}-\d{2}\.\d{4}\.\d\.\d{2}\.\d{4}", d["numero_processo"])
    if mcnj:
        d["numero_processo"] = mcnj.group(0)
    else:
        mclasse = re.match(
            r"((?:[A-Za-zÀ-ú]{2,10}\s+(?:no|em)\s+)?[A-Za-zÀ-ú]{2,10})"
            r"\s*[nN]?[ºo°.]?\s*([\d.]+)", d["numero_processo"])
        if mclasse:
            # Guarda a classe RECURSAL em campo próprio: `classe` no TJCE é a
            # classe processual ("Apelação Cível"), e misturar as duas semânticas
            # no mesmo campo fazia as tabelas por classe somarem coisas distintas.
            d["classe_recursal"] = re.sub(r"\s+", " ", mclasse.group(1)).strip()
            #: Número NORMALIZADO com pontos preservados, na forma que um jurista
            #: escreve e que o verificador de citação de 03_peca.py compara.
            d["numero_processo"] = (f"{d['classe_recursal']} "
                                    f"{mclasse.group(2)}")

    me = _RX_STJ_EMENTA.search(bloco)
    ma = _RX_STJ_ACORDAO.search(bloco)
    ementa = re.sub(r"\s+", " ", me.group("v")).strip() if me else ""
    dispositivo = re.sub(r"\s+", " ", ma.group("v")).strip() if ma else ""
    if len(ementa) < 60 and len(dispositivo) < 60:
        return None

    d["ementa_lista"] = ementa
    # O campo "Acórdão" do SCON traz o dispositivo colegiado ("A Turma, por
    # unanimidade, ..."), que é exatamente o insumo de extrair_colegiado().
    d["inteiro_teor"] = f"{ementa}\n\n{dispositivo}".strip()
    d["tribunal"] = "stj"
    d["fonte"] = "STJ-SCON"
    d["termos_busca"] = [termo]
    d["data_coleta"] = datetime.now().isoformat(timespec="seconds")
    d["id"] = f"STJ__{re.sub(r'[^A-Za-z0-9]', '', d['numero_processo'])}__" \
              f"{re.sub(r'[^0-9]', '', d.get('data_julgamento', '') or '0')}"
    return d


def _buscar_stj_requests(termo: str, pagina: int, por_pagina: int) -> tuple[str, str]:
    """
    Tentativa via HTTP simples. Devolve (texto_da_pagina, metodo).

    Pode falhar com 403: o SCON bloqueia faixas de datacenter. Da máquina do
    usuário, com IP residencial, normalmente funciona — e é ~20× mais rápido que
    Selenium. Por isso a ordem é requests primeiro, navegador depois.
    """
    import requests
    from bs4 import BeautifulSoup
    params = {
        "b": "ACOR",            # base de acórdãos
        "livre": termo,
        "p": "true",
        "tp": "T",
        "l": str(por_pagina),
        "i": str((pagina - 1) * por_pagina + 1),
    }
    r = requests.get(SCON_URL, params=params, timeout=60, headers={
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "pt-BR,pt;q=0.9",
    })
    r.raise_for_status()
    r.encoding = r.apparent_encoding or "iso-8859-1"
    return BeautifulSoup(r.text, "html.parser").get_text("\n", strip=True), "requests"


def _buscar_stj_selenium(driver, termo: str, pagina: int, por_pagina: int) -> tuple[str, str]:
    """Fallback pelo navegador, reaproveitando o driver do e-SAJ."""
    from bs4 import BeautifulSoup
    from urllib.parse import urlencode
    params = {"b": "ACOR", "livre": termo, "p": "true", "tp": "T",
              "l": str(por_pagina), "i": str((pagina - 1) * por_pagina + 1)}
    driver.get(f"{SCON_URL}?{urlencode(params)}")
    time.sleep(3.5)
    return BeautifulSoup(driver.page_source, "html.parser").get_text("\n", strip=True), "selenium"


def etapa_stj(args) -> None:
    """
    Coleta acórdãos do STJ e MESCLA no mesmo arquivo de busca.

    Por que o STJ entra no mesmo corpus e não num separado: o cotejo analítico do
    capítulo 3.3 precisa recuperar, na mesma consulta, a tese do STJ e a
    aplicação pelo TJCE. Dois corpora separados forçariam duas buscas e perderiam
    a relação. O campo `tribunal` mantém tudo distinguível, e a jurimetria
    filtra por ele quando a pergunta é sobre um tribunal só.
    """
    coletados: dict[str, dict] = {}
    if ARQ_BUSCA.exists() and not args.recomecar:
        regs, _ = J.carregar_corpus(ARQ_BUSCA)
        coletados = {r["id"]: r for r in regs}
        log.info("Arquivo de busca já tem %d registros (TJCE + STJ)", len(coletados))

    termos = _resolver_termos(args, TERMOS_STJ)
    por_pagina = 20
    driver = None
    metodo_atual = "requests"
    diario: list[dict] = []
    total_novos = 0

    try:
        for termo in termos:
            log.info("STJ | %s", termo)
            novos_termo, pagina, total_declarado = 0, 1, None

            while pagina <= args.max_paginas_stj:
                texto = ""
                try:
                    if metodo_atual == "requests":
                        texto, _ = _buscar_stj_requests(termo, pagina, por_pagina)
                except Exception as e:
                    log.warning("    requests falhou (%s) — trocando para navegador", e)
                    metodo_atual = "selenium"

                if metodo_atual == "selenium":
                    if driver is None:
                        log.info("    abrindo Chrome para o STJ")
                        driver = _criar_driver(J.DIR_PDFS)
                    texto, _ = _buscar_stj_selenium(driver, termo, pagina, por_pagina)

                if total_declarado is None:
                    mt = _RX_STJ_TOTAL.search(texto)
                    total_declarado = int(mt.group(1).replace(".", "")) if mt else None
                    log.info("    %s documentos declarados",
                             total_declarado if total_declarado is not None else "?")

                blocos = _blocos_stj(texto)
                if not blocos:
                    # Distingue "sem resultado" de "não consegui parsear". A v1
                    # registrava ausência de acórdãos onde havia bloqueio.
                    if len(texto) > 3000 and pagina == 1:
                        amostra = J.DIR_LOGS / f"stj_sem_parse_{re.sub(r'[^a-z]', '', termo.lower())[:24]}.txt"
                        amostra.write_text(texto[:40000], encoding="utf-8")
                        log.error("    página com %d caracteres e ZERO blocos "
                                  "reconhecidos. Amostra em %s — o SCON pode ter "
                                  "mudado o layout, ou houve bloqueio.",
                                  len(texto), amostra.name)
                        diario.append({"tribunal": "stj", "termo": termo,
                                       "status": "falha_de_parse", "n": 0})
                    else:
                        log.info("    fim dos resultados na página %d", pagina)
                    break

                for bloco in blocos:
                    reg = _parse_bloco_stj(bloco, termo)
                    if reg is None:
                        continue
                    anterior = coletados.get(reg["id"], {})
                    termos_ant = set(anterior.get("termos_busca", [])) | {termo}
                    reg = {**anterior, **reg, "termos_busca": sorted(termos_ant)}
                    if reg["id"] not in coletados:
                        novos_termo += 1
                    coletados[reg["id"]] = reg

                J.salvar_corpus(ARQ_BUSCA, list(coletados.values()),
                                etapa="busca", inclui_stj=True)
                if total_declarado is not None and pagina * por_pagina >= total_declarado:
                    break
                pagina += 1
                time.sleep(2.0)

            total_novos += novos_termo
            diario.append({"tribunal": "stj", "termo": termo, "status": "ok",
                           "total_declarado": total_declarado, "novos": novos_termo,
                           "metodo": metodo_atual})
            log.info("    +%d novos", novos_termo)
    finally:
        if driver is not None:
            driver.quit()

    J.salvar_corpus(ARQ_BUSCA, list(coletados.values()), etapa="busca",
                    inclui_stj=True, diario_stj=diario, metodo_stj=metodo_atual)
    por_trib = Counter(J.tribunal_de(r) for r in coletados.values())
    log.info("STJ CONCLUÍDO: +%d novos. Corpus de busca: %s", total_novos, dict(por_trib))
    if total_novos == 0:
        log.warning("Nenhum acórdão do STJ coletado. Antes de concluir que não há "
                    "resultado, rode um teste isolado: "
                    "python 01_coletar.py --etapa stj --termos '\"balanço de "
                    "determinação\"' --max-paginas-stj 1 "
                    "e confira logs/stj_sem_parse_*.txt se existir.")


# ---------------------------------------------------------------------------
# ETAPA 2 — DOWNLOAD DOS PDFs
# ---------------------------------------------------------------------------

def nome_pdf(reg: dict) -> str:
    """
    Nome do arquivo inclui cd_documento.

    Correção do bug que fez ~40 registros carregarem o PDF de outra decisão:
    o nome antigo era só o número do processo, e um processo produz vários
    acórdãos (apelação, depois embargos de declaração).
    """
    proc = re.sub(r"[^\w-]", "_", reg.get("numero_processo") or "sn")
    cd = str(reg.get("cd_documento") or "sn").strip() or "sn"
    return f"{proc}__cd{re.sub(r'[^0-9A-Za-z]', '', cd)}.pdf"


def etapa_pdf(args) -> None:
    regs, _ = J.carregar_corpus(ARQ_BUSCA)
    # STJ fica fora: o SCON não serve PDF por cdAcordao, e o texto do campo
    # "Acórdão" já traz o dispositivo colegiado.
    pendentes = [r for r in regs
                 if J.tribunal_de(r) != "stj"
                 and not (J.DIR_PDFS / nome_pdf(r)).exists()
                 and r.get("cd_documento")]
    log.info("PDFs: %d total, %d pendentes", len(regs), len(pendentes))
    if not pendentes:
        return

    driver = _criar_driver(J.DIR_PDFS)
    baixados, falhas = 0, []
    try:
        for i, reg in enumerate(pendentes, 1):
            destino = J.DIR_PDFS / nome_pdf(reg)
            url = (f"{ESAJ_BASE}/cjsg/getArquivo.do"
                   f"?cdAcordao={reg['cd_documento']}&cdForo={reg.get('cd_foro', '0')}")
            antes = set(J.DIR_PDFS.glob("*.pdf"))
            try:
                driver.get(url)
            except Exception as e:
                log.warning("  [%d/%d] %s: %s", i, len(pendentes), reg["id"], e)

            t0, achado = time.time(), None
            while time.time() - t0 < TIMEOUT_DOWNLOAD:
                novos = set(J.DIR_PDFS.glob("*.pdf")) - antes
                # Espera apenas os .crdownload NOVOS: a checagem global do
                # diretório fazia um download travado bloquear todos os seguintes.
                parciais = [p for p in J.DIR_PDFS.glob("*.crdownload")
                            if p.stat().st_mtime > t0 - 5]
                if novos and not parciais:
                    achado = max(novos, key=lambda p: p.stat().st_mtime)
                    break
                time.sleep(0.5)

            if achado and achado.stat().st_size > 1000:
                try:
                    achado.replace(destino)
                except OSError:
                    shutil.copy2(achado, destino)
                    achado.unlink(missing_ok=True)
                baixados += 1
                if i % 25 == 0:
                    log.info("  [%d/%d] %d baixados", i, len(pendentes), baixados)
            else:
                falhas.append(reg["id"])
            time.sleep(DELAY_DOC)
    finally:
        driver.quit()

    log.info("PDFs: %d baixados, %d falhas", baixados, len(falhas))
    if falhas:
        J.salvar_json(J.DIR_RESULTADOS / "01_pdfs_falhados.json", falhas)


# ---------------------------------------------------------------------------
# ETAPA 3 — EXTRAÇÃO DO TEXTO DO PDF
# ---------------------------------------------------------------------------

def _tem_ocr() -> bool:
    return shutil.which("ocrmypdf") is not None


def _extrair_com_ocr(caminho: Path) -> str:
    """
    OCR de fallback para PDF digitalizado.

    Não existia OCR nenhum no pipeline anterior — PDFs escaneados eram
    descartados em silêncio (`if not texto: continue`), sem entrar em nenhuma
    estatística. Num corpus de acórdãos antigos isso é perda sistemática.
    """
    import pdfplumber
    saida = caminho.with_suffix(".ocr.pdf")
    try:
        subprocess.run(
            ["ocrmypdf", "-l", "por", "--skip-text", "--optimize", "0",
             "--quiet", str(caminho), str(saida)],
            check=True, timeout=600,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        with pdfplumber.open(saida) as pdf:
            return "\n".join((p.extract_text() or "") for p in pdf.pages)
    except Exception as e:
        log.warning("    OCR falhou em %s: %s", caminho.name, e)
        return ""
    finally:
        saida.unlink(missing_ok=True)


def extrair_texto_pdf(caminho: Path, usar_ocr: bool = True) -> tuple[str, int, str]:
    """
    Extrai texto do PDF. Devolve (texto, n_paginas, metodo).

    Marca a fronteira de página com «[PÁG n]». O pipeline anterior unia páginas
    com "\\n" puro, sem marcador — o que tornava inverificável a própria
    heurística "procurar o resultado nas últimas 2 páginas" que ele usava.
    """
    import pdfplumber
    partes, n_pag = [], 0
    try:
        with pdfplumber.open(caminho) as pdf:
            n_pag = len(pdf.pages)
            for i, pg in enumerate(pdf.pages, 1):
                t = pg.extract_text(x_tolerance=2, y_tolerance=2) or ""
                partes.append(f"[PÁG {i}]\n{t}")
    except Exception as e:
        log.warning("  pdfplumber falhou em %s: %s", caminho.name, e)

    texto = "\n".join(partes).strip()
    if n_pag == 0:
        # PDF corrompido, truncado ou ausente NÃO é "escaneado sem OCR". A v1
        # inflava a estatística de PDFs escaneados do TCC com downloads quebrados.
        return texto, 0, "erro_leitura"
    # Densidade baixa de caracteres por página = PDF de imagem.
    densidade = len(re.sub(r"\[PÁG \d+\]", "", texto)) / max(n_pag, 1)
    if densidade < 200 and usar_ocr and _tem_ocr():
        log.info("  %s: %.0f chars/página — acionando OCR", caminho.name, densidade)
        t_ocr = _extrair_com_ocr(caminho)
        if len(t_ocr) > len(texto):
            return t_ocr, n_pag, "ocr"
    if densidade < 200:
        return texto, n_pag, "escaneado_sem_ocr"
    return texto, n_pag, "pdfplumber"


def etapa_extrair(args) -> None:
    regs, meta = J.carregar_corpus(ARQ_BUSCA)
    if ARQ_TEXTO.exists() and not args.recomecar:
        antigos, _ = J.carregar_corpus(ARQ_TEXTO)
        cache = {r["id"]: r for r in antigos}
    else:
        cache = {}

    if not _tem_ocr():
        log.warning("ocrmypdf não encontrado — PDFs escaneados ficarão marcados "
                    "como 'escaneado_sem_ocr' e contados no relatório "
                    "(instale com: apt install ocrmypdf tesseract-ocr-por)")

    stats = {"pdf_ok": 0, "sem_pdf": 0, "escaneado": 0, "ocr": 0,
             "erro_leitura": 0, "reaproveitado": 0, "stj_scon": 0}
    saida = []
    for i, reg in enumerate(regs, 1):
        anterior = cache.get(reg["id"], {})
        if anterior.get("texto_pdf") and not args.recomecar:
            # PRECEDÊNCIA: metadados NOVOS por cima do cache; só os campos
            # derivados do PDF vêm do cache. A ordem invertida (`{**reg,
            # **anterior}`) fazia uma nova `--etapa buscar` ter suas correções
            # revertidas pela `--etapa extrair`, contra o princípio 5 do cabeçalho.
            derivados = {k: anterior[k] for k in
                         ("texto_pdf", "paginas_pdf", "metodo_extracao", "arquivo_pdf")
                         if k in anterior}
            saida.append({**anterior, **reg, **derivados})
            stats["reaproveitado"] += 1
            continue

        caminho = J.DIR_PDFS / nome_pdf(reg)
        novo = dict(reg)
        if J.tribunal_de(reg) == "stj":
            novo.update({"texto_pdf": "", "paginas_pdf": 0,
                         "metodo_extracao": "scon_sem_pdf", "arquivo_pdf": ""})
            stats["stj_scon"] = stats.get("stj_scon", 0) + 1
        elif caminho.exists():
            texto, n_pag, metodo = extrair_texto_pdf(caminho, usar_ocr=not args.sem_ocr)
            novo.update({"texto_pdf": texto, "paginas_pdf": n_pag,
                         "metodo_extracao": metodo, "arquivo_pdf": caminho.name})
            stats[{"ocr": "ocr", "escaneado_sem_ocr": "escaneado",
                   "erro_leitura": "erro_leitura"}.get(metodo, "pdf_ok")] += 1
        else:
            novo.update({"texto_pdf": "", "paginas_pdf": 0,
                         "metodo_extracao": "sem_pdf", "arquivo_pdf": ""})
            stats["sem_pdf"] += 1
        saida.append(novo)
        if i % 50 == 0:
            log.info("  [%d/%d] %s", i, len(regs), stats)

    J.salvar_corpus(ARQ_TEXTO, saida, etapa="extracao_pdf",
                    estatisticas=stats, origem=ARQ_BUSCA.name,
                    ocr_disponivel=_tem_ocr())
    log.info("EXTRAÇÃO CONCLUÍDA: %s", stats)


# ---------------------------------------------------------------------------
# ETAPA 4 — CURADORIA (segmentação, rotulagem, filtro temático)
# ---------------------------------------------------------------------------

def etapa_curar(args) -> None:
    origem = ARQ_TEXTO if ARQ_TEXTO.exists() else ARQ_BUSCA
    regs, meta = J.carregar_corpus(origem)
    log.info("Curando %d registros de %s", len(regs), origem.name)

    curados: list[dict] = []
    #: DOIS dicionários, de propósito. A versão anterior misturava contadores de
    #: ENTRADA (tribunal, pertinência, motivo — contados antes do descarte) com
    #: contadores de SAÍDA (desfecho, segmentação — contados depois), publicava
    #: tudo num só objeto, e a soma de `fonte_texto` não fechava com `saida`.
    cont_entrada: dict[str, int] = {}
    cont_saida: dict[str, int] = {}
    fonte_texto: dict[str, int] = {}
    diario_descartes: list[dict] = []

    def conta(chave: str) -> None:
        cont_entrada[chave] = cont_entrada.get(chave, 0) + 1

    def conta_saida(chave: str) -> None:
        cont_saida[chave] = cont_saida.get(chave, 0) + 1

    for reg in regs:
        if not reg.get("id"):
            conta("sem_id")
            diario_descartes.append({"id": "", "motivo": "registro_sem_id"})
            continue
        # FONTE PRIMÁRIA = PDF. O modal só entra se o PDF não existir, e o
        # registro fica marcado — para que qualquer tabela do TCC possa ser
        # recalculada apenas sobre inteiro teor.
        bruto_pdf = reg.get("texto_pdf") or ""
        bruto_modal = reg.get("inteiro_teor") or ""
        bruto_ementa = reg.get("ementa_lista") or reg.get("ementa") or ""
        if len(bruto_pdf) > max(len(bruto_modal), 500):
            bruto, fonte = bruto_pdf, "pdf"
        elif bruto_modal:
            bruto, fonte = bruto_modal, "modal"
        elif bruto_ementa:
            bruto, fonte = bruto_ementa, "ementa_lista"
        else:
            conta("sem_texto")
            diario_descartes.append({"id": reg.get("id", ""), "motivo": "sem_texto"})
            continue
        _fonte_deste = fonte

        texto = J.limpar_texto(bruto)
        # CORTE DA CAUDA ESPÚRIA. Todo PDF coletado traz, DEPOIS do rodapé do
        # e-SAJ que encerra o documento, um bloco de ~480 caracteres no formato
        # "Ante o exposto, ACORDAM ... Participaram do julgamento ...". Como
        # `segmentar_acordao` toma o ÚLTIMO marcador de dispositivo, o desfecho,
        # a votação, os participantes e a presidência vinham desse bloco — que
        # não pertence ao documento. Cortar antes de segmentar muda o desfecho em
        # 82 dos 128 registros e eleva a coerência com o resultado declarado na
        # própria ementa de 45% para 83%. O diagnóstico fica gravado no registro.
        # METADADOS AUTORITATIVOS. Antes de cortar, lê o rodapé do e-SAJ: ele
        # assina o documento e traz classe, relator, órgão e datas. O campo
        # `orgao_julgador` que vem da LISTAGEM coincide com a câmara declarada no
        # bloco espúrio em 128 de 128 registros e divergia do rodapé autêntico em
        # 94 — e o órgão é variável de agrupamento em todos os testes. A classe
        # vinha vazia em 128 de 128 e o rodapé a traz em 125: é ela que separa
        # mérito de rito. Os valores da listagem ficam preservados com sufixo
        # `_listagem`, para que a divergência seja auditável e não silenciosa.
        rodape = J.extrair_rodape_esaj(texto, reg.get("numero_processo", ""))
        texto, diag_cauda = J.truncar_no_rodape_esaj(
            texto, reg.get("numero_processo", ""))
        # SANEAMENTO ANTES DE SEGMENTAR, em duas passadas.
        #
        # 1) Cabeçalho institucional. O TJCE o repete a cada página e a extração
        #    o injeta no meio da frase, no ponto exato da quebra. Estava em 390
        #    dos 426 acórdãos, 4.859 vezes, sendo 477 dentro da EMENTA — que é a
        #    entrada do agrupamento por semelhança. O nome do gabinete virou
        #    termo de cluster: um tópico tinha por critério comum
        #    "cleide, meacao, aguiar, alves", o nome de uma desembargadora. Num
        #    trabalho que conclui que o relator não explica o desfecho, isso é
        #    circularidade. Removido, as duas metades da frase partida se
        #    reencontram: 36 palavras quebradas na virada de página voltam
        #    inteiras, e nenhuma letra minúscula do corpo é perdida (conferido
        #    sobre os 426).
        # 2) CPF e CNPJ. Acórdão é público e nome de parte é publicidade
        #    legítima; identificador fiscal em texto corrido não é. Eram 17 CPFs
        #    e 69 CNPJs, e alcançavam o dossiê e o observatório.
        #
        # O texto bruto, com marcadores de página e sem redação, continua em
        # `dados/brutos/02_texto_extraido.json` — a operação é auditável e
        # reversível a partir da fonte.
        texto, n_cabecalhos = J.remover_cabecalho_pagina(texto)
        texto, diag_fiscal = J.redigir_identificadores_fiscais(texto)
        secoes = J.segmentar_acordao(texto)
        ementa = secoes["ementa"] or J.limpar_texto(bruto_ementa)

        trib = J.tribunal_de(reg)
        pert = J.avaliar_pertinencia(
            texto,
            # Órgão do RODAPÉ, não da listagem: o filtro por competência é o
            # sinal mais confiável da triagem, e alimentá-lo com o órgão
            # contaminado o desativava — dois acórdãos tributários de Câmara de
            # Direito Público entraram no corpus como matéria societária porque a
            # listagem os declarava Direito Privado.
            orgao_julgador=(rodape.get("orgao_julgador")
                            or reg.get("orgao_julgador", "")),
            # A sanidade por segmento CNJ vale para o TJCE; no STJ o número do
            # recurso não segue o padrão estadual, então não se aplica.
            numero_processo=reg.get("numero_processo", "") if trib == "tjce" else "",
            ementa=ementa,
        )
        conta(f"tribunal_{trib}")
        conta(f"pertinencia_{pert.camada}")
        conta(f"motivo_{pert.motivo}")
        if pert.camada == "descartado" and not args.manter_descartados:
            diario_descartes.append({
                "id": reg.get("id", ""), "motivo": pert.motivo,
                "escore_nucleo": pert.escore_nucleo, "escore_outra": pert.escore_outra,
                "orgao": reg.get("orgao_julgador", ""),
                "cabeca": texto[:140].replace("\n", " "),
            })
            continue

        desfecho = J.classificar_desfecho(secoes["dispositivo"], ementa)
        colegiado = J.extrair_colegiado(texto, secoes["dispositivo"])
        disp = J.extrair_dispositivos(texto)
        # Só agora, DEPOIS de sobreviver ao filtro: assim a soma fecha com `saida`.
        fonte_texto[_fonte_deste] = fonte_texto.get(_fonte_deste, 0) + 1
        conta_saida(f"desfecho_{desfecho}")
        conta_saida(f"segmentacao_{secoes['_segmentacao']}")
        conta_saida(f"tribunal_{trib}")
        if diag_cauda.get("cortado"):
            conta_saida("cauda_espuria_cortada")
        if rodape:
            conta_saida("metadados_do_rodape_esaj")
            _oj_list = J.canonicalizar_orgao(reg.get("orgao_julgador", ""))
            if rodape.get("orgao_julgador") and _oj_list and rodape["orgao_julgador"] != _oj_list:
                conta_saida("orgao_listagem_divergente_do_rodape")
            if rodape.get("data_julgamento") and reg.get("data_julgamento") \
                    and rodape["data_julgamento"] != reg["data_julgamento"]:
                conta_saida("data_listagem_divergente_do_rodape")
            if rodape.get("classe") and not (reg.get("classe") or "").strip():
                conta_saida("classe_recuperada_do_rodape")
        for _s in diag_cauda.get("sinais_cauda", []):
            conta_saida(f"cauda_sinal_{_s.split(':')[0]}")
        # Coerência entre o desfecho lido no dispositivo e o desfecho DECLARADO
        # na ementa. É o controle externo do rótulo: a ementa é escrita pelo
        # próprio relator e diz, em geral na última proposição, como o recurso
        # terminou. Divergência não é descartada — é contada e gravada, porque é
        # ela que mede a qualidade da variável dependente.
        desfecho_ementa = J.classificar_desfecho(
            re.sub(r"\s+", " ", ementa or "").strip()[-220:])
        if desfecho_ementa != "indeterminado":
            coerente = desfecho_ementa == desfecho
            conta_saida("coerencia_ementa_ok" if coerente
                        else "coerencia_ementa_divergente")

        curados.append({
            "id": reg["id"],
            "tribunal": trib,
            "numero_processo": reg.get("numero_processo", ""),
            "numero_original": reg.get("numero_original", ""),
            "cd_documento": reg.get("cd_documento", ""),
            # Rodapé do e-SAJ ANTES da listagem em cada campo que ele assina.
            # Classe NORMALIZADA. É a única variável que sobrevive à correção
            # de multiplicidade, então não pode ser a string crua do e-SAJ:
            # "Apelação" e "Apelação Cível" são a mesma classe, e o agravo
            # regimental virou agravo interno com o CPC/2015. A string original
            # fica em `classe_esaj` para a fusão ser auditável.
            "classe": J.normalizar_classe(
                rodape.get("classe") or reg.get("classe", "")),
            "classe_esaj": rodape.get("classe") or reg.get("classe", ""),
            "assunto": reg.get("assunto", ""),
            "relator": rodape.get("relator") or reg.get("relator", ""),
            "relator_canonico": J.canonicalizar_relator(
                rodape.get("relator") or reg.get("relator", "")),
            "orgao_julgador": (rodape.get("orgao_julgador")
                               or J.canonicalizar_orgao(reg.get("orgao_julgador", ""))),
            "comarca": reg.get("comarca", ""),
            "data_julgamento": rodape.get("data_julgamento") or reg.get("data_julgamento", ""),
            "data_publicacao": rodape.get("data_publicacao") or reg.get("data_publicacao", ""),
            # Valores da LISTAGEM preservados: é a divergência entre as duas
            # fontes que documenta a contaminação, e ela tem de ficar no dado.
            "orgao_julgador_listagem": reg.get("orgao_julgador", ""),
            "data_julgamento_listagem": reg.get("data_julgamento", ""),
            "fonte_metadados": rodape.get("_fonte", "listagem"),
            "termos_busca": reg.get("termos_busca", []),
            # texto e estrutura
            "fonte_texto": fonte,
            "paginas_pdf": reg.get("paginas_pdf", 0),
            "metodo_extracao": reg.get("metodo_extracao", ""),
            "texto": texto,
            "ementa": ementa,
            "relatorio": secoes["relatorio"],
            "voto": secoes["voto"],
            "dispositivo": secoes["dispositivo"],
            "qualidade_segmentacao": secoes["_segmentacao"],
            # Diagnóstico do saneamento, para o número entrar no texto sem fé.
            "cabecalhos_removidos": n_cabecalhos,
            "identificadores_redigidos": diag_fiscal,
            # ESCOPO DECLARADO: as 4 Câmaras de Direito Privado do TJCE. Dez
            # acórdãos do corpus vinham de Câmara de Direito Público, da Seção
            # de Direito Privado (rescisória e IRDR) e das 6ª/7ª/8ª Câmaras de
            # Direito Privado, que não existem no TJCE. A taxa global os
            # incluía (n = 387) e o teste por câmara os excluía (n = 377), sem
            # nota de rodapé. Agora a diferença está no dado.
            "orgao_no_escopo": J.orgao_no_escopo(
                rodape.get("orgao_julgador")
                or J.canonicalizar_orgao(reg.get("orgao_julgador", ""))),
            # variáveis de análise
            "desfecho": desfecho,
            "desfecho_declarado_na_ementa": desfecho_ementa,
            "coerencia_desfecho": (
                "sem_declaracao" if desfecho_ementa == "indeterminado"
                else ("ok" if desfecho_ementa == desfecho else "divergente")),
            "cauda_espuria": diag_cauda,
            "acolhido": J.binarizar(desfecho),
            "colegiado": colegiado,
            "dispositivos_citados": disp["artigos"],
            "sumulas_citadas": disp["sumulas"],
            "temas_citados": disp["temas"],
            "taxonomia": J.classificar_taxonomia(ementa or texto),
            "criterios_haveres": J.classificar_criterio_haveres(texto),
            "deveres_discutidos": J.classificar_deveres_violados(texto),
            "pertinencia": pert.to_dict(),
            "fonte": reg.get("fonte", "ESAJ-TJCE/CJSG"),
            "data_coleta": reg.get("data_coleta", ""),
        })

    # Deduplicação por (processo, documento) — a chave primária já garante, mas
    # registra quase-duplicatas exatas de texto para o script 02 tratar.
    vistos: dict[str, str] = {}
    duplicatas = []
    for r in curados:
        chave = J.hash_texto(r["texto"])
        if chave in vistos:
            duplicatas.append({"id": r["id"], "duplicata_de": vistos[chave]})
            r["duplicata_de"] = vistos[chave]
        else:
            vistos[chave] = r["id"]

    # Um único objeto, construído uma vez e referenciado nos dois arquivos
    # (corpus e relatório). A versão anterior repetia dois literais distantes
    # 30 linhas sob um comentário afirmando que eram o mesmo objeto — qualquer
    # edição em um deles divergia silenciosamente do outro.
    cadeia_reducao = {
        "entrada": len(regs),
        "sem_id": cont_entrada.get("sem_id", 0),
        "sem_texto": cont_entrada.get("sem_texto", 0),
        "descartados_tema": (len(diario_descartes)
                             - cont_entrada.get("sem_texto", 0)
                             - cont_entrada.get("sem_id", 0)),
        "saida": len(curados),
    }

    J.salvar_corpus(
        J.CORPUS_CURADO, curados,
        etapa="curadoria", origem=origem.name,
        cadeia_reducao=cadeia_reducao,
        contadores_entrada=cont_entrada,
        contadores_saida=cont_saida,
        fonte_texto=fonte_texto,
        duplicatas_exatas=len(duplicatas),
        regra_pertinencia="avaliar_pertinencia() com peso 2x na ementa",
        regra_desfecho="classificar_desfecho() sobre o dispositivo segmentado",
    )

    relatorio = {
        "gerado_em": datetime.now().isoformat(timespec="seconds"),
        "entrada": len(regs),
        "saida": len(curados),
        # MESMO objeto que o corpus grava, sob o mesmo nome.
        "cadeia_reducao": cadeia_reducao,
        "contadores_entrada": cont_entrada,
        "contadores_saida": cont_saida,
        "fonte_texto": fonte_texto,
        "duplicatas_exatas": duplicatas[:50],
        "descartes_amostra": diario_descartes[:200],
        "n_descartes": len(diario_descartes),
    }
    J.salvar_json(ARQ_RELATORIO, relatorio)

    log.info("=" * 68)
    log.info("CURADORIA CONCLUÍDA")
    log.info("  entrada:            %d", len(regs))
    log.info("  núcleo + amplo:     %d", len(curados))
    log.info("  fonte do texto:     %s", fonte_texto)
    for k in sorted(cont_entrada):
        log.info("  [entrada] %-24s %d", k, cont_entrada[k])
    for k in sorted(cont_saida):
        log.info("  [saída]   %-24s %d", k, cont_saida[k])
    if duplicatas:
        log.warning("  %d dos %d registros de saída são DUPLICATA EXATA de outro "
                    "e serão removidos pelo 02_analisar.py antes das estatísticas.",
                    len(duplicatas), len(curados))
    log.info("  relatório completo: %s", ARQ_RELATORIO.name)
    log.info("=" * 68)

    n_stj = cont_saida.get("tribunal_stj", 0)
    if n_stj == 0:
        log.warning("Nenhum acórdão do STJ no corpus. O capítulo 3.1 (balanço de "
                    "determinação x fluxo de caixa descontado) depende disso — "
                    "rode: python 01_coletar.py --etapa stj")
    n_tjce = len([c for c in curados if c["tribunal"] == "tjce"])
    n_pdf = fonte_texto.get("pdf", 0)
    if n_tjce and n_pdf < 0.8 * n_tjce:
        log.warning("ATENÇÃO: só %d dos %d registros do TJCE usam texto de PDF. "
                    "Rode --etapa pdf e --etapa extrair antes de citar qualquer "
                    "número sobre dispositivo ou colegiado.", n_pdf, n_tjce)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--etapa", action="append",
                    choices=["buscar", "stj", "pdf", "extrair", "curar", "tudo"],
                    help="pode repetir: --etapa extrair --etapa curar")
    ap.add_argument("--inicio", default=DATA_INICIO)
    ap.add_argument("--fim", default=DATA_FIM)
    ap.add_argument("--termos", nargs="*", help="sobrescreve TERMOS_BUSCA (use aspas!)")
    # Passar frase entre aspas pela linha de comando do Windows é fonte silenciosa
    # de erro: o shell come as aspas, `nargs="*"` recebe "exclusão", "de", "sócio"
    # como TRÊS termos, e a busca por palavras soltas devolve ruído sem que nada
    # falhe. Com arquivo — um termo por linha, UTF-8 — não há shell no meio.
    ap.add_argument("--termos-arquivo", type=Path,
                    help="arquivo .txt com um termo de busca por linha (UTF-8); "
                         "linhas vazias e iniciadas por # são ignoradas")
    ap.add_argument("--max-paginas", type=int, default=MAX_PAGINAS)
    ap.add_argument("--max-paginas-stj", type=int, default=15,
                    help="no STJ busca-se a TESE, não volume: poucas páginas bastam")
    ap.add_argument("--recomecar", action="store_true", help="ignora checkpoints")
    ap.add_argument("--sem-ocr", action="store_true")
    ap.add_argument("--manter-descartados", action="store_true",
                    help="mantém no corpus os acórdãos fora do tema (para auditoria)")
    args = ap.parse_args()

    etapas = args.etapa or ["tudo"]
    if "tudo" in etapas:
        etapas = ["buscar", "stj", "pdf", "extrair", "curar"]

    t0 = time.time()
    for etapa in etapas:
        log.info("### ETAPA: %s", etapa.upper())
        {"buscar": etapa_buscar, "stj": etapa_stj, "pdf": etapa_pdf,
         "extrair": etapa_extrair, "curar": etapa_curar}[etapa](args)
    log.info("Tempo total: %.1f min", (time.time() - t0) / 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
