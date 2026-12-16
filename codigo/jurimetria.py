"""
jurimetria.py — módulo comum do TCC (Jurimetria da quebra do vínculo societário, TJCE).

FONTE ÚNICA DE VERDADE. Nenhum dos três scripts do pipeline redefine as regras
que estão aqui. Isso é deliberado: a versão anterior do projeto tinha 6 cópias
divergentes da binarização do desfecho, 3 de intervalo de confiança e 3 semânticas
diferentes de "dispositivo citado", e os números não fechavam entre si.

Regras estruturais deste módulo
-------------------------------
1. Um único vocabulário de desfecho (REGRA_DESFECHO). A máscara anti-vazamento
   (mascarar_desfecho) é DERIVADA dele por construção — é impossível a máscara
   deixar passar um token que o rotulador usa para decidir.
2. Um único canonicalizador de relator. Sem ele, "PAULO  DE TARSO PIRES NOGUEIRA"
   e "PAULO DE TARSO PIRES NOGUEIRA - PORT. 2696/2023" são dois desembargadores.
3. Toda taxa sai com intervalo de confiança. taxa_por_grupo() não tem modo sem IC.
4. Todo corpus salvo carrega bloco de metadados com hash do conteúdo. Nenhum
   número do TCC pode ser rastreado a um arquivo sem proveniência.

Autor: Thalis Rebouças — UFC
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# 1. CONFIGURAÇÃO GLOBAL E CAMINHOS
# ---------------------------------------------------------------------------

SEED = 42

#: Raiz do projeto, resolvida a partir deste arquivo — nunca do cwd.
#: A versão anterior usava "../dados/..." e só funcionava com cwd em codigo/.
RAIZ = Path(__file__).resolve().parent.parent

DIR_DADOS = RAIZ / "dados"
DIR_BRUTOS = DIR_DADOS / "brutos"
DIR_PDFS = DIR_DADOS / "pdfs"
DIR_PROCESSADOS = DIR_DADOS / "processados"
DIR_RESULTADOS = RAIZ / "resultados"
DIR_FIGURAS = RAIZ / "figuras"
DIR_LOGS = RAIZ / "logs"

#: Arquivos canônicos do pipeline. Qualquer script que grave fora daqui está errado.
CORPUS_CURADO = DIR_PROCESSADOS / "corpus_quebra_societaria.json"
TESES_EXTRAIDAS = DIR_RESULTADOS / "teses_extraidas.json"
TOPICOS_SEMELHANCA = DIR_RESULTADOS / "topicos_semelhanca.json"
JURIMETRIA_JSON = DIR_RESULTADOS / "jurimetria.json"

for _d in (DIR_BRUTOS, DIR_PDFS, DIR_PROCESSADOS, DIR_RESULTADOS, DIR_FIGURAS, DIR_LOGS):
    _d.mkdir(parents=True, exist_ok=True)

# Identidade visual PWR — paleta única para todas as figuras do TCC.
# A versão anterior misturava viridis, magma, husl, verde e amarelo.
COR_AZUL_ESCURO = "#05244F"
COR_LARANJA = "#FF5B00"
COR_AZUL_MEDIO = "#273A76"
COR_AZUL_CLARO = "#3C58B4"
COR_CINZA = "#8A94A6"
COR_BRANCO = "#FFFFFF"
PALETA = [COR_AZUL_ESCURO, COR_LARANJA, COR_AZUL_MEDIO, COR_AZUL_CLARO, COR_CINZA]

#: PALETA MONOCROMÁTICA, para as figuras do TCC. Trabalho acadêmico é impresso e
#: fotocopiado em preto e branco: cor que só se distingue por matiz vira cinza
#: indistinguível no papel. Aqui a distinção é por LUMINÂNCIA, e os pares
#: adjacentes têm contraste suficiente para sobreviver à impressão.
PALETA_PB = ["#000000", "#666666", "#333333", "#999999", "#CCCCCC"]

_CORES_COLORIDAS = {
    "COR_AZUL_ESCURO": COR_AZUL_ESCURO, "COR_LARANJA": COR_LARANJA,
    "COR_AZUL_MEDIO": COR_AZUL_MEDIO, "COR_AZUL_CLARO": COR_AZUL_CLARO,
    "COR_CINZA": COR_CINZA,
}
_CORES_PB = {
    "COR_AZUL_ESCURO": "#000000", "COR_LARANJA": "#666666",
    "COR_AZUL_MEDIO": "#333333", "COR_AZUL_CLARO": "#888888",
    "COR_CINZA": "#AAAAAA",
}


def configurar_matplotlib(mono: bool = True) -> None:
    """
    Aplica a identidade visual em qualquer figura gerada depois desta chamada.

    `mono=True` é o PADRÃO porque o consumidor destas figuras é o TCC, que é
    impresso e fotocopiado em preto e branco. Cor que se distingue só por matiz
    (azul contra laranja, por exemplo) converte para dois cinzas quase iguais, e
    o leitor perde a informação exatamente na versão em papel que a banca lê.

    O modo mono REVINCULA as constantes de cor do módulo, de propósito: as
    figuras as referenciam por nome (`J.COR_AZUL_ESCURO`), então trocar aqui vale
    para todos os pontos de uso sem editar nenhum deles. `mono=False` restaura a
    paleta institucional, para o observatório e para apresentação em tela.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cycler import cycler

    globals().update(_CORES_PB if mono else _CORES_COLORIDAS)
    paleta = PALETA_PB if mono else [globals()[k] for k in
                                     ("COR_AZUL_ESCURO", "COR_LARANJA",
                                      "COR_AZUL_MEDIO", "COR_AZUL_CLARO",
                                      "COR_CINZA")]

    plt.rcParams.update({
        "figure.dpi": 130,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "figure.facecolor": COR_BRANCO,
        "axes.facecolor": COR_BRANCO,
        "axes.edgecolor": "#000000" if mono else globals()["COR_CINZA"],
        "axes.labelcolor": "#000000" if mono else globals()["COR_AZUL_ESCURO"],
        "axes.titlecolor": "#000000" if mono else globals()["COR_AZUL_ESCURO"],
        "axes.titleweight": "semibold",
        "axes.grid": True,
        "grid.color": "#D9D9D9" if mono else "#E6E9EF",
        "grid.linewidth": 0.6,
        "grid.linestyle": ":" if mono else "-",
        "text.color": "#000000" if mono else globals()["COR_AZUL_MEDIO"],
        "xtick.color": "#000000" if mono else globals()["COR_AZUL_MEDIO"],
        "ytick.color": "#000000" if mono else globals()["COR_AZUL_MEDIO"],
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.prop_cycle": cycler(color=paleta),
        "legend.frameon": False,
        "hatch.linewidth": 0.6,
        "patch.edgecolor": "#000000" if mono else globals()["COR_AZUL_ESCURO"],
        "patch.force_edgecolor": bool(mono),
    })


def logger(nome: str) -> logging.Logger:
    """Logger com handler de arquivo em logs/ e console. Padrão para os 3 scripts."""
    log = logging.getLogger(nome)
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(DIR_LOGS / f"{nome}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(ch)
    return log


# ---------------------------------------------------------------------------
# 2. NORMALIZAÇÃO E LIMPEZA DE TEXTO
# ---------------------------------------------------------------------------

def normalizar(texto: str) -> str:
    """Minúsculas sem diacríticos. Usado para casamento de regex, nunca para exibir."""
    if not texto:
        return ""
    t = unicodedata.normalize("NFKD", str(texto))
    t = "".join(c for c in t if not unicodedata.combining(c))
    return t.lower()


#: Artefatos de codificação observados no corpus real do e-SAJ.
#: O travessão chega como "¿" (U+00BF) em 45,7% dos documentos — 1.109 ocorrências.
#: Sem isso, a numeração dos itens da ementa ("I ¿", "II ¿") fica ilegível.
_MOJIBAKE = {
    "¿": "–",   # ¿ -> – (travessão do e-SAJ)
    "�": "–",   # replacement char
    "“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
    "‘": "'", "’": "'", "‚": "'",
    "—": "–", "−": "-",
    " ": " ", " ": " ", " ": " ",
}

#: Ruído de cabeçalho/rodapé de PDF do e-SAJ. Cada padrão foi verificado contra
#: o corpus real; os padrões da versão anterior exigiam sufixos que não existem
#: ("fls. N do processo") e deixavam 155 documentos com "fls." residual.
_RUIDO = [
    re.compile(r"PODER\s+JUDICI[ÁA]RIO.{0,120}?TRIBUNAL\s+DE\s+JUSTI[ÇC]A[^\n]*", re.I | re.S),
    # "fls. 45" só é removido quando NÃO está no interior de uma frase — senão
    # "a cláusula da folha 3 prevê" perde a referência e o texto fica truncado.
    re.compile(r"(?:^|\n)\s*\bfls?\.?\s*\d+(?:\s*/\s*\d+)?\s*(?=$|\n)", re.I | re.M),
    re.compile(r"\bfls?\.?\s*\d+\s*(?:do|dos)\s+(?:processo|autos)\b", re.I),
    re.compile(r"Documento\s+assinado\s+digitalmente[^\n]*", re.I),
    re.compile(r"Este\s+documento\s+(?:foi|é)\s+(?:assinado|c[óo]pia)[^\n]*", re.I),
    re.compile(r"Validar?\s+(?:o\s+documento\s+)?em\s+https?://\S+", re.I),
    re.compile(r"C[óo]digo\s+(?:de\s+)?(?:validador?|verificador)[:\s]*\S+", re.I),
    re.compile(r"https?://esaj\.\S+", re.I),
    re.compile(r"n[ºo°]\s*do\s*documento[:\s]*\d+", re.I),
    # Linha só com número: é nº de página SE estiver isolada por linhas vazias.
    # Sem essa exigência, itens numerados de lista ("1\n2\n3") eram apagados —
    # exatamente o defeito da v1 que esta etapa diz corrigir.
    re.compile(r"\n\s*\n\s*-?\s*\d{1,4}\s*-?\s*\n\s*\n", re.M),
    re.compile(r"assinado\s+eletronicamente\s+por[^\n]*", re.I),
]


def limpar_texto(texto: str) -> str:
    """
    Limpeza conservadora: corrige codificação, remove cabeçalho/rodapé de PDF e
    normaliza espaços — sem tocar em pontuação jurídica relevante.

    Conservadora de propósito: a etapa de limpeza anterior apagava itens numerados
    de lista junto com números de página, e a normalização de aspas era um no-op
    silencioso (bug de string tripla na linha 304 do 02_preprocessamento.py).
    """
    if not texto:
        return ""
    t = unicodedata.normalize("NFC", str(texto))
    for de, para in _MOJIBAKE.items():
        if de in t:
            t = t.replace(de, para)
    for rx in _RUIDO:
        t = rx.sub(" ", t)
    t = re.sub(r"[ \t\f]+", " ", t)
    t = re.sub(r" ?\n ?", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


# ---------------------------------------------------------------------------
# 3. CANONICALIZAÇÃO DE RELATOR
# ---------------------------------------------------------------------------

#: Sufixos de portaria de juiz convocado. No corpus real, 61 valores de relator
#: traziam "- PORT. 252/2025" e afins, fragmentando o mesmo magistrado em até
#: 5 entidades distintas — o que inflava a contagem de relatores e quebrava o
#: N mínimo por relator no encolhimento empirical Bayes.
#: Sufixo de portaria. Sem o `+` externo, só a ÚLTIMA portaria era removida e
#: "ANTONIO CARLOS - PORT. 252/2025 - PORT. 300/2026" virava um segundo
#: desembargador sintético.
_RX_PORTARIA = re.compile(
    r"(?:\s*[-–]?\s*PORT(?:ARIA)?\.?\s*n?[ºo°]?\.?\s*\d+\s*/?\s*\d*)+\s*$", re.I)
#: Cargo aposto ao fim do nome: ", Relatora", "- Relator".
_RX_CARGO_APOSTO = re.compile(
    r"\s*[,;\-–]\s*(?:RELATOR(?:A|\(A\))?|REVISOR(?:A)?|PRESIDENTE|VOGAL)\s*$", re.I)
#: Título ou rótulo de cargo NA FRENTE do nome, removido iterativamente.
#:
#: Um só passe não basta porque o e-SAJ combina os prefixos livremente:
#: "Desembargador Relator: X", "Relatora Desembargadora X", "Des. Rel. X".
#: A versão anterior removia só o primeiro título e o resíduo ("Relator: X")
#: casava com _RX_NAO_PESSOA — o relator de acórdãos assim virava "" e o
#: acórdão saía da contagem por julgador.
_RX_TITULO = re.compile(
    r"^\s*(?:EXM[ºO°]?\.?\s*)?(?:SR[A]?\.?\s*)?"
    r"(?:DES(?:A|\.|EMBARGADOR(?:A)?)?|MIN(?:\.|ISTR[OA])?|JUIZ(?:A)?(?:\s+CONVOCAD[OA])?|DR[A]?)"
    r"\.?(?:\s+|\s*[:\-–]\s*)",
    re.I,
)
#: Rótulo funcional na frente ("Relator:", "Rel.", "Relatora"). Só é removido
#: quando SOBRA texto depois — "RELATOR" sozinho continua caindo em "".
_RX_ROTULO_FRENTE = re.compile(
    r"^\s*(?:RELATOR(?:A|\(A\))?|REL\.|REVISOR(?:A)?|VOGAL)"
    r"(?:\s+|\s*[:\-–]\s*)(?=\S)",
    re.I,
)
_RX_NAO_PESSOA = re.compile(
    r"^\s*(?:VICE[\s-]?PRESIDENTE|PRESIDENTE|CORREGEDOR|N[ÃA]O\s+INFORMADO|"
    r"RELATOR(?:\(A\))?|SEM\s+RELATOR)\b",
    re.I,
)


def canonicalizar_relator(nome: str) -> str:
    """
    Devolve o nome do relator em forma canônica para agrupamento.

    Remove sufixo de portaria, título de tratamento, pontuação terminal e espaços
    duplos. Devolve "" quando o valor não identifica uma pessoa (cargo, vazio,
    lixo de citação de precedente).

    >>> canonicalizar_relator("PAULO  DE TARSO PIRES NOGUEIRA - PORT. 2696/2023")
    'PAULO DE TARSO PIRES NOGUEIRA'
    >>> canonicalizar_relator("Des. Cleide Alves de Aguiar;")
    'CLEIDE ALVES DE AGUIAR'
    >>> canonicalizar_relator("VICE PRESIDENTE TJCE")
    ''
    >>> canonicalizar_relator("Desembargador Relator: Ricardo Nunes")
    'RICARDO NUNES'
    >>> canonicalizar_relator("Relatora Desembargadora Ana Paula Lima")
    'ANA PAULA LIMA'
    >>> canonicalizar_relator("Relator")
    ''
    >>> canonicalizar_relator("Relator: não informado")
    ''
    """
    if not nome:
        return ""
    n = str(nome).strip()
    # Lixo de citação de precedente: relator com vírgula+cargo, "Turma", "julgado em".
    if len(n) > 80 or re.search(r"\b(?:turma|julgad[oa]\s+em|dje|publicad[oa]|rel\.?\s*min)\b", n, re.I):
        return ""
    n = _RX_PORTARIA.sub("", n)
    n = _RX_CARGO_APOSTO.sub("", n)
    # Descasca prefixos até estabilizar: os rótulos aparecem combinados e em
    # qualquer ordem. O limite de 4 voltas evita laço infinito se um padrão
    # futuro casar string vazia.
    for _ in range(4):
        antes = n
        n = _RX_TITULO.sub("", n)
        n = _RX_ROTULO_FRENTE.sub("", n)
        if n == antes:
            break
    n = n.strip(" .,;:-–\t\n")
    n = re.sub(r"\s+", " ", n)
    if not n or _RX_NAO_PESSOA.match(n):
        return ""
    n = unicodedata.normalize("NFC", n).upper()
    if len(n) < 6 or not re.search(r"[A-ZÀ-Ú]{3}", n):
        return ""
    return n


# ---------------------------------------------------------------------------
# 4. DESFECHO — VOCABULÁRIO ÚNICO E MÁSCARA DERIVADA
# ---------------------------------------------------------------------------

#: Regra de rotulagem do desfecho recursal. A ORDEM É SIGNIFICATIVA: o primeiro
#: rótulo cujo padrão casar vence.
#:
#: Cobre o SUBSTANTIVO "provimento" ("negaram provimento", "deram provimento"),
#: que é a forma canônica do dispositivo colegiado brasileiro e que a regra
#: anterior não cobria — daí 38,4% de resultados vazios no corpus antigo.
REGRA_DESFECHO: list[tuple[str, str]] = [
    ("parcial", r"""
        parcial(?:mente)?\s+provid|provid\w*\s+(?:em\s+)?parte|provimento\s+parcial|
        parcial\s+provimento|d(?:ar|eram|ou|ei)[\s-]+(?:lhe\s+)?parcial\s+provimento|
        parcialmente\s+proced|proced\w*\s+em\s+parte|
        acolh\w*\s+(?:em\s+)?parte|parcialmente\s+acolh|parcialmente\s+reform
    """),
    ("nao_conhecido", r"""
        n[ãa]o\s+conhe[cç]|n[ãa]o\s+se\s+conhe[cç]|deix\w+\s+de\s+conhecer|
        inadmit|n[ãa]o\s+admit|recurso\s+inadmiss|
        prejudicad\w*\s+o\s+(?:recurso|agravo|apelo)|extin\w+\s+o\s+recurso|
        n[ãa]o\s+conhecimento
    """),
    ("desprovido", r"""
        neg\w+\s+(?:lhe\s+)?provimento|neg\w+[\s-]+lhe\s+provimento|
        n[ãa]o[\s-]+provid|desprovid|improvid|improvimento|
        improced|julg\w+\s+improcedente|
        rejeit\w+|desacolh|n[ãa]o\s+acolh|indefer\w+\s+o\s+(?:recurso|pedido)|
        mant(?:er|eve|ida|ido|enho|emos)[\s\w]{0,20}?(?:senten[çc]a|decis[ãa]o|ac[óo]rd[ãa]o)|
        (?:senten[çc]a|decis[ãa]o|ac[óo]rd[ãa]o)\s+mantid|
        confirm\w+\s+a\s+senten
    """),
    ("provido", r"""
        d(?:ar|eram|ou|ei|amos)[\s-]+(?:lhe\s+)?provimento|
        d(?:ar|eram|ou|ei)[\s-]+provimento|
        \bprovid[oa]s?\b|\bprovimento\s+(?:ao|do|d[oa]s|integral)|
        acolh\w+|julg\w+\s+procedente|\bproced[êe]ncia\b|
        reform\w+\s+a\s+senten|anul\w+\s+a\s+senten|
        casс?\w*\s+a\s+decis|revog\w+\s+a\s+decis|
        \bprocedente\b
    """),
]

_RX_DESFECHO = {
    rotulo: re.compile(padrao, re.I | re.X)
    for rotulo, padrao in REGRA_DESFECHO
}

#: MÁSCARA ANTI-VAZAMENTO, DERIVADA DA REGRA ACIMA POR CONSTRUÇÃO.
#: É a correção do achado mais sério da versão anterior: MARCADORES_DESFECHO
#: mascarava "provido/improvido" mas deixava passar "acolhido", "rejeito",
#: "anulada", "sentença mantida" — que eram justamente parte do critério de
#: rotulagem. O F1 "mitigado" continuava contaminado, e o ΔF1 declarado como
#: "número canônico do texto" era calculado sobre base vazada.
MASCARA_DESFECHO = re.compile(
    "|".join(f"(?:{padrao})" for _, padrao in REGRA_DESFECHO),
    re.I | re.X,
)

ROTULOS_ACOLHIMENTO = {"provido", "parcial"}
ROTULOS_REJEICAO = {"desprovido"}


# ---------------------------------------------------------------------------
# 4-bis. CABEÇALHO DE PÁGINA, CLASSE E ÓRGÃO — SANEAMENTO DO QUE O PDF INJETA
# ---------------------------------------------------------------------------

#: Cabeçalho institucional que o TJCE repete em TODA página do PDF e que a
#: extração injeta no meio da frase, no ponto da quebra de página.
#:
#: POR QUE ISSO EXISTE. Em 390 dos 426 acórdãos do corpus o cabeçalho aparece
#: dentro do texto extraído — 4.859 ocorrências no total, 477 delas dentro da
#: EMENTA. E a ementa mascarada é justamente a entrada do agrupamento por
#: semelhança. O resultado é que o nome do gabinete virou termo distintivo de
#: cluster: o tópico "Dissolução Parcial" tinha por critério comum
#: "cleide, meacao, aguiar, alves" — o nome de uma desembargadora. Num trabalho
#: cuja conclusão é que o relator NÃO explica o desfecho, deixar a identidade do
#: relator entrar como atributo latente da variável de agrupamento é
#: circularidade, e é atacável.
#:
#: SEM re.I, de propósito: o cabeçalho é caixa alta e o corpo do acórdão não é.
#: Uma classe de caracteres case-insensitive comeria o texto que vem depois do
#: nome, que é exatamente o que se quer preservar.
_RX_CABECALHO_PAGINA = re.compile(
    r"""
    (?:
        \[P[ÁA]G\s*\d+\]                              # marcador posto pelo extrator
      |
        # Sem marcador: é o formato do extrator da v1, e dos registros
        # recuperados dela. Aqui o bloco institucional NÃO é opcional — só
        # "ESTADO DO CEARÁ" ou "PODER JUDICIÁRIO" solto não basta para
        # caracterizar cabeçalho, e sem essa exigência o padrão casaria a
        # string vazia em todo lugar.
        (?=\s*(?:ESTADO\s+DO\s+CEAR[ÁA]|PODER\s+JUDICI[ÁA]RIO|
                 TRIBUNAL\s+DE\s+JUSTI[ÇC]A)[\s\S]{0,90}?GABINETE\s)
    )
    (?:\s*ESTADO\s+DO\s+CEAR[ÁA])?
    (?:\s*PODER\s+JUDICI[ÁA]RIO)?
    (?:\s*TRIBUNAL\s+DE\s+JUSTI[ÇC]A(?:\s+DO\s+ESTADO(?:\s+DO\s+CEAR[ÁA])?)?)?
    (?:\s*GABINETE(?:\s+D[AO])?\s+
        (?:DESEMBARGADORA|DESEMBARGADOR|DES\.?|JUIZ[AO]?\s+CONVOCAD[AO])
        # Nome do gabinete: de 1 a 7 palavras em caixa alta.
        #
        # DUAS SALVAGUARDAS, e as duas custaram registro. `+` em vez de `*`
        # exige ao menos DUAS letras por palavra: com `*`, o "A" de "Ante o
        # exposto" — logo depois do nome, na linha seguinte — casava como se
        # fosse mais um nome, o texto virava " nte o exposto" e o marcador de
        # dispositivo desaparecia. Sete acórdãos perdiam o dispositivo assim.
        # E o lookahead protege os marcadores de seção em caixa alta, que
        # também vêm colados ao nome na virada de página e não são nome de
        # ninguém.
        (?:\s+
            (?!RELAT[ÓO]RIO\b|VOTO\b|EMENTA\b|AC[ÓO]RD[ÃA]O\b|
               DISPOSITIVO\b|DECIS[ÃA]O\b|RELATOR[AE]?\b)
            [A-ZÀ-Ú][A-ZÀ-Ú'’\-]+
        ){1,7}
    )?
    """,
    re.X,
)


def remover_cabecalho_pagina(texto: str) -> tuple[str, int]:
    """
    Remove o cabeçalho institucional repetido a cada página e devolve a contagem.

    Aplique ANTES de segmentar: o cabeçalho parte frases no meio e, removido,
    as duas metades se reencontram. O campo `texto` do registro guarda a versão
    com os marcadores `[PÁG n]`, para que a proveniência por página não se perca.
    """
    if not texto:
        return "", 0
    limpo, n = _RX_CABECALHO_PAGINA.subn(" ", texto)
    return re.sub(r"[ \t]{2,}", " ", limpo), n


#: Fusões de classe processual. A classe é a ÚNICA variável que sobrevive à
#: correção de multiplicidade (X² = 23,4; q = 0,0034), então ela não pode ser a
#: string crua do e-SAJ. Duas fusões são dogmaticamente obrigatórias:
#: "Apelação" é "Apelação Cível", e o agravo regimental virou agravo interno com
#: o CPC/2015 — são o mesmo recurso, com nomes de épocas diferentes.
FUSOES_CLASSE: dict[str, str] = {
    "APELACAO": "Apelação Cível",
    "APELACAO CIVEL": "Apelação Cível",
    "AGRAVO REGIMENTAL CIVEL": "Agravo Interno Cível",
    "AGRAVO REGIMENTAL": "Agravo Interno Cível",
    "AGRAVO INTERNO CIVEL": "Agravo Interno Cível",
    "AGRAVO INTERNO": "Agravo Interno Cível",
    "AGRAVO DE INSTRUMENTO": "Agravo de Instrumento",
    "EMBARGOS DE DECLARACAO CIVEL": "Embargos de Declaração Cível",
    "EMBARGOS DE DECLARACAO": "Embargos de Declaração Cível",
    "CONFLITO DE COMPETENCIA CIVEL": "Conflito de competência cível",
    "CONFLITO DE COMPETENCIA": "Conflito de competência cível",
}


def normalizar_classe(classe: str) -> str:
    """
    Canonicaliza a classe processual do e-SAJ, fundindo o que é o mesmo recurso.

    Devolve a classe original quando não há fusão prevista — não inventa
    categoria e não agrupa o que a dogmática não agrupa (ação rescisória,
    mandado de segurança e IRDR continuam separados, e fora dos testes por
    n mínimo).
    """
    if not classe or not classe.strip():
        return ""
    chave = unicodedata.normalize("NFKD", classe.strip().upper())
    chave = "".join(c for c in chave if not unicodedata.combining(c))
    chave = re.sub(r"\s+", " ", chave)
    return FUSOES_CLASSE.get(chave, classe.strip())


#: Órgãos dentro do escopo declarado do trabalho: as 4 Câmaras de Direito
#: Privado do TJCE. Existem para que o denominador pare de divergir em silêncio
#: — a taxa global usava n = 387 e o teste por câmara n = 377, sem nota.
ORGAOS_NO_ESCOPO: frozenset[str] = frozenset({
    "1ª Câmara Direito Privado",
    "2ª Câmara Direito Privado",
    "3ª Câmara Direito Privado",
    "4ª Câmara Direito Privado",
})


def orgao_no_escopo(orgao: str) -> bool:
    """
    True quando o órgão julgador é uma das 4 Câmaras de Direito Privado do TJCE.

    Fica FALSE para Câmara de Direito Público (matéria alheia), para a Seção de
    Direito Privado (rescisória e IRDR, que não são recursos de mérito) e para
    6ª/7ª/8ª Câmara de Direito Privado — que não existem no TJCE e são o resíduo
    de metadado do TJSP que a metodologia já registra.
    """
    return canonicalizar_orgao(orgao or "") in ORGAOS_NO_ESCOPO


#: Identificadores fiscais. Acórdão é documento público e o nome das partes é
#: publicidade legítima, mas CPF e CNPJ em texto corrido não são: saem do corpus
#: antes de qualquer entregável. 10 acórdãos traziam CPF e 39 traziam CNPJ, e
#: eles alcançavam o dossiê e o observatório, que é público.
_RX_CPF = re.compile(r"\b\d{3}\.\d{3}\.\d{3}-\d{2}\b")
_RX_CNPJ = re.compile(r"\b\d{2}\.\d{3}\.\d{3}/\d{4}-\d{2}\b")


def redigir_identificadores_fiscais(texto: str) -> tuple[str, dict]:
    """
    Substitui CPF e CNPJ por marcador, devolvendo texto e contagem auditável.

    Independe de spaCy de propósito: é regex sobre formato, roda em qualquer
    ambiente e não pode degradar em silêncio como a anonimização da v1.
    """
    if not texto:
        return "", {"cpf": 0, "cnpj": 0}
    t, n_cpf = _RX_CPF.subn("[CPF]", texto)
    t, n_cnpj = _RX_CNPJ.subn("[CNPJ]", t)
    return t, {"cpf": n_cpf, "cnpj": n_cnpj}


#: Corte da cláusula de voto vencido / divergência. A cláusula recita o desfecho
#: CONTRÁRIO ("...dar provimento, vencido o Des. X que negava provimento") e sem
#: o corte invertia a variável dependente nas decisões não unânimes.
_RX_CORTE_VOTO_VENCIDO = (
    r",?\s*(?:vencid[oa]s?\b|com\s+voto\s+vencido|"
    r"contra\s+o\s+voto\b|em\s+diverg[êe]ncia\s+a[o]?\b)"
)

#: Abertura do comando decisório no acórdão brasileiro. É o que separa o comando
#: real da fundamentação e das citações de precedente que o dispositivo
#: segmentado costuma engolir.
_RX_COMANDO_DECISORIO = re.compile(
    r"(?:\bACORDAM?\b|ANTE\s+O\s+EXPOSTO|ISS?O\s+POSTO|ISTO\s+POSTO|"
    r"DIANTE\s+DO\s+EXPOSTO|POR\s+TAIS\s+RAZ[ÕO]ES|EM\s+FACE\s+DO\s+EXPOSTO|"
    r"PELO\s+EXPOSTO|POSTO\s+ISSO)",
    re.I,
)

#: Tamanho da cauda tratada como zona de comando quando nenhum marcador aparece.
#: Mesmo valor usado por mascarar_zona_decisoria(), de propósito: as duas
#: funções falam da mesma região do documento.
CAUDA_DECISORIA = 1800


def _inicio_do_comando(zona: str) -> int:
    """
    Índice onde começa o comando decisório dentro de `zona`.

    Último marcador dispositivo, se houver; senão os últimos CAUDA_DECISORIA
    caracteres. Serve para não deixar vocabulário de desfecho vindo de
    precedente citado governar o rótulo.
    """
    marcadores = list(_RX_COMANDO_DECISORIO.finditer(zona or ""))
    if marcadores:
        return marcadores[-1].start()
    return max(0, len(zona or "") - CAUDA_DECISORIA)


def classificar_desfecho(dispositivo: str, fallback: str = "") -> str:
    """
    Classifica o desfecho a partir do DISPOSITIVO segmentado — não do texto inteiro.

    Essa é a diferença metodológica central em relação à versão anterior, que
    procurava o desfecho em `texto[:800] + texto[-1600:]`. Os primeiros 800
    caracteres são a ementa, que frequentemente descreve o resultado da SENTENÇA
    de primeiro grau ("SENTENÇA PARCIALMENTE PROCEDENTE"), invertendo o sinal.

    `fallback` recebe a ementa quando o dispositivo não pôde ser segmentado;
    nesse caso o registro deve ser marcado para conferência manual.
    """
    for zona in (dispositivo, fallback):
        if not zona or not zona.strip():
            continue
        # PRIORIDADE POSICIONAL, de verdade. A versão anterior percorria os
        # rótulos na ordem da lista e devolvia o primeiro que casasse em qualquer
        # ponto — então "rejeito a preliminar e dou provimento ao apelo" virava
        # DESPROVIDO, invertendo a variável dependente do trabalho.
        #
        # `parcial` mantém precedência — "parcial provimento" contém "provimento"
        # e o desfecho parcial é o mais informativo — mas SÓ DENTRO DA ZONA DE
        # COMANDO. A precedência era absoluta sobre o dispositivo inteiro, e o
        # dispositivo segmentado frequentemente engole citação de precedente e
        # assinatura de acórdão anterior: um "DAR-LHE PARCIAL PROVIMENTO" de um
        # julgado citado, 4.639 caracteres antes do comando real, vencia um
        # "conhecer e negar provimento". Em 426 acórdãos isso invertia 11 rótulos,
        # 8 deles contra o que a própria ementa declarava.
        #
        # A zona de comando começa no ÚLTIMO marcador dispositivo do acórdão
        # brasileiro ("ACORDAM", "Ante o exposto", "Isso posto"); sem marcador,
        # nos últimos CAUDA_DECISORIA caracteres. Fora dela `parcial` continua
        # competindo, mas como rótulo comum — vence por sobreposição, não por
        # decreto.
        zona_par = re.split(_RX_CORTE_VOTO_VENCIDO, zona, maxsplit=1,
                            flags=re.I)[0] or zona
        _ini_cmd = _inicio_do_comando(zona_par)
        if any(m.start() >= _ini_cmd
               for m in _RX_DESFECHO["parcial"].finditer(zona_par)):
            return "parcial"

        # Coleta todos os casamentos e resolve SOBREPOSIÇÃO antes de decidir pela
        # posição. É necessário porque "negar provimento" e "provimento ao"
        # casam rótulos opostos sobre o mesmo trecho: a frase verbal começa antes
        # e é ela que governa. Entre spans que se sobrepõem vence o de início
        # mais à esquerda; entre grupos disjuntos vence o ÚLTIMO — que é onde
        # está o comando decisório, depois das concessivas.
        # A cláusula de VOTO VENCIDO recita o desfecho CONTRÁRIO ("...dar
        # provimento, vencido o Des. X que negava provimento"). Como a regra é
        # "vence o último grupo disjunto", essa cláusula governava e invertia a
        # variável dependente exatamente nas decisões não unânimes.
        zona_util = re.split(
            r",?\s*(?:vencid[oa]s?\b|com\s+voto\s+vencido|"
            r"contra\s+o\s+voto\b|em\s+diverg[êe]ncia\s+a[o]?\b)",
            zona, maxsplit=1, flags=re.I)[0]
        if len(zona_util) < 20:
            zona_util = zona

        spans: list[tuple[int, int, str]] = []
        for rotulo, _ in REGRA_DESFECHO:
            for m in _RX_DESFECHO[rotulo].finditer(zona_util):
                spans.append((m.start(), m.end(), rotulo))
        if not spans:
            continue
        spans.sort(key=lambda x: (x[0], -x[1]))

        vencedor, fim_grupo = None, -1
        for ini, fim, rotulo in spans:
            if ini >= fim_grupo:        # começa um novo grupo disjunto
                vencedor, fim_grupo = rotulo, fim
            else:                       # sobrepõe o grupo atual
                # Dentro de um grupo sobreposto `parcial` vence: "parcial
                # provimento" e "provimento ao" descrevem o mesmo comando, e o
                # parcial é o mais informativo dos dois.
                if rotulo == "parcial":
                    vencedor = "parcial"
                fim_grupo = max(fim_grupo, fim)
        if vencedor:
            return vencedor
    return "indeterminado"


def binarizar(rotulo: str) -> float:
    """1 = acolhimento (provido ∪ parcial); 0 = rejeição; NaN = fora do denominador."""
    r = (rotulo or "").strip().lower()
    if r in ROTULOS_ACOLHIMENTO:
        return 1.0
    if r in ROTULOS_REJEICAO:
        return 0.0
    return float("nan")


def mascarar_desfecho(texto: str) -> str:
    """
    Remove do texto todo vocabulário que o rotulador usa para decidir.

    Use SEMPRE que o texto for insumo de um modelo cuja variável-alvo é o
    desfecho, e também ao calcular similaridade entre acórdãos: sem isso, pares
    que terminam em "RECURSO DESPROVIDO" compartilham n-gramas e sobem no
    ranking de similaridade só por causa do desfecho — circularidade.
    """
    return MASCARA_DESFECHO.sub(" ", texto or "")


def mascarar_zona_decisoria(texto: str, cauda: int = 1800) -> str:
    """
    Máscara mais agressiva: descarta a cauda do documento inteira.

    Complementa mascarar_desfecho() para o caso em que se quer garantir, por
    construção, que nenhum resíduo do dispositivo alcance o modelo. Reportar as
    duas condições (token e zona) é o que sustenta o argumento anti-vazamento —
    veja auditar_vazamento_desfecho(), que é quem produz esse número.
    """
    t = texto or ""
    return t[:-cauda] if len(t) > cauda * 2 else t


def auditar_vazamento_desfecho(
    textos_usados: Sequence[str],
    textos_fonte: Sequence[str] | None = None,
    cauda: int = 1800,
) -> dict:
    """
    Verifica as DUAS condições anti-vazamento e devolve números reportáveis.

    Condição 1 (token): nenhum texto efetivamente usado no cálculo pode conter
    vocabulário de desfecho. `residuo_token` DEVE ser 0 — se não for, a máscara
    não foi aplicada em algum caminho e o resultado é circular.

    Condição 2 (zona): descreve ONDE o vocabulário de desfecho vive no documento
    original. `so_na_cauda` é o número de documentos cujo vocabulário de desfecho
    aparece exclusivamente nos últimos `cauda` caracteres; `fora_da_cauda` é o
    número em que ele também aparece no corpo. Quanto maior `so_na_cauda`, mais
    a máscara por token e a máscara por zona coincidem, e mais forte é a
    afirmação de que o vazamento foi controlado por duas vias independentes.

    Sem essa auditoria a afirmação "apliquei máscara anti-vazamento" é uma
    alegação sobre o código; com ela, é um resultado verificável.
    """
    residuo = [i for i, t in enumerate(textos_usados)
               if MASCARA_DESFECHO.search(t or "")]
    saida = {
        "n_textos": len(textos_usados),
        "residuo_token": len(residuo),
        "indices_com_residuo": residuo[:20],
        "condicao_token_ok": not residuo,
        "cauda": cauda,
    }
    if textos_fonte is None:
        saida.update({"n_fonte": 0, "so_na_cauda": None, "fora_da_cauda": None,
                      "sem_vocabulario": None, "concordancia_zona": None})
        return saida

    so_cauda = fora = nenhum = curtos = 0
    for t in textos_fonte:
        t = t or ""
        corpo = mascarar_zona_decisoria(t, cauda)
        if corpo == t:
            # Documento curto demais para o corte de cauda ter significado (o
            # guard de mascarar_zona_decisoria devolve o texto inteiro). Contar
            # esses como "vocabulário no corpo" inflaria artificialmente a
            # discordância entre as duas máscaras: eles ficam fora da conta.
            curtos += 1
            continue
        no_corpo = bool(MASCARA_DESFECHO.search(corpo))
        na_cauda = bool(MASCARA_DESFECHO.search(t[len(corpo):]))
        if no_corpo:
            fora += 1
        elif na_cauda:
            so_cauda += 1
        else:
            nenhum += 1
    com_vocab = so_cauda + fora
    saida.update({
        "n_fonte": len(textos_fonte),
        "curtos_para_zona": curtos,
        "so_na_cauda": so_cauda,
        "fora_da_cauda": fora,
        "sem_vocabulario": nenhum,
        # Fração dos documentos em que cortar a cauda já bastaria: é a medida de
        # concordância entre as duas máscaras.
        "concordancia_zona": (so_cauda / com_vocab) if com_vocab else None,
    })
    return saida


# ---------------------------------------------------------------------------
# 4b. RODAPÉ DO e-SAJ E CAUDA ESPÚRIA
# ---------------------------------------------------------------------------

#: Assinatura de fim de documento do e-SAJ: "(Apelação Cível - 0123456-78...,
#: Rel. Desembargador(a) NOME, 2ª Câmara Direito Privado, data do julgamento:
#: 22/05/2024, data da publicação: 22/05/2024)".
#:
#: A tolerância a UM nível de parênteses aninhado é obrigatória: o rodapé contém
#: "Desembargador(a)", e um `[^()]*` simples nunca casa.
RX_RODAPE_ESAJ = re.compile(
    r"\((?:[^()]|\([^()]*\)){0,240}?\bdata\s+d[aeo]\s+(?:julgamento|publica[cç][aã]o)\s*:\s*"
    r"\d{2}/\d{2}/\d{4}(?:[^()]|\([^()]*\)){0,240}?\)",
    re.I,
)
_RX_NUM_CNJ_SOLTO = re.compile(r"\d{7}-\d{2}\.\d{4}\.\d\.\d{2}\.\d{4}")


def sinais_de_cauda_espuria(trecho: str) -> list[str]:
    """
    Sinais de que um trecho de "dispositivo" NÃO veio do documento.

    Existe para tornar a exclusão da cauda AUDITÁVEL: em vez de "cortei porque
    decidi cortar", o corpus grava quais sinais cada cauda apresentava. Os
    sinais abaixo são todos impossíveis num acórdão real:

    - o mesmo desembargador listado duas vezes entre os participantes;
    - "DESEMBARGADOR" no masculino imediatamente antes de um nome que a lista de
      participantes traz como desembargadora;
    - provimento "ao apelo" num documento cuja classe é embargos de declaração
      ou agravo — não há apelo a prover ali;
    - ausência de qualquer marca de assinatura ou data real ("assinatura
      digital" genérica sem nome de mês nem hora).

    Não decide nada sozinho: quem decide o corte é a posição do rodapé do e-SAJ.
    """
    t = re.sub(r"\s+", " ", trecho or "")
    sinais: list[str] = []
    nomes = re.findall(r"\b[A-ZÁÂÃÉÊÍÓÔÕÚÇ]{3,}(?:\s+(?:[A-ZÁÂÃÉÊÍÓÔÕÚÇ]{2,}|DE|DA|DO|DOS|DAS|E)){1,6}\b", t)
    vistos, repetidos = set(), set()
    for n in nomes:
        n = n.strip()
        if n in vistos:
            repetidos.add(n)
        vistos.add(n)
    if repetidos:
        sinais.append(f"participante_repetido:{sorted(repetidos)[0][:40]}")
    if re.search(r"\bem\s+dar\s+provimento\s+ao\s+apelo\b", t, re.I):
        sinais.append("provimento_ao_apelo")
    if re.search(r"dia\s+e\s+hora\s+da\s+assinatura\s+digital", t, re.I):
        sinais.append("data_generica")
    return sinais


_ORDINAIS_ORGAO = {
    "primeira": "1", "segunda": "2", "terceira": "3", "quarta": "4",
    "quinta": "5", "sexta": "6", "setima": "7", "sétima": "7", "oitava": "8",
    "nona": "9", "decima": "10", "décima": "10",
}


def canonicalizar_orgao(bruto: str) -> str:
    """
    Normaliza o órgão julgador para uma chave estável de agrupamento.

    "3ª Câmara Direito Privado", "3a. Câmara de Direito Privado" e "Terceira
    Câmara de Direito Privado" são o MESMO órgão e apareciam como três grupos
    distintos — o que pulveriza o n de qualquer teste por câmara.
    """
    t = re.sub(r"\s+", " ", (bruto or "")).strip(" ,.;:")
    if not t:
        return ""
    m = re.search(r"(\d{1,2})\s*[ºª°ao]?\.?\s*(C[âa]mara|Se[çc][ãa]o|Turma)", t, re.I)
    if not m:
        m2 = re.search(r"\b(" + "|".join(_ORDINAIS_ORGAO) + r")\s+(c[âa]mara|se[çc][ãa]o|turma)",
                       t, re.I)
        if m2:
            numero = _ORDINAIS_ORGAO[m2.group(1).lower()]
            tipo = m2.group(2)
        else:
            return t
    else:
        numero, tipo = m.group(1), m.group(2)
    tipo = ("Câmara" if tipo.lower().startswith("c")
            else "Seção" if tipo.lower().startswith("se") else "Turma")
    materia = ""
    if re.search(r"direito\s+privado|c[íi]vel|civil", t, re.I):
        materia = " Direito Privado"
    elif re.search(r"direito\s+p[úu]blico", t, re.I):
        materia = " Direito Público"
    elif re.search(r"criminal|penal", t, re.I):
        materia = " Criminal"
    return f"{numero}ª {tipo}{materia}"


def extrair_rodape_esaj(texto: str, numero_processo: str = "") -> dict:
    """
    Lê os metadados do rodapé do e-SAJ, que é a fonte AUTORITATIVA do documento.

    O rodapé traz classe, número, relator, órgão e datas, e cita o próprio número
    do processo — é a assinatura que o e-SAJ imprime ao final do inteiro teor.

    POR QUE PRECISA SER LIDO. No corpus coletado, o campo `orgao_julgador` da
    listagem coincide com a câmara declarada no BLOCO ESPÚRIO em 128 de 128
    registros e divergiu do rodapé autêntico em 94. Como o órgão é variável de
    agrupamento (teste por câmara, "órgão predominante" de cada tópico, dummies
    do logit), usar a listagem contamina esses resultados. O dispositivo extraído,
    por outro lado, concorda com o rodapé em 126 de 128 — é a listagem que está
    errada, não a extração.

    A classe também vem daqui: a listagem vinha vazia em 128 de 128, e o rodapé a
    traz em 125. É ela que distingue mérito (apelação) de rito (embargos de
    declaração, agravo interno) — distinção que o dossiê precisa fazer.
    """
    t = texto or ""
    rodapes = list(RX_RODAPE_ESAJ.finditer(t))
    if not rodapes:
        return {}
    # CORREÇÃO 18/08/2026 — ver `revisao-pipeline-achado-critico.md`.
    # RX_RODAPE_ESAJ casa QUALQUER parêntese com "data do julgamento: dd/mm/aaaa",
    # e isso inclui as citações de precedentes feitas DENTRO do acórdão. Na
    # recoleta de 522 PDFs, 133 registros liam metadados de um rodapé que NÃO
    # citava o próprio processo: em 130 deles o bloco escolhido era jurisprudência
    # alheia (apareciam "4ª Turma" e "3ª Turma" do STJ, "26ª Câmara Direito
    # Privado" do TJSP, e datas de julgamento de 2014 em acórdãos de 2024).
    # Como órgão, relator e data são variáveis de agrupamento, isso contamina
    # todo o capítulo de resultados. Agora só se lê o rodapé que cita o número
    # DESTE processo; sem ele, os metadados da listagem do e-SAJ prevalecem.
    escolhido = None
    if numero_processo:
        for m in rodapes:
            if numero_processo in m.group(0):
                escolhido = m
    if escolhido is None:
        return {}
    bloco = re.sub(r"\s+", " ", escolhido.group(0))
    saida: dict[str, str] = {"_fonte": "rodape_esaj"}

    m = re.search(r"\(\s*([A-Za-zÀ-ú][A-Za-zÀ-ú ]{3,60}?)\s*[-–]\s*\d{7}-", bloco)
    if m:
        saida["classe"] = m.group(1).strip()
    m = _RX_NUM_CNJ_SOLTO.search(bloco)
    if m:
        saida["numero_processo"] = m.group(0)
    m = re.search(r"Rel(?:\.|ator[a]?)?\s*(?:Desembargador(?:\(a\))?|Des\.|Ministr[oa]|Min\.|"
                  r"Ju[íi]z(?:\(a\))?)?\s*(.+?)\s*,\s*(?=(?:\d{1,2}\s*[ºª°ao]?\.?\s*)?"
                  r"(?:C[âa]mara|Se[çc][ãa]o|Turma|" + "|".join(_ORDINAIS_ORGAO) + r"))",
                  bloco, re.I)
    if m:
        saida["relator"] = m.group(1).strip()
    m = re.search(r"((?:\d{1,2}\s*[ºª°ao]?\.?\s*|(?:" + "|".join(_ORDINAIS_ORGAO) + r")\s+)"
                  r"(?:C[âa]mara|Se[çc][ãa]o|Turma)[^,)]{0,60})", bloco, re.I)
    if m:
        saida["orgao_julgador"] = canonicalizar_orgao(m.group(1))
    m = re.search(r"data\s+d[eo]\s+julgamento\s*:\s*(\d{2}/\d{2}/\d{4})", bloco, re.I)
    if m:
        saida["data_julgamento"] = m.group(1)
    m = re.search(r"data\s+d[ae]\s+publica[cç][ãa]o\s*:\s*(\d{2}/\d{2}/\d{4})", bloco, re.I)
    if m:
        saida["data_publicacao"] = m.group(1)
    return saida


def truncar_no_rodape_esaj(texto: str, numero_processo: str = "") -> tuple[str, dict]:
    """
    Corta o texto no fim do rodapé do e-SAJ e devolve (texto, diagnóstico).

    POR QUE ISSO EXISTE. Nos PDFs coletados, TODO documento traz, DEPOIS do
    rodapé do e-SAJ, um bloco de 464 a 518 caracteres no formato "Ante o exposto,
    ACORDAM os Desembargadores integrantes da Nª Câmara ... Participaram do
    julgamento ...". Esse bloco não pertence ao documento: em 128 de 128 casos o
    rodapé imediatamente anterior cita o próprio número do processo (isto é, o
    documento já terminou ali), o bloco repete nomes de desembargador, dá
    "provimento ao apelo" em embargos de declaração e traz sempre o mesmo
    terceiro participante.

    O efeito prático era grave: `segmentar_acordao` toma o ÚLTIMO marcador de
    dispositivo, de modo que o desfecho, a votação, os participantes e a
    presidência vinham desse bloco. Cortando a cauda, o desfecho muda em 82 dos
    128 registros, e a coerência com o resultado declarado na própria ementa sobe
    de 45% para 83%.

    Prefere o rodapé que cita `numero_processo` — é o fim do documento DESTE
    registro. Se nenhum casar, usa o último rodapé encontrado.
    """
    t = texto or ""
    diag = {"cortado": False, "chars_removidos": 0, "n_rodapes": 0,
            "rodape_casou_processo": False, "sinais_cauda": [],
            "motivo": "sem_rodape"}
    if not t:
        return t, diag
    rodapes = list(RX_RODAPE_ESAJ.finditer(t))
    diag["n_rodapes"] = len(rodapes)
    if not rodapes:
        return t, diag
    escolhido = None
    if numero_processo:
        for m in rodapes:
            if numero_processo in m.group(0):
                escolhido = m
                diag["rodape_casou_processo"] = True
    # CORREÇÃO 18/08/2026 — duas condições, ambas necessárias.
    # (1) O rodapé tem de citar o número DESTE processo. Cortar no último match
    #     qualquer significa cortar na última citação de precedente do voto: na
    #     recoleta isso truncou 133 de 172 registros (mediana 1.026 caracteres,
    #     máximo 35.696) e deixou 64 deles sem dispositivo — o texto descartado
    #     continha a fundamentação final e a parte decisória reais.
    # (2) A cauda tem de exibir sinal de espuriedade. Nos 522 PDFs recoletados
    #     em 14/08/2026 o bloco "Ante o exposto, ACORDAM os Desembargadores…"
    #     não aparece uma única vez: ele era artefato do processamento antigo,
    #     não vinha do e-SAJ. Sem sinal, a cauda é assinatura legítima do
    #     relator e fica onde está.
    if escolhido is None:
        diag["motivo"] = "rodape_nao_cita_o_proprio_processo"
        return t, diag
    cauda = t[escolhido.end():]
    if len(cauda.strip()) < 40:
        diag["motivo"] = "cauda_curta"
        return t[:escolhido.end()], diag
    sinais = sinais_de_cauda_espuria(cauda)
    if not sinais:
        diag["motivo"] = "cauda_sem_sinal_de_espuriedade"
        return t, diag
    diag.update({
        "cortado": True,
        "chars_removidos": len(cauda),
        "sinais_cauda": sinais,
        "motivo": "cauda_espuria_confirmada",
    })
    return t[:escolhido.end()], diag


# ---------------------------------------------------------------------------
# 5. SEGMENTAÇÃO DO ACÓRDÃO
# ---------------------------------------------------------------------------

#: Marcadores INLINE. A versão anterior ancorava tudo em ^...$ com MULTILINE,
#: exigindo que "VOTO" ocupasse uma linha isolada. No texto do e-SAJ os títulos
#: vêm no meio do parágrafo: a palavra VOTO aparecia em 557 documentos e casava
#: em ZERO. Resultado: relatório 0/622, dispositivo 41/622, e em 91,5% dos casos
#: o campo "voto" continha o acórdão inteiro.
_MARCADORES = {
    "ementa": [
        re.compile(r"\bE\s?M\s?E\s?N\s?T\s?A\b\s*[:.\-–]?", re.I),
    ],
    "relatorio": [
        re.compile(r"\bRELAT[ÓO]RI[OA]\b\s*[:.\-–]?", re.I),
        re.compile(r"\bVIST[OA]S?,?\s+(?:relatad|examinad)", re.I),
    ],
    "voto": [
        re.compile(r"[ÉE]\s+o\s+relat[óo]rio\b\s*[.:]?", re.I),   # fecha o relatório
        # "VOTO" como TÍTULO, não como substantivo dentro de "nos termos do voto
        # do Relator" — frase que fecha praticamente todo dispositivo do TJCE. Sem
        # esses guardas o marcador de voto era ancorado a 92% do documento, o que
        # empurrava o início da busca do dispositivo para depois dele: 29 registros
        # ficavam "sem_dispositivo" tendo o dispositivo escrito no texto.
        re.compile(r"(?<!\bdo\s)(?<!\bda\s)(?<!\bde\s)(?<!\bao\s)(?<!\bno\s)"
                   r"(?<!\bseu\s)(?<!\bmeu\s)(?<!\bcom\so\s)"
                   r"\bVOTO\b(?!\s+(?:do|da|de|vencido|proferido|divergente|"
                   r"condutor|em\s+separado))\s*[:.\-–]?", re.I),
        re.compile(r"\bFUNDAMENTA[ÇC][ÃA]O\b\s*[:.\-–]?", re.I),
        re.compile(r"\bpassa?\w*\s+ao\s+exame\s+d[oa]\s+m[ée]rito\b", re.I),
    ],
    "dispositivo": [
        re.compile(r"\bACORDAM\s+os\b", re.I),
        # Forma do e-SAJ/TJCE no SINGULAR, que é a do acórdão autêntico:
        # "ACÓRDÃO: Vistos, relatados e discutidos estes autos, acorda a 3ª
        # Câmara Direito Privado ... em CONHECER dos Embargos e NEGAR-LHE
        # PROVIMENTO". Faltando esse marcador, 55 dos 66 registros ficavam
        # "sem_dispositivo" depois de removida a cauda espúria — e o desfecho
        # caía no fallback pela ementa, que não é o dispositivo.
        re.compile(r"\bacord[ao]m?\s+(?:a|o|as|os)\s+"
                   r"(?:\d{1,2}\s*[ºª°ao]?\.?\s*)?(?:C[âa]mara|Se[çc][ãa]o|Turma|"
                   r"[ÓO]rg[ãa]o|Tribunal|Pleno|Corte)", re.I),
        # "ACÓRDÃO Vistos, relatados e discutidos estes autos" — com e SEM
        # dois-pontos: as duas grafias ocorrem no mesmo corpus.
        re.compile(r"\bAC[ÓO]RD[ÃA]O\b\s*[:.\-–]?\s*(?=Vist)", re.I),
        re.compile(r"\bDISPOSITIVO\b\s*[:.\-–]?", re.I),
        re.compile(r"\b(?:Ante|Diante|Pelo|Isso\s+posto|Por\s+todo|Em\s+face|À\s+vista|Nesses?\s+termos)"
                   r"[,\s]*(?:o|do|dos|ao)?\s*(?:exposto|posto)\b", re.I),
        re.compile(r"\bpelas?\s+raz[õo]es\s+(?:acima|expostas)\b", re.I),
    ],
}

#: Formas reais de ACORDAM no TJCE, medidas no corpus. A regra anterior cobria
#: apenas "ACORDAM os membros" (8 ocorrências) e perdia a forma dominante,
#: "ACORDAM os Desembargadores integrantes" (23 + 15 + 14 ocorrências).
RX_ACORDAM = re.compile(
    r"ACORDAM\s+os\s+(?:Senhores\s+|Excelent[íi]ssimos\s+)?"
    r"(?:Desembargadores?|Des\.|membros|integrantes|Ju[íi]zes)"
    r"(?:\s+(?:integrantes|membros|componentes))?"
    r"(?:\s+d[aeo]s?)?\s*"
    r"(?P<orgao>[^,.;]{0,90}?C[âa]mara[^,.;]{0,60}|[^,.;]{0,60}Se[çc][ãa]o[^,.;]{0,40})?",
    re.I,
)


def segmentar_acordao(texto: str) -> dict[str, str]:
    """
    Segmenta o acórdão em ementa / relatório / voto / dispositivo.

    Duas decisões que corrigem a versão anterior:

    * Marcadores inline (sem ^...$), porque é assim que o e-SAJ entrega o texto.
    * O DISPOSITIVO é buscado da METADE FINAL para o fim, e vale a ÚLTIMA
      ocorrência. "Ante o exposto" aparece rotineiramente dentro do relatório,
      quando o acórdão transcreve a sentença de primeiro grau; pegar a primeira
      ocorrência colocava o dispositivo antes do voto.

    Devolve sempre as 4 chaves, mais "_segmentacao" com a qualidade obtida, para
    que a análise downstream possa filtrar em vez de consumir fallback silencioso.
    """
    vazio = {"ementa": "", "relatorio": "", "voto": "", "dispositivo": ""}
    if not texto or not texto.strip():
        return {**vazio, "_segmentacao": "sem_texto"}

    n = len(texto)
    pos: dict[str, int] = {}

    # Ementa, relatório e voto: primeira ocorrência, na ordem canônica crescente.
    limite_inferior = 0
    for secao in ("ementa", "relatorio", "voto"):
        melhor = None
        for rx in _MARCADORES[secao]:
            m = rx.search(texto, limite_inferior)
            if m and (melhor is None or m.start() < melhor.start()):
                melhor = m
        # Limite POSICIONAL por seção. O voto não pode começar nos últimos 8% —
        # ali é dispositivo. E o relatório não pode começar depois de 60%: a
        # fórmula do acórdão do TJCE é "ACÓRDÃO: Vistos, relatados e discutidos
        # estes autos, acorda a 3ª Câmara...", que casa o marcador de relatório
        # ("Vistos, relatad") no FIM do documento. Sem o teto, o relatório era
        # ancorado na fórmula final e a segmentação inteira saía invertida.
        teto = {"voto": 0.92, "relatorio": 0.60}.get(secao)
        if melhor is not None and not (teto is not None and melhor.start() > teto * n):
            pos[secao] = melhor.start()
            limite_inferior = melhor.end()

    # Dispositivo: última ocorrência na metade final. Em documento CURTO — o
    # formato de acórdão resumido do e-SAJ, que às vezes é só o dispositivo — a
    # janela de 45% descartava o único marcador existente e o texto inteiro caía
    # em `voto` como fallback, com desfecho `indeterminado`.
    inicio_busca = max(int(n * 0.45), limite_inferior) if n > 1200 else limite_inferior

    def _ultimo_marcador(desde: int):
        achado = None
        for rx in _MARCADORES["dispositivo"]:
            for m in rx.finditer(texto, desde):
                if achado is None or m.start() > achado.start():
                    achado = m
        return achado

    ultimo = _ultimo_marcador(inicio_busca)
    # SEGUNDA TENTATIVA ignorando o `limite_inferior`. A ordem canônica (voto
    # antes do dispositivo) é uma boa heurística, mas não pode APAGAR um
    # dispositivo explícito: se o marcador de voto foi ancorado tarde por engano,
    # a janela começava depois do dispositivo e o documento saía sem ele. Perder o
    # dispositivo é pior que violar a ordem presumida.
    if ultimo is None and n > 1200:
        ultimo = _ultimo_marcador(int(n * 0.45))
        if ultimo is not None:
            # O voto não pode continuar depois do dispositivo: reancora.
            for secao in ("voto", "relatorio"):
                if pos.get(secao, -1) > ultimo.start():
                    pos.pop(secao)
    if ultimo is not None:
        pos["dispositivo"] = ultimo.start()

    if not pos:
        # Fallback explícito e ETIQUETADO. A versão anterior devolvia o texto
        # inteiro no campo "voto" sem marca alguma, e a análise seguinte tratava
        # isso como se fosse o voto de fato.
        return {**vazio, "voto": texto, "_segmentacao": "fallback_integral"}

    ordem = sorted(pos.items(), key=lambda kv: kv[1])
    resultado = dict(vazio)
    for i, (secao, ini) in enumerate(ordem):
        fim = ordem[i + 1][1] if i + 1 < len(ordem) else n
        resultado[secao] = texto[ini:fim].strip()

    # Texto anterior ao primeiro marcador: cabeçalho + provável ementa.
    cabeca = texto[: ordem[0][1]].strip()
    if cabeca and not resultado["ementa"] and len(cabeca) > 200:
        resultado["ementa"] = cabeca
        resultado["_ementa_inferida"] = "1"

    preenchidas = sum(1 for s in ("ementa", "relatorio", "voto", "dispositivo") if resultado[s])
    # Quatro rótulos, não três. O e-SAJ publica dois formatos: o inteiro teor com
    # relatório e voto, e o ACÓRDÃO RESUMIDO, que traz ementa + fórmula decisória
    # e nada mais. Chamar o segundo de "parcial" sugere falha de extração onde não
    # há: o documento é assim. A distinção importa porque afirmações sobre a
    # FUNDAMENTAÇÃO só podem ser feitas sobre os registros com voto.
    if not resultado["dispositivo"]:
        rotulo = "sem_dispositivo"
    elif preenchidas >= 3:
        rotulo = "completa"
    elif resultado["ementa"] and preenchidas == 2:
        rotulo = "ementa_e_dispositivo"
    else:
        rotulo = "parcial"
    resultado["_segmentacao"] = rotulo
    return resultado


# ---------------------------------------------------------------------------
# 6. COMPOSIÇÃO DO COLEGIADO — "QUEM JULGOU"
# ---------------------------------------------------------------------------

#: Âncoras de cargo. O NOME não é capturado por classe de caracteres larga —
#: em acórdão do TJCE o rodapé é todo em caixa alta ("NOS TERMOS DO VOTO DO
#: RELATOR. DESEMBARGADORA CLEIDE ALVES DE AGUIAR / Presidente"), e uma classe
#: [A-ZÀ-Ú\s.]+ engole a cláusula decisória inteira junto com o nome.
#: Em vez disso, tokeniza-se a janela anterior e caminha-se de trás para frente.
_RX_ANCORA_PRESIDENTE = re.compile(r"Presid(?:ente|iu\s+o\s+julgamento)\b", re.I)
_RX_ANCORA_PRESIDIU_POS = re.compile(r"Presidiu\s+o\s+julgamento[^A-ZÀ-Ú]{0,40}", re.I)

#: Tokens que NUNCA fazem parte de um nome — a caminhada para trás para aqui.
_NAO_NOME = {
    "TERMOS", "TERMO", "VOTO", "VOTOS", "RELATOR", "RELATORA", "RELATOR(A)",
    "ACORDAM", "ACORDAO", "CAMARA", "CÂMARA", "DIREITO", "PRIVADO", "PUBLICO",
    "PÚBLICO", "CRIMINAL", "TRIBUNAL", "JUSTICA", "JUSTIÇA", "ESTADO", "CEARA",
    "CEARÁ", "ORGAO", "ÓRGÃO", "JULGADOR", "JULGAMENTO", "UNANIMIDADE", "MAIORIA",
    "RECURSO", "PROVIMENTO", "SENTENCA", "SENTENÇA", "FORTALEZA", "DIA", "HORA",
    "ASSINATURA", "DIGITAL", "SESSAO", "SESSÃO", "EGREGIO", "EGRÉGIO", "DESTE",
    "DESTA", "INTEGRANTES", "MEMBROS", "SENHORES", "EXCELENTISSIMOS", "SEGUNDA",
    "TERCEIRA", "QUARTA", "PRIMEIRA", "VISTO", "VISTOS", "RELATADO", "DISCUTIDO",
    "PRESIDENTE", "PRESIDIU", "REVISOR", "VOGAL", "PROCURADOR", "PROCURADORIA",
    "PARTICIPARAM", "PARTICIPOU", "VOTARAM", "VOTOU", "PRESENTES", "TOMARAM",
    "ENTENDEU", "CONSIDEROU", "ACOMPANHOU", "DIVERGIU", "MATERIA", "MATÉRIA",
    "CONTROVERTIDA", "AUSENTE", "JUSTIFICADAMENTE", "SUBSTITUICAO", "SUBSTITUIÇÃO",
    "MINISTERIO", "MINISTÉRIO", "PUBLICO/PGJ", "CONHECER", "NEGAR", "DAR",
    # Fórmulas de data e local que antecedem o nome no rodapé assinado:
    # "Fortaleza, data registrada no sistema. JOSÉ EVANDRO..." e "Fortaleza, 11
    # de junho de 2025. JOSÉ RICARDO...". Sem esses tokens a caminhada para trás
    # colava "Sistema" e "Junho de" no nome do presidente.
    "SISTEMA", "DATA", "REGISTRADA", "REGISTRADO", "INDICADA", "INDICADO",
    "ELETRONICA", "ELETRÔNICA", "ELETRONICO", "ELETRÔNICO",
    "JANEIRO", "FEVEREIRO", "MARCO", "MARÇO", "ABRIL", "MAIO", "JUNHO",
    "JULHO", "AGOSTO", "SETEMBRO", "OUTUBRO", "NOVEMBRO", "DEZEMBRO",
}
#: Títulos de tratamento: encerram a caminhada, mas não entram no nome.
_TITULOS = {"DES", "DES.", "DESA", "DESA.", "DESEMBARGADOR", "DESEMBARGADORA",
            "MIN", "MIN.", "MINISTRO", "MINISTRA", "JUIZ", "JUIZA", "JUÍZA",
            "DR", "DR.", "DRA", "DRA.", "EXMO", "EXMA", "SR", "SRA"}
#: Partículas válidas dentro de nome brasileiro.
_PARTICULAS = {"DE", "DA", "DO", "DAS", "DOS", "E"}

_RX_TOKEN = re.compile(r"[A-ZÀ-Úa-zà-ú][A-ZÀ-Úa-zà-ú.']*")


def _nome_antes(texto: str, pos: int, janela: int = 110) -> str:
    """Extrai o nome próprio imediatamente anterior a `pos`, de trás para frente."""
    janela_txt = texto[max(0, pos - janela): pos]
    tokens = _RX_TOKEN.findall(janela_txt)
    nome: list[str] = []
    for tok in reversed(tokens):
        alto = tok.upper().strip(".")
        if alto in _TITULOS:
            break
        if alto in _NAO_NOME or len(alto) < 2:
            break
        nome.append(tok)
        if len(nome) >= 7:
            break
    nome.reverse()
    while nome and nome[0].upper().strip(".") in _PARTICULAS:
        nome.pop(0)
    while nome and nome[-1].upper().strip(".") in _PARTICULAS:
        nome.pop()
    return " ".join(nome)


def _nome_depois(texto: str, pos: int, janela: int = 110) -> str:
    """
    Extrai o nome próprio imediatamente posterior a `pos` (forma "Presidiu o
    julgamento o Des. X", "Revisor: DES. Y", "Presidente: Z").

    Três guardas que a versão anterior não tinha, e cada uma corrigiu um defeito
    medido: exige INICIAL MAIÚSCULA (sem isso, "Revisor: o desembargador entendeu
    que..." devolvia "ENTENDEU QUE"); PARA na fronteira de frase (sem isso o nome
    vazava para a oração seguinte, "JOSE MARIA DE SOUZA LIMA. PARTICIPARAM"); e a
    precedência de `or`/`and` está parentesada.
    """
    tokens = _RX_TOKEN.findall(texto[pos: pos + janela])
    nome: list[str] = []
    for tok in tokens:
        alto = tok.upper().strip(".")
        if alto in _TITULOS or (alto in _PARTICULAS and not nome):
            continue
        if alto in _NAO_NOME or len(alto) < 2:
            if nome:
                break
            continue
        # Nome próprio começa com maiúscula. Token minúsculo que não é partícula
        # significa que a âncora não era seguida de nome.
        if not tok[0].isupper() and alto not in _PARTICULAS:
            if nome:
                break
            continue
        fim_de_frase = tok.endswith(".") and len(alto) > 2
        nome.append(tok.rstrip("."))
        if fim_de_frase or len(nome) >= 7:
            break
    while nome and nome[-1].upper().strip(".") in _PARTICULAS:
        nome.pop()
    return " ".join(nome)
#: Âncora da lista de julgadores. O preenchedor `[^:.]{0,60}` da versão anterior
#: era GULOSO e engolia os primeiros nomes: em 125 de 128 acórdãos do corpus a
#: lista saía com 2 nomes em vez de 3. Como esta é a variável "quem julgou", que
#: o trabalho apresenta como o dado que a v1 prometia e não entregava, o defeito
#: invalidava justamente a contribuição.
#:
#: Agora a âncora é NÃO-GULOSA e a lista começa depois do primeiro nome próprio.
_RX_ANCORA_PARTICIPARAM = re.compile(
    r"(?:Participaram|Presentes|Tomaram\s+parte|Votaram)\s+"
    r"(?:d[oe]\s+julgamento|na\s+sess[ãa]o|com\s+o\s+relator)?"
    r"[^A-ZÀ-Ú]{0,40}?",
    re.I,
)
#: Âncora de revisor. O regex anterior tinha `re.I` sobre uma classe
#: `[A-ZÀ-Ú\s.']{8,60}`, o que fazia a classe casar minúsculas e o `.` atravessar
#: o ponto final: no corpus real o campo era extraído em 1 de 128 registros, e
#: esse único era lixo ("A NO AGRAVO DE INSTRUMENTO PRETÉRITO DE N").
#: Agora usa a mesma caminhada por tokens do presidente.
_RX_ANCORA_REVISOR = re.compile(r"Revisor(?:\(a\))?\s*[:\-]?\s*", re.I)
_RX_VOTACAO = [
    ("unanimidade", re.compile(r"(?:por|[àa])\s+unanimidade|unanimemente|un[âa]nime", re.I)),
    ("maioria", re.compile(r"por\s+maioria|maioria\s+de\s+votos", re.I)),
    ("voto_vencido", re.compile(r"vencid[oa]s?\s+(?:o|a|os|as)\b|voto\s+vencido|"
                               r"com\s+ressalva\s+de\s+entendimento", re.I)),
]
_RX_NOME_MAIUSCULO = re.compile(r"\b[A-ZÀ-Ú][A-ZÀ-Ú'\.]*(?:\s+(?:[A-ZÀ-Ú][A-ZÀ-Ú'\.]*|D[AEO]S?|E))+\b")


def extrair_colegiado(texto: str, dispositivo: str = "") -> dict[str, Any]:
    """
    Extrai a composição do colegiado do rodapé do acórdão.

    Este é o dado que o TCC prometia e não entregava: o script antigo chamado
    "07_jurimetria_composicao.py" não extraía revisor, vogais, presidente,
    câmara nem tipo de votação — usava relator e comarca como proxies. A
    informação está no texto e é o insumo de qualquer afirmação sobre "quem
    julgou".

    Devolve: orgao_acordam, presidente, revisor, participantes[], votacao,
    unanime (bool|None), n_julgadores.
    """
    fonte = f"{dispositivo}\n{(texto or '')[-4000:]}"
    out: dict[str, Any] = {
        "orgao_acordam": "", "presidente": "", "revisor": "",
        "participantes": [], "votacao": "", "unanime": None, "n_julgadores": 0,
    }
    if not fonte.strip():
        return out

    # ÚLTIMA ocorrência, coerente com segmentar_acordao. A versão anterior usava
    # `search` (primeira), e num acórdão que transcreve outro julgado o órgão
    # capturado era o do precedente — semânticas divergentes para o mesmo marcador.
    ultimo_acordam = None
    for m in RX_ACORDAM.finditer(fonte):
        if m.group("orgao"):
            ultimo_acordam = m
    if ultimo_acordam:
        out["orgao_acordam"] = re.sub(
            r"\s+", " ", ultimo_acordam.group("orgao")).strip(" ,.;")

    # "Presidiu o julgamento o Des. X" (nome depois) OU o rodapé assinado
    # "DESEMBARGADORA X / Presidente do Órgão Julgador" (nome antes).
    mp = _RX_ANCORA_PRESIDIU_POS.search(fonte)
    if mp:
        out["presidente"] = canonicalizar_relator(_nome_depois(fonte, mp.end()))
    if not out["presidente"]:
        # Formato "Presidente: <nome>" (nome DEPOIS do rótulo).
        mpd = re.search(r"Presidente\s*(?:d[oe]\s+[ÓO]rg[ãa]o\s+Julgador)?\s*[:\-]\s*",
                        fonte, re.I)
        if mpd:
            out["presidente"] = canonicalizar_relator(_nome_depois(fonte, mpd.end()))
    if not out["presidente"]:
        # Rodapé assinado: "DESEMBARGADORA X / Presidente do Órgão Julgador".
        for mp in _RX_ANCORA_PRESIDENTE.finditer(fonte):
            nome = canonicalizar_relator(_nome_antes(fonte, mp.start()))
            if nome:
                out["presidente"] = nome
                break

    mr = _RX_ANCORA_REVISOR.search(fonte)
    if mr:
        out["revisor"] = canonicalizar_relator(_nome_depois(fonte, mr.end()))

    ml = _RX_ANCORA_PARTICIPARAM.search(fonte)
    if ml:
        # A lista vai da âncora até o próximo ponto final que encerre frase.
        # Buscar a partir de ml.end() evita que o preenchedor consuma nomes.
        resto = fonte[ml.end(): ml.end() + 420]
        # O corte não pode disparar em ABREVIAÇÃO ("PORT. Nº 1981/2024",
        # "Srs. Desembargadores", "Des. X"): perdia um julgador em 2/128 e zerava
        # a lista na forma "os Srs. Desembargadores A, B e C".
        corte = re.search(
            r"(?<!\bPORT)(?<!\bSRS)(?<!\bSR)(?<!\bSRA)(?<!\bDES)(?<!\bDESA)"
            r"(?<!\bMIN)(?<!\bEXMOS)(?<!\bEXMO)(?<!\bN)(?<!\bNº)"
            r"\.\s+[A-ZÀ-Ú][a-zà-ú]|\.\s*$|\n\s*\n", resto, re.I)
        bruto = resto[: corte.start()] if corte else resto
        nomes = [canonicalizar_relator(x) for x in _RX_NOME_MAIUSCULO.findall(bruto)]
        out["participantes"] = sorted({x for x in nomes if x})

    # PRECEDÊNCIA POR DIVERGÊNCIA, não por ordem de lista. A versão anterior
    # devolvia o primeiro casamento com `unanimidade` em primeiro lugar, então
    # "por maioria de votos, vencido o Des. X, à unanimidade quanto à preliminar"
    # saía como UNÂNIME — justamente nos casos com divergência, que são os
    # interessantes para "quem julgou", e a citação imprimia "Decisão unânime".
    achados = {rotulo for rotulo, rx in _RX_VOTACAO if rx.search(fonte)}
    if "voto_vencido" in achados:
        out["votacao"] = "voto_vencido"
    elif "maioria" in achados:
        out["votacao"] = "maioria"
    elif "unanimidade" in achados:
        out["votacao"] = "unanimidade"
    out["votacao_marcadores"] = sorted(achados)
    if out["votacao"]:
        out["unanime"] = out["votacao"] == "unanimidade"

    out["n_julgadores"] = len(out["participantes"])
    return out


# ---------------------------------------------------------------------------
# 7. DISPOSITIVOS LEGAIS CITADOS — SEMÂNTICA ÚNICA
# ---------------------------------------------------------------------------

_DIPLOMAS = [
    ("CC", r"c[óo]digo\s+civil|\bcc\b(?:/\s?2002)?|cc/2002"),
    ("CPC", r"c[óo]digo\s+de\s+processo\s+civil|\bcpc\b(?:/\s?2015)?|cpc/2015"),
    ("CF", r"constitui[çc][ãa]o\s+(?:federal|da\s+rep[úu]blica)|\bcf\b(?:/\s?88)?"),
    ("LSA", r"lei\s+das\s+s\.?\s?a\.?|\blsa\b|lei\s+n?[ºo°.]?\s*6\.?404"),
    ("LREF", r"lei\s+n?[ºo°.]?\s*11\.?101|lei\s+de\s+recupera[çc][ãa]o|lei\s+de\s+fal[êe]nc"),
    ("LC123", r"lei\s+complementar\s+n?[ºo°.]?\s*123|\blc\s*123\b|estatuto\s+da\s+microempresa"),
    ("CDC", r"c[óo]digo\s+de\s+defesa\s+do\s+consumidor|\bcdc\b"),
    ("LLE", r"lei\s+n?[ºo°.]?\s*14\.?195|lei\s+de\s+ambiente\s+de\s+neg[óo]cios"),
]
_RX_DIPLOMAS = [(sigla, re.compile(p, re.I)) for sigla, p in _DIPLOMAS]

#: Aceita conjunção e ordinal: "arts. 1.028 e 1.031 do CC", "art. 599, III, do CPC",
#: "art. 1.085, parágrafo único, do Código Civil". A versão anterior falhava em
#: todos esses casos porque o grupo de captura não admitia letras e a tokenização
#: dividia por "e" — regex e tokenizador logicamente incompatíveis.
#: O item da enumeração é DÍGITO ou romano MAIÚSCULO — `(?-i:...)` desliga o
#: `re.I` só nessa parte. Com o `re.I` valendo para `[\dIVXLC]`, a classe casava
#: o "c" minúsculo de "caput": "art. 1.030, caput, e art. 1.031" era capturado
#: como "1.030, c", sobrava "aput" no texto seguinte e a janela de contexto ficava
#: deslocada — o diploma do artigo deixava de ser encontrado.
_RX_ARTIGO = re.compile(
    r"art(?:igo)?s?\.?\s*"
    r"(?P<nums>\d{1,4}(?:\.\d{3})?(?:[-–]?[A-Za-z])?"
    r"(?:\s*(?:,|;|\be\b|\ba\b|\bao\b)\s*(?:inc(?:iso)?s?\.?\s*)?"
    r"(?:\d{1,6}(?:\.\d{3})?|(?-i:[IVXLC]{1,6}))(?:[-–]?[A-Za-z]\b)?)*)",
    re.I,
)
#: Súmula, com três correções sobre a versão anterior:
#:  - PLURAL + ENUMERAÇÃO ("Súmulas 5 e 7 do STJ"): o `s[úu]mula\s*` sem o `s?`
#:    não casava a forma plural, e a citação inteira era perdida — zero súmulas
#:    extraídas de um dos formatos mais comuns de ementa.
#:  - SÚMULA VINCULANTE: o marcador era consumido e descartado, de modo que a
#:    Súmula Vinculante 10 virava "Súmula 10" e se fundia com a súmula ordinária
#:    de mesmo número, que é outro enunciado.
_RX_SUMULA = re.compile(
    r"s[úu]mulas?\s*(?P<vinc>vinculantes?\s*)?(?:n?[ºo°.]?\s*)?"
    r"(?P<nums>\d{1,4}(?:\s*(?:,|;|\be\b)\s*(?:n?[ºo°.]?\s*)?\d{1,4})*)",
    re.I,
)
_RX_CORTE = re.compile(r"\b(stj|stf|tjce|tst|tribunal\s+de\s+justi[çc]a\s+do\s+cear[áa])\b", re.I)
#: A alternância ANTERIOR era `\d{1,3}(?:\.\d{3})?|\d{1,4}`: para "Tema 1076" o
#: primeiro ramo casava "107" e a alternância não retrocede para o segundo ramo
#: depois de um sucesso — o tema 1076 do STJ (dissolução parcial) era contado
#: como "Tema 107". A forma pontuada tem de vir primeiro, e o número tem de ser
#: seguido por não-dígito.
_RX_TEMA = re.compile(
    r"tema\s*(?:repetitivo\s*)?(?:n?[ºo°.]?\s*)?(?P<num>\d{1,2}\.\d{3}|\d{1,4})(?!\d)",
    re.I)


def _numero_canonico(bruto: str) -> str:
    """
    1.022 e 1022 são o MESMO artigo — e "5º" também é o mesmo que "5".

    O ordinal era o furo: `normalizar()` converte "5º" em "5o" (NFKD), e o
    `.upper()` produzia a chave `5O`. No corpus real isso gerava 19 chaves
    espúrias em 37 ocorrências (`CF art. 5O`, `LREF art. 6O`), dividindo o n
    exatamente como na v1 — o defeito que esta função existe para corrigir.
    """
    t = bruto.replace(".", "").replace(" ", "").upper()
    t = re.sub(r"[ºO°]$", "", t) if re.match(r"^\d+[ºO°]$", t) else t
    return t.lstrip("0") or "0"


#: Palavras que podem aparecer ENTRE dois artigos da mesma enumeração sem que
#: ela deixe de ser uma enumeração. Se sobra qualquer outra palavra, as duas
#: citações estão em orações diferentes e o diploma não se herda.
_LIGACAO_ENUMERACAO = frozenset({
    "e", "ou", "a", "ao", "aos", "as", "do", "da", "dos", "das", "de",
    "caput", "paragrafo", "paragrafos", "unico", "inciso", "incisos",
    "alinea", "alineas", "letra", "item", "itens", "ambos", "ambas",
    "todos", "todas", "seguintes", "ss",
    # A própria palavra "art." é material de citação: numa enumeração como
    # "CC, art. 1.085 e art. 1.086" ela é o que liga os dois dispositivos ao
    # mesmo diploma. Sem isso o segundo artigo sai como "s/ diploma" e a mesma
    # norma se divide em duas chaves na contagem agregada.
    "art", "arts", "artigo", "artigos",
})


_RX_ROMANO = re.compile(r"^[ivxlcdm]+$")


def _palavras_estranhas(gap: str) -> int:
    """
    Quantas palavras do trecho NÃO são material de citação.

    Numerais romanos (incisos) e letras isoladas (alíneas) não contam: fazem
    parte da própria citação. Critério de palavras, não de distância — "art.
    1.030, caput, e art. 1.031" e "art. 606 do CPC. Em outro tema, o art. 12"
    têm tamanho parecido e naturezas opostas, e a versão por contagem de
    caracteres tratava os dois do mesmo jeito.
    """
    g = gap.lower()
    # O marcador de ordinal colado ao número não é palavra: normalizar() converte
    # "§2º" em "§2o", e o "o" resultante era contado como palavra estranha — o que
    # bastava para recusar o diploma de "art. 1.031, §2º, ambos do Código Civil".
    g = re.sub(r"(?<=\d)\s*[ºo°ª]\b", " ", g)
    # Letra isolada só é material de citação quando há uma alínea por perto.
    # Sem essa condição o artigo definido de "art. 599 do CPC; o art. 47" passava
    # como se fosse rótulo de alínea, e o art. 47 herdava o CPC de outra oração.
    letra_livre = bool(re.search(r"al[íi]nea|letra", g))
    n = 0
    for t in re.findall(r"[a-zà-úçãõáéíóúâêô]+", g):
        if t in _LIGACAO_ENUMERACAO or _RX_ROMANO.match(t):
            continue
        if len(t) == 1 and letra_livre:
            continue
        n += 1
    return n


def _mesma_enumeracao(gap: str) -> bool:
    """Trecho entre duas citações contendo apenas material de ligação."""
    return _palavras_estranhas(gap) == 0


def _diploma_mais_proximo(contexto: str, lado: str,
                          max_estranhas: int = 0) -> str:
    """
    Escolhe o diploma pela PROXIMIDADE ao artigo, não pela ordem da lista.

    Dois defeitos corrigidos aqui:

    1. ORDEM DA LISTA. A versão anterior varria `_DIPLOMAS` na ordem em que a
       lista foi escrita e parava no primeiro que aparecesse em qualquer ponto da
       janela. Como "CC" é o primeiro item, em "arts. 606 e 607 do CPC, artigo
       489" o art. 489 era atribuído ao Código Civil por causa de um "CC" citado
       60 caracteres antes, ainda que o CPC estivesse a 15. Numa contagem de
       "artigos mais citados" isso troca o diploma do dispositivo, que é a
       variável de interesse.
    2. TRAVESSIA DE ORAÇÃO. Estar perto não basta: em "art. 606 do CPC. Em outro
       tema, o art. 12", o CPC é o mais próximo do art. 12 pela esquerda e não
       tem nada a ver com ele. Por isso o trecho entre o diploma e o artigo é
       submetido a `_palavras_estranhas`: acima do limite, o diploma é recusado e
       o artigo sai como "s/ diploma" — perder o diploma é menos grave que
       inventar o diploma errado.

    `lado="direita"`: vence o diploma de menor início (o mais próximo do artigo).
    `lado="esquerda"`: vence o de maior fim (idem, olhando para trás).
    """
    melhor, melhor_pos = "", None
    for sigla, rx in _RX_DIPLOMAS:
        for m in rx.finditer(contexto):
            # O gap é sempre o trecho ENTRE o diploma e o artigo: à esquerda,
            # o que vem depois do diploma; à direita, o que vem antes dele.
            gap = contexto[m.end():] if lado == "esquerda" else contexto[:m.start()]
            if _palavras_estranhas(gap) > max_estranhas:
                continue
            pos = m.start() if lado == "direita" else -m.end()
            if melhor_pos is None or pos < melhor_pos:
                melhor, melhor_pos = sigla, pos
    return melhor


def extrair_dispositivos(texto: str, janela: int = 70) -> dict[str, list[str]]:
    """
    Extrai dispositivos legais, súmulas e temas repetitivos com o diploma inferido.

    Semântica ÚNICA para todo o projeto. Antes havia três: janela de 60 com
    diploma (script 14), janela de 50 sem corte de súmula (21) e nenhuma
    inferência de diploma (18) — logo os "artigos mais citados" de cada script
    eram incomparáveis entre si, e o TCC citava os três.

    Devolve chaves normalizadas: "CC art. 1030", "CPC art. 373",
    "art. 186 (s/ diploma)", "Súmula 7 STJ", "Tema 1076".
    """
    if not texto:
        return {"artigos": [], "sumulas": [], "temas": []}
    tnorm = normalizar(texto)
    artigos: set[str] = set()

    for m in _RX_ARTIGO.finditer(tnorm):
        # Diploma à DIREITA ("art. 1.030 do CC") tem prioridade; se ausente,
        # procura à ESQUERDA ("Lei nº 6.404/1976, art. 206", "CC, art. 1.085").
        # A versão anterior só olhava à direita e perdia a citação invertida —
        # inclusive a Lei das S.A. na sua grafia mais comum.
        depois = tnorm[m.end(): m.end() + janela]
        antes = tnorm[max(0, m.start() - janela): m.start()]
        # A janela PARA no próximo "art." — o diploma que vem depois de outra
        # citação de artigo pertence àquela, não a esta. Sem esse corte,
        # "CPC, art. 373, II, e art. 1.022 do CC" atribuía o art. 373 ao Código
        # Civil, porque o "CC" do artigo SEGUINTE caía dentro da janela direita.
        _rx_corte_art = re.compile(r"\bart(?:igo)?s?\b", re.I)
        depois_cheio, antes_cheio = depois, antes
        _cd = _rx_corte_art.search(depois)
        if _cd:
            depois = depois[:_cd.start()]
        _cs = list(_rx_corte_art.finditer(antes))
        if _cs:
            antes = antes[_cs[-1].end():]
        # À DIREITA a tolerância é maior: "art. 606 do CPC" é a forma canônica, e
        # aposto no meio ("art. 606, que rege a apuração de haveres, do CPC") não
        # desfaz o vínculo. À ESQUERDA a exigência é estrita, porque ali o risco é
        # herdar o diploma de outra oração.
        diploma = (_diploma_mais_proximo(depois, "direita", max_estranhas=4)
                   or _diploma_mais_proximo(antes, "esquerda", max_estranhas=0))
        # DIPLOMA HERDADO DENTRO DA ENUMERAÇÃO. O corte acima isola cada artigo
        # do diploma dos vizinhos — necessário para não trocar CPC por CC —, mas
        # em "CC, art. 1.085 e art. 1.086" e em "art. 1.030, caput, e art. 1.031,
        # ambos do Código Civil" o diploma é um só e vale para os dois. Sem a
        # herança o segundo (ou o primeiro) sai como "s/ diploma" e o mesmo
        # dispositivo se divide em duas chaves na contagem.
        if not diploma:
            if _cs and _mesma_enumeracao(antes):
                diploma = _diploma_mais_proximo(antes_cheio, "esquerda")
            if not diploma and _cd and _mesma_enumeracao(depois):
                diploma = _diploma_mais_proximo(depois_cheio, "direita")
        if not diploma:
            for contexto, lado in ((depois, "direita"), (antes, "esquerda")):
                achados = list(re.finditer(
                    r"lei\s+n?[ºo°.]?\s*(\d{1,2}\.?\d{3})", contexto))
                if achados:
                    mlei = (achados[0] if lado == "direita" else achados[-1])
                    diploma = f"Lei {mlei.group(1).replace('.', '')}"
                    break
        bruto = m.group("nums")
        # ENUMERAÇÃO: "arts. 1.028 e 1.031 do CC" são DOIS artigos. A versão
        # anterior casava o span inteiro e depois descartava tudo após o primeiro
        # número — 36 enumerações truncadas no corpus real. Incisos em romano
        # ficam fora da chave para não pulverizar o n.
        # Intervalo ("arts. 599 a 609"): o `\bao?\b` do regex de captura fazia o
        # "a" entrar no span e `-a` virava sufixo alfabético — nascia "art. 599-A",
        # artigo inexistente, e o 609 era perdido. Justamente arts. 599 a 609 do
        # CPC, o procedimento da dissolução parcial, é o intervalo mais citado do
        # tema. Agora o intervalo é expandido nos ENDPOINTS.
        m_intervalo = re.match(
            r"\s*(\d{1,4}(?:\.\d{3})?)\s+ao?\s+(\d{1,4}(?:\.\d{3})?)\s*$", bruto)
        if m_intervalo:
            for extremo in m_intervalo.groups():
                num = _numero_canonico(extremo)
                if num.isdigit() and num != "0" and len(num) <= 4:
                    artigos.add(f"{diploma} art. {num}" if diploma
                                else f"art. {num} (s/ diploma)")
            continue
        for pedaco in re.split(r"\s*(?:,|;|\be\b)\s*", bruto):
            mp = re.match(r"(\d{1,4}(?:\.\d{3})?)\s*([ºo°]?)\s*(-?[a-z]\b)?",
                          pedaco.strip())
            if not mp:
                continue
            num = _numero_canonico(mp.group(1) + (mp.group(2) or ""))
            sufixo = (mp.group(3) or "").upper().lstrip("-")
            # Inciso romano isolado ("III") não é artigo.
            if not num.isdigit() or num == "0" or len(num) > 4:
                continue
            chave_num = f"{num}-{sufixo}" if sufixo else num
            artigos.add(f"{diploma} art. {chave_num}" if diploma
                        else f"art. {chave_num} (s/ diploma)")

    sumulas: set[str] = set()
    for m in _RX_SUMULA.finditer(tnorm):
        # Corte inferido da janela À DIREITA, e só se for a PRIMEIRA menção nela.
        # A versão anterior aceitava qualquer corte na janela: "consolidado no
        # Superior Tribunal de Justiça e na súmula nº 18 do TJCE" atribuía a
        # súmula ao STJ, e a mesma súmula do TJCE saía em três chaves.
        janela_dir = tnorm[m.end(): m.end() + 45]
        corte = _RX_CORTE.search(janela_dir)
        sigla = corte.group(1).upper() if corte else ""
        if sigla.startswith("TRIBUNAL"):
            sigla = "TJCE"
        # Súmula vinculante é enunciado próprio: nunca se funde com a ordinária
        # de mesmo número, e o corte é o STF por definição.
        vinculante = bool(m.group("vinc"))
        rotulo = "Súmula Vinculante" if vinculante else "Súmula"
        if vinculante:
            sigla = ""
        for parte in re.split(r"\s*(?:,|;|\be\b)\s*", m.group("nums")):
            num = re.sub(r"\D", "", parte)
            if not num:
                continue
            num = num.lstrip("0") or "0"
            sumulas.add(f"{rotulo} {num}" + (f" {sigla}" if sigla else ""))

    # Consolida "Súmula 18" com "Súmula 18 TJCE" DENTRO do mesmo documento: é a
    # mesma citação, ora com corte explícito ora sem. Sem isso a mesma súmula
    # aparece como três entradas distintas na contagem agregada, dividindo o n.
    # Divergência de corte ENTRE documentos é preservada — ali é ambiguidade real.
    qualificadas = {s.rsplit(" ", 1)[0] for s in sumulas if re.search(r"\s(?:STJ|STF|TJCE|TST)$", s)}
    sumulas = {s for s in sumulas if s not in qualificadas}

    # "tema repetitivo nº 1.076" saía como "Tema 1" — o \d{1,4} parava no ponto.
    temas = {f"Tema {_numero_canonico(m.group('num'))}"
             for m in _RX_TEMA.finditer(tnorm)}
    return {
        "artigos": sorted(artigos),
        "sumulas": sorted(sumulas),
        "temas": sorted(temas),
    }


def consolidar_sumulas_agregado(contador: "Counter[str] | dict[str, int]") -> "Counter[str]":
    """
    Funde "Súmula 18" em "Súmula 18 TJCE" na contagem AGREGADA do corpus.

    `extrair_dispositivos` já faz essa fusão dentro de um documento, mas o
    documento que cita a súmula sem o tribunal continuava produzindo uma chave
    própria no agregado: o dossiê exibia "Súmula 18 TJCE (9); Súmula 18 (1)" —
    dez citações do mesmo enunciado divididas em duas linhas, e a segunda linha
    parecendo um enunciado distinto.

    A fusão só ocorre quando existe UM único tribunal qualificando aquele número
    no corpus. Se o mesmo número aparece qualificado por dois tribunais (Súmula
    380 do STF e Súmula 380 do STJ são enunciados diferentes), a forma sem
    tribunal é ambígua de verdade e é mantida separada.
    """
    from collections import Counter as _C
    cont = _C(contador)
    cortes: dict[str, set[str]] = {}
    for chave in cont:
        m = re.match(r"^(Súmula(?: Vinculante)? \d+) (STJ|STF|TJCE|TST)$", chave)
        if m:
            cortes.setdefault(m.group(1), set()).add(m.group(2))
    saida: "Counter[str]" = _C()
    for chave, n in cont.items():
        alvo = chave
        if re.match(r"^Súmula(?: Vinculante)? \d+$", chave):
            siglas = cortes.get(chave, set())
            if len(siglas) == 1:
                alvo = f"{chave} {next(iter(siglas))}"
        saida[alvo] += n
    return saida


# ---------------------------------------------------------------------------
# 8. PERTINÊNCIA TEMÁTICA — QUEBRA DO VÍNCULO SOCIETÁRIO
# ---------------------------------------------------------------------------

#: NÚCLEO ESTRITO: quebra do vínculo societário. Cada termo é inequívoco.
#: Peso 3 = tese; peso 2 = instituto; peso 1 = vocabulário de apoio.
LEXICO_NUCLEO: list[tuple[str, int]] = [
    (r"exclus[ãa]o\s+(?:judicial\s+)?d[eo]\s+s[óo]ci", 3),
    (r"dissolu[çc][ãa]o\s+parcial", 3),
    (r"apura[çc][ãa]o\s+de\s+haveres", 3),
    (r"affectio\s+societatis", 3),
    (r"quebra\s+d[ao]\s+(?:affectio|v[íi]nculo\s+societ)", 3),
    (r"s[óo]cio\s+remisso", 3),
    (r"retirada\s+d[eo]\s+s[óo]ci|direito\s+de\s+retirada", 3),
    (r"dissolu[çc][ãa]o\s+(?:total\s+)?d[ae]\s+sociedade", 2),
    (r"sociedade\s+(?:limitada|empres[áa]ria|de\s+fato|simples)", 2),
    (r"contrato\s+social", 2),
    (r"quotas?\s+sociais|cotas?\s+sociais|quotista", 2),
    (r"capital\s+social", 2),
    (r"justa\s+causa\b.{0,60}?s[óo]ci|s[óo]ci.{0,60}?justa\s+causa", 2),
    (r"balan[çc]o\s+de\s+determina[çc][ãa]o", 2),
    (r"\bhaveres\b", 1),
    (r"s[óo]cio[s]?\s+(?:majorit|minorit|administrad|excluend)", 1),
    (r"art(?:igo)?s?\.?\s*1\.?0(?:28|29|30|31|33|85|86)", 2),
    (r"art(?:igo)?s?\.?\s*599", 2),
    # ACIONISTA. A dissolução parcial e a exclusão alcançam a sociedade anônima
    # fechada — é o objeto de GEBRAN e PARGENDLER (2021), que está na
    # bibliografia. O léxico só cobria "sócio", e por isso a "AÇÃO DE EXCLUSÃO
    # DE ACIONISTA" do processo 0622348-23.2020 (dois acórdãos, 3ª Câmara de
    # Direito Privado) ficava fora do corpus com escore 5, a um ponto do limiar.
    #
    # DELIBERADAMENTE ESTRITO: só a AÇÃO. Testei também
    # "acionista minoritário/majoritário/dissidente" e "sócio retirante" e os
    # dois trazem mais ruído que sinal — "acionistas minoritários" aparece
    # dentro de precedente do STJ transcrito, e "sócio retirante" aparece em
    # execução de dívida bancária e em contrato de distribuição de combustíveis.
    # A expansão do léxico rendeu 3 acórdãos verdadeiros e 4 falsos; ficou só a
    # regra cuja precisão é de 100% no corpus de 1.221.
    (r"exclus[ãa]o\s+d[eo]\s+acionist", 3),
]

#: CAMADA AMPLA: societário sim, quebra do vínculo não. Marcada, não descartada —
#: entra como análise de sensibilidade.
LEXICO_AMPLO: list[tuple[str, int]] = [
    (r"desconsidera[çc][ãa]o\s+d[ae]\s+personalidade", 2),
    (r"responsabilidade\s+d[eo]\s+administrador|administrador\s+d[ae]\s+sociedade", 2),
    (r"acordo\s+d[eo]\s+(?:acionistas|s[óo]cios)", 2),
    (r"recupera[çc][ãa]o\s+judicial|fal[êe]ncia", 2),
    # `\b` NOS DOIS LADOS e alternância AGRUPADA. Sem isso, `cis[ãa]o` casava
    # dentro de "de-cisão", "pre-cisão" e "inde-cisão": o alternante disparava em
    # 110 de 128 registros, e em 104 deles o único motivo era esse substring.
    # Peso 2 dobrado na ementa = 4 dos 6 pontos do limiar `amplo` de graça, o que
    # colocou 63 registros (49% do corpus) na análise por acidente — recuperação
    # judicial, compra e venda de imóvel, execução fiscal.
    #
    # É a mesma classe do bug `penal` sem fecho: a correção foi aplicada ao
    # léxico de EXCLUSÃO e esquecida no de INCLUSÃO, três linhas acima.
    (r"\b(?:incorpora[çc][ãa]o|cis[ãa]o|fus[ãa]o)\b[^.;]{0,40}?"
     r"\b(?:societ[áa]ri|sociedade|empresa|companhia)", 2),
    (r"assembleia\s+(?:geral\s+)?(?:de\s+s[óo]cios|de\s+acionistas)", 2),
]

#: EXCLUSÃO POSITIVA. "penal" com \b nos DOIS lados: a regra anterior era
#: r"\b(penal|...)" sem fecho, e "cláusula penal" (23 ocorrências, direito
#: contratual) descartava acórdãos societários legítimos — inclusive um com
#: 29 hits do léxico societário.
MARCADORES_OUTRA_MATERIA: list[tuple[str, int]] = [
    (r"\bdireito\s+penal\b", 4),
    (r"\bapela[çc][ãa]o\s+criminal\b", 4),
    (r"\bhabeas\s+corpus\b", 4),
    (r"\bc[âa]mara\s+criminal\b", 4),
    (r"\bdosimetria\b|\bpena\s+privativa\b|\bregime\s+(?:semiaberto|fechado)\b", 3),
    (r"\btr[áa]fico\s+de\s+(?:drogas|entorpecentes)\b", 3),
    (r"\bhomic[íi]dio\b|\bfeminic[íi]dio\b|\bestupro\b|\blatroc[íi]nio\b", 3),
    (r"\bdireito\s+de\s+fam[íi]lia\b", 3),
    (r"\buni[ãa]o\s+est[áa]vel\b|\bdiv[óo]rcio\b|\bguarda\s+compartilhada\b", 2),
    (r"\bsociedade\s+conjugal\b", 3),          # falso amigo clássico de "sociedade"
    (r"\bal(?:imentos|iment[ãa]o)\b.{0,40}\bprest", 2),
    (r"\busucapi[ãa]o\b|\breintegra[çc][ãa]o\s+de\s+posse\b", 2),
    (r"\bdireito\s+do\s+consumidor\b|\bnegativa[çc][ãa]o\s+indevida\b", 2),
    (r"\bservidor\s+p[úu]blico\b|\bconcurso\s+p[úu]blico\b", 2),
    (r"\bimprobidade\s+administrativa\b", 2),
    # MATÉRIA TRIBUTÁRIA. "Exclusão de sócio" na execução fiscal significa excluir
    # o sócio do polo passivo da execução — nada a ver com exclusão da sociedade.
    # E "integralização de capital social" aparece em ITBI. São os dois falsos
    # positivos que sobraram no corpus depois de corrigido o órgão julgador.
    (r"\bexecu[çc][ãa]o\s+fiscal\b", 4),
    (r"\bITBI\b|\bICMS\b|\bISS\b|\bIPTU\b|\bIRPJ\b", 3),
    (r"\bexce[çc][ãa]o\s+de\s+pr[ée][\s-]?executividade\b", 3),
    (r"\bredirecionamento\s+d[ao]\s+execu[çc][ãa]o\b", 3),
    (r"\btribut[áa]ri[oa]\b", 2),
    (r"\bd[íi]vida\s+ativa\b|\bcertid[ãa]o\s+de\s+d[íi]vida\s+ativa\b|\bCDA\b", 2),
]

_RX_NUCLEO = [(re.compile(p, re.I), w) for p, w in LEXICO_NUCLEO]
_RX_AMPLO = [(re.compile(p, re.I), w) for p, w in LEXICO_AMPLO]
_RX_OUTRA = [(re.compile(p, re.I), w) for p, w in MARCADORES_OUTRA_MATERIA]

#: Órgãos competentes para matéria societária no TJCE. O filtro por órgão é o
#: sinal mais confiável disponível e estava preenchido em 100% dos registros do
#: corpus antigo sem nunca ser usado — 110 acórdãos criminais entraram por isso.
_RX_ORGAO_COMPETENTE = re.compile(
    r"c[âa]mara\s+(?:de\s+)?direito\s+privado|se[çc][ãa]o\s+(?:de\s+)?direito\s+privado|"
    r"c[âa]mara\s+c[íi]vel|[óo]rg[ãa]o\s+especial",
    re.I,
)

#: Entidade associativa: clube, loja maçônica, associação. Ver o comentário em
#: avaliar_pertinencia() — "sócio" aqui significa associado.
_RX_ENTIDADE_ASSOCIATIVA = re.compile(
    r"s[óo]cio\s+de\s+clube|clube\s+(?:recreativo|social|de\s+campo)|"
    r"iate\s+clube|ma[çc][ôo]nic|gr[ãa]o[\s-]mestre|"
    r"s[óo]cio\s+d[ae]\s+associa[çc][ãa]o|associa[çc][ãa]o\s+de\s+moradores",
    re.I,
)
_RX_ORGAO_INCOMPETENTE = re.compile(r"criminal|c[âa]mara\s+(?:de\s+)?direito\s+p[úu]blico", re.I)


@dataclass
class Pertinencia:
    """Resultado da triagem temática de um acórdão."""
    camada: str                 # "nucleo" | "amplo" | "descartado"
    escore_nucleo: int = 0
    escore_amplo: int = 0
    escore_outra: int = 0
    orgao_competente: bool | None = None
    motivo: str = ""
    termos_nucleo: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "camada": self.camada,
            "escore_nucleo": self.escore_nucleo,
            "escore_amplo": self.escore_amplo,
            "escore_outra": self.escore_outra,
            "orgao_competente": self.orgao_competente,
            "motivo": self.motivo,
            "termos_nucleo": self.termos_nucleo,
        }


def avaliar_pertinencia(
    texto: str,
    orgao_julgador: str = "",
    numero_processo: str = "",
    ementa: str = "",
    limiar_nucleo: int = 6,
    limiar_amplo: int = 6,
) -> Pertinencia:
    """
    Triagem temática por escore ponderado, não por presença/ausência.

    Diferenças em relação à regra anterior (`soc >= 1 and crim == 0`):

    * Escore ponderado: um acórdão com 1 hit de "sociedade" não entra; um com
      "exclusão de sócio" + "apuração de haveres" + "affectio" entra com folga.
    * PESO DOBRADO NA EMENTA. É a distinção decisiva entre "o caso É sobre
      quebra do vínculo societário" e "o caso MENCIONA quebra do vínculo".
      A ementa enuncia o objeto do recurso; o corpo cita precedentes e
      transcreve peças. Sem isso, embargos de declaração tributários que citam
      "dissolução parcial" de passagem entram no corpus.
    * Contraindicação também é ponderada e comparada — um único "penal" não
      elimina mais um acórdão com 29 hits societários.
    * Órgão julgador entra como sinal forte (câmara criminal descarta direto).
    * Devolve o MOTIVO, para que a cadeia de redução do corpus seja auditável.
      A etapa de filtragem antiga não deixava registro em arquivo nenhum.
    """
    t = texto or ""
    # Zona de enunciação: a ementa segmentada, ou o cabeçalho como aproximação.
    cabeca = ementa if ementa else t[:1600]

    en, termos = 0, []
    for rx, w in _RX_NUCLEO:
        na_ementa = bool(rx.search(cabeca))
        if na_ementa:
            en += 2 * w
            termos.append(rx.pattern)
        elif rx.search(t):
            en += w
            termos.append(rx.pattern)
    # `or rx.search(cabeca)` é essencial: quando a segmentação falha, `01_coletar`
    # passa a ementa da lista de resultados como texto EXTERNO, e um termo que só
    # existisse nela não contava — inclusive contraindicação criminal, que saía
    # com escore zero.
    ea = sum((2 * w if rx.search(cabeca) else w)
             for rx, w in _RX_AMPLO if rx.search(t) or rx.search(cabeca))
    eo = sum((2 * w if rx.search(cabeca) else w)
             for rx, w in _RX_OUTRA if rx.search(t) or rx.search(cabeca))

    # ENTIDADE ASSOCIATIVA. "Sócio" de clube, de loja maçônica ou de associação
    # é ASSOCIADO: a exclusão se rege pelo estatuto e pelo art. 57 do Código
    # Civil, não pelo art. 1.085. A palavra é a mesma e a matéria não é.
    # Sem esta regra, "EXCLUSÃO DE SÓCIO DE CLUBE RECREATIVO" entrava no corpus
    # com escore 6 (processo 0011405-37.2015). O teste é feito só na ZONA DE
    # ENUNCIAÇÃO: menção de passagem no corpo não descarta acórdão societário.
    if _RX_ENTIDADE_ASSOCIATIVA.search(cabeca):
        return Pertinencia("descartado", en, ea, eo, None,
                           "associacao_nao_sociedade_empresaria", termos)

    orgao_ok: bool | None = None
    if orgao_julgador:
        if _RX_ORGAO_INCOMPETENTE.search(orgao_julgador):
            orgao_ok = False
        elif _RX_ORGAO_COMPETENTE.search(orgao_julgador):
            orgao_ok = True

    # Sanidade de tribunal: segmento J.TR do número CNJ = 8.06 para o TJCE.
    if numero_processo and not re.search(r"\.8\.06\.", numero_processo):
        return Pertinencia("descartado", en, ea, eo, orgao_ok,
                           "numero_cnj_fora_do_tjce", termos)

    if orgao_ok is False and en < 12:
        return Pertinencia("descartado", en, ea, eo, orgao_ok,
                           "orgao_incompetente", termos)
    if eo >= 8 and en < eo:
        return Pertinencia("descartado", en, ea, eo, orgao_ok,
                           "materia_predominante_diversa", termos)
    if en >= limiar_nucleo:
        # Registros exatamente no limiar entram, mas ficam marcados para
        # conferência manual — é onde vivem os falsos positivos (embargos de
        # declaração que citam a tese de passagem).
        motivo = "escore_nucleo_marginal" if en <= limiar_nucleo else "escore_nucleo"
        return Pertinencia("nucleo", en, ea, eo, orgao_ok, motivo, termos)
    if en + ea >= limiar_amplo and (en + ea) > eo:
        return Pertinencia("amplo", en, ea, eo, orgao_ok, "escore_societario_amplo", termos)
    return Pertinencia("descartado", en, ea, eo, orgao_ok, "escore_insuficiente", termos)


#: Taxonomia das teses de quebra do vínculo. Usada como rótulo supervisionado de
#: apoio ao agrupamento — o agrupamento em si é feito sobre as teses extraídas.
TAXONOMIA_TESE = {
    "exclusao_falta_grave": r"exclus[ãa]o\s+(?:judicial\s+)?d[eo]\s+s[óo]ci|justa\s+causa|falta\s+grave|"
                            r"art(?:igo)?s?\.?\s*1\.?030",
    "exclusao_extrajudicial": r"exclus[ãa]o\s+extrajudicial|art(?:igo)?s?\.?\s*1\.?085|"
                              r"delibera[çc][ãa]o\s+d[eo]s\s+s[óo]cios",
    "socio_remisso": r"s[óo]cio\s+remisso|mora\s+na\s+integraliza|art(?:igo)?s?\.?\s*1\.?004",
    "dissolucao_parcial": r"dissolu[çc][ãa]o\s+parcial|art(?:igo)?s?\.?\s*599|resolu[çc][ãa]o\s+d[ae]\s+sociedade",
    "dissolucao_total": r"dissolu[çc][ãa]o\s+total|liquida[çc][ãa]o\s+d[ae]\s+sociedade",
    "quebra_affectio": r"affectio\s+societatis|quebra\s+d[ao]\s+v[íi]nculo|perda\s+d[ao]\s+confian",
    "apuracao_haveres": r"apura[çc][ãa]o\s+de\s+haveres|balan[çc]o\s+de\s+determina[çc][ãa]o|"
                        r"crit[ée]rio\s+de\s+avalia[çc][ãa]o",
    "direito_retirada": r"direito\s+de\s+retirada|retirada\s+imotivada|denuncia[çc][ãa]o\s+d[eo]\s+v[íi]nculo",
    "sociedade_de_fato": r"sociedade\s+de\s+fato|sociedade\s+irregular|sociedade\s+em\s+comum",
    "desconsideracao_pj": r"desconsidera[çc][ãa]o\s+d[ae]\s+personalidade|art(?:igo)?s?\.?\s*50\b",
}
_RX_TAXONOMIA = {k: re.compile(v, re.I) for k, v in TAXONOMIA_TESE.items()}


def classificar_taxonomia(texto: str) -> list[str]:
    """Rótulos da taxonomia jurídica presentes no acórdão (multirrótulo)."""
    return [k for k, rx in _RX_TAXONOMIA.items() if rx.search(texto or "")]


# ---------------------------------------------------------------------------
# 9. ESTATÍSTICA
# ---------------------------------------------------------------------------

def ic_wilson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """
    Intervalo de Wilson para proporção. Correto com n pequeno, ao contrário do
    Wald — e n pequeno é a condição normal deste corpus.
    """
    from scipy import stats
    if n <= 0:
        return (float("nan"), float("nan"))
    z = stats.norm.ppf(1 - (1 - conf) / 2)
    p = k / n
    d = 1 + z * z / n
    centro = (p + z * z / (2 * n)) / d
    meia = (z / d) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, centro - meia), min(1.0, centro + meia))


def taxa_por_grupo(
    df, coluna: str, alvo: str = "acolhido", min_n: int = 5, conf: float = 0.95
):
    """
    Taxa de acolhimento por grupo COM intervalo de confiança. Não existe modo sem.

    A versão anterior exportava taxas por relator e por comarca ordenadas de
    forma decrescente e sem nenhuma medida de incerteza — o formato canônico do
    ranking espúrio, e ainda por cima ao lado de um funnel plot que concluía o
    contrário.
    """
    import pandas as pd
    base = df[[coluna, alvo]].dropna()
    if base.empty:
        return pd.DataFrame(columns=[coluna, "n", "k", "taxa", "ic_inf", "ic_sup"])
    agg = base.groupby(coluna)[alvo].agg(n="count", k="sum").reset_index()
    agg = agg[agg["n"] >= min_n].copy()
    agg["taxa"] = agg["k"] / agg["n"]
    ics = [ic_wilson(int(r.k), int(r.n), conf) for r in agg.itertuples()]
    agg["ic_inf"] = [a for a, _ in ics]
    agg["ic_sup"] = [b for _, b in ics]
    return agg.sort_values("taxa", ascending=False).reset_index(drop=True)


def beta_binomial_eb(
    y: np.ndarray, n: np.ndarray, kappa_max: float = 5_000.0
) -> tuple[float, float, float, bool]:
    """
    Empirical Bayes beta-binomial com kappa LIMITADO.

    O limite é a correção de um problema real: sob homogeneidade verdadeira — que
    é a conclusão dos testes neste corpus — a verossimilhança marginal é
    maximizada com kappa → ∞. O Nelder-Mead sem limites subia indefinidamente e
    devolvia alpha/beta arbitrariamente grandes, não reprodutíveis entre versões
    do SciPy, e esses números iam para o JSON do TCC.

    Devolve (alpha, beta, loglik, convergiu). Se `convergiu` for False ou kappa
    encostar em kappa_max, reporte homogeneidade em vez do valor de kappa.
    """
    from scipy import optimize
    from scipy.special import betaln

    y = np.asarray(y, dtype=float)
    n = np.asarray(n, dtype=float)
    if y.size == 0 or n.size == 0 or n.sum() <= 0:
        raise ValueError("beta_binomial_eb: sem dados (n vazio ou soma zero). "
                         "Devolver 'convergiu=True' sobre zero dados seria "
                         "afirmar estimativa onde não há observação.")
    if y.size != n.size:
        raise ValueError(f"beta_binomial_eb: y e n com tamanhos diferentes "
                         f"({y.size} vs {n.size})")

    def neg_loglik(params: np.ndarray) -> float:
        a, b = np.exp(params)
        if not np.isfinite(a) or not np.isfinite(b) or a + b > kappa_max:
            return 1e12
        return -float(np.sum(betaln(y + a, n - y + b) - betaln(a, b)))

    p0 = float(np.clip(y.sum() / max(n.sum(), 1), 1e-3, 1 - 1e-3))
    melhor, melhor_val = None, np.inf
    for kappa in (2.0, 5.0, 20.0, 100.0, 500.0):
        x0 = np.log([max(p0 * kappa, 1e-3), max((1 - p0) * kappa, 1e-3)])
        res = optimize.minimize(neg_loglik, x0, method="L-BFGS-B",
                                bounds=[(-6, 9), (-6, 9)])
        if res.fun < melhor_val:
            melhor, melhor_val = res, res.fun
    a, b = np.exp(melhor.x)
    kappa = a + b
    # A flag testa os DOIS extremos do bound. A versão anterior só testava o
    # teto, e com dados extremos (todos 0 ou todos 1 por grupo) os parâmetros
    # colavam no PISO devolvendo "convergiu=True".
    no_limite = kappa >= kappa_max * 0.99 or min(a, b) <= np.exp(-6) * 1.01
    return float(a), float(b), float(-melhor_val), bool(melhor.success and not no_limite)


def taxa_encolhida(y: float, n: float, alpha: float, beta: float) -> float:
    """Média a posteriori: (alpha + y) / (alpha + beta + n)."""
    denom = alpha + beta + n
    if denom <= 0:
        raise ValueError(f"taxa_encolhida: denominador inválido ({denom})")
    return float((alpha + y) / denom)


def ic_posterior(y: float, n: float, alpha: float, beta: float, conf: float = 0.95):
    """
    Intervalo de credibilidade CONDICIONAL aos hiperparâmetros estimados.

    Nome deliberado: é condicional, ignora a incerteza em (alpha, beta) e
    portanto é mais estreito que o correto. Precisa ser declarado como tal no
    texto — a versão anterior o apresentava como IC 95% sem ressalva.
    """
    from scipy import stats
    lo = (1 - conf) / 2
    return (
        float(stats.beta.ppf(lo, alpha + y, beta + n - y)),
        float(stats.beta.ppf(1 - lo, alpha + y, beta + n - y)),
    )


def chi2_monte_carlo(y: np.ndarray, n: np.ndarray, n_sim: int = 20_000, seed: int = SEED):
    """
    Heterogeneidade entre grupos com p-valor por Monte Carlo.

    Substitui o chi2_contingency assintótico: com ~10 relatores e n de 8 a 25,
    boa parte das células esperadas fica abaixo de 5, e o script antigo apenas
    sinalizava o problema enquanto continuava reportando o p-valor.
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, dtype=float)
    n = np.asarray(n, dtype=float)
    # Grupo com n=0 gerava divisão por zero -> X2=nan -> comparação com nan é
    # sempre False -> p-valor MÍNIMO possível, isto é, "heterogeneidade
    # altamente significativa" a partir de um grupo vazio.
    validos = n > 0
    descartados = int((~validos).sum())
    y, n = y[validos], n[validos]
    if len(n) < 2:
        return {"X2": float("nan"), "p_valor": float("nan"),
                "p0": float("nan"), "n_sim": n_sim,
                "grupos_descartados_n_zero": descartados,
                "aviso": "menos de 2 grupos com n > 0: teste não aplicável"}
    p0 = float(y.sum() / max(n.sum(), 1))
    if p0 <= 0 or p0 >= 1:
        return {"X2": 0.0, "p_valor": 1.0, "p0": p0, "n_sim": n_sim,
                "aviso": "taxa degenerada (0 ou 1)"}

    def X2(yy: np.ndarray) -> np.ndarray:
        esp1, esp0 = n * p0, n * (1 - p0)
        return ((yy - esp1) ** 2 / esp1 + ((n - yy) - esp0) ** 2 / esp0).sum(axis=-1)

    obs = float(X2(y))
    sim = X2(rng.binomial(n.astype(int), p0, size=(n_sim, len(n))))
    p = float((1 + np.sum(sim >= obs)) / (1 + n_sim))
    return {"X2": obs, "p_valor": p, "p0": p0, "n_sim": n_sim,
            "graus_liberdade_nominal": len(n) - 1,
            "grupos_descartados_n_zero": descartados}


def lrt_heterogeneidade(y: np.ndarray, n: np.ndarray, loglik_bb: float):
    """Razão de verossimilhança na fronteira (Self & Liang, 1987): p = ½·χ²₁."""
    from scipy import stats
    y = np.asarray(y, dtype=float)
    n = np.asarray(n, dtype=float)
    p0 = float(np.clip(y.sum() / max(n.sum(), 1), 1e-12, 1 - 1e-12))
    ll0 = float(np.sum(y * np.log(p0) + (n - y) * np.log1p(-p0)))
    g2 = max(0.0, 2 * (loglik_bb - ll0))
    return {"G2": g2, "p_valor": float(0.5 * stats.chi2.sf(g2, df=1)),
             "loglik_h0": ll0, "loglik_bb": loglik_bb}


def benjamini_hochberg(pvalores: Sequence[float], q: float = 0.05):
    """
    Controle de FDR. Não existia no projeto: 8 p-valores Wald no modelo logístico,
    ~10 relatores em ranking e top-8 z-scores por gabinete eram todos
    interpretados individualmente a 5%.
    """
    p_bruto = np.asarray(pvalores, dtype=float)
    # Um único nan propagava por np.minimum.accumulate e zerava TODOS os
    # q-valores, deixando `rejeitadas` aparentemente correto ao lado de um vetor
    # de q inutilizável — e contando o nan em `m`.
    finito = np.isfinite(p_bruto)
    n_descartados = int((~finito).sum())
    p = p_bruto[finito]
    m = len(p)
    if m == 0:
        return {"q_valores": [float("nan")] * len(p_bruto),
                "rejeitadas": [False] * len(p_bruto), "limiar": float("nan"),
                "q": q, "m": 0, "p_nao_finitos_descartados": n_descartados}
    ordem = np.argsort(p)
    ranks = np.arange(1, m + 1)
    qv = np.minimum.accumulate((p[ordem] * m / ranks)[::-1])[::-1]
    qval = np.empty(m)
    qval[ordem] = np.clip(qv, 0, 1)
    sig = p[ordem] <= (ranks / m) * q
    limiar = float(p[ordem][sig].max()) if sig.any() else 0.0
    # Reexpande para o tamanho da entrada, com nan onde o p era não-finito.
    q_saida = np.full(len(p_bruto), float("nan"))
    rej_saida = np.zeros(len(p_bruto), dtype=bool)
    q_saida[finito] = qval
    rej_saida[finito] = p <= limiar
    return {"q_valores": q_saida.tolist(),
            "rejeitadas": rej_saida.tolist(),
            "limiar": limiar, "q": q, "m": m,
            "p_nao_finitos_descartados": n_descartados}


def kappa_cohen(a: Sequence[str], b: Sequence[str], n_boot: int = 2_000, seed: int = SEED):
    """Kappa de Cohen com IC por bootstrap, para a concordância regra × LLM."""
    from sklearn.metrics import cohen_kappa_score
    a, b = list(a), list(b)
    if len(a) < 3 or len(set(a) | set(b)) < 2:
        return {"kappa": float("nan"), "ic95": [float("nan")] * 2, "n": len(a)}
    k = float(cohen_kappa_score(a, b))
    rng = np.random.default_rng(seed)
    idx = np.arange(len(a))
    boots = []
    for _ in range(n_boot):
        s = rng.choice(idx, size=len(idx), replace=True)
        aa = [a[i] for i in s]
        bb = [b[i] for i in s]
        if len(set(aa) | set(bb)) > 1:
            boots.append(cohen_kappa_score(aa, bb))
    ic = ([float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
          if boots else [float("nan")] * 2)
    return {"kappa": k, "ic95": ic, "n": len(a), "n_boot": len(boots)}


# ---------------------------------------------------------------------------
# 10. PERSISTÊNCIA COM PROVENIÊNCIA
# ---------------------------------------------------------------------------

def hash_corpus(registros: Iterable[dict]) -> str:
    """SHA-256 dos ids + CONTEÚDO do texto. Vai no metadados de tudo que é salvo."""
    #: Ordena por id e inclui as VARIÁVEIS DE ANÁLISE, com separador explícito.
    #: A versão anterior era sensível à ordem dos registros (corpora idênticos
    #: davam hashes diferentes), ambígua na concatenação (id="a"+texto="b"
    #: colidia com id="ab"+texto="") e — o pior — IGNORAVA o desfecho: dois
    #: corpora com rótulos opostos tinham o mesmo hash, de modo que o hash não
    #: certificava nada do que a análise produziu.
    linhas = sorted(
        "\x1f".join([
            str(r.get("id", "")),
            str(r.get("numero_processo", "")),
            str(r.get("desfecho", "")),
            str((r.get("pertinencia") or {}).get("camada", "")),
            hashlib.sha256(
                (r.get("texto") or r.get("texto_limpo") or "").encode()
            ).hexdigest(),
        ])
        for r in registros
    )
    h = hashlib.sha256()
    for linha in linhas:
        h.update(linha.encode())
        h.update(b"\x1e")
    return h.hexdigest()[:16]


def hash_texto(texto: str, n_chars: int = 6000) -> str:
    """
    Hash do conteúdo normalizado, para detectar duplicata exata.

    Normaliza antes de hashear porque duas versões do mesmo acórdão podem
    divergir em espaçamento e acentuação sem serem documentos diferentes.
    """
    t = re.sub(r"\s+", " ", normalizar(texto or ""))
    # Inclui o comprimento total: sem ele, dois textos que só divergem DEPOIS do
    # corte tinham o mesmo hash, e a "duplicata exata" era inexata.
    return hashlib.sha256(
        f"{len(t)}\x1f{t[:n_chars]}".encode()).hexdigest()[:20]


def salvar_corpus(caminho: Path, registros: list[dict], **metadados: Any) -> Path:
    """
    Grava corpus com bloco de metadados obrigatório.

    Nenhum número do TCC deve poder ser rastreado a um arquivo sem proveniência.
    A etapa de filtragem anterior — a mais sensível metodologicamente — gravava
    `{"acordaos": [...]}` puro e mandava o relatório só para o stdout.
    """
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadados": {
            "gerado_em": datetime.now().isoformat(timespec="seconds"),
            "script": Path(sys.argv[0]).name or "interativo",
            "n_registros": len(registros),
            "hash_corpus": hash_corpus(registros),
            "seed": SEED,
            **metadados,
        },
        "acordaos": registros,
    }
    caminho.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return caminho


def carregar_corpus(caminho: Path, camadas: Sequence[str] | None = None) -> tuple[list[dict], dict]:
    """
    Carrega corpus e devolve (registros, metadados).

    `camadas` filtra por pertinência (ex.: ("nucleo",)). Falha explicitamente se
    o arquivo não existir, em vez de devolver lista vazia e produzir métricas
    zeradas que parecem resultado científico.
    """
    caminho = Path(caminho)
    if not caminho.exists():
        raise FileNotFoundError(
            f"Corpus não encontrado: {caminho}\n"
            f"Rode a etapa anterior do pipeline antes desta."
        )
    try:
        dados = json.loads(caminho.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Corpus corrompido em {caminho}: {e}") from e
    if isinstance(dados, list):
        regs, meta = dados, {"aviso": "arquivo sem bloco de metadados (formato legado)"}
    elif isinstance(dados, dict):
        if "acordaos" not in dados:
            raise RuntimeError(
                f"{caminho} não tem a chave 'acordaos'. Arquivo presente mas "
                f"inválido produz métricas zeradas que parecem resultado "
                f"científico — a mesma razão pela qual a ausência do arquivo "
                f"falha explicitamente.")
        regs = dados.get("acordaos") or []
        meta = dados.get("metadados", {})
    else:
        raise RuntimeError(f"{caminho} tem estrutura inesperada: {type(dados)}")
    if not regs:
        raise RuntimeError(f"{caminho} não contém nenhum acórdão.")
    # `camadas=()` é falsy e silenciosamente NÃO filtrava — armadilha de API.
    if camadas is not None:
        regs = [r for r in regs
                if (r.get("pertinencia") or {}).get("camada") in set(camadas)]
    return regs, meta


def salvar_json(caminho: Path, obj: Any) -> Path:
    """json.dump com encoding explícito. Em Windows/cp1252, ensure_ascii=False
    sem encoding levanta UnicodeEncodeError — bug real do 08_quali_quanti.py."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str),
                       encoding="utf-8")
    return caminho


def salvar_csv(caminho: Path, df) -> Path:
    """CSV em utf-8-sig com separador ';' — convenção única do projeto (Excel BR)."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(caminho, index=False, sep=";", encoding="utf-8-sig")
    return caminho


# ---------------------------------------------------------------------------
# 11. CITAÇÃO DE ACÓRDÃO — formato ABNT para o dossiê argumentativo
# ---------------------------------------------------------------------------

def _nome_proprio(nome: str) -> str:
    """Title case que preserva partículas em minúsculas. `.title()` produzia
    "Paulo De Tarso Pires Nogueira", que é erro de citação."""
    tokens = (nome or "").split()
    saida = []
    for i, tok in enumerate(tokens):
        baixo = tok.lower()
        saida.append(baixo if i and baixo in {"de", "da", "do", "das", "dos", "e"}
                     else tok.capitalize())
    return " ".join(saida)


def citar_acordao(reg: dict, com_colegiado: bool = True) -> str:
    """
    Monta a citação do acórdão no formato usável em peça e em TCC.

    Sempre inclui QUEM JULGOU: relator, órgão e votação. O RAG anterior exibia
    número e relator, mas escondia data, comarca e órgão — que estavam no índice
    e não eram mostrados.
    """
    col = reg.get("colegiado")
    col = col if isinstance(col, dict) else {}
    chave_trib = tribunal_de(reg)
    trib = TRIBUNAIS.get(chave_trib, {
        "sigla": (reg.get("tribunal") or "TRIBUNAL").upper(),
        "tratamento": "Des.",
    })
    partes = [
        trib["sigla"],
        reg.get("classe") or "Acórdão",
        f"n. {reg.get('numero_processo', 's/n')}",
    ]
    orgao = reg.get("orgao_julgador") or col.get("orgao_acordam") or ""
    if orgao:
        partes.append(orgao)
    rel = reg.get("relator_canonico") or reg.get("relator") or ""
    if rel:
        # Desembargador no TJ, Ministro no STJ. Citar "Des." um ministro do STJ
        # numa peça é erro que a parte contrária usa.
        partes.append(f"Rel. {trib['tratamento']} {_nome_proprio(rel)}")
    if reg.get("data_julgamento"):
        partes.append(f"j. {reg['data_julgamento']}")
    if reg.get("comarca"):
        partes.append(f"Comarca de {reg['comarca']}")
    cit = ", ".join(partes) + "."
    if com_colegiado and col.get("votacao"):
        detalhe = {"unanimidade": "Decisão unânime",
                   "maioria": "Decisão por maioria",
                   "voto_vencido": "Decisão com voto vencido"}.get(col["votacao"], "")
        if detalhe:
            cit += f" {detalhe}."
        if col.get("presidente"):
            # Forma sem artigo e sem tratamento flexionado: o corpus tem
            # presidentes de ambos os gêneros e "o Des. Cleide Alves de Aguiar"
            # é erro de concordância numa citação que vai para a peça. Inferir
            # gênero pelo nome seria adivinhação; a forma neutra é correta em
            # todos os casos.
            cit += f" Presidência: {_nome_proprio(col['presidente'])}."
    return cit


# ---------------------------------------------------------------------------
# 12. TRIBUNAIS — TJCE e STJ têm vocabulário e formato de citação diferentes
# ---------------------------------------------------------------------------

TRIBUNAIS: dict[str, dict[str, str]] = {
    "desconhecido": {
        "nome": "tribunal não identificado", "sigla": "TRIBUNAL",
        "grau": "", "tratamento": "Rel.", "orgao_termo": "Órgão",
        "segmento_cnj": "", "papel": "não classificado",
    },
    "outro_tj": {
        "nome": "outro Tribunal de Justiça estadual", "sigla": "TJ",
        "grau": "2º grau estadual", "tratamento": "Des.",
        "orgao_termo": "Câmara", "segmento_cnj": "", "papel": "aplicação estadual",
    },
    "tjce": {
        "nome": "Tribunal de Justiça do Estado do Ceará",
        "sigla": "TJCE",
        "grau": "2º grau estadual",
        "tratamento": "Des.",
        "orgao_termo": "Câmara",
        "segmento_cnj": "8.06",
        "papel": ("aplica as teses federais ao caso concreto; é onde a prova da "
                  "quebra da affectio é valorada"),
    },
    "stj": {
        "nome": "Superior Tribunal de Justiça",
        "sigla": "STJ",
        "grau": "corte superior",
        "tratamento": "Min.",
        "orgao_termo": "Turma",
        "segmento_cnj": "3.00",
        "papel": ("fixa a tese sobre critério de apuração de haveres — é a fonte "
                  "da controvérsia entre balanço de determinação e fluxo de caixa "
                  "descontado"),
    },
}


def tribunal_de(reg: dict) -> str:
    """
    Inferido do campo explícito ou do segmento J.TR do número CNJ.

    Devolve "desconhecido" quando não dá para inferir. O default "tjce" da versão
    anterior fazia um precedente de OUTRO tribunal ser citado como TJCE, com
    tratamento "Des." — a mesma classe de erro que a distinção STJ/TJCE existe
    para evitar.
    """
    t = (reg.get("tribunal") or "").lower().strip()
    if t in TRIBUNAIS:
        return t
    num = reg.get("numero_processo", "") or ""
    if ".3.00." in num or re.match(r"^(?:A?R?E?Sp|AgInt|AgRg|EDcl|EREsp|HC|RHC)\b",
                                   num, re.I):
        return "stj"
    if ".8.06." in num:
        return "tjce"
    if re.search(r"\.8\.\d{2}\.", num):
        return "outro_tj"
    # SEMPRE uma chave existente em TRIBUNAIS: devolver o campo cru fazia
    # `J.TRIBUNAIS[J.tribunal_de(reg)]` levantar KeyError na etapa de teses.
    return t if t in TRIBUNAIS else "desconhecido"


# ---------------------------------------------------------------------------
# 13. CRITÉRIO DE APURAÇÃO DE HAVERES — o eixo doutrinário do capítulo 3.1
# ---------------------------------------------------------------------------

#: A controvérsia central: o art. 606 do CPC manda apurar por balanço de
#: determinação, mas parte da jurisprudência admite fluxo de caixa descontado
#: quando o contrato social o prevê ou quando aquele critério não reflete o valor
#: real. Classificar isso por acórdão é o que permite medir a controvérsia em vez
#: de apenas afirmá-la.
CRITERIOS_HAVERES = {
    "balanco_determinacao": (
        r"balan[çc]o\s+(?:especial\s+)?de\s+determina[çc][ãa]o|"
        r"art(?:igo)?s?\.?\s*606\b|"
        r"avalia[çc][ãa]o\s+d[eo]\s+(?:ativo|patrim[ôo]nio)\s+a\s+(?:pre[çc]o|valor)\s+de\s+(?:mercado|sa[íi]da)"
    ),
    "fluxo_caixa_descontado": (
        r"fluxo\s+de\s+caixa\s+descontado|\bFCD\b|"
        r"discounted\s+cash\s+flow|valor\s+econ[ôo]mico\s+d[ae]\s+empresa|"
        r"rentabilidade\s+futura|goodwill"
    ),
    "valor_patrimonial_contabil": (
        r"valor\s+patrimonial\s+cont[áa]bil|balan[çc]o\s+patrimonial\s+ordin[áa]rio|"
        r"[úu]ltimo\s+balan[çc]o\s+aprovado|crit[ée]rio\s+contab[íi]l"
    ),
    "criterio_contratual": (
        r"crit[ée]rio\s+(?:previsto|estabelecido|pactuado)\s+no\s+contrato\s+social|"
        r"cl[áa]usula\s+(?:contratual\s+)?de\s+apura[çc][ãa]o|"
        r"preval[êe]ncia\s+d[ao]\s+(?:conven[çc][ãa]o|contrato)"
    ),
    "fundo_de_comercio": (
        r"fundo\s+de\s+com[ée]rcio|aviamento|intang[íi]ve(?:l|is)\s+n[ãa]o\s+contabiliz"
    ),
    "remetido_a_liquidacao": (
        r"remet\w+\s+[àa]\s+(?:fase\s+de\s+)?liquida[çc][ãa]o|"
        r"apura[çc][ãa]o\s+em\s+liquida[çc][ãa]o\s+de\s+senten[çc]a|"
        r"per[íi]cia\s+cont[áa]bil\s+a\s+ser\s+realizada"
    ),
    "data_base": (
        r"data[\s-]base\s+d[ae]\s+(?:apura[çc][ãa]o|resolu[çc][ãa]o)|"
        r"art(?:igo)?s?\.?\s*605\b|data\s+d[ao]\s+(?:notifica[çc][ãa]o|tr[âa]nsito)"
    ),
}
_RX_HAVERES = {k: re.compile(v, re.I) for k, v in CRITERIOS_HAVERES.items()}


def classificar_criterio_haveres(texto: str) -> list[str]:
    """Critérios de apuração de haveres discutidos no acórdão (multirrótulo)."""
    return [k for k, rx in _RX_HAVERES.items() if rx.search(texto or "")]


#: Deveres do sócio cuja violação configura a justa causa do art. 1.085 do CC.
#: É a grade fática que a etapa 1 da matriz precisa preencher.
#: Deveres do sócio cuja violação configura justa causa (art. 1.085 do CC).
#: É a grade fática que a etapa 1 da matriz precisa preencher.
#:
#: OS PADRÕES COBREM FORMA NOMINAL E VERBAL. A versão anterior era escrita só em
#: substantivo — a linguagem da EMENTA — enquanto petição, relato de fatos e
#: depoimento usam verbo no pretérito. Medido: "recusou-se a prestar contas",
#: "não prestou contas", "desviou valores", "abandonou a sociedade", "sonegou
#: informações", "obstou o acesso" e "majorou o pro labore" davam TODOS lista
#: vazia. Como estes falsos negativos vão direto para a peça, o viés era o mais
#: caro do módulo.
DEVERES_SOCIETARIOS = {
    "dever_lealdade":
        r"dever\s+de\s+lealdade|conflito\s+de\s+interesse|"
        r"concorr[êe]ncia\s+desleal|desvi\w*\s+d[eao]\s+clientela|"
        r"aproveita\w*\s+de\s+oportunidade|"
        r"(?:violou|violar|violad\w+|descumpriu|quebrou)\s+(?:o\s+)?dever",
    "gestao_temeraria":
        r"gest[ãa]o\s+temer[áa]ria|administra[çc][ãa]o\s+ruinosa|"
        r"ato\s+de\s+gest[ãa]o\s+lesiv|m[áa]\s+gest[ãa]o|"
        r"(?:geriu|administrou|conduziu)\s+\w*\s*(?:de\s+forma\s+)?"
        r"(?:temer[áa]ri|ruinos|lesiv)",
    "desvio_de_recursos":
        r"desvi\w*\s+de\s+(?:recursos|valores|verbas|dinheiro|numer[áa]rio)|"
        r"(?:desviou|desviar|desviad\w+|apropriou|apropriar|subtraiu)\b|"
        r"apropria[çc][ãa]o\s+ind[ée]bita|confus[ãa]o\s+patrimonial|"
        r"retirad\w*\s+n[ãa]o\s+autorizad|"
        r"pro\s*labore\s+(?:excessivo|indevido|majorad|desproporcion|"
        r"unilateral|sem\s+delibera)|"
        r"(?:majora\w*|majorou|aument\w*|aumentou|fix\w*|fixou|elev\w*|elevou)"
        r"\s+(?:o\s+|seu\s+)?pro\s*labore|"
        r"pro\s*labore\b[^.;]{0,60}?(?:majorad|majorou|aumentad|aumentou|"
        r"elevad|elevou|fixad|fixou|reajustad|reajustou)|"
        r"despesas?\s+(?:pessoa(?:l|is)|particular\w*)\s+(?:pag|custead)|"
        r"us(?:o|ou|ar)\s+(?:de\s+)?(?:bens|recursos)\s+d[ae]\s+"
        r"(?:sociedade|empresa)\s+(?:em|para)\s+(?:proveito|benef[íi]cio)",
    "descumprimento_integralizacao":
        r"integraliza[çc][ãa]o|integraliz(?:ou|ar|ado)|s[óo]cio\s+remisso|"
        r"mora\s+n[ao]\s+aporte|art(?:igo)?s?\.?\s*1\.?004",
    "obstrucao_informacao":
        r"recus\w*(?:-se)?\s*(?:de|em|a|ao|à)?\s*(?:exibi[çc][ãa]o|prestar\s+contas|"
        r"acesso|fornecer|apresentar|entregar|exibir)|"
        r"(?:recusou|recusa|recusar|negou|nega|negar|obstou|obstar|obsta|"
        r"impediu|impedir|sonegou|sonegar|omitiu)"
        r"[^.;]{0,25}?(?:acesso|exibi[çc][ãa]o|livros|documentos|contas|"
        r"informa[çc]|balan[çc]o)|"
        r"n[ãa]o\s+(?:prest\w+|apresent\w+|fornec\w+|exib\w+|"
        r"disponibiliz\w+)\s+(?:as\s+|os\s+)?(?:contas|livros|documentos|"
        r"informa[çc][õo]es|balan[çc]os?)|"
        r"art(?:igo)?s?\.?\s*1\.?021|direito\s+de\s+fiscaliza[çc][ãa]o|"
        r"sonega[çc][ãa]o\s+de\s+(?:informa|documento)|"
        r"presta[çc][ãa]o\s+de\s+contas\s+(?:negad|recusad|omitid)",
    "abandono":
        r"abandon\w+\s+(?:d?[ae]\s+)?(?:sociedade|empresa|gest[ãa]o|"
        r"atividade)|abandonou|inatividade\s+d[eo]\s+s[óo]cio|"
        r"aus[êe]ncia\s+injustificada|deix\w+\s+de\s+(?:comparecer|participar)",
    "quebra_confianca":
        r"quebra\s+d[ae]\s+(?:confian[çc]a|affectio)|affectio\s+societatis\s+"
        r"(?:rompid|quebrad|abalad)|rompi\w*\s+d[ao]\s+(?:confian|v[íi]nculo)|"
        r"anima[çc][ãa]o\s+societ[áa]ria|inviabilidade\s+d[ae]\s+conviv|"
        r"perd\w+\s+d[ae]\s+confian",
    "deadlock":
        r"impasse\s+(?:societ[áa]rio|deliberativo)|deadlock|"
        r"paralisia\s+(?:d[eo]s\s+[óo]rg[ãa]os|decis[óo]ria|d[ae]\s+administra)|"
        r"empate\s+(?:nas\s+)?delibera[çc]|"
        r"(?:n[ãa]o\s+houve|sem)\s+consenso\s+[^.;]{0,30}delibera",
    "violacao_acordo_socios":
        r"acordo\s+d[eo]\s+(?:s[óo]cios|cotistas|acionistas)|"
        r"(?:viola[çc][ãa]o|violou|violar|descumpri\w+|descumprimento)"
        r"[^.;]{0,30}?(?:acordo|cl[áa]usula)|"
        r"cl[áa]usula\s+de\s+(?:n[ãa]o[\s-]concorr[êe]ncia|lock[\s-]?up|"
        r"tag[\s-]?along|drag[\s-]?along|prefer[êe]ncia)",
}
_RX_DEVERES = {k: re.compile(v, re.I) for k, v in DEVERES_SOCIETARIOS.items()}


def classificar_deveres_violados(texto: str) -> list[str]:
    """Deveres societários cuja violação o texto alega ou reconhece."""
    return [k for k, rx in _RX_DEVERES.items() if rx.search(texto or "")]


# ---------------------------------------------------------------------------
# 14. TOULMIN — o método central da argumentação
# ---------------------------------------------------------------------------

#: MODELO ARGUMENTATIVO DE TOULMIN, seis elementos. É o método central do
#: trabalho, e a escolha sobre o FIRAC tem uma razão específica no contencioso
#: societário: o FIRAC descreve como a decisão FOI estruturada; Toulmin descreve
#: como o argumento SE SUSTENTA — e tem dois elementos que o FIRAC não isola.
#:
#: O primeiro é a REFUTAÇÃO. Uma peça que não antecipa a defesa provável não
#: cumpre o art. 489, §1º, IV do CPC quando a defesa já está nos autos, e perde
#: a chance de fazer o distinguish antes de o réu invocar o precedente contrário.
#:
#: O segundo é o QUALIFICADOR, e é onde este projeto tem contribuição própria —
#: ver `calibrar_qualificador`.
CAMPOS_TOULMIN = {
    "alegacao": "a conclusão pretendida (claim) — o que se pede que seja reconhecido",
    "dados": "os fatos e provas que servem de base (data/grounds)",
    "garantia": "a regra que autoriza passar dos dados à alegação (warrant)",
    "respaldo": "a autoridade que valida a garantia — lei, súmula ou precedente (backing)",
    "qualificador": "o grau de força com que a alegação é sustentada (qualifier)",
    "refutacao": "a exceção ou defesa que limita a alegação (rebuttal)",
}

#: Ordem canônica de exposição na peça. Não é a ordem lógica de Toulmin (que
#: parte dos dados), e sim a ordem retórica forense: fato, direito, precedente,
#: enfrentamento da defesa, pedido.
#: Ordem retórica forense de exposição. Consumida por 03_peca.py.
ORDEM_PECA = ["dados", "garantia", "respaldo", "refutacao", "qualificador", "alegacao"]

#: FIRAC permanece como camada ESTRUTURAL, não argumentativa. Serve para uma
#: coisa que Toulmin não faz: descrever a anatomia do acórdão (relatório,
#: fundamentação, dispositivo) para segmentação e para localizar a ratio. Não é
#: mais o método do capítulo 2.
CAMPOS_FIRAC = {
    "facts": "os fatos que o tribunal considerou provados",
    "issue": "a questão jurídica controvertida",
    "rule": "a regra jurídica aplicada",
    "analysis": "a aplicação da regra aos fatos",
    "conclusion": "a conclusão a que a aplicação conduziu",
}


def toulmin_vazio() -> dict[str, str]:
    return {k: "" for k in CAMPOS_TOULMIN}


# --- 14.1 O papel do acórdão: garantia autônoma ou respaldo? ----------------

#: Matérias em que a jurisprudência opera como GARANTIA AUTÔNOMA, não como mero
#: respaldo da lei. O critério é simples: a lei sozinha não decide a questão.
#:
#: O art. 606 do CPC manda apurar por balanço de determinação, mas não diz o que
#: fazer quando esse critério não reflete o valor real, nem resolve a disputa com
#: o fluxo de caixa descontado. Quem resolve é o STJ. Ali o acórdão não apoia a
#: garantia — ele É a garantia. Forçá-lo sempre para o campo `respaldo`
#: descreveria mal a estrutura do argumento.
MATERIAS_GARANTIA_AUTONOMA = {
    "criterio_apuracao_haveres": (
        r"crit[ée]rio\s+de\s+apura[çc][ãa]o|fluxo\s+de\s+caixa\s+descontado|"
        r"balan[çc]o\s+de\s+determina[çc][ãa]o|valor\s+econ[ôo]mico\s+d[ae]\s+empresa"),
    "fundo_de_comercio_nos_haveres": (
        r"fundo\s+de\s+com[ée]rcio|aviamento|intang[íi]vel\s+n[ãa]o\s+contabiliz"),
    "data_base_da_resolucao": (
        # Alinhado com CRITERIOS_HAVERES["data_base"]: exigir o complemento evita
        # que qualquer "data-base" solta (salarial, contratual) vire tese
        # societária. Duas definições divergentes do mesmo conceito dentro da
        # fonte única de verdade seria contradição.
        r"data[\s-]base\s+d[ae]\s+(?:apura[çc][ãa]o|resolu[çc][ãa]o|dissolu)|"
        r"art(?:igo)?s?\.?\s*605\b"),
    "affectio_como_fundamento_autonomo": (
        r"quebra\s+d[ao]\s+affectio\s+societatis\s+(?:como|enquanto)|"
        r"insuficiente\s+a\s+(?:mera\s+)?quebra\s+d[ao]\s+affectio"),
    "exclusao_extrajudicial_requisitos": (
        r"exclus[ãa]o\s+extrajudicial|art(?:igo)?s?\.?\s*1\.?085.{0,80}"
        r"(?:requisit|procedim|defesa)"),
    "legitimidade_e_procedimento": (
        r"legitimidade\s+(?:ativa|passiva).{0,60}(?:sociedade|s[óo]cio)|"
        r"litiscons[óo]rcio\s+necess[áa]rio"),
}
_RX_GARANTIA_AUTONOMA = {k: re.compile(v, re.I)
                         for k, v in MATERIAS_GARANTIA_AUTONOMA.items()}


def classificar_papel_do_acordao(texto: str, garantia_legal: str = "") -> dict:
    """
    Decide se o acórdão funciona como GARANTIA autônoma ou como RESPALDO.

    Devolve {papel, materias, justificativa}. `papel` ∈
    {"garantia_autonoma", "respaldo", "ambos"}.

    Achado que isso viabiliza e que o trabalho não teria de outro modo: medir em
    QUE matérias societárias a jurisprudência opera como garantia autônoma e em
    quais apenas respalda o texto legal. É uma afirmação sobre a estrutura da
    argumentação, não sobre volume de casos.
    """
    if not (texto or "").strip():
        return {"papel": "indeterminado", "materias": [],
                "justificativa": ("Texto ausente: não é possível classificar o "
                                  "papel do acórdão. NÃO conte como 'respaldo' — "
                                  "toda falha de extração entraria no numerador e "
                                  "enviesaria a medida numa direção conhecida.")}
    materias = [k for k, rx in _RX_GARANTIA_AUTONOMA.items() if rx.search(texto or "")]
    tem_regra_legal = bool(re.search(
        r"art(?:igo)?s?\.?\s*(?:1\.?0(?:28|29|30|31|33|85|86)|59[0-9]|60[0-9])",
        (texto or "") + " " + (garantia_legal or ""), re.I))
    if materias and tem_regra_legal:
        papel, just = "ambos", ("A decisão invoca dispositivo legal E fixa critério "
                                "que o dispositivo não resolve.")
    elif materias:
        papel, just = "garantia_autonoma", ("A questão decidida não é resolvida pelo "
                                            "texto legal; a tese jurisprudencial é a "
                                            "própria garantia do argumento.")
    else:
        papel, just = "respaldo", ("A decisão aplica regra legal identificável; opera "
                                   "como autoridade que valida a garantia.")
    return {"papel": papel, "materias": materias, "justificativa": just}


# --- 14.2 O QUALIFICADOR CALIBRADO ------------------------------------------

#: ESCALA DE MODALIZAÇÃO CALIBRADA PELA EVIDÊNCIA EMPÍRICA.
#:
#: Este é o ponto em que a jurimetria e a teoria da argumentação deixam de ser
#: dois trabalhos grampeados e passam a ser um. Toulmin identifica o qualificador
#: como elemento necessário do argumento, mas não oferece critério para escolhê-lo
#: — a literatura fica em "presumably", "certainly", "probably". Na prática
#: forense o modalizador é escolhido por hábito retórico: escreve-se
#: "inequivocamente" independentemente de a tese ganhar em 80% ou em 25% dos
#: casos semelhantes.
#:
#: Aqui o modalizador é DERIVADO da taxa de acolhimento dos precedentes
#: semelhantes, com intervalo de confiança. O limite inferior do IC é o que
#: governa: afirmar força exige que o pior cenário compatível com os dados ainda
#: sustente a afirmação.
#:
#: As faixas são CONVENÇÃO DECLARADA, não achado empírico. Precisam constar do
#: texto do TCC como escolha metodológica justificada, e são parametrizáveis.
ESCALA_QUALIFICADOR = [
    # (nome, limite_inferior_do_IC_minimo, expressões modais admitidas)
    ("imperativo", 0.85, [
        "impõe-se", "é imperativo", "não comporta solução diversa",
        "impõe-se necessariamente"]),
    ("forte", 0.70, [
        "é de rigor", "deve ser", "impõe-se, à luz dos precedentes",
        "a jurisprudência é firme no sentido de que"]),
    ("provavel", 0.55, [
        "há sólido fundamento para", "a jurisprudência majoritária admite",
        "deve prevalecer o entendimento de que"]),
    ("controvertido", 0.0, [
        "há fundamento para", "sustenta-se, com apoio em precedentes, que",
        "a matéria é controvertida, e há precedentes no sentido de que"]),
]

#: Faixa para tese contra-majoritária: o IC fica inteiramente abaixo de 50%.
#: Não é proibição de sustentar — é obrigação de sustentar declarando o ônus.
QUALIFICADOR_MINORITARIO = (
    "minoritario",
    ["embora a orientação dominante seja em sentido contrário, sustenta-se que",
     "pleiteia-se, com fundamento em precedentes minoritários, que",
     "a tese, ainda que não majoritária, encontra apoio em"])

QUALIFICADOR_SEM_BASE = (
    "sem_base_empirica",
    ["pleiteia-se que", "requer-se o reconhecimento de que"])


def calibrar_qualificador(
    k: int, n: int, taxa_base: float | None = None,
    n_minimo: int = 5, conf: float = 0.95,
) -> dict:
    """
    Deriva o qualificador de Toulmin da evidência empírica.

    `k` de `n` precedentes semelhantes acolheram a tese. `taxa_base` é a taxa de
    acolhimento do corpus inteiro, para dizer se o resultado está acima ou abaixo
    do esperado — 60% num corpus que acolhe 55% não é força, é média.

    Governa o LIMITE INFERIOR do IC de Wilson, não a taxa pontual: afirmar
    "imperativo" com 3 de 3 casos seria absurdo, porque o IC inferior de 3/3 é
    0,44. Essa é a diferença entre modalizar com dado e modalizar com anedota.

    Devolve, entre outras chaves, `alerta_overclaim` — a mensagem que o checklist
    de revisão humana usa quando a minuta afirma mais do que os dados sustentam.
    """
    # VALIDAÇÃO DE ENTRADA. Sem ela, um off-by-one no chamador produzia
    # "Taxa de acolhimento de 200% em 5 precedentes" — texto plausível indo para
    # a peça, porque ic_wilson devolve nan e nan degrada para [0%; 100%].
    try:
        k, n = int(k), int(n)
    except (TypeError, ValueError) as e:
        raise ValueError(f"calibrar_qualificador: k e n devem ser inteiros ({e})")
    if n < 0 or k < 0 or k > n:
        raise ValueError(
            f"calibrar_qualificador: contagem inválida (k={k}, n={n}). "
            f"Exige 0 <= k <= n. Verifique a contagem no chamador — este erro "
            f"existe para não produzir modalização a partir de número impossível."
        )

    if n < n_minimo:
        return {
            "faixa": QUALIFICADOR_SEM_BASE[0],
            "expressoes_admitidas": list(QUALIFICADOR_SEM_BASE[1]),
            "expressoes_vedadas": [e for _, _, exprs in ESCALA_QUALIFICADOR
                                   for e in exprs],
            "n": n, "k": k, "taxa": (k / n) if n else None,
            "ic95": None, "taxa_base": taxa_base,
            "justificativa": (
                f"Apenas {n} precedente(s) semelhante(s) com mérito julgado "
                f"(mínimo {n_minimo}). Não há base empírica para modalizar a "
                f"alegação; use forma neutra de pedido."),
            "alerta_overclaim": (
                "Qualquer advérbio de certeza nesta minuta é infundado: a base "
                "empírica é insuficiente."),
        }

    lo, hi = ic_wilson(k, n, conf)
    taxa = k / n

    if hi < 0.5:
        faixa = QUALIFICADOR_MINORITARIO[0]
        # Admite a própria linguagem de ônus MAIS a faixa "controvertido": dizer
        # "há fundamento para" numa tese minoritária subestima o ônus, mas não é
        # afirmação de certeza. O que se veda é a certeza, não a sobriedade.
        expressoes = list(QUALIFICADOR_MINORITARIO[1]) + list(ESCALA_QUALIFICADOR[-1][2])
        just = (f"O intervalo de confiança [{lo:.0%}; {hi:.0%}] fica inteiramente "
                f"abaixo de 50%: entre precedentes semelhantes, a tese é "
                f"minoritária. Sustentável, mas o ônus argumentativo é maior e a "
                f"peça deve reconhecê-lo.")
        alerta = ("A tese é CONTRA-MAJORITÁRIA nos precedentes semelhantes. "
                  "Afirmá-la como imperativa ou inequívoca é incorreto e "
                  "vulnerável em contestação.")
    else:
        faixa, expressoes, just, alerta = None, None, "", None
        for nome, minimo, exprs in ESCALA_QUALIFICADOR:
            if lo >= minimo:
                faixa, expressoes = nome, list(exprs)
                just = (f"Taxa de acolhimento de {taxa:.0%} em {n} precedentes "
                        f"semelhantes, IC 95% [{lo:.0%}; {hi:.0%}]. O limite "
                        f"inferior ({lo:.0%}) sustenta a faixa '{nome}'.")
                break
        if faixa is None:
            faixa, expressoes = ESCALA_QUALIFICADOR[-1][0], list(ESCALA_QUALIFICADOR[-1][2])
            just = f"IC 95% [{lo:.0%}; {hi:.0%}] cruza 50%: matéria controvertida."

    # VEDADAS = as faixas ESTRITAMENTE ACIMA da calibrada. Para `minoritario`,
    # que não está na escala, veda-se tudo menos a faixa mais baixa.
    if faixa == QUALIFICADOR_MINORITARIO[0]:
        vedadas = [e for nome, _, exprs in ESCALA_QUALIFICADOR
                   if nome != ESCALA_QUALIFICADOR[-1][0] for e in exprs]
    else:
        vedadas = []
        for nome, _minimo, exprs in ESCALA_QUALIFICADOR:
            if nome == faixa:
                break
            vedadas.extend(exprs)

    saida = {
        "faixa": faixa,
        "expressoes_admitidas": expressoes,
        "expressoes_vedadas": vedadas,
        "n": n, "k": k, "taxa": round(taxa, 4),
        "ic95": [round(lo, 4), round(hi, 4)],
        "taxa_base": taxa_base,
        "justificativa": just,
        "alerta_overclaim": alerta,
    }
    if taxa_base is not None:
        saida["razao_sobre_base"] = round(taxa / taxa_base, 3) if taxa_base else None
        if lo > taxa_base:
            saida["comparacao_com_base"] = (
                f"Acima da taxa geral do corpus ({taxa_base:.0%}), com o "
                f"intervalo inteiramente acima dela.")
        elif hi < taxa_base:
            saida["comparacao_com_base"] = (
                f"Abaixo da taxa geral do corpus ({taxa_base:.0%}): a tese vai "
                f"pior que a média, e a peça não deve sugerir o contrário.")
        else:
            saida["comparacao_com_base"] = (
                f"Compatível com a taxa geral do corpus ({taxa_base:.0%}): não há "
                f"evidência de que esta tese seja mais forte que a média.")
    return saida


#: Advérbios e locuções de certeza que costumam aparecer em peça e que só se
#: justificam nas faixas altas. Usados para AUDITAR a minuta gerada.
_RX_MODAL_FORTE = re.compile(
    r"\b(?:inequivocamente|incontestavelmente|indubitavelmente|inquestionavelmente|"
    r"induvidosamente|certamente|obviamente|evidentemente|manifestamente|"
    r"imperativ\w+|imp[õo]e-se|inafast[áa]vel|irrefut[áa]vel|indiscut[íi]vel|"
    r"n[ãa]o\s+comporta\s+d[úu]vida|sem\s+sombra\s+de\s+d[úu]vida)\b", re.I)


def auditar_qualificador(texto: str, calibracao: dict | None) -> dict:
    """
    Confere se a minuta modaliza além do que os dados sustentam.

    Fecha o ciclo: o pipeline calibra, o modelo redige, e aqui se verifica se
    obedeceu. Sem esta conferência, a calibração é decoração de prompt.

    Verifica DUAS coisas, e a segunda faltava: (i) advérbios e locuções de
    certeza, por regex; (ii) as EXPRESSÕES LITERALMENTE VEDADAS que a calibração
    produziu. Sem (ii), 6 de 7 expressões proibidas passavam — inclusive "não
    comporta solução diversa", que é linguagem da faixa `imperativo`. A malha de
    contenção tinha um único fio.
    """
    calibracao = calibracao or {}
    t = texto or ""
    tnorm = re.sub(r"\s+", " ", normalizar(t))
    faixa = str(calibracao.get("faixa", "") or "")

    fortes = sorted({m.group(0).lower() for m in _RX_MODAL_FORTE.finditer(t)})
    faixa_permite_certeza = faixa in ("imperativo", "forte")

    vedadas_encontradas = []
    for expr in (calibracao.get("expressoes_vedadas") or []):
        alvo = re.sub(r"\s+", " ", normalizar(str(expr))).strip()
        if not alvo:
            continue
        if alvo in tnorm:
            vedadas_encontradas.append(str(expr))
            continue
        # NÚCLEO da expressão vedada. "a jurisprudência é firme no sentido de que"
        # não casava contra a minuta que escreve só "a jurisprudência é firme" —
        # e essa é a forma que o modelo produz. Compara os primeiros 4 tokens
        # significativos, que é o que carrega a força modal.
        tokens = [x for x in alvo.split() if len(x) > 1]
        if len(tokens) >= 4 and " ".join(tokens[:4]) in tnorm:
            vedadas_encontradas.append(str(expr))

    overclaim = bool(vedadas_encontradas) or (bool(fortes) and not faixa_permite_certeza)
    admitidas = [str(x) for x in (calibracao.get("expressoes_admitidas") or [])]

    partes = []
    if fortes and not faixa_permite_certeza:
        partes.append(f"expressão(ões) de certeza: {', '.join(fortes[:6])}")
    if vedadas_encontradas:
        partes.append(f"expressão(ões) explicitamente vedada(s): "
                      f"{', '.join(vedadas_encontradas[:4])}")

    return {
        "modalizadores_fortes_encontrados": fortes,
        "expressoes_vedadas_encontradas": vedadas_encontradas,
        "faixa_calibrada": faixa or "(não calibrada)",
        "compativel": not overclaim,
        "overclaim": overclaim,
        "mensagem": (
            f"A minuta usa {'; '.join(partes)}, mas a evidência empírica sustenta "
            f"apenas a faixa '{faixa or 'não calibrada'}'."
            + (f" Substitua por: {'; '.join(admitidas[:3])}." if admitidas else "")
        ) if overclaim else "",
    }


# --- 14.3 Cotejo analítico sobre os elementos de Toulmin --------------------

def cotejo_toulmin(toulmin_acordao: dict, toulmin_caso: dict) -> list[dict]:
    """
    Grade do cotejo analítico, elemento a elemento.

    Comparar por Toulmin é melhor que por FIRAC para o art. 489, §1º, VI porque a
    operação de DISTINGUISH é literalmente a comparação das refutações: o que o
    precedente reconheceu como exceção, e se essa exceção incide no caso. Num
    cotejo por FIRAC essa comparação não tem campo próprio.

    `estado` distingue "ambos_preenchidos" de "falta_no_caso" e
    "falta_no_acordao", para que a peça não afirme aderência sobre campo vazio.
    """
    grade = []
    for campo, descricao in CAMPOS_TOULMIN.items():
        a = (toulmin_acordao.get(campo) or "").strip()
        c = (toulmin_caso.get(campo) or "").strip()
        if a and c:
            estado = "ambos_preenchidos"
        elif a and not c:
            estado = "falta_no_caso"
        elif c and not a:
            estado = "falta_no_acordao"
        else:
            estado = "ambos_vazios"
        grade.append({
            "campo": campo, "descricao": descricao,
            "acordao": a, "caso": c, "estado": estado,
            "operacao": {
                "dados": "comparar a base fática — é o núcleo da aproximação",
                "garantia": "verificar se a mesma regra autoriza a inferência",
                "respaldo": "confirmar que a autoridade invocada é a mesma",
                "refutacao": "DISTINGUISH: a exceção reconhecida no precedente "
                             "incide no caso?",
                "qualificador": "a força afirmada é compatível com a do precedente?",
                "alegacao": "a conclusão pretendida é a mesma que o precedente "
                            "acolheu?",
            }.get(campo, ""),
        })
    return grade


def cotejo_firac(firac_acordao: dict, firac_caso: dict) -> list[dict]:
    """Camada estrutural. Mantido para compatibilidade; prefira cotejo_toulmin."""
    grade = []
    for campo, descricao in CAMPOS_FIRAC.items():
        a = (firac_acordao.get(campo) or "").strip()
        c = (firac_caso.get(campo) or "").strip()
        estado = ("ambos_preenchidos" if a and c else
                  "falta_no_caso" if a else
                  "falta_no_acordao" if c else "ambos_vazios")
        grade.append({"campo": campo, "descricao": descricao,
                      "acordao": a, "caso": c, "estado": estado})
    return grade


# ---------------------------------------------------------------------------
# 15. ANONIMIZAÇÃO — sigilo empresarial e LGPD (capítulo 4.1)
# ---------------------------------------------------------------------------

def _valida_mod11_cpf(d: str) -> bool:
    d = re.sub(r"\D", "", d)
    if len(d) != 11 or len(set(d)) == 1:
        return False
    for tam in (9, 10):
        soma = sum(int(d[i]) * ((tam + 1) - i) for i in range(tam))
        dig = (soma * 10) % 11
        if dig == 10:
            dig = 0
        if dig != int(d[tam]):
            return False
    return True


def _valida_mod11_cnpj(d: str) -> bool:
    d = re.sub(r"\D", "", d)
    if len(d) != 14 or len(set(d)) == 1:
        return False
    for pesos in ([5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2],
                  [6, 5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]):
        pos = len(pesos)
        soma = sum(int(d[i]) * pesos[i] for i in range(pos))
        resto = soma % 11
        dig = 0 if resto < 2 else 11 - resto
        if dig != int(d[pos]):
            return False
    return True


#: Sufixos de tipo societário. Uma razão social termina quase sempre em um
#: destes, e é isso que permite reconhecê-la sem depender de NER.
#: Sufixos de tipo societário, em QUALQUER caixa (o regex é compilado com re.I).
#:
#: `ME`, `SS`, `EPP` e `CIA` saíram da lista: são siglas de duas ou três letras que
#: colidem com palavras comuns ("O SOCIO ME PROCUROU", "A EMPRESA BETA SS"), e em
#: documento todo em caixa alta produziam casamento em cascata que apagava frases
#: inteiras. Ficam cobertos pela forma expandida.
_SUFIXOS_SOCIETARIOS = (
    r"(?:LTDA|S\.?\s?A\.?\b|S/A|EIRELI|E\.?I\.?R\.?E\.?L\.?I|"
    r"SOCIEDADE\s+SIMPLES|SOCIEDADE\s+AN[ÔO]NIMA|SOCIEDADE\s+LIMITADA|"
    r"COMPANHIA|HOLDING|PARTICIPA[ÇC][ÕO]ES|EMPREENDIMENTOS|"
    r"EMPRESA\s+INDIVIDUAL|MICROEMPRESA)"
)

#: Razão social. UM ÚNICO regex, usado por `anonimizar` E por `auditar` — se
#: fossem dois, a auditoria poderia declarar limpo o que a anonimização não pegou,
#: que foi exatamente o defeito medido.
#: O PREFIXO é sensível à caixa (nome próprio começa com maiúscula); só o
#: SUFIXO é insensível, via flag em escopo `(?i:...)`. Com `re.I` global, o
#: prefixo passava a casar palavras comuns e engolia "A sociedade ALPHA…".
_RX_RAZAO_SOCIAL = re.compile(
    r"\b(?:[A-ZÀ-Ú][\wÀ-ú&'-]*\s+){1,6}(?i:" + _SUFIXOS_SOCIETARIOS + r")"
)


def _aparar_nao_nome(bruto: str) -> tuple[str, str]:
    """
    Separa o prefixo que NÃO é nome da razão social propriamente dita.

    Em documento todo em caixa alta, "CONTRATO DA ALPHA COMERCIO LTDA" casa
    inteiro, e usar a captura crua como chave dava rótulos diferentes para a mesma
    empresa em contextos diferentes — quebrando o pseudônimo estável e, por
    consequência, o grounding, porque o trecho citado usava um rótulo e o corpus
    outro.

    Devolve (prefixo_a_preservar, nome_a_mascarar).
    """
    tokens = bruto.split()
    i = 0
    while i < len(tokens) - 1:
        alto = normalizar(tokens[i]).strip(".,;:")
        if alto in _NAO_ENTIDADE or tokens[i].upper().strip(".") in _PARTICULAS:
            i += 1
        else:
            break
    prefixo = (" ".join(tokens[:i]) + " ") if i else ""
    return prefixo, " ".join(tokens[i:])


def _tem_token_distintivo(nome: str) -> bool:
    """
    Uma razão social precisa de ao menos um token PRÓPRIO, além do tipo societário.

    Sem esta guarda, "A sociedade limitada foi constituída" era mascarado como se
    fosse nome de empresa — o tipo societário sozinho não identifica ninguém, e
    mascará-lo destrói o texto sem proteger dado algum.
    """
    for tok in nome.split():
        if normalizar(tok).strip(".,;:") not in _NAO_ENTIDADE:
            return True
    return False

#: Nº de processo CNJ. Protegido ANTES de tudo: a v1 tratava número de processo
#: de precedente citado como RG e o destruía — 116 de 116 hits de "RG" eram
#: falsos positivos, e o dano era irreversível justamente no insumo da análise
#: de precedentes.
_RX_CNJ_PROTEGER = re.compile(r"\b\d{7}-\d{2}\.\d{4}\.\d\.\d{2}\.\d{4}\b")
_RX_ARTIGO_PROTEGER = re.compile(
    r"\bart(?:igo)?s?\.?\s*\d{1,4}(?:\.\d{3})?", re.I)
_RX_LEI_PROTEGER = re.compile(
    r"\b(?:lei|s[úu]mula|tema|resolu[çc][ãa]o|decreto)\s*"
    r"(?:complementar\s*)?n?[ºo°.]?\s*[\d.]{1,12}(?:/\d{2,4})?", re.I)


#: Palavras de ESTRUTURA de documento que o NER rotula como PER/ORG com
#: frequência, sobretudo em texto todo em caixa alta (cabeçalho de contrato, de
#: ata, de petição). Mascará-las torna o documento ilegível — "[ORGANIZACAO_7] DO
#: [ORGANIZACAO_6]" no lugar de "RELATO DO IMPASSE" — sem proteger dado algum.
#: A lista é curta de propósito: é para artefato de rotulação, não para censura
#: de conteúdo.
_NAO_ENTIDADE = {
    "relato", "impasse", "ata", "atas", "contrato", "social", "estatuto",
    "clausula", "clausulas", "paragrafo", "capital", "quotas", "cotas", "quota",
    "socio", "socios", "sociedade", "empresa", "administracao", "administrador",
    "reuniao", "assembleia", "pauta", "presentes", "deliberacao", "haveres",
    "apuracao", "exclusao", "dissolucao", "retirada", "notificacao", "peticao",
    "inicial", "direito", "fatos", "pedidos", "excelencia", "juizo", "vara",
    "comarca", "processo", "autos", "anexo", "anexos", "doc", "docs", "extrato",
    "extratos", "balanco", "lucros", "pro labore", "prolabore", "cnpj", "cpf",
    "rua", "avenida", "cep", "brasil", "estado", "municipio", "ltda", "eireli",
    "objeto", "sede", "foro", "arbitragem", "camara", "tribunal", "justica",
    # diplomas e vocabulário jurídico que o NER rotula como PER/ORG
    "codigo", "civil", "penal", "processo", "constituicao", "federal", "lei",
    "sumula", "tema", "repetitivo", "superior", "supremo", "regional", "estadual",
    "recurso", "especial", "agravo", "apelacao", "embargos", "declaracao",
    "instrumento", "sentenca", "acordao", "decisao", "monocratica", "relatoria",
    "concordancia", "manifestou", "proferida", "recorreu",
    # determinantes e genéricos: sozinhos não formam razão social
    "a", "o", "as", "os", "um", "uma", "e", "limitada", "anonima", "empresaria",
    "simples", "individual", "microempresa", "epp", "me", "ss", "cia",
}


_PARTICULAS_MIN = {"de", "da", "do", "das", "dos", "e"}

#: Rótulo já emitido por este anonimizador.
#: `{2,}` e não `{3,}`: com 3+ o padrão exigia 4 letras antes do `_\d+`, então
#: `[CPF_1]`, `[CEP_1]` e `[OAB_1]` NÃO casavam — e são as categorias mais
#: frequentes num relato fático. O spaCy rotulava `[CPF_1]` como ORG, saía
#: `[[ORGANIZACAO_1]]`, a auditoria acusava rótulo aninhado e o modo ABORTAVA:
#: o script era inutilizável em qualquer documento com CPF.
_RX_ROTULO_EMITIDO = re.compile(r"\[?[A-Z][A-Z_]{2,}_\d+\]?")

#: Cauda de nome que sobrou ao lado de um rótulo já emitido.
_RX_CAUDA_DE_NOME = re.compile(
    r"\[PESSOA_\d+\]\s+(?P<cauda>(?:[A-ZÀ-Ú][\wÀ-ú']+|D[AEO]S?|d[aeo]s?)"
    r"(?:\s+(?:[A-ZÀ-Ú][\wÀ-ú']+|D[AEO]S?|d[aeo]s?)){0,4})")

#: Papéis que introduzem nome de pessoa física em documento societário. É o
#: fallback determinístico de alta precisão para quando o NER falha.
_RX_NOME_APOS_PAPEL = re.compile(
    r"(?:\b(?:s[óo]ci[oa]s?|administrador(?:a)?|quotista|cotista|acionista|"
    r"representante|procurador(?:a)?|outorgante|outorgad[oa]|"
    r"promovente|promovid[oa]|requerente|requerid[oa]|autor(?:a)?|r[ée]u|r[ée]|"
    r"apelante|apelad[oa]|agravante|agravad[oa]|embargante|embargad[oa]|"
    r"Sr\.?|Sra\.?|Senhor(?:a)?)\b"
    r"[,:\s]{1,4}(?:o\s+|a\s+)?)"
    r"(?P<nome>[A-ZÀ-Ú][\wÀ-ú']+(?:\s+(?:d[aeo]s?|D[AEO]S?|e|E|[A-ZÀ-Ú][\wÀ-ú']+)){1,5})",
    re.I,   # o PAPEL casa em qualquer caixa; a forma do nome é validada depois
)

#: Terminações de verbo conjugado em português. É o sinal que permite cortar o
#: nome em texto TODO EM CAIXA ALTA, onde "O SOCIO JOAO DA SILVA RECUSOU ACESSO"
#: é lexicalmente indistinguível de um nome de seis tokens. Sem isso o fallback
#: mascarava o verbo e o objeto junto com o nome.
#: Lista DELIBERADAMENTE CONSERVADORA. Terminações que também são de sobrenome
#: brasileiro foram excluídas, porque em anonimização o erro seguro é mascarar
#: demais: truncar um nome deixa metade dele exposto (falha de sigilo), enquanto
#: mascarar um verbo a mais é só ruído no texto.
#:
#: Fora da lista, e por quê: "-ira" (Pereira, Vieira, Nogueira, Teixeira,
#: Moreira, Siqueira), "-ado/-ada" (Machado, Prado, Furtado, Delgado, Estrada),
#: "-ido/-ida" (Cândido, Almeida), "-eu" (Abreu), "-era/-ara" (Rivera, Alcântara)
#: e "-aria" — que colide com MARIA, o nome mais frequente do país.
#: `-ando` SAIU: colide com FERNANDO, ORLANDO, ARMANDO, ROLANDO. O efeito medido
#: era o pior possível — `_cortar_nome("FERNANDO ALVES LIMA")` devolvia "" e o
#: nome completo do sócio ia em claro para a API, com a auditoria (que usa a
#: mesma função) atestando `limpo: True`.
#:
#: Gerúndio real ("recusando", "desviando") é coberto pelo teste de PAPEL
#: gramatical: exige 6+ letras E não estar na lista de nomes próprios comuns.
_RX_TOKEN_VERBAL = re.compile(
    r"(?:ou|aram|eram|iram|iu|avam|asse|esse|isse|endo|indo|riam)$", re.I)

#: Nomes próprios que terminam em sequência verbal. Lista curta e explícita, para
#: o caso de alguém reintroduzir uma terminação ambígua.
_NOMES_QUE_PARECEM_VERBO = {
    "fernando", "orlando", "armando", "rolando", "fernanda", "iolanda",
    "yolanda", "wanda", "amanda", "servando", "aparecido", "aparecida",
}

#: Palavras funcionais que encerram um nome próprio.
_FIM_DE_NOME = {"que", "qual", "quais", "cujo", "cuja", "para", "por", "com",
                "sem", "sob", "sobre", "ate", "apos", "desde", "conforme",
                "nos", "nas", "num", "numa", "pelo", "pela", "ao", "aos", "as"}


def _parece_verbo(tok: str) -> bool:
    limpo = normalizar(tok).strip(".,;:()")
    if len(limpo) < 5 or limpo in _NOMES_QUE_PARECEM_VERBO:
        return False
    return bool(_RX_TOKEN_VERBAL.search(limpo))


def _cortar_nome(bruto: str) -> str:
    """Trunca o candidato a nome no primeiro token que é verbo ou palavra
    funcional. Devolve "" se nada sobrar."""
    saida: list[str] = []
    for tok in (bruto or "").split():
        alto = normalizar(tok).strip(".,;:()")
        if alto in _FIM_DE_NOME or _parece_verbo(tok) or alto in _NAO_ENTIDADE:
            break
        saida.append(tok)
    while saida and normalizar(saida[-1]) in _PARTICULAS_MIN:
        saida.pop()
    return " ".join(saida)


def _parece_nome_de_pessoa(trecho: str) -> bool:
    """
    Forma de nome próprio de pessoa: 2 a 6 tokens, cada um capitalizado ou em
    caixa alta, nenhum deles vocabulário de estrutura de documento, e nenhum
    sufixo de tipo societário (senão captura razão social como pessoa).
    """
    tokens = (trecho or "").split()
    if not (2 <= len(tokens) <= 6):
        return False
    if re.search(r"(?i:" + _SUFIXOS_SOCIETARIOS + r")", trecho):
        return False
    distintivos = 0
    for tok in tokens:
        limpo = tok.strip(".,;:()")
        if not limpo:
            return False
        alto = normalizar(limpo)
        if alto in _PARTICULAS_MIN:
            continue
        if alto in _NAO_ENTIDADE or alto in _FIM_DE_NOME or _parece_verbo(limpo):
            return False
        if not (limpo[0].isupper() or limpo.isupper()):
            return False
        distintivos += 1
    return distintivos >= 2


@dataclass
class Anonimizador:
    """
    Anonimizador para documentos do caso concreto.

    Três decisões de projeto, todas reagindo a defeitos da v1:

    1. **Falha em vez de degradar.** Se `exigir_ner=True` e o modelo de NER não
       estiver disponível, `preparar()` levanta exceção. A v1 capturava o
       OSError, emitia um warning e seguia com `usar_ner = False` — resultado:
       o corpus declarava anonimização e entregou ZERO nomes anonimizados em
       622 acórdãos, com razões sociais e nomes de partes preservados.

    2. **Protege antes de mascarar.** Números de processo, artigos e leis são
       substituídos por sentinelas antes de qualquer regex de identificador, e
       restaurados ao final.

    3. **Valida dígito verificador.** CPF e CNPJ só são mascarados se passarem no
       módulo 11. Isso elimina de uma vez a classe de falso positivo que a v1
       produzia em massa, e captura também as formas sem pontuação
       (`12345678901`), que a v1 não pegava — e sobre as quais ainda assim
       afirmava, no JSON, que "zero ocorrências confirma a efetividade da
       anonimização".
    """

    exigir_ner: bool = True
    mascarar_valores: bool = True
    mascarar_razao_social: bool = True
    _nlp: Any = None
    _mapa: dict = field(default_factory=dict)
    _contador: Counter = field(default_factory=Counter)

    def preparar(self) -> "Anonimizador":
        if not self.exigir_ner:
            return self
        try:
            import spacy
        except ImportError as e:
            raise RuntimeError(
                "spaCy não instalado e anonimização exigida.\n"
                "  pip install spacy && python -m spacy download pt_core_news_lg\n"
                "Para rodar sem anonimização de nomes (NÃO use em documento com "
                "dado de cliente), passe --permitir-sem-anonimizar."
            ) from e
        for modelo in ("pt_core_news_lg", "pt_core_news_md", "pt_core_news_sm"):
            try:
                self._nlp = spacy.load(modelo, disable=["parser", "lemmatizer"])
                self._nlp.max_length = 3_000_000
                break
            except OSError:
                continue
        if self._nlp is None:
            raise RuntimeError(
                "Nenhum modelo pt_core_news_* encontrado.\n"
                "  python -m spacy download pt_core_news_lg\n"
                "Para prosseguir sem ele, passe --permitir-sem-anonimizar "
                "(e não use em documento com dado de cliente)."
            )
        return self

    #: Categorias cuja identidade é o NÚMERO, não a grafia: 111.444.777-35,
    #: 11144477735 e "111 444 777 35" são o mesmo CPF e têm de receber o mesmo
    #: rótulo. A versão anterior indexava por `normalizar()`, que não remove
    #: pontuação, e dava três pseudônimos ao mesmo documento.
    _SO_DIGITOS = {"CPF", "CNPJ", "CEP", "TELEFONE", "OAB", "CONTA_BANCARIA"}

    def _chave_canonica(self, categoria: str, original: str) -> str:
        if categoria in self._SO_DIGITOS:
            return re.sub(r"\D", "", original)
        # Nome e razão social: colapsa espaço (inclusive quebra de linha dentro do
        # nome, que fragmentava a mesma empresa em seis rótulos) e pontuação final.
        return re.sub(r"\s+", " ", normalizar(original)).strip(" .,;:-")

    def _rotulo(self, categoria: str, original: str) -> str:
        """Pseudônimo ESTÁVEL: a mesma entidade recebe sempre o mesmo rótulo.
        Sem isso a peça fica ilegível ('[NOME] processou [NOME] e [NOME]'), o
        cotejo perde a identidade dos atores e o grounding falha, porque o trecho
        citado usa um rótulo e o corpus outro."""
        chave = (categoria, self._chave_canonica(categoria, original))
        if chave not in self._mapa:
            self._contador[categoria] += 1
            self._mapa[chave] = f"[{categoria}_{self._contador[categoria]}]"
        return self._mapa[chave]

    def carregar_mapa(self, mapa_serializado: dict) -> "Anonimizador":
        """
        Semeia o anonimizador com um mapa já existente.

        Sem isso, cada chamada de `carregar_e_anonimizar` criava numeração nova, e
        os pseudônimos DIVERGIAM entre etapas quando o conjunto de documentos
        mudava: `fatos.json` guardava [PESSOA_4] e `clausulas.json` [PESSOA_5]
        para a mesma pessoa, enquanto o único mapa em disco documentava só a
        numeração da última etapa. Como a minuta instrui o revisor a substituir os
        pseudônimos usando esse mapa, ele trocaria pessoa e empresa erradas na
        petição.
        """
        for chave_str, rotulo in (mapa_serializado or {}).items():
            if ":" not in chave_str:
                continue
            categoria, original = chave_str.split(":", 1)
            self._mapa[(categoria, original)] = rotulo
            m = re.search(r"_(\d+)\]$", str(rotulo))
            if m:
                self._contador[categoria] = max(self._contador[categoria],
                                                int(m.group(1)))
        return self

    def exportar_mapa(self) -> dict:
        """Serializa o mapa para persistir entre etapas."""
        return {f"{cat}:{orig}": rot for (cat, orig), rot in self._mapa.items()}

    def _rotulo_contando(self, achados: Counter, categoria: str, original: str) -> str:
        achados[categoria] += 1
        return self._rotulo(categoria, original)

    def anonimizar(self, texto: str) -> tuple[str, dict]:
        """Devolve (texto_anonimizado, relatorio)."""
        if not texto:
            return "", {"total": 0, "por_categoria": {}}
        # Sanitiza o sentinela: `\x00P0\x00` presente no texto de ENTRADA era
        # substituído na restauração por conteúdo protegido, FABRICANDO número de
        # processo onde não havia.
        t = (texto or "").replace("\x00", "")
        protegidos: list[str] = []

        def _proteger(m: re.Match) -> str:
            protegidos.append(m.group(0))
            return f"\x00P{len(protegidos) - 1}\x00"

        for rx in (_RX_CNJ_PROTEGER, _RX_LEI_PROTEGER, _RX_ARTIGO_PROTEGER):
            t = rx.sub(_proteger, t)

        achados: Counter = Counter()

        def _sub_validado(rx: re.Pattern, validador, categoria: str) -> None:
            nonlocal t

            def rep(m: re.Match) -> str:
                if not validador(m.group(0)):
                    return m.group(0)
                achados[categoria] += 1
                return self._rotulo(categoria, m.group(0))
            t = rx.sub(rep, t)

        _sub_validado(re.compile(r"\b\d{2}[.\s]?\d{3}[.\s]?\d{3}[/\s]?\d{4}[-\s]?\d{2}\b"),
                      _valida_mod11_cnpj, "CNPJ")
        _sub_validado(re.compile(r"\b\d{14}\b"), _valida_mod11_cnpj, "CNPJ")
        _sub_validado(re.compile(r"\b\d{3}[.\s]?\d{3}[.\s]?\d{3}[-\s]?\d{2}\b"),
                      _valida_mod11_cpf, "CPF")
        _sub_validado(re.compile(r"\b\d{11}\b"), _valida_mod11_cpf, "CPF")

        simples = [
            ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]{2,}\b")),
            # EXIGE formatação de telefone (parênteses, separador ou +55). Um
            # bloco nu de 10-11 dígitos NÃO é tratado como telefone: era assim
            # que a v1 fatiava número de processo e CPF ao meio. Telefone sem
            # nenhuma formatação fica por conta da auditoria, que o sinaliza
            # para revisão humana em vez de destruí-lo.
            ("TELEFONE", re.compile(
                r"(?:\+55[\s.-]?)?(?:\(\d{2}\)\s?|\b\d{2}[\s.-])9?\d{4}[-.\s]?\d{4}\b")),
            ("CEP", re.compile(r"\b\d{5}-?\d{3}\b")),
            ("OAB", re.compile(r"\bOAB[/\s]?[A-Z]{2}\s*n?[ºo°.]?\s*\d{2,6}\b", re.I)),
            ("CONTA_BANCARIA", re.compile(
                r"\b(?:ag[êe]ncia|ag\.)\s*\d{3,5}[-\s]?\d?\s*(?:,|e|/)?\s*"
                r"(?:conta|c/c|c\.c\.)\s*\d{4,12}[-\s]?\d?\b", re.I)),
            ("CHAVE_PIX", re.compile(r"\bpix\s*[:\-]?\s*\S{8,}", re.I)),
        ]
        for categoria, rx in simples:
            def rep(m: re.Match, _c=categoria) -> str:
                achados[_c] += 1
                return self._rotulo(_c, m.group(0))
            t = rx.sub(rep, t)

        if self.mascarar_razao_social:
            # `re.I` para pegar caixa mista ("Beta Participações Ltda"), que é a
            # forma normal no corpo de uma petição e que a versão anterior deixava
            # passar enquanto a auditoria — usando o mesmo regex — declarava limpo.
            #
            # O prefixo NÃO admite `.` na classe: com o ponto, "Fortaleza." contava
            # como palavra do nome e o casamento atravessava a fronteira de frase,
            # apagando texto e dando três rótulos à mesma empresa.
            def _rep_rs(m: re.Match) -> str:
                prefixo, nome = _aparar_nao_nome(m.group(0))
                if len(nome.split()) < 2 or not _tem_token_distintivo(nome):
                    return m.group(0)
                return prefixo + self._rotulo_contando(achados, "RAZAO_SOCIAL", nome)
            t = _RX_RAZAO_SOCIAL.sub(_rep_rs, t)

        if self.mascarar_valores:
            # Segredo de negócio: faturamento, pro labore, valor de quota. A
            # ORDEM DE GRANDEZA é preservada no rótulo — sem ela, a peça perde a
            # informação de que se trata de R$ 3 milhões e não de R$ 300, o que
            # é justamente o que sustenta o pedido.
            rx_val = re.compile(
                r"R\$\s*\d{1,3}(?:\.\d{3})*(?:,\d{2})?|"
                r"\b\d{1,3}(?:\.\d{3})+(?:,\d{2})?\s*reais\b", re.I)

            def rep_val(m: re.Match) -> str:
                achados["VALOR"] += 1
                bruto = re.sub(r"[^\d,]", "", m.group(0)).replace(",", ".")
                try:
                    v = float(bruto) if bruto.count(".") <= 1 else float(
                        bruto.replace(".", "", bruto.count(".") - 1))
                    ordem = len(f"{int(v):d}")
                except ValueError:
                    ordem = 0
                return f"[VALOR_ORDEM_{ordem}]"
            t = rx_val.sub(rep_val, t)

        if self._nlp is not None:
            doc = self._nlp(t[: self._nlp.max_length])
            # Ordena do fim para o início para não invalidar os offsets.
            for ent in sorted(doc.ents, key=lambda e: -e.start_char):
                if ent.label_ not in ("PER", "ORG", "MISC"):
                    continue
                trecho = ent.text.strip()
                if len(trecho) < 4 or "\x00" in trecho:
                    continue
                # NÃO reanonimizar rótulo já emitido: o spaCy rotulava
                # `TELEFONE_2` e `EMAIL_1` como entidade e produzia
                # `[[PESSOA_6]]` aninhado, que o mapa não reverte.
                if _RX_ROTULO_EMITIDO.search(trecho):
                    continue
                # Artefato de rotulação: cabeçalho e vocabulário jurídico em caixa
                # alta que o NER confunde com nome próprio.
                if all(tok in _NAO_ENTIDADE
                       for tok in normalizar(trecho).split()
                       if len(tok) > 2):
                    continue
                # Não anonimiza magistrado: destruir o nome do relator destrói a
                # variável de análise.
                janela = t[max(0, ent.start_char - 60): ent.start_char].lower()
                if re.search(r"\b(des|desa|desembargador|desembargadora|min|"
                             r"ministro|ministra|relator|relatora|juiz|ju[íi]za)\b\.?\s*$",
                             janela):
                    continue

                # VALIDAÇÃO DE FORMA por rótulo. Ela vale para PER também, não só
                # para MISC: o rótulo PER passava cru e era ele que produzia o pior
                # ruído em caixa alta — "Sr. LUIS INACIO DA SILVA MANIFESTOU
                # CONCORDANCIA." virava "[PESSOA_1]." (a frase inteira), e "artigo
                # 1.085 do Codigo Civil" perdia o diploma, que é insumo do cotejo.
                if ent.label_ in ("PER", "MISC"):
                    cand = _cortar_nome(trecho)
                    if not cand or not _parece_nome_de_pessoa(cand):
                        continue
                    categoria, alvo = "PESSOA", cand
                else:   # ORG
                    # Organização de UM token só é quase sempre artefato
                    # ("ACESSO", "IMPASSE"): exige 2+ tokens ou sufixo societário.
                    toks = trecho.split()
                    tem_sufixo = re.search(
                        r"(?i:" + _SUFIXOS_SOCIETARIOS + r")", trecho)
                    if len(toks) < 2 and not tem_sufixo:
                        continue
                    if all(normalizar(x).strip(".,;:") in _NAO_ENTIDADE
                           for x in toks):
                        continue
                    categoria, alvo = "ORGANIZACAO", trecho

                # Substitui SÓ o span que tem forma de entidade, não a entidade
                # inteira que o NER devolveu.
                desloc = trecho.find(alvo)
                if desloc < 0:
                    desloc, alvo = 0, trecho
                a_ini = ent.start_char + desloc
                a_fim = a_ini + len(alvo)
                achados[categoria] += 1
                t = t[:a_ini] + self._rotulo(categoria, alvo) + t[a_fim:]

        # FALLBACK DETERMINÍSTICO ancorado em papel societário. Alta precisão e
        # independente do NER: cobre o caso em que o modelo de linguagem falha
        # (documento em caixa alta, nome pouco frequente, modelo pequeno).
        def _rep_papel(m: re.Match) -> str:
            bruto = m.group("nome").strip()
            nome = _cortar_nome(bruto)
            if not nome or not _parece_nome_de_pessoa(nome):
                return m.group(0)
            return m.group(0).replace(
                nome, self._rotulo_contando(achados, "PESSOA", nome), 1)
        t = _RX_NOME_APOS_PAPEL.sub(_rep_papel, t)

        # SEGUNDA PASSADA do fallback: quando o NER mascarou parte do nome, o
        # texto fica "[PESSOA_1] TEIXEIRA MACHADO ALMEIDA" e o resto do nome
        # continua exposto. Meia identidade em claro é falha de sigilo — e a
        # auditoria também declarava `limpo: True`.
        def _rep_cauda(m: re.Match) -> str:
            cauda = _cortar_nome(m.group("cauda"))
            if not cauda or len(cauda.split()) < 1:
                return m.group(0)
            if not all(tok[:1].isupper() or tok.isupper() for tok in cauda.split()):
                return m.group(0)
            if any(normalizar(tok) in _NAO_ENTIDADE for tok in cauda.split()):
                return m.group(0)
            return m.group(0).replace(
                cauda, self._rotulo_contando(achados, "PESSOA", cauda), 1)

        t = _RX_CAUDA_DE_NOME.sub(_rep_cauda, t)

        for i, original in enumerate(protegidos):
            t = t.replace(f"\x00P{i}\x00", original)

        relatorio = {
            "total": int(sum(achados.values())),
            "por_categoria": dict(achados),
            "ner_ativo": self._nlp is not None,
            "entidades_distintas": len(self._mapa),
        }
        return t, relatorio

    def auditar(self, texto: str) -> dict:
        """
        Confere se sobrou identificador no texto JÁ anonimizado.

        LIMITE ESTRUTURAL, declarado de propósito: para CPF, CNPJ, e-mail e razão
        social esta função usa os MESMOS regex de `anonimizar`, e portanto só
        detecta falha de SUBSTITUIÇÃO, nunca falha de DETECÇÃO. Um identificador
        que o regex não vê é invisível aqui por construção.

        Por isso ela acrescenta DOIS testes independentes, que não reusam a
        detecção: (i) nome de pessoa ancorado em papel societário, que pega o que
        o NER perdeu; (ii) blocos numéricos nus, que ficam para revisão humana em
        vez de mascarados automaticamente. E declara em `nao_testado` o que não é
        capaz de verificar — sem isso, `limpo: True` seria uma afirmação vazia,
        e é essa afirmação que o capítulo de sigilo usaria como prova.
        """
        t = texto or ""
        residuos: dict[str, int] = {}

        for nome, rx, val in [
            ("CNPJ", re.compile(r"\b\d{2}[.\s]?\d{3}[.\s]?\d{3}[/\s]?\d{4}[-\s]?\d{2}\b"),
             _valida_mod11_cnpj),
            ("CNPJ_sem_pontuacao", re.compile(r"\b\d{14}\b"), _valida_mod11_cnpj),
            ("CPF", re.compile(r"\b\d{3}[.\s]?\d{3}[.\s]?\d{3}[-\s]?\d{2}\b"),
             _valida_mod11_cpf),
            ("CPF_sem_pontuacao", re.compile(r"\b\d{11}\b"), _valida_mod11_cpf),
        ]:
            n = sum(1 for m in rx.finditer(t) if val(m.group(0)))
            if n:
                residuos[nome] = n

        # CPF/CNPJ EMBUTIDO em bloco maior: `\b` falha em "X9111.444.777-35Z", e
        # era um furo real da versão anterior. Aqui a busca é sem fronteira.
        for nome, rx, val in [
            ("CPF_embutido", re.compile(r"\d{3}[.\s]?\d{3}[.\s]?\d{3}[-\s]?\d{2}"),
             _valida_mod11_cpf),
            ("CNPJ_embutido",
             re.compile(r"\d{2}[.\s]?\d{3}[.\s]?\d{3}[/\s]?\d{4}[-\s]?\d{2}"),
             _valida_mod11_cnpj),
        ]:
            n = sum(1 for m in rx.finditer(t) if val(m.group(0)))
            if n and n > residuos.get(nome.replace("_embutido", ""), 0):
                residuos[nome] = n

        for nome, rx in [
            ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]{2,}\b")),
            ("RAZAO_SOCIAL", _RX_RAZAO_SOCIAL),
            ("VALOR_MONETARIO", re.compile(r"R\$\s*\d")),
            ("TELEFONE", re.compile(
                r"(?:\+55[\s.-]?)?(?:\(\d{2}\)\s?|\b\d{2}[\s.-])9?\d{4}[-.\s]?\d{4}\b")),
            ("OAB", re.compile(r"\bOAB[/\s]?[A-Z]{2}\s*n?[ºo°.]?\s*\d{2,6}\b", re.I)),
            ("ROTULO_ANINHADO", re.compile(r"\[\[[A-Z_]+_\d+\]\]")),
        ]:
            achados_rx = [m.group(0) for m in rx.finditer(t)]
            if nome == "RAZAO_SOCIAL":
                achados_rx = [x for x in achados_rx
                              if _tem_token_distintivo(_aparar_nao_nome(x)[1])]
            if achados_rx:
                residuos[nome] = len(achados_rx)

        # TESTE INDEPENDENTE 1 — nome de pessoa que o NER pode ter perdido.
        nomes_suspeitos = []
        for m in _RX_NOME_APOS_PAPEL.finditer(t):
            cand = _cortar_nome(m.group("nome"))
            if cand and _parece_nome_de_pessoa(cand):
                nomes_suspeitos.append(cand)
        if nomes_suspeitos:
            residuos["NOME_DE_PESSOA"] = len(nomes_suspeitos)

        # TESTE INDEPENDENTE 2 — blocos nus, para revisão humana.
        nus = [m.group(0) for m in re.finditer(r"(?<![\d./-])\d{10,11}(?![\d./-])", t)]

        return {
            "limpo": not residuos,
            "residuos": residuos,
            "amostra_nomes_suspeitos": sorted(set(nomes_suspeitos))[:10],
            "revisar_manualmente": {
                "blocos_numericos_nus": nus[:20],
                "n": len(nus),
                "motivo": ("Sequências de 10-11 dígitos sem formatação. Podem ser "
                           "telefone, mas também número de processo antigo ou código "
                           "contábil — mascarar automaticamente destruiria esses "
                           "últimos. Confira e mascare à mão se for dado pessoal."),
            } if nus else None,
            "nao_testado": [
                "nome de pessoa sem papel societário adjacente e não reconhecido "
                "pelo NER",
                "apelido, iniciais e forma abreviada de nome",
                "endereço sem CEP",
                "identificador em imagem dentro de PDF (só o texto é auditado)",
                "valor monetário escrito em palavras",
            ],
            "nota": ("Para CPF, CNPJ, e-mail e razão social este teste compartilha os "
                     "regex de `anonimizar` e só detecta falha de substituição. Os "
                     "campos `amostra_nomes_suspeitos` e `revisar_manualmente` são "
                     "testes independentes. `limpo: True` significa 'nenhum resíduo "
                     "nas classes testadas', NÃO 'documento anonimizado' — a revisão "
                     "humana continua obrigatória, e é isso que sustenta o capítulo "
                     "sobre revisão."),
        }


# ---------------------------------------------------------------------------
# 15b. GROUNDING — a citação existe no documento?
# ---------------------------------------------------------------------------

def verificar_grounding_texto(trecho: str, fonte: str) -> dict:
    """
    Confere se `trecho` é citação literal de `fonte`.

    Existe porque os prompts pedem citação literal e a v1 nunca conferia — o
    mecanismo anti-alucinação vivia no papel. Aqui vira número reportável.

    Tolera diferença de pontuação e acentuação (compara 5-gramas de palavra
    normalizados), mas não tolera reescrita: um trecho parafraseado cai abaixo do
    limiar e é sinalizado. O piso de 5 palavras é aplicado ANTES do teste de
    substring, senão um trecho de 4 palavras passava por coincidência fraca.
    """
    if not trecho or not fonte or len(trecho.split()) < 4:
        return {"literal": False, "sobreposicao": 0.0, "motivo": "trecho_curto"}
    a = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", normalizar(trecho))).strip()
    b = re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", normalizar(fonte))).strip()
    pa, pb = a.split(), b.split()
    if len(pa) < 5:
        return {"literal": False, "sobreposicao": 0.0, "motivo": "trecho_curto"}
    if a and a in b:
        return {"literal": True, "sobreposicao": 1.0, "motivo": "exato"}
    ga = {" ".join(pa[i:i + 5]) for i in range(len(pa) - 4)}
    gb = {" ".join(pb[i:i + 5]) for i in range(len(pb) - 4)}
    sob = len(ga & gb) / max(len(ga), 1)
    return {"literal": sob >= 0.8, "sobreposicao": round(sob, 3), "motivo": "ngramas"}


# ---------------------------------------------------------------------------
# 16. CONTRATO SOCIAL E ACORDO DE SÓCIOS — parsing de cláusulas
# ---------------------------------------------------------------------------

#: Cláusulas que importam para dissolução parcial, exclusão e apuração. Cada uma
#: é um item da etapa 2 da matriz metodológica.
TIPOS_CLAUSULA = {
    "apuracao_haveres": r"apura[çc][ãa]o\s+de\s+haveres|crit[ée]rio\s+de\s+avalia[çc][ãa]o|"
                        r"balan[çc]o\s+(?:especial|de\s+determina[çc][ãa]o)|"
                        r"valor\s+d[ae]s?\s+(?:quotas?|cotas?|a[çc][õo]es)",
    "exclusao_socio": r"exclus[ãa]o\s+d[eo]\s+s[óo]cio|justa\s+causa|"
                      r"perda\s+d[ao]\s+condi[çc][ãa]o\s+d[eo]\s+s[óo]cio|falta\s+grave",
    "retirada": r"retirada|direito\s+de\s+recesso|den[úu]ncia\s+d[ao]\s+v[íi]nculo|"
                r"desliga?mento\s+volunt[áa]rio",
    "deadlock": r"impasse|deadlock|empate\s+(?:nas\s+)?delibera[çc]|"
                r"buy[\s-]?sell|shot[\s-]?gun|voto\s+de\s+desempate",
    "nao_concorrencia": r"n[ãa]o[\s-]concorr[êe]ncia|non[\s-]compete|"
                        r"exclusividade|confidencialidade|sigilo",
    "preferencia": r"direito\s+de\s+prefer[êe]ncia|first\s+refusal|"
                   r"cess[ãa]o\s+d[ae]\s+quotas?",
    "tag_drag": r"tag[\s-]?along|drag[\s-]?along|venda\s+conjunta",
    "administracao": r"administra[çc][ãa]o\s+d[ae]\s+sociedade|poderes\s+d[eo]\s+administrador|"
                     r"representa[çc][ãa]o\s+(?:legal|ativa\s+e\s+passiva)|assinatura\s+conjunta|"
                     r"\badministrador\b|compete\s+(?:isoladamente|conjuntamente)|"
                     r"\bgest[ãa]o\s+d[ae]\s+(?:sociedade|empresa)\b",
    "distribuicao_lucros": r"distribui[çc][ãa]o\s+d[eo]s?\s+(?:lucros|dividendos)|"
                           r"pro\s*labore|reten[çc][ãa]o\s+d[eo]\s+lucros",
    "quorum": r"qu[óo]rum|maioria\s+(?:simples|qualificada|absoluta)|"
              r"unanimidade\s+d[eo]s\s+s[óo]cios",
    "foro_arbitragem": r"ju[íi]zo\s+arbitral|arbitragem|c[âa]mara\s+de\s+arbitragem|"
                       r"foro\s+d[ae]\s+comarca|elei[çc][ãa]o\s+de\s+foro",
    "capital_integralizacao": r"capital\s+social|integraliza[çc][ãa]o|aporte|"
                              r"aumento\s+d[eo]\s+capital",
}
_RX_CLAUSULA = {k: re.compile(v, re.I) for k, v in TIPOS_CLAUSULA.items()}

#: Numeração de cláusula em contrato social e acordo de sócios brasileiro.
_RX_NUM_CLAUSULA = re.compile(
    r"^[ \t]*(?:"
    r"CL[ÁA]USULA\s+(?P<ord>[\wÁÉÍÓÚÂÊÔÃÕ]+(?:\s+[\wÁÉÍÓÚÂÊÔÃÕ]+)?)|"
    r"(?P<num>\d{1,2}(?:\.\d{1,2}){0,3})\s*[-–.)]|"
    r"(?P<par>Par[áa]grafo\s+(?:[ÚU]nico|Primeiro|Segundo|Terceiro|\d+[ºo°]?))"
    r")\s*[-–.:)]?\s*",
    re.I | re.M,
)


def parse_clausulas(texto: str) -> list[dict]:
    """
    Segmenta contrato social ou acordo de sócios em cláusulas classificadas.

    Devolve uma lista de {rotulo, tipos, texto, inicio}. `tipos` é multirrótulo:
    uma cláusula de apuração de haveres frequentemente também trata de data-base.

    Cláusulas não classificadas entram com `tipos: []` e são reportadas — não
    descartadas. Numa peça, cláusula que o pipeline não entendeu é justamente a
    que precisa de leitura humana.
    """
    t = limpar_texto(texto or "")
    if not t.strip():
        return []
    marcas = list(_RX_NUM_CLAUSULA.finditer(t))
    blocos: list[dict] = []
    if not marcas:
        # Sem numeração reconhecível: cai para parágrafos, e diz que caiu.
        for i, par in enumerate(p for p in re.split(r"\n{2,}", t) if len(p.strip()) > 60):
            blocos.append({"rotulo": f"§{i + 1} (sem numeração)", "texto": par.strip(),
                           "inicio": t.find(par), "numeracao_inferida": True})
    else:
        for i, m in enumerate(marcas):
            fim = marcas[i + 1].start() if i + 1 < len(marcas) else len(t)
            rotulo = (m.group("ord") or m.group("num") or m.group("par") or "?").strip()
            corpo = t[m.start():fim].strip()
            if len(corpo) < 25:
                continue
            blocos.append({"rotulo": rotulo, "texto": corpo, "inicio": m.start(),
                           "numeracao_inferida": False})

    for b in blocos:
        b["tipos"] = [k for k, rx in _RX_CLAUSULA.items() if rx.search(b["texto"])]
        b["criterios_haveres"] = classificar_criterio_haveres(b["texto"])
    return blocos


# ---------------------------------------------------------------------------
# 17. LINHA DO TEMPO DOS ATOS — etapa 1 da matriz metodológica
# ---------------------------------------------------------------------------

_MESES = {"janeiro": 1, "fevereiro": 2, "março": 3, "marco": 3, "abril": 4,
          "maio": 5, "junho": 6, "julho": 7, "agosto": 8, "setembro": 9,
          "outubro": 10, "novembro": 11, "dezembro": 12}
_RX_DATA_NUM = re.compile(r"\b(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})\b")
_RX_DATA_TXT = re.compile(
    r"\b(\d{1,2})\s+de\s+(" + "|".join(_MESES) + r")\s+de\s+(\d{4})\b", re.I)
_RX_MES_ANO = re.compile(r"\b(" + "|".join(_MESES) + r")\s+de\s+(\d{4})\b", re.I)


def desdobrar_linhas(texto: str) -> str:
    """
    Junta linhas quebradas no meio da frase.

    Arquivo .txt e PDF extraído vêm com quebra rígida de linha. A detecção de
    sentença quebra nessas quebras, então "passou a recusar\nacesso aos livros"
    é tratado como duas sentenças — e o dever violado, que estava na segunda
    metade, não é atribuído ao evento datado na primeira.

    Só junta quando a linha NÃO termina em pontuação final e a seguinte começa
    em minúscula ou continuação — preserva a estrutura de listas, cláusulas
    numeradas e cabeçalhos.
    """
    linhas = (texto or "").split("\n")
    saida: list[str] = []
    for linha in linhas:
        atual = linha.rstrip()
        # NÃO junta linha de TABELA. Sem esta guarda, uma tabela "data<TAB>fato"
        # virava uma única sentença e todos os eventos herdavam os deveres de
        # todos os outros — a garantia central de `extrair_linha_do_tempo`
        # quebrava exatamente no formato mais comum de cronologia.
        parece_tabela = ("\t" in atual or "\t" in (saida[-1] if saida else "")
                         or atual.count("|") >= 2
                         or re.match(r"\s*\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\s", atual))
        if (saida and saida[-1] and not re.search(r"[.;:!?]$", saida[-1])
                and atual and not parece_tabela
                and not re.match(
                    r"\s*(?:CL[ÁA]USULA|Par[áa]grafo|\d{1,2}[.)]|[-*•]|[A-Z]{4,}\b)",
                    atual)
                and not saida[-1].isupper()):
            saida[-1] = f"{saida[-1]} {atual.lstrip()}"
        else:
            saida.append(atual)
    return "\n".join(saida)


def extrair_linha_do_tempo(texto: str, janela: int = 260) -> list[dict]:
    """
    Extrai eventos datados com o trecho de contexto e os deveres societários
    que o trecho sugere.

    Deliberadamente NÃO tenta inferir o autor do ato por regra: atribuir conduta
    a pessoa é juízo, e um erro aqui vira acusação numa petição. O campo `atores`
    lista apenas os pseudônimos já presentes na sentença anonimizada, e a
    imputação fica para o LLM com revisão humana.

    Cada evento traz `trecho` (o período que contém a data, base de
    `deveres_sugeridos`) e `contexto` (a vizinhança, apenas para leitura). Os
    deveres NUNCA são calculados sobre o contexto — ver `_sentenca`.
    """
    t = desdobrar_linhas(texto or "")
    eventos: list[dict] = []
    #: Trechos já consumidos por uma data de precisão maior. Sem isso,
    #: "15 de janeiro de 2023" gera DOIS eventos: um de precisão 'dia' e outro
    #: de precisão 'mes', porque "janeiro de 2023" também casa isoladamente.
    consumidos: list[tuple[int, int]] = []

    def _sobrepoe(ini: int, fim: int) -> bool:
        return any(ini < f and i < fim for i, f in consumidos)

    #: Fronteiras de sentença, para o contexto não vazar de um evento para o
    #: seguinte. Uma janela fixa de caracteres faz todos os eventos de um
    #: parágrafo curto compartilharem o mesmo trecho — e, por consequência, os
    #: mesmos deveres sugeridos, o que numa peça vira imputação errada.
    fronteiras = ([0] + [m.end() for m in re.finditer(r"[.;!?]\s+|\n+|\t+|\s\|\s", t)]
                  + [len(t)])

    def _sentenca(pos: int, fim_m: int) -> tuple[str, str]:
        """
        Devolve (sentenca, contexto).

        A separação é deliberada e não é cosmética. `deveres_sugeridos` é
        calculado SÓ sobre `sentenca` — o período que contém a data. `contexto`
        inclui a sentença vizinha e serve apenas para leitura humana.

        Sem essa separação, um evento herda os deveres do ato descrito na
        sentença ao lado: a data de um impasse deliberativo passa a vir marcada
        como desvio de recursos porque a frase seguinte falava disso. Numa
        petição, isso é imputação de conduta ao ato errado.
        """
        ini = max([f for f in fronteiras if f <= pos] or [0])
        fim = min([f for f in fronteiras if f >= fim_m] or [len(t)])
        sent = re.sub(r"\s+", " ", t[ini:fim]).strip()
        anteriores = [f for f in fronteiras if f < ini]
        ini_ctx = max(anteriores[-1], ini - janela) if anteriores else ini
        ctx = re.sub(r"\s+", " ", t[ini_ctx: min(fim + janela // 2, len(t))]).strip()
        return sent, ctx

    def _add(dt: str, m: re.Match, precisao: str) -> None:
        if _sobrepoe(m.start(), m.end()):
            return
        consumidos.append((m.start(), m.end()))
        sent, ctx = _sentenca(m.start(), m.end())
        eventos.append({
            "data": dt, "precisao": precisao,
            "trecho": sent,          # o período do ato — base da imputação
            "contexto": ctx,         # vizinhança, só para leitura humana
            "deveres_sugeridos": classificar_deveres_violados(sent),
            "atores": sorted(set(re.findall(
                r"\[(?:PESSOA|ORGANIZACAO|RAZAO_SOCIAL)_\d+\]", sent))),
            "posicao": m.start(),
        })

    # ORDEM IMPORTANTE: precisão de dia primeiro, para reservar o trecho.
    for m in _RX_DATA_TXT.finditer(t):
        d, mes, a = m.groups()
        _add(f"{int(a):04d}-{_MESES[mes.lower()]:02d}-{int(d):02d}", m, "dia")
    import datetime as _dt
    for m in _RX_DATA_NUM.finditer(t):
        d, mes, a = m.groups()
        ano = int(a) if len(a) == 4 else 2000 + int(a)
        # Validação de CALENDÁRIO, não só de faixa: 31/02, 30/02 e 31/04 passavam
        # e entravam na linha do tempo da petição como datas reais.
        try:
            _dt.date(ano, int(mes), int(d))
        except ValueError:
            # Reserva o span mesmo rejeitando: senão "31/02/2023" era descartado
            # como dia e o padrão mês/ano relia o fragmento "02/2023",
            # ressuscitando a data inválida com precisão menor.
            consumidos.append((m.start(), m.end()))
            continue
        if not (1980 <= ano <= 2100):
            continue
        # Numeração de cláusula ("1.2.30", "5.1.15") casa `d.d.dd` e virava data.
        # Se o trecho anterior indica cláusula/item/artigo, não é data.
        antes = t[max(0, m.start() - 40): m.start()]
        if re.search(r"(?:cl[áa]usula|item|artigo|art\.|inciso|par[áa]grafo|"
                     r"anexo|se[çc][ãa]o|subitem)\s*$", antes, re.I):
            continue
        _add(f"{ano:04d}-{int(mes):02d}-{int(d):02d}", m, "dia")
    # Mês/ano em forma numérica ("03/2023"), que _RX_DATA_NUM não alcança.
    for m in re.finditer(r"\b(0?[1-9]|1[0-2])/(20\d{2})\b", t):
        mes, a = m.groups()
        _add(f"{int(a):04d}-{int(mes):02d}", m, "mes")
    for m in _RX_MES_ANO.finditer(t):
        mes, a = m.groups()
        _add(f"{int(a):04d}-{_MESES[mes.lower()]:02d}", m, "mes")

    return sorted(eventos, key=lambda e: (e["data"], e["posicao"]))


# ---------------------------------------------------------------------------
# 18. AUTOTESTE
# ---------------------------------------------------------------------------

def _autoteste() -> int:
    """Casos que a versão anterior errava. `python jurimetria.py --teste`."""
    falhas = []

    def checa(nome, obtido, esperado):
        if obtido != esperado:
            falhas.append(f"  {nome}: obtido={obtido!r} esperado={esperado!r}")

    # Desfecho: formas reais do dispositivo do TJCE que a regra antiga não cobria.
    casos = [
        ("ACORDAM os Desembargadores, por unanimidade, em negar provimento ao recurso.", "desprovido"),
        ("deram provimento ao apelo", "provido"),
        ("deram parcial provimento ao recurso", "parcial"),
        ("nego provimento", "desprovido"),
        ("recurso conhecido e improvido", "desprovido"),
        ("sentença mantida", "desprovido"),
        ("dou provimento parcial", "parcial"),
        ("conhecer do recurso, mas para rejeitá-lo", "desprovido"),
        ("julgo improcedente o pedido", "desprovido"),
        ("não conheço do recurso", "nao_conhecido"),
        ("acolho os embargos para reformar a sentença", "provido"),
    ]
    for texto, esperado in casos:
        checa(f"desfecho({texto[:34]!r})", classificar_desfecho(texto), esperado)

    # Máscara derivada: deve remover TUDO que o rotulador usa.
    for texto, _ in casos:
        if classificar_desfecho(mascarar_desfecho(texto)) != "indeterminado":
            falhas.append(f"  máscara não cobre o rotulador: {texto[:40]!r}")

    # ZONA DE COMANDO. `parcial` não pode ser decidido por precedente citado.
    # Caso real: 0629070-68.2023, cuja ementa diz "conhecer e negar provimento"
    # e cujo dispositivo segmentado carrega um "DAR-LHE PARCIAL PROVIMENTO" de
    # um julgado citado, 4.639 caracteres antes do comando.
    checa("desfecho/parcial em precedente citado",
          classificar_desfecho(
              "Nesse sentido, Apelação Cível nº 0501303-64.2011.8.06.0001, "
              "Relator o Desembargador Gomes Correia, em que se deu parcial "
              "provimento ao apelo. ACORDAM os Desembargadores integrantes da "
              "2ª Câmara de Direito Privado, à unanimidade, em conhecer e negar "
              "provimento ao agravo de instrumento."),
          "desprovido")
    checa("desfecho/parcial no comando",
          classificar_desfecho(
              "ACORDAM os Desembargadores, à unanimidade, em conhecer do apelo "
              "e dar-lhe parcial provimento, nos termos do voto do relator."),
          "parcial")
    checa("desfecho/voto vencido não inverte",
          classificar_desfecho(
              "ACORDAM em dar provimento ao recurso, vencido o Desembargador "
              "que negava provimento."),
          "provido")

    # Cabeçalho de página: sai inteiro, reconstrói a palavra partida na virada e
    # não come minúscula do corpo.
    _bruto = ("são indevidos embargos que têm por única\n[PÁG 2]\nESTADO DO "
              "CEARÁ\n\nGABINETE DESEMBARGADOR FRANCISCO BEZERRA CAVALCANTE\n"
              "finalidade o reexame da controvérsia já apreciada.")
    _limpo, _n = remover_cabecalho_pagina(_bruto)
    checa("cabecalho/removidos", _n, 1)
    for _termo in ("GABINETE", "ESTADO DO CEARÁ", "[PÁG"):
        if _termo in _limpo:
            falhas.append(f"  cabeçalho sobreviveu: {_termo!r}")
    for _termo in ("única", "finalidade", "reexame", "apreciada"):
        if _termo not in _limpo:
            falhas.append(f"  cabeçalho comeu texto do corpo: {_termo!r}")

    # REGRESSÃO: o nome do gabinete não pode engolir a inicial da palavra
    # seguinte. Com `*` no lugar de `+` na palavra do nome, o "A" de "Ante o
    # exposto" casava como se fosse mais um sobrenome; o texto saía
    # " nte o exposto" e o marcador de dispositivo desaparecia junto. Sete
    # acórdãos ficavam `sem_dispositivo` por causa de uma letra.
    _tail = ("eventual nova exclusão.\n[PÁG 12]\nESTADO DO CEARÁ\n\nGABINETE "
             "DESEMBARGADOR CARLOS AUGUSTO GOMES CORREIA\nAnte o exposto, "
             "CONHEÇO do presente recurso, mas para NEGAR-LHE PROVIMENTO.")
    _tail_limpo, _ = remover_cabecalho_pagina(_tail)
    if "Ante o exposto" not in _tail_limpo:
        falhas.append("  cabeçalho comeu a inicial do marcador de dispositivo")
    checa("cabecalho/desfecho preservado",
          classificar_desfecho(_tail_limpo), "desprovido")

    # REGRESSÃO: marcador de seção em caixa alta colado ao nome não é nome.
    _sec = ("[PÁG 3]\nESTADO DO CEARÁ\nGABINETE DESEMBARGADORA MARIA VILAUBA "
            "FAUSTO LOPES\nRELATÓRIO\nTrata-se de agravo de instrumento.")
    if "RELATÓRIO" not in remover_cabecalho_pagina(_sec)[0]:
        falhas.append("  cabeçalho comeu o marcador RELATÓRIO")

    # Fusão de classe: obrigatória, porque a classe é a variável do único achado
    # que sobrevive ao FDR.
    checa("classe/apelação", normalizar_classe("Apelação"), "Apelação Cível")
    checa("classe/regimental", normalizar_classe("Agravo Regimental Cível"),
          "Agravo Interno Cível")
    checa("classe/não inventa", normalizar_classe("Ação Rescisória"),
          "Ação Rescisória")
    checa("classe/vazia", normalizar_classe(""), "")

    # Triagem temática: as duas regras da revisão de 26/08/2026 sobre os 1.221.
    _acion = avaliar_pertinencia(
        "AGRAVO DE INSTRUMENTO. AÇÃO DE EXCLUSÃO DE ACIONISTA. TUTELA DE "
        "URGÊNCIA. SOCIEDADE ANÔNIMA FECHADA.",
        orgao_julgador="3ª Câmara Direito Privado",
        numero_processo="0622348-23.2020.8.06.0000",
        ementa="AÇÃO DE EXCLUSÃO DE ACIONISTA. SOCIEDADE ANÔNIMA FECHADA.")
    checa("triagem/exclusao de acionista entra", _acion.camada, "nucleo")

    _clube = avaliar_pertinencia(
        "APELAÇÃO CÍVEL. AÇÃO ANULATÓRIA. EXCLUSÃO DE SÓCIO DE CLUBE "
        "RECREATIVO. INOBSERVÂNCIA DO CONTRADITÓRIO ESTATUTÁRIO.",
        orgao_julgador="1ª Câmara Direito Privado",
        numero_processo="0011405-37.2015.8.06.0043",
        ementa="EXCLUSÃO DE SÓCIO DE CLUBE RECREATIVO.")
    checa("triagem/socio de clube sai", _clube.motivo,
          "associacao_nao_sociedade_empresaria")

    # E o contrário: menção associativa no CORPO não pode descartar acórdão
    # societário — a regra só olha a zona de enunciação.
    _soc = avaliar_pertinencia(
        "EXCLUSÃO DE SÓCIO. SOCIEDADE LIMITADA. APURAÇÃO DE HAVERES. "
        "Cita-se precedente sobre iate clube apenas por analogia.",
        orgao_julgador="2ª Câmara Direito Privado",
        numero_processo="0600000-00.2020.8.06.0000",
        ementa="EXCLUSÃO DE SÓCIO. SOCIEDADE LIMITADA. APURAÇÃO DE HAVERES.")
    checa("triagem/mencao associativa no corpo nao descarta",
          _soc.camada, "nucleo")

    # Escopo de órgão julgador.
    checa("escopo/2ª privado", orgao_no_escopo("2ª Câmara Direito Privado"), True)
    checa("escopo/6ª privado não existe no TJCE",
          orgao_no_escopo("6ª Câmara Direito Privado"), False)
    checa("escopo/direito público",
          orgao_no_escopo("1ª Câmara Direito Público"), False)
    checa("escopo/seção", orgao_no_escopo("Seção de Direito Privado"), False)

    # Identificador fiscal: não pode alcançar entregável público.
    _red, _diag = redigir_identificadores_fiscais(
        "o sócio, CPF 123.456.789-00, e a sociedade, CNPJ 32.254.106/0001-08")
    checa("fiscal/cpf", _diag["cpf"], 1)
    checa("fiscal/cnpj", _diag["cnpj"], 1)
    if re.search(r"\d{3}\.\d{3}\.\d{3}-\d{2}", _red):
        falhas.append("  CPF sobreviveu à redação")

    # Canonicalização de relator.
    checa("relator/portaria",
          canonicalizar_relator("PAULO  DE TARSO PIRES NOGUEIRA - PORT. 2696/2023"),
          "PAULO DE TARSO PIRES NOGUEIRA")
    checa("relator/titulo", canonicalizar_relator("Des. Cleide Alves de Aguiar;"),
          "CLEIDE ALVES DE AGUIAR")
    checa("relator/cargo", canonicalizar_relator("VICE PRESIDENTE TJCE"), "")
    checa("relator/precedente",
          canonicalizar_relator("ROSA WEBER, Primeira Turma, julgado em 06-08-2013"), "")
    # Prefixos combinados: um só passe de remoção deixava "Relator: X", que casava
    # com _RX_NAO_PESSOA e zerava o relator.
    checa("relator/titulo+rotulo",
          canonicalizar_relator("Desembargador Relator: Ricardo Nunes"), "RICARDO NUNES")
    checa("relator/rotulo+titulo",
          canonicalizar_relator("Relatora Desembargadora Ana Paula Lima"), "ANA PAULA LIMA")
    checa("relator/rotulo_sozinho", canonicalizar_relator("Relator"), "")
    checa("relator/rotulo_vazio", canonicalizar_relator("Relator: não informado"), "")

    # Artigos com conjunção, inciso e parágrafo.
    art = extrair_dispositivos("arts. 1.028 e 1.031 do Código Civil")["artigos"]
    if "CC art. 1028" not in art:
        falhas.append(f"  artigo/conjuncao: {art}")
    art = extrair_dispositivos("art. 599, III, do CPC")["artigos"]
    if "CPC art. 599" not in art:
        falhas.append(f"  artigo/inciso: {art}")
    art = extrair_dispositivos("art. 1.085, parágrafo único, do Código Civil")["artigos"]
    if "CC art. 1085" not in art:
        falhas.append(f"  artigo/paragrafo: {art}")
    # 1.022 e 1022 devem colapsar na mesma chave.
    a1 = extrair_dispositivos("art. 1.022 do CPC")["artigos"]
    a2 = extrair_dispositivos("art. 1022 do CPC")["artigos"]
    checa("artigo/milhar", a1, a2)
    # Lei das S.A. na grafia usual, com ordinal masculino.
    if "LSA" not in " ".join(extrair_dispositivos("Lei nº 6.404/1976, art. 206")["artigos"]):
        falhas.append("  LSA não detectada na grafia 'Lei nº 6.404/1976'")

    # --- Atribuição de diploma: proximidade, não ordem da lista, e sem
    # --- atravessar oração. Cada caso abaixo saía errado na versão anterior.
    casos_disp = [
        # O CC citado antes não pode capturar o artigo que tem o CPC ao lado.
        ("art. 1.031 do CC, arts. 606 e 607 do CPC, artigo 489, §1º, VI",
         ["CC art. 1031", "CPC art. 489", "CPC art. 606", "CPC art. 607"]),
        # O diploma do artigo SEGUINTE não vale para este.
        ("CPC, art. 373, II, e art. 1.022 do CC", ["CC art. 1022", "CPC art. 373"]),
        # Enumeração: o diploma vale para os dois artigos, para trás...
        ("CC, art. 1.085 e art. 1.086", ["CC art. 1085", "CC art. 1086"]),
        # ...e para frente ("ambos do Código Civil").
        ("art. 1.030, caput, e art. 1.031, §2º, ambos do Codigo Civil",
         ["CC art. 1030", "CC art. 1031"]),
        # Fim de período: o diploma NÃO se herda de outra oração.
        ("art. 606 do CPC. Em outro tema, o art. 12 nada diz.",
         ["CPC art. 606", "art. 12 (s/ diploma)"]),
        ("art. 599 do CPC; o art. 47 trata de outra coisa",
         ["CPC art. 599", "art. 47 (s/ diploma)"]),
        # Aposto entre o artigo e o diploma não desfaz o vínculo.
        ("art. 606, que rege a apuracao de haveres, do CPC", ["CPC art. 606"]),
        ("art. 206, II, alinea b, da Lei das S.A.", ["LSA art. 206"]),
    ]
    for texto, esperado in casos_disp:
        checa(f"diploma({texto[:38]!r})",
              extrair_dispositivos(texto)["artigos"], sorted(esperado))

    # Súmula: plural com enumeração, e vinculante como enunciado próprio.
    checa("sumula/plural", extrair_dispositivos("Conforme as Súmulas 5 e 7 do STJ.")["sumulas"],
          ["Súmula 5 STJ", "Súmula 7 STJ"])
    checa("sumula/vinculante",
          extrair_dispositivos("Súmula 265 do STF e Súmula Vinculante 10.")["sumulas"],
          ["Súmula 265 STF", "Súmula Vinculante 10"])
    # Tema 1076 saía como "Tema 107": a alternância não retrocedia de ramo.
    checa("tema/quatro_digitos",
          extrair_dispositivos("Tema 1076 do STJ e Tema Repetitivo 902.")["temas"],
          ["Tema 1076", "Tema 902"])
    checa("tema/pontuado",
          extrair_dispositivos("tema repetitivo nº 1.076")["temas"], ["Tema 1076"])

    # Consolidação agregada de súmulas: funde a forma sem tribunal quando há um
    # único corte no corpus; mantém separada quando o número é ambíguo.
    from collections import Counter as _CT
    _cs = consolidar_sumulas_agregado(_CT({
        "Súmula 18 TJCE": 9, "Súmula 18": 1,
        "Súmula 380 STF": 1, "Súmula 380 STJ": 1, "Súmula 380": 2,
    }))
    checa("sumula/agregado_funde", _cs.get("Súmula 18 TJCE"), 10)
    checa("sumula/agregado_nao_funde_ambigua", _cs.get("Súmula 380"), 2)

    # Auditoria anti-vazamento: a condição de token tem de acusar resíduo.
    aud = auditar_vazamento_desfecho(["texto neutro", "nego provimento ao recurso"])
    checa("vazamento/detecta_residuo", aud["residuo_token"], 1)
    checa("vazamento/indice", aud["indices_com_residuo"], [1])
    aud_ok = auditar_vazamento_desfecho([mascarar_desfecho("nego provimento")])
    checa("vazamento/mascarado_ok", aud_ok["condicao_token_ok"], True)

    # Pertinência: cláusula penal não pode descartar societário legítimo.
    p = avaliar_pertinencia(
        "APELAÇÃO CÍVEL. AÇÃO DE DISSOLUÇÃO PARCIAL DE SOCIEDADE. EXCLUSÃO DE SÓCIO "
        "POR JUSTA CAUSA. APURAÇÃO DE HAVERES. QUEBRA DA AFFECTIO SOCIETATIS. "
        "Incidência de cláusula penal prevista no contrato social.",
        orgao_julgador="3ª Câmara Direito Privado",
        numero_processo="0123456-78.2024.8.06.0001",
    )
    checa("pertinencia/clausula_penal", p.camada, "nucleo")
    # Criminal com "sócio" solto deve cair.
    p = avaliar_pertinencia(
        "DIREITO PENAL. APELAÇÃO CRIMINAL. TRÁFICO DE DROGAS. EXCLUSÃO DA QUALIFICADORA. "
        "O sócio do estabelecimento foi ouvido como testemunha.",
        orgao_julgador="2ª Câmara Criminal",
        numero_processo="0200281-54.2024.8.06.0303",
    )
    checa("pertinencia/criminal", p.camada, "descartado")
    # "Sociedade conjugal" não é societário.
    p = avaliar_pertinencia(
        "DIREITO DE FAMÍLIA. DIVÓRCIO. PARTILHA DE BENS DA SOCIEDADE CONJUGAL.",
        orgao_julgador="1ª Câmara Direito Privado",
        numero_processo="0111111-11.2024.8.06.0001",
    )
    checa("pertinencia/conjugal", p.camada, "descartado")

    # Segmentação com marcadores INLINE (é assim que o e-SAJ entrega).
    txt = ("EMENTA DIREITO EMPRESARIAL. APELAÇÃO. DISSOLUÇÃO PARCIAL. RECURSO DESPROVIDO. "
           + "Trata-se de apelação interposta contra sentença. " * 40
           + "É o relatório. VOTO Presentes os requisitos de admissibilidade. "
           + "A jurisprudência é firme. " * 40
           + "Ante o exposto, ACORDAM os Desembargadores integrantes da 3ª Câmara de "
             "Direito Privado, por unanimidade, em negar provimento ao recurso, nos "
             "termos do voto do Relator. DESEMBARGADORA CLEIDE ALVES DE AGUIAR "
             "Presidente do Órgão Julgador")
    sec = segmentar_acordao(txt)
    for s in ("ementa", "voto", "dispositivo"):
        if not sec[s]:
            falhas.append(f"  segmentacao: secao '{s}' vazia")
    if sec.get("_segmentacao") == "fallback_integral":
        falhas.append("  segmentacao caiu em fallback integral")
    checa("segmentacao/desfecho", classificar_desfecho(sec["dispositivo"]), "desprovido")

    col = extrair_colegiado(txt, sec["dispositivo"])
    checa("colegiado/votacao", col["votacao"], "unanimidade")
    checa("colegiado/presidente", col["presidente"], "CLEIDE ALVES DE AGUIAR")
    if "Câmara" not in (col["orgao_acordam"] or ""):
        falhas.append(f"  colegiado/orgao: {col['orgao_acordam']!r}")

    # Estatística.
    lo, hi = ic_wilson(4, 8)
    if not (0.15 < lo < 0.25 and 0.75 < hi < 0.85):
        falhas.append(f"  ic_wilson(4,8) = ({lo:.3f}, {hi:.3f})")
    bh = benjamini_hochberg([0.001, 0.02, 0.04, 0.3, 0.6])
    if sum(bh["rejeitadas"]) < 1:
        falhas.append(f"  BH não rejeitou nada: {bh}")
    a, b, ll, ok = beta_binomial_eb(np.array([3, 5, 8, 2]), np.array([10, 10, 12, 8]))
    if not np.isfinite(a + b) or a + b > 5_000:
        falhas.append(f"  beta_binomial_eb sem limite: alpha={a} beta={b}")

    # Limpeza de artefato de codificação.
    if "¿" in limpar_texto("I ¿ A omissão prevista no art. 1.022"):
        falhas.append("  limpar_texto não corrigiu o artefato ¿")

    # --- Anonimização (capítulo 4.1) -------------------------------------
    anon = Anonimizador(exigir_ner=False).preparar()
    entrada = ("ALPHA COMERCIO LTDA (CNPJ 11.222.333/0001-81), João (CPF 111.444.777-35), "
               "CPF sem pontuação 52998224725, R$ 1.250.000,00, a@b.com.br, "
               "processo 0175023-85.2018.8.06.0001, art. 1.085 do CC, "
               "Súmula 18 do TJCE, Lei nº 6.404/1976.")
    saida, rel_anon = anon.anonimizar(entrada)
    # O que NUNCA pode ser destruído: é o insumo da análise de precedentes, e a
    # v1 destruía número de processo achando que era RG (116/116 falsos positivos).
    for preservar in ("0175023-85.2018.8.06.0001", "art. 1.085",
                      "Súmula 18", "Lei nº 6.404/1976"):
        if preservar not in saida:
            falhas.append(f"  anonimizacao destruiu {preservar!r}")
    for categoria in ("CNPJ", "CPF", "EMAIL", "RAZAO_SOCIAL", "VALOR"):
        if not rel_anon["por_categoria"].get(categoria):
            falhas.append(f"  anonimizacao nao mascarou {categoria}")
    # CPF sem pontuação: a v1 não detectava e ainda afirmava efetividade.
    if rel_anon["por_categoria"].get("CPF", 0) < 2:
        falhas.append("  anonimizacao nao pegou CPF sem pontuacao")
    if not anon.auditar(saida)["limpo"]:
        falhas.append(f"  auditoria achou residuo: {anon.auditar(saida)['residuos']}")
    # Número que NÃO passa no dígito verificador não deve ser mascarado.
    s_falso, r_falso = Anonimizador(exigir_ner=False).preparar().anonimizar(
        "O código interno 12345678901 não é CPF.")
    if "12345678901" not in s_falso:
        falhas.append("  anonimizacao mascarou numero invalido no mod-11")
    # Pseudônimo estável: a mesma entidade, o mesmo rótulo.
    a2 = Anonimizador(exigir_ner=False).preparar()
    p1, _ = a2.anonimizar("CNPJ 11.222.333/0001-81 aqui.")
    p2, _ = a2.anonimizar("E o CNPJ 11.222.333/0001-81 de novo.")
    if re.search(r"\[CNPJ_\d+\]", p1).group(0) != re.search(r"\[CNPJ_\d+\]", p2).group(0):
        falhas.append("  pseudonimo instavel entre chamadas")

    # --- Critério de haveres (capítulo 3.1) ------------------------------
    for frase, esperado in [
        ("apuração por balanço de determinação, art. 606 do CPC", "balanco_determinacao"),
        ("adotou-se o fluxo de caixa descontado", "fluxo_caixa_descontado"),
        ("deve prevalecer o critério previsto no contrato social", "criterio_contratual"),
        ("inclusão do fundo de comércio", "fundo_de_comercio"),
    ]:
        if esperado not in classificar_criterio_haveres(frase):
            falhas.append(f"  criterio_haveres nao achou {esperado} em {frase[:36]!r}")

    # --- Deveres societários (etapa 1 da matriz) -------------------------
    for frase, esperado in [
        ("passou a recusar acesso aos livros contábeis", "obstrucao_informacao"),
        ("o pro labore do administrador foi majorado sem deliberação", "desvio_de_recursos"),
        ("houve impasse deliberativo com empate nas deliberações", "deadlock"),
        ("violação da cláusula de não-concorrência do acordo de sócios",
         "violacao_acordo_socios"),
    ]:
        if esperado not in classificar_deveres_violados(frase):
            falhas.append(f"  deveres nao achou {esperado} em {frase[:36]!r}")

    # --- Cláusulas de contrato social ------------------------------------
    contrato = ("CLÁUSULA DÉCIMA - DA EXCLUSÃO DE SÓCIO\nO sócio que praticar falta "
                "grave poderá ser excluído por justa causa mediante deliberação.\n\n"
                "CLÁUSULA DÉCIMA PRIMEIRA - DA APURAÇÃO DE HAVERES\nOs haveres serão "
                "apurados por balanço especial de determinação, com data-base na "
                "data da notificação.\n")
    cls = parse_clausulas(contrato)
    if len(cls) != 2:
        falhas.append(f"  parse_clausulas devolveu {len(cls)} clausulas, esperado 2")
    else:
        if "exclusao_socio" not in cls[0]["tipos"]:
            falhas.append(f"  clausula 1 tipos={cls[0]['tipos']}")
        if "apuracao_haveres" not in cls[1]["tipos"]:
            falhas.append(f"  clausula 2 tipos={cls[1]['tipos']}")
        if "balanco_determinacao" not in cls[1]["criterios_haveres"]:
            falhas.append(f"  clausula 2 haveres={cls[1]['criterios_haveres']}")

    # --- Linha do tempo: deveres vêm da SENTENÇA, não do contexto -------
    linha = extrair_linha_do_tempo(
        "Em 03/2023 houve impasse deliberativo. "
        "Em 20/06/2023 constatou-se desvio de recursos.")
    if len(linha) != 2:
        falhas.append(f"  linha_do_tempo devolveu {len(linha)} eventos, esperado 2")
    else:
        if linha[0]["deveres_sugeridos"] != ["deadlock"]:
            falhas.append(f"  evento 1 herdou dever do vizinho: "
                          f"{linha[0]['deveres_sugeridos']}")
        if linha[1]["deveres_sugeridos"] != ["desvio_de_recursos"]:
            falhas.append(f"  evento 2 herdou dever do vizinho: "
                          f"{linha[1]['deveres_sugeridos']}")
    # "15 de janeiro de 2023" não pode gerar evento de dia E de mês.
    if len(extrair_linha_do_tempo("Em 15 de janeiro de 2023 houve o ato.")) != 1:
        falhas.append("  linha_do_tempo duplicou data (dia + mes)")

    # --- Cotejo de Toulmin (método central) ------------------------------
    grade = cotejo_toulmin(
        {"alegacao": "a", "dados": "d", "garantia": "g", "respaldo": "r",
         "qualificador": "q", "refutacao": ""},
        {"alegacao": "a2", "dados": "d2", "garantia": "g2", "respaldo": "r2",
         "qualificador": "", "refutacao": "ref2"})
    est = {g["campo"]: g["estado"] for g in grade}
    if est["refutacao"] != "falta_no_acordao" or est["qualificador"] != "falta_no_caso":
        falhas.append(f"  cotejo_toulmin com estado errado: {est}")
    if not any(g["campo"] == "refutacao" and "DISTINGUISH" in g["operacao"]
               for g in grade):
        falhas.append("  cotejo_toulmin sem a operacao de distinguish na refutacao")

    # --- QUALIFICADOR CALIBRADO (a contribuição do trabalho) -------------
    # 3/3 não autoriza "imperativo": o IC inferior de 3/3 é 0,44. É a diferença
    # entre modalizar com dado e modalizar com anedota.
    c33 = calibrar_qualificador(3, 3, taxa_base=0.48)
    checa("qualificador/n_minimo", c33["faixa"], "sem_base_empirica")
    if any("imperativo" in e for e in c33["expressoes_admitidas"]):
        falhas.append("  qualificador admitiu 'imperativo' com n=3")
    # Evidência forte de verdade alcança a faixa alta.
    c = calibrar_qualificador(28, 30, taxa_base=0.48)
    checa("qualificador/forte", c["faixa"], "forte")
    # Tese contra-majoritária tem faixa própria e alerta.
    cm = calibrar_qualificador(6, 30, taxa_base=0.48)
    checa("qualificador/minoritario", cm["faixa"], "minoritario")
    if not cm["alerta_overclaim"]:
        falhas.append("  tese minoritaria sem alerta de overclaim")
    # IC que cruza 50% é controvertido, ainda que a taxa pontual seja alta.
    checa("qualificador/controvertido",
          calibrar_qualificador(20, 30, taxa_base=0.48)["faixa"], "controvertido")
    # Comparação com a taxa base do corpus.
    if "Abaixo" not in cm.get("comparacao_com_base", ""):
        falhas.append(f"  comparacao_com_base errada: {cm.get('comparacao_com_base')}")

    # A auditoria tem de pegar a minuta que modaliza além dos dados.
    aud = auditar_qualificador(
        "A exclusão é inequivocamente devida e impõe-se de forma inafastável.", cm)
    if not aud["overclaim"]:
        falhas.append("  auditar_qualificador nao detectou overclaim")
    if auditar_qualificador("Há fundamento para o acolhimento.", cm)["overclaim"]:
        falhas.append("  auditar_qualificador acusou overclaim em texto sóbrio")
    # A expressão LITERALMENTE vedada tem de ser pega, mesmo sem advérbio.
    if not auditar_qualificador(
            "A pretensão não comporta solução diversa.", cm)["overclaim"]:
        falhas.append("  auditar_qualificador ignorou expressao vedada")
    if not auditar_qualificador("É de rigor o provimento.", cm)["overclaim"]:
        falhas.append("  auditar_qualificador ignorou expressao de faixa superior")
    # Contagem impossível tem de FALHAR, não degradar.
    for kk, nn in ((10, 5), (-3, 10)):
        try:
            calibrar_qualificador(kk, nn)
            falhas.append(f"  calibrar_qualificador aceitou k={kk}, n={nn}")
        except ValueError:
            pass
    # Auditoria com calibração ausente não deve explodir.
    for cal in (None, {}):
        try:
            auditar_qualificador("texto qualquer", cal)
        except Exception as e:
            falhas.append(f"  auditar_qualificador({cal!r}) levantou {e!r}")

    # --- Papel do acórdão: garantia autônoma x respaldo ------------------
    checa("papel/garantia_autonoma",
          classificar_papel_do_acordao(
              "O critério deve ser o fluxo de caixa descontado, afastando o "
              "balanço de determinação.")["papel"], "garantia_autonoma")
    checa("papel/respaldo",
          classificar_papel_do_acordao(
              "Mantida a sentença que reconheceu a dissolução da sociedade de "
              "fato entre os conviventes.")["papel"], "respaldo")

    # --- Cotejo FIRAC (camada estrutural, compatibilidade) --------------
    estados = {g["campo"]: g["estado"] for g in cotejo_firac(
        {"facts": "f", "issue": "i", "rule": "r", "analysis": "", "conclusion": "c"},
        {"facts": "f2", "issue": "i2", "rule": "r2", "analysis": "a2",
         "conclusion": ""})}
    if estados["analysis"] != "falta_no_acordao" or estados["conclusion"] != "falta_no_caso":
        falhas.append(f"  cotejo_firac com estado errado: {estados}")

    # --- Rodapé do e-SAJ x citação de precedente (recoleta 14/08/2026) ---
    # A citação de jurisprudência dentro do voto casa RX_RODAPE_ESAJ. Ela não
    # pode ser lida como rodapé nem servir de ponto de corte: fazê-lo truncava
    # 133 de 172 registros e trocava órgão, relator e data pelos do precedente.
    _NUM = "0003851-16.2013.8.06.0045"
    _CITACAO = ("(Apelacao Civel - 0000194-97.2002.8.06.0030, Rel. "
                "Desembargador(a) FULANO DE TAL, 13\u00aa C\u00e2mara Direito Privado, "
                "data do julgamento: 27/09/2016, data da publicacao: 27/09/2016)")
    _TEXTO_CIT = ("EMENTA. Dissolucao parcial. " + _CITACAO +
                  " Prosseguindo, tenho que a sentenca merece reparo. Ante o "
                  "exposto, conheco do recurso para lhe dar provimento. E como "
                  "voto. Fortaleza, data da assinatura digital. DESEMBARGADOR "
                  "JOSE RICARDO Relator")
    checa("rodape/citacao_nao_e_rodape",
          extrair_rodape_esaj(_TEXTO_CIT, _NUM), {})
    _t, _d = truncar_no_rodape_esaj(_TEXTO_CIT, _NUM)
    checa("cauda/nao_corta_em_citacao", _d["cortado"], False)
    checa("cauda/texto_intacto", _t, _TEXTO_CIT)
    checa("cauda/motivo_citacao", _d["motivo"], "rodape_nao_cita_o_proprio_processo")

    # Rodapé autêntico (cita o próprio processo) sem sinal de espuriedade na
    # cauda: lê os metadados, mas NÃO corta a assinatura do relator.
    _RODAPE_OK = ("(Apelacao Civel - " + _NUM + ", Rel. Desembargador(a) "
                  "JOSE RICARDO, 1\u00aa C\u00e2mara Direito Privado, data do julgamento: "
                  "10/09/2024, data da publicacao: 11/09/2024)")
    _TEXTO_OK = "EMENTA. Dissolucao parcial. " + _RODAPE_OK + \
                " Fortaleza, 10 de setembro de 2024. DESEMBARGADOR JOSE RICARDO Relator"
    _r = extrair_rodape_esaj(_TEXTO_OK, _NUM)
    checa("rodape/proprio_processo_orgao", _r.get("orgao_julgador"),
          canonicalizar_orgao("1\u00aa Camara Direito Privado"))
    checa("rodape/proprio_processo_data", _r.get("data_julgamento"), "10/09/2024")
    _t2, _d2 = truncar_no_rodape_esaj(_TEXTO_OK, _NUM)
    checa("cauda/assinatura_legitima_preservada", _d2["cortado"], False)
    checa("cauda/motivo_sem_sinal", _d2["motivo"], "cauda_sem_sinal_de_espuriedade")

    # Cauda espúria de verdade (participante repetido) segue sendo cortada.
    _ESPURIA = (" Ante o exposto, ACORDAM os Desembargadores integrantes da 3a "
                "Camara de Direito Privado em dar provimento ao apelo. "
                "Participaram do julgamento MARIA DAS DORES, JOAO DA SILVA e "
                "MARIA DAS DORES. Fortaleza, dia e hora da assinatura digital.")
    _t3, _d3 = truncar_no_rodape_esaj(_TEXTO_OK + _ESPURIA, _NUM)
    checa("cauda/espuria_ainda_cortada", _d3["cortado"], True)
    if "participante_repetido" not in " ".join(_d3["sinais_cauda"]):
        falhas.append(f"  cauda espuria sem sinal esperado: {_d3['sinais_cauda']}")

    # --- Tribunal por segmento CNJ --------------------------------------
    checa("tribunal/stj", tribunal_de({"numero_processo": "1234567-89.2023.3.00.0000"}), "stj")
    checa("tribunal/tjce", tribunal_de({"numero_processo": "0175023-85.2018.8.06.0001"}), "tjce")

    if falhas:
        print(f"FALHOU — {len(falhas)} problema(s):")
        print("\n".join(falhas))
        return 1
    print("jurimetria.py — autoteste OK (todos os casos que a versão anterior errava).")
    return 0


if __name__ == "__main__":
    raise SystemExit(_autoteste())
