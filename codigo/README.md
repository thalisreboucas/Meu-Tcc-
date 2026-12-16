# Pipeline — IA aplicada ao contencioso societário (TJCE + STJ)

Três scripts e um módulo comum, alinhados à matriz metodológica do projeto.

| arquivo | matriz | o que faz |
|---|---|---|
| `jurimetria.py` | — | módulo comum: Toulmin, calibração do qualificador, anonimização, estatística |
| `01_coletar.py` | etapa 3 (entrada) | e-SAJ/TJCE + SCON/STJ → PDF → texto → corpus curado |
| `02_analisar.py` | etapa 3 (processo) | Toulmin por acórdão → tópicos de semelhança → jurimetria → dossiê e tabelas |
| `03_peca.py` | etapas 1, 2 e 4 | caso concreto → anonimização, cláusulas, linha do tempo, refutação adversarial, cotejo, seção DO DIREITO |

`jurimetria.py` é biblioteca, não etapa. É onde vivem as regras que antes
existiam em três a seis versões divergentes espalhadas por 22 scripts.

---

## Instalação

```bash
pip install -r requirements.txt

# OBRIGATÓRIO para 03_peca.py — anonimização (capítulo 5.1).
# O script FALHA sem isso, de propósito.
python -m spacy download pt_core_news_lg     # recomendado (~570 MB)
python -m spacy download pt_core_news_sm     # mínimo aceitável (~20 MB)

# Opcional: OCR de PDF digitalizado
sudo apt install ocrmypdf tesseract-ocr-por     # Linux
choco install tesseract                          # Windows

# Chave da Groq (nunca versione)
echo 'GROQ_API_KEY=sua_chave' > .env
```

Antes de qualquer coisa, sempre:

```bash
python jurimetria.py --teste
```

O autoteste cobre os casos concretos que a versão anterior errava: as formas
reais do dispositivo do TJCE, nomes de relator com portaria, artigos com
conjunção e inciso, "cláusula penal" não descartando acórdão societário,
segmentação com marcadores inline, extração do presidente do colegiado,
anonimização preservando número de processo, e a linha do tempo não herdando o
dever violado da frase vizinha.

---

## Parte A — o corpus de precedentes

```bash
# TESTE O STJ ISOLADO PRIMEIRO. O endpoint do SCON não pôde ser verificado
# na máquina onde este código foi escrito (403 em faixa de datacenter), então a
# primeira execução é um smoke test.
python 01_coletar.py --etapa stj --termos '"balanço de determinação"' --max-paginas-stj 1

# Se vier zero e existir logs/stj_sem_parse_*.txt, o layout do SCON mudou ou
# houve bloqueio — abra o arquivo antes de concluir que não há resultado.

python 01_coletar.py --etapa buscar     # e-SAJ/TJCE, Chrome visível, ~1-3 h
python 01_coletar.py --etapa stj        # SCON/STJ, ~10-20 min
python 01_coletar.py --etapa pdf        # ~2-4 h, só TJCE
python 01_coletar.py --etapa extrair    # ~20-40 min
python 01_coletar.py --etapa curar      # segundos

python 02_analisar.py --etapa tudo      # teses, tópicos, jurimetria, dossiê, tabelas
```

Reprocessar sem recoletar (usa os PDFs que já estão no disco):

```bash
python 01_coletar.py --etapa extrair --etapa curar
python 02_analisar.py --etapa tudo
```

Rodar sem nenhuma chamada de LLM (100% determinístico, tópicos piores):

```bash
python 02_analisar.py --etapa topicos --etapa jurimetria --etapa dossie --sem-llm
```

---

## Parte B — do caso concreto à peça

```bash
python 03_peca.py --modo init --caso-id alpha-2026
```

Coloque em `dados/casos/alpha-2026/` (leia o `LEIA-ME.md` que o init cria):

| arquivo | o que é |
|---|---|
| `contrato_social.*` | contrato social ou estatuto vigente |
| `acordo_socios.*` | acordo de sócios, cotistas ou acionistas |
| `relato_fatico.*` | a narrativa do impasse, em prosa, **com datas** |
| `atas/`, `emails/`, `balancos/` | prova documental |

Aceita `.txt`, `.md`, `.pdf`, `.docx`.

```bash
python 03_peca.py --modo fatos     --caso-id alpha-2026   # etapa 1 da matriz
python 03_peca.py --modo clausulas --caso-id alpha-2026   # etapa 2
python 03_peca.py --modo paradigma --caso-id alpha-2026   # etapa 3 + qualificador calibrado
python 03_peca.py --modo refutacao --caso-id alpha-2026   # Rebuttal adversarial
python 03_peca.py --modo direito   --caso-id alpha-2026   # etapa 4
python 03_peca.py --modo tudo      --caso-id alpha-2026

# Consulta rápida, sem montar pasta de caso:
python 03_peca.py --modo consulta --caso "descrição do conflito"
```

**Leia sempre o `CHECKLIST_REVISAO.md` antes do `DO_DIREITO.md`.** Os
bloqueadores no topo do checklist são o que o pipeline detectou de errado na
própria saída: precedente inventado, citação que não existe no documento, data
que o modelo criou, cotejo parcial apresentado como aderência, valor monetário
que o modelo reconstruiu depois de mascarado.

---

## Sigilo empresarial e LGPD (capítulo 5.1)

Nenhum documento de cliente sai da máquina em claro. `03_peca.py` anonimiza
**antes** de qualquer chamada de API:

| mascarado | preservado |
|---|---|
| nomes de pessoas e organizações (NER) | número de processo CNJ |
| razão social (por sufixo societário) | artigo de lei, súmula, tema |
| CPF e CNPJ, **com validação de módulo 11**, formatados ou não | nome do relator, do presidente e dos vogais |
| e-mail, telefone, CEP, OAB, conta bancária, chave PIX | ordem de grandeza dos valores (`[VALOR_ORDEM_7]` = milhões) |
| valores monetários | |

Três decisões que valem explicar na banca:

1. **Falha em vez de degradar.** Sem o modelo de NER instalado, o script para. A
   v1 capturava o erro, emitia um `warning` e seguia com `usar_ner = False` —
   resultado: o corpus declarava anonimização e entregou **zero** nomes
   anonimizados em 622 acórdãos, com nomes de partes e razões sociais intactos.
   Para assumir o risco conscientemente: `--permitir-sem-anonimizar`.

2. **Valida dígito verificador.** CPF e CNPJ só são mascarados se passarem no
   módulo 11. Sem isso, o regex de "RG" da v1 destruía **número de processo de
   precedente citado** — 116 de 116 hits eram falso positivo, e o dano caía
   justamente sobre o insumo da análise de precedentes.

3. **Pseudônimo estável.** A mesma entidade recebe sempre o mesmo rótulo. Sem
   isso a peça fica ilegível (`[NOME] processou [NOME] e [NOME]`) e o cotejo
   perde a identidade dos atores.

O mapa pseudônimo → original fica **só** em
`dados/casos/<id>/_saida/mapa_anonimizacao.json`, na sua máquina. Não versione e
não envie a ninguém. O `.gitignore` que o `--modo init` cria já cobre a pasta.

---

## Revisão humana (capítulo 5.3)

O `CHECKLIST_REVISAO.md` é o operacional do *human-in-the-loop* — sem ele, a
expressão é retórica. Ele traz:

- **Bloqueadores detectados automaticamente**, com três estados distintos para
  cada citação: conferida, **não existe no documento**, e *não verificada*.
  Tratar "não verificada" como aprovação é o erro que treina o revisor a ignorar
  a lista.
- **Conferência jurídica obrigatória** — 13 itens que nenhum pipeline pode
  validar: vigência do dispositivo, superação do precedente, cumprimento do
  procedimento prévio que o contrato exige, prescrição, competência.
- **Fragilidades que o próprio pipeline apontou** e **provas a produzir**.

---

## Decisões metodológicas que precisam constar do texto

1. **Dois tribunais, um corpus.** O TJCE aplica a tese; o STJ a fixa. A
   controvérsia do capítulo 3.1 é federal e não se resolve lendo só o TJCE. Os
   dois ficam no mesmo arquivo, distinguidos por `tribunal`, porque o cotejo
   precisa recuperar tese e aplicação na mesma consulta. `03_peca.py` recupera
   separadamente por tribunal de propósito — um ranking único costuma devolver
   só um dos dois.

2. **Toulmin é o método; FIRAC é camada estrutural.** O cotejo do art. 489, §1º,
   VI compara caso e precedente elemento a elemento, e a comparação das
   **refutações** é literalmente a operação de *distinguish* — algo que uma grade
   FIRAC não tem campo para fazer. FIRAC permanece só para descrever a anatomia
   do acórdão (relatório, fundamentação, dispositivo).

2b. **O QUALIFICADOR É CALIBRADO, NÃO ASSERIDO.** É a contribuição original do
   trabalho. Toulmin identifica o *qualifier* como elemento necessário e não dá
   critério para escolhê-lo; na prática forense escreve-se "inequivocamente"
   independentemente de a tese ganhar em 80% ou em 25% dos casos semelhantes.
   Aqui a expressão modal admissível é função do **limite inferior** do IC de
   Wilson da taxa de acolhimento dos precedentes semelhantes: afirmar força exige
   que o pior cenário compatível com os dados ainda a sustente. As faixas são
   convenção declarada (`ESCALA_QUALIFICADOR`), não achado — precisam constar do
   texto do TCC como escolha justificada. O texto gerado é auditado contra a
   faixa, e o `overclaim` vira bloqueador no checklist.

2c. **A refutação é gerada adversarialmente, em chamada separada.** Pedir ao
   mesmo modelo que sustente e refute na mesma chamada produz refutação de palha:
   ele já está condicionado a defender e escreve a versão mais fácil de derrubar.
   O `--modo refutacao` põe o modelo no papel do réu e lhe entrega os precedentes
   **desfavoráveis**, recuperados de propósito — coisa que RAG jurídico
   normalmente não faz, e é por isso que produz peça confiante e vulnerável.

3. **Fonte do texto.** O inteiro teor do PDF é primário no TJCE; o texto do modal
   entra só na falta dele, marcado em `fonte_texto`. No STJ a fonte é o SCON
   (ementa + campo "Acórdão"), marcada como tal.

4. **Denominador da taxa de acolhimento.** Exclui `indeterminado` e
   `nao_conhecido`. Recurso não conhecido não tem mérito julgado.

5. **Máscara anti-vazamento.** `MASCARA_DESFECHO` é derivada de `REGRA_DESFECHO`
   por construção — é impossível deixar passar um token que o rotulador usa para
   decidir. Aplicada antes de qualquer cálculo de similaridade, inclusive na
   recuperação de paradigma: senão acórdãos se agrupam pelo desfecho, não pela
   tese.

6. **Agrupamento pela estrutura do argumento, não pelos fatos.** Os tópicos usam
   `alegacao + garantia + respaldo + refutacao`; os `dados` ficam **fora** de
   propósito. Incluir os fatos faz o agrupamento reunir casos do mesmo ramo de
   atividade em vez de casos da mesma tese. Incluir a **refutação** é o que separa
   dois grupos que sustentam a mesma conclusão por caminhos com limites
   diferentes — e é essa distinção que a peça usa para fazer *distinguish*.

7. **Encolhimento.** `kappa` só é interpretável quando há heterogeneidade
   detectável. Sob homogeneidade a verossimilhança marginal cresce
   monotonicamente com `kappa`, e o valor pontual é artefato do otimizador. O
   script emite aviso e o dossiê o reproduz — não cite kappa no texto quando o
   aviso aparecer.

8. **Multiplicidade.** Todos os p-valores entram numa única correção de
   Benjamini-Hochberg. O que não sobrevive a FDR 5% não é achado.

9. **Associação, não causa.** As características do caso são lidas da ementa, que
   o julgador redige depois de decidir. Vale também para o critério de apuração
   de haveres: ele é escolhido depois de resolvido o mérito.

10. **Imputação de conduta.** A linha do tempo calcula o dever violado **só sobre
    a sentença que contém a data**, nunca sobre a vizinhança. Herdar o dever da
    frase ao lado é atribuir conduta ao ato errado — numa petição, acusação
    indevida.

---

## Onde mexer quando algo mudar

| quero | mexo em |
|---|---|
| adicionar termo de busca no TJCE | `01_coletar.py` → `TERMOS_BUSCA` (mantenha as aspas) |
| adicionar termo de busca no STJ | `01_coletar.py` → `TERMOS_STJ` |
| mudar o recorte temático | `jurimetria.py` → `LEXICO_NUCLEO`, `LEXICO_AMPLO`, `MARCADORES_OUTRA_MATERIA` |
| mudar a regra de desfecho | `jurimetria.py` → `REGRA_DESFECHO` (a máscara se ajusta sozinha) |
| adicionar critério de apuração | `jurimetria.py` → `CRITERIOS_HAVERES` |
| adicionar dever societário | `jurimetria.py` → `DEVERES_SOCIETARIOS` |
| adicionar tipo de cláusula | `jurimetria.py` → `TIPOS_CLAUSULA` |
| ampliar a anonimização | `jurimetria.py` → `Anonimizador` |
| ajustar granularidade dos tópicos | `02_analisar.py --min-topico N --topicos-alvo N` |
| mudar a estrutura da peça | `03_peca.py` → `PROMPT_DIREITO` |
| mudar as faixas de modalização | `jurimetria.py` → `ESCALA_QUALIFICADOR` |
| mudar as matérias de garantia autônoma | `jurimetria.py` → `MATERIAS_GARANTIA_AUTONOMA` |
| mudar a simulação de defesa | `03_peca.py` → `PROMPT_REFUTACAO` |
| trocar de modelo de LLM | `--modelo`, ou `MODELO_LLM` no ambiente |
| trocar de embedding | `MODELO_EMB` no ambiente |
| mudar a paleta | `jurimetria.py` → constantes `COR_*` |

Depois de mexer em `REGRA_DESFECHO`, `CRITERIOS_HAVERES` ou `DEVERES_SOCIETARIOS`,
rode `python jurimetria.py --teste` antes de reprocessar. O autoteste verifica
que a máscara continua cobrindo o rotulador — é essa verificação que impede o
vazamento de voltar.

---

## Custo e cache

Toda chamada de LLM é cacheada por SHA-256 de `(provedor, modelo, temperatura,
prompt)` em `resultados/cache_llm/`. Reexecutar sem mudar o prompt é grátis;
mudar o prompt recobra só o que mudou. A v1 cacheava por ID de acórdão — trocar o
prompt ou o modelo não invalidava nada, e o checkpoint virava mistura silenciosa
de versões.

Ordem de grandeza com a Groq: `--etapa teses` sobre ~200 acórdãos leva 15-25 min
e cabe no free tier diário. `03_peca.py --modo tudo` num caso leva 2-5 min.
