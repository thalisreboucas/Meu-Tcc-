# Jurimetria e modelos de linguagem de grande escala em acórdãos societários do TJCE, 2015–2026: da extração argumentativa à calibração da linguagem modal

**Autor:** Thalis Rebouças
**Orientador:** Prof. Dr. Rafael Braz Azevedo Farias
**Curso:** Bacharelado em Estatística, Departamento de Estatística e Matemática Aplicada, Centro de Ciências, Universidade Federal do Ceará (UFC)
**Ano:** 2026

Este repositório reúne o código, os dados processados e os resultados do Trabalho de Conclusão de Curso, para que as análises possam ser reproduzidas.

---

## Resumo

Este trabalho propõe e avalia um método para converter jurisprudência em argumento verificável, aplicando o modelo de argumentação de Toulmin a acórdãos de Direito Societário do Tribunal de Justiça do Estado do Ceará (TJCE) sobre quebra do vínculo societário. A contribuição central é a calibração empírica do qualificador: a expressão modal admissível numa petição resulta do limite inferior do intervalo de confiança de Wilson da taxa de acolhimento entre precedentes semelhantes. Foram coletados 1.221 acórdãos do e-SAJ entre 2015 e 2026, dos quais 422 foram analisados. A auditoria do corpus corrigiu dois defeitos opostos na extração do desfecho, e a concordância entre o desfecho lido no dispositivo e o declarado na ementa é de 92,0% (κ = 0,863). A taxa de acolhimento é de 37,2% (IC 95%: 32,6% a 42,2%) e cai de 57,1% no conflito de competência a 15,4% nos embargos de declaração, ordem que reproduz a devolutividade de cada recurso. Dos dezessete testes submetidos ao controle de Benjamini-Hochberg, dois são rejeitados: classe processual (q = 0,0068) e ano de julgamento (q = 0,036), não separáveis neste corpus. Não há evidência de que câmara, relator ou tese expliquem o desfecho. A calibração classifica seis tópicos como controvertidos e dois como minoritários, vedando linguagem peremptória em todos. A contribuição é metodológica, e o desfecho se associa ao rito que veicula o recurso, não à tese nem ao gabinete.

**Palavras-chave:** Jurimetria. Direito Societário. Modelo de Toulmin. Argumentação Jurídica. Processamento de Linguagem Natural. Dissolução Parcial de Sociedade.

---

## Conteúdo do repositório

| Pasta ou arquivo | O que contém |
|---|---|
| `TCC_Thalis_Reboucas.pdf` | Versão final do trabalho |
| `codigo/` | *Pipeline* em Python: coleta, triagem, segmentação, extração de Toulmin, estatística e calibração |
| `codigo/jurimetria.py` | Módulo comum com todas as regras de decisão e o autoteste (`--teste`) |
| `resultados/` | Resultados agregados: `jurimetria.json`, `metricas_extracao.json`, `dependencia_e_kappa.json`, razões de chances, encolhimento por relator, taxas por classe, câmara, relator, comarca, ano e votação, e as tabelas em LaTeX |
| `figuras/` | Figuras do capítulo de resultados |
| `latex_overleaf/` | Fonte LaTeX do trabalho (modelo ABNT/UFC); compile com `compilar_local.bat` ou no Overleaf |

**Não incluídos:** o corpus curado (`dados/processados/`), as extrações por acórdão e o relatório de coleta, porque reproduzem o texto dos acórdãos com o nome das partes; os 1.221 PDFs de inteiro teor (cerca de 570 MB, disponíveis no portal de jurisprudência do TJCE); o cache de respostas do modelo de linguagem; e qualquer arquivo de credenciais (`.env`). O corpus pode ser regenerado com `01_coletar.py` (seção abaixo).

---

## Como reproduzir

Requisitos: Python 3.10 ou superior.

```bash
cd codigo
pip install -r requirements.txt

# Autoteste: precisa passar antes de qualquer análise
python jurimetria.py --teste
```

### Reprocessar a partir do corpus curado

Requer o corpus em `dados/processados/`, gerado pela coleta.

```bash
# Análise completa (tópicos, jurimetria, dossiê e tabelas)
python 02_analisar.py --etapa tudo

# Sem nenhuma chamada a modelo de linguagem (100% determinístico)
python 02_analisar.py --etapa topicos --etapa jurimetria --etapa dossie --sem-llm

# Dependência entre acórdãos do mesmo processo e kappa de Cohen
python 10_dependencia_e_kappa.py --camadas nucleo

# Métricas da extração por modelo de linguagem
python 09_metricas_extracao.py
```

### Extração de Toulmin com o modelo usado no trabalho

A extração reportada no capítulo 6 usou `qwen2.5:7b-instruct`, servido localmente pelo Ollama, temperatura 0,0, janela de contexto de 8.192 tokens.

```bash
ollama pull qwen2.5:7b-instruct
python 02_analisar.py --etapa teses --provedor ollama --modelo qwen2.5:7b-instruct --num-ctx 8192
```

### Coleta do zero (opcional, demorada)

```bash
python 01_coletar.py --etapa buscar     # e-SAJ/TJCE, navegador visível
python 01_coletar.py --etapa pdf
python 01_coletar.py --etapa extrair
python 01_coletar.py --etapa curar
```

Todos os procedimentos com simulação usam semente fixa 42.

---

## Dados pessoais

Os acórdãos são documentos públicos. No corpus, CPF e CNPJ foram substituídos por regra determinística com validação de dígito verificador. Nomes de magistrados foram mantidos, por serem variáveis de análise e constarem da publicação oficial.

---

## Como citar

REBOUÇAS, Thalis. **Jurimetria e modelos de linguagem de grande escala em acórdãos societários do TJCE, 2015–2026**: da extração argumentativa à calibração da linguagem modal. 2026. Trabalho de Conclusão de Curso (Bacharelado em Estatística) – Centro de Ciências, Universidade Federal do Ceará, Fortaleza, 2026.
