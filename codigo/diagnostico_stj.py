"""
diagnostico_stj.py — descobre por que a etapa STJ voltou vazia e o que mudou.

CONTEXTO. Em 19/08/2026 a `--etapa stj` retornou "+0 novos" com oito arquivos de
log BYTE A BYTE IDÊNTICOS (mesmo md5), todos contendo apenas o formulário de
pesquisa — nenhum resultado. O rodapé da página informa "Versão 5.1.19.2 de
05/08/2026": o SCON foi atualizado, e a nova versão provavelmente renderiza os
resultados por JavaScript, de modo que o GET simples do `requests` recebe só a
casca da aplicação.

Este script NÃO coleta nada. Ele só produz evidência para consertar o parser:

  1. testa os dois hosts conhecidos (scon. e processo.stj.jus.br);
  2. compara o HTML do `requests` com o HTML renderizado pelo navegador;
  3. espera de verdade pelos resultados, em vez de dormir um tempo fixo;
  4. registra as chamadas XHR/fetch que a página faz — é ali que está o
     endereço real dos dados, se houver;
  5. salva tudo em logs/diag_stj/ para leitura.

USO (janela do Chrome fica visível, de propósito):

    cd C:\\Users\\thali\\Desktop\\TCC_Thalis_Jurimetria\\codigo
    python diagnostico_stj.py

Se aparecer captcha ou aviso de cookies, resolva na janela: o script espera.
"""
from __future__ import annotations
import json, pathlib, re, sys, time
from urllib.parse import urlencode

RAIZ = pathlib.Path(__file__).resolve().parent.parent
DIAG = RAIZ / "logs" / "diag_stj"
DIAG.mkdir(parents=True, exist_ok=True)

TERMO = '"dissolução parcial de sociedade"'
HOSTS = [
    "https://scon.stj.jus.br/SCON/pesquisar.jsp",
    "https://processo.stj.jus.br/SCON/pesquisar.jsp",
    "https://processo.stj.jus.br/SCON/",
]
PARAMS = {"b": "ACOR", "livre": TERMO, "p": "true", "tp": "T", "l": "10", "i": "1"}

#: Sinais de que a página TEM resultado. Qualquer um basta.
SINAIS_RESULTADO = [
    r"\bdocumentos?\s+(?:encontrado|localizado)",
    r"\n\s*Processo\s*[:\n]",
    r"\bRelator\(a\)\s*:",
    r"\bEmenta\s*:",
]
#: Sinais de que a página é só o formulário.
SINAIS_FORMULARIO = [r"Adicionar outra norma", r"Jurisprudência em Teses",
                     r"Pesquisa Pronta", r"Avalie nosso serviço"]


def _texto(html: str) -> str:
    from bs4 import BeautifulSoup
    return BeautifulSoup(html, "html.parser").get_text("\n", strip=True)


def _classificar(texto: str) -> dict:
    res = {s: bool(re.search(s, texto, re.I)) for s in SINAIS_RESULTADO}
    form = {s: bool(re.search(s, texto, re.I)) for s in SINAIS_FORMULARIO}
    m = re.search(r"([\d.]+)\s*documentos?\s*(?:encontrado|localizado)", texto, re.I)
    return {
        "tem_resultado": any(res.values()),
        "parece_formulario_vazio": sum(form.values()) >= 2 and not any(res.values()),
        "n_documentos_declarado": m.group(1) if m else None,
        "sinais_resultado": res,
        "chars": len(texto),
    }


# ---------------------------------------------------------------------------
def teste_requests() -> list[dict]:
    import requests
    saida = []
    for host in HOSTS:
        reg = {"host": host, "metodo": "requests"}
        try:
            r = requests.get(host, params=PARAMS, timeout=60, headers={
                "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                               "AppleWebKit/537.36 (KHTML, like Gecko) "
                               "Chrome/124.0 Safari/537.36"),
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Language": "pt-BR,pt;q=0.9",
            })
            reg["status"] = r.status_code
            reg["url_final"] = r.url
            reg["redirecionou"] = r.url.split("?")[0] != host
            r.encoding = r.apparent_encoding or "iso-8859-1"
            texto = _texto(r.text)
            reg.update(_classificar(texto))
            nome = re.sub(r"\W+", "_", host)[-40:]
            (DIAG / f"requests_{nome}.html").write_text(r.text, encoding="utf-8",
                                                        errors="replace")
            (DIAG / f"requests_{nome}.txt").write_text(texto, encoding="utf-8")
        except Exception as e:
            reg["erro"] = f"{type(e).__name__}: {e}"
        saida.append(reg)
        print(f"  requests {host} -> {reg.get('status', reg.get('erro'))} | "
              f"resultado={reg.get('tem_resultado')}")
    return saida


def teste_navegador() -> list[dict]:
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC

    op = Options()
    op.add_argument("--start-maximized")
    op.add_argument("--lang=pt-BR")
    # captura de rede: é aqui que aparece o endpoint real da nova versão
    op.set_capability("goog:loggingPrefs", {"performance": "ALL", "browser": "ALL"})
    drv = webdriver.Chrome(options=op)
    saida = []
    try:
        for host in HOSTS:
            reg = {"host": host, "metodo": "selenium"}
            url = f"{host}?{urlencode(PARAMS)}"
            try:
                drv.get(url)
                # espera de verdade: até 25 s por QUALQUER sinal de resultado
                achou = False
                fim = time.time() + 25
                while time.time() < fim:
                    txt = _texto(drv.page_source)
                    if any(re.search(s, txt, re.I) for s in SINAIS_RESULTADO):
                        achou = True
                        break
                    time.sleep(1.0)
                texto = _texto(drv.page_source)
                reg["esperou_ate_aparecer"] = achou
                reg["url_final"] = drv.current_url
                reg.update(_classificar(texto))
                nome = re.sub(r"\W+", "_", host)[-40:]
                (DIAG / f"selenium_{nome}.html").write_text(drv.page_source,
                                                            encoding="utf-8")
                (DIAG / f"selenium_{nome}.txt").write_text(texto, encoding="utf-8")

                # ---- chamadas de rede feitas pela página --------------------
                chamadas = []
                for entrada in drv.get_log("performance"):
                    try:
                        msg = json.loads(entrada["message"])["message"]
                    except Exception:
                        continue
                    if msg.get("method") != "Network.responseReceived":
                        continue
                    r = msg["params"]["response"]
                    tipo = msg["params"].get("type", "")
                    if tipo in ("XHR", "Fetch") or "json" in (r.get("mimeType") or ""):
                        chamadas.append({"url": r.get("url"), "status": r.get("status"),
                                         "mime": r.get("mimeType"), "tipo": tipo})
                reg["chamadas_xhr"] = chamadas[:40]
                reg["n_chamadas_xhr"] = len(chamadas)
                print(f"  selenium {host} -> resultado={reg.get('tem_resultado')} "
                      f"| XHR={len(chamadas)}")

                # ---- se não achou, tenta preencher o formulário na mão -------
                if not reg["tem_resultado"]:
                    for seletor in ('input[name="livre"]', "#livre",
                                    'input[id*="livre"]', 'input[type="search"]'):
                        try:
                            campo = WebDriverWait(drv, 4).until(
                                EC.presence_of_element_located((By.CSS_SELECTOR, seletor)))
                            campo.clear()
                            campo.send_keys(TERMO)
                            campo.submit()
                            time.sleep(6)
                            texto2 = _texto(drv.page_source)
                            c2 = _classificar(texto2)
                            reg["submissao_manual"] = {"seletor": seletor, **c2}
                            (DIAG / f"selenium_form_{nome}.txt").write_text(
                                texto2, encoding="utf-8")
                            print(f"     submissão via {seletor} -> "
                                  f"resultado={c2['tem_resultado']}")
                            if c2["tem_resultado"]:
                                break
                        except Exception:
                            continue
            except Exception as e:
                reg["erro"] = f"{type(e).__name__}: {e}"
                print(f"  selenium {host} -> ERRO {reg['erro']}")
            saida.append(reg)
    finally:
        input("\n  >> Olhe a janela do Chrome. Enter para fechar e gravar o relatório...")
        drv.quit()
    return saida


def main() -> int:
    print("DIAGNÓSTICO DO SCON/STJ\n")
    print("1) HTTP simples (requests)")
    r1 = teste_requests()
    print("\n2) Navegador com espera real e captura de rede")
    try:
        r2 = teste_navegador()
    except Exception as e:
        print(f"  falhou ao abrir o Chrome: {type(e).__name__}: {e}")
        r2 = [{"erro": f"{type(e).__name__}: {e}"}]

    rel = {"gerado_em": time.strftime("%Y-%m-%dT%H:%M:%S"), "termo": TERMO,
           "params": PARAMS, "requests": r1, "selenium": r2}
    (DIAG / "relatorio.json").write_text(
        json.dumps(rel, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n" + "=" * 66)
    ok_req = [x for x in r1 if x.get("tem_resultado")]
    ok_sel = [x for x in r2 if x.get("tem_resultado")]
    if ok_req:
        print(f"HTTP simples FUNCIONA em: {ok_req[0]['host']}")
        print("  -> o parser é que precisa de ajuste, não o transporte.")
    elif ok_sel:
        print(f"Só o NAVEGADOR funciona em: {ok_sel[0]['host']}")
        print("  -> a etapa stj precisa usar Selenium com espera explícita.")
        xhr = ok_sel[0].get("chamadas_xhr") or []
        if xhr:
            print("  -> endpoints candidatos (dados vindos por XHR):")
            for c in xhr[:8]:
                print(f"       [{c['status']}] {c['url'][:110]}")
    else:
        print("NENHUM caminho devolveu resultado.")
        print("  Possibilidades: bloqueio por IP, captcha, ou mudança de rota.")
        print("  Confira as chamadas XHR em logs/diag_stj/relatorio.json.")
    print(f"\nEvidência completa em: {DIAG}")
    print("Me mande o relatorio.json (e um dos .txt) que eu conserto o parser.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
