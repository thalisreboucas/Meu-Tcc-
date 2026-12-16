@echo off
chcp 65001 >nul
cd /d "%~dp0"

where pdflatex >nul 2>nul
if errorlevel 1 (
  echo.
  echo LaTeX nao encontrado. Instale o MiKTeX com o comando abaixo, feche este
  echo cmd, abra um novo e rode este arquivo de novo:
  echo.
  echo     winget install --id MiKTeX.MiKTeX -e
  echo.
  echo Ou baixe em https://miktex.org/download
  pause
  exit /b 1
)

rem MiKTeX: instala sozinho os pacotes que faltarem (abntex2, glossaries etc.)
where initexmf >nul 2>nul && initexmf --set-config-value=[MPM]AutoInstall=1 >nul 2>nul

rem Remove o PDF antigo para nunca sobrar uma versao desatualizada
if exist documento.pdf del /q documento.pdf

pdflatex -interaction=nonstopmode documento.tex >nul
makeglossaries documento >nul 2>nul
if errorlevel 1 makeglossaries-lite documento
pdflatex -interaction=nonstopmode documento.tex >nul
pdflatex -interaction=nonstopmode documento.tex

if exist documento.pdf (
  echo.
  echo Pronto: documento.pdf gerado.
) else (
  echo.
  echo ERRO: o PDF nao foi gerado. Veja documento.log nesta pasta.
)
pause
