# HAVEN — Plataforma Inteligente de Comunicação e Acessibilidade em Libras

*Every voice deserves to be understood.*

Versão 5.0 — HAVEN Academy, tema claro/escuro e reconhecimento de sinais isolados. Frontend HTML/CSS/JS; FastAPI; Supabase Auth/PostgreSQL; reconhecimento temporal de sinais isolados por MediaPipe e Extra Trees. Não é tradução gramatical completa de Libras.

## 1. Execute no Windows

1. Clone o repositório `vggochi/HAVEN-5.0` ou extraia o ZIP em uma nova pasta.
2. Execute `INSTALAR.bat` (Python 3.13 e internet necessários).
3. Copie seu `Haven-main/backend/.env` existente para `.env` na raiz, ou edite o arquivo gerado usando a URL e a chave **publishable** do seu projeto. Nunca use uma chave secret/service_role. Ajuste `FRONTEND_URL=http://127.0.0.1:8000`. No painel Supabase, confira a lista de Redirect URLs para permitir `http://127.0.0.1:8000/?confirmed=1`. A configuração do painel não foi alterada.
4. Execute `INICIAR.bat` e abra http://127.0.0.1:8000 no navegador. A API serve o próprio frontend; não é necessário Live Server, Node ou Codex.
5. API: http://127.0.0.1:8000/docs. Saúde: http://127.0.0.1:8000/api/health. Saúde dos modelos: http://127.0.0.1:8000/api/recognition/health.

O servidor e a interface podem iniciar sem Supabase configurado, mas login, cadastro, dicionário, histórico, perfil e aprendizado dependem da configuração e das políticas do Supabase. Não há contas simuladas.

## 2. Imagens originais

A estrutura, CSS e animações do HTML foram preservados. O pacote inclui PNGs de substituição simples para evitar imagens quebradas. Os PNGs originais existem no repositório, mas não puderam ser transferidos para o ZIP neste ambiente. Para recuperar seu design original, copie `frontend/Logo.png` e `frontend/assets/` da sua pasta anterior. Alternativamente, execute na raiz:

```powershell
powershell -ExecutionPolicy Bypass -File .\RESTAURAR-IMAGENS.ps1
```

O script baixa somente os sete PNGs conhecidos do repositório público; não modifica o HTML ou o backend.

## 3. Reconhecimento de sinais isolados

O modelo incluído em `models/words.joblib` oferece os 20 sinais isolados da base MINDS-Libras. Acontecer, Aluno, Amarelo, América, Aproveitar, Bala, Banco, Banheiro, Barulho, Cinco, Conhecer, Espelho, Esquina, Filho, Maçã, Medo, Ruim, Sapo, Vacina e Vontade. O modo de letras requer um modelo separado. Os vídeos brutos ficam fora do repositório. [Acesso à base](https://huggingface.co/datasets/ibmectech/minds-libras-raw)

- Coloque os vídeos autorizados em `datasets/minds-libras/videos/`. Preserve os nomes originais ou forneça `annotations.csv` com `class,video_id,user_id` e opcionalmente `video_name`. Use pelo menos três sinalizantes, com todas as classes representadas em treino e teste.
- Execute `TREINAR-SINAIS.bat`. Instala as dependências de visão, extrai 32 frames por vídeo e guarda features de duas mãos, avalia por sinalizante e gera `models/words.joblib`. O MediaPipe baixa seu detector oficial na primeira extração. O relatório de acurácia é calculado com os dados realmente processados; não há porcentagem predefinida.
- Abra o endpoint de health de reconhecimento. `models.words.ready: true` indica que o arquivo foi carregado. Vá ao Tradutor, selecione Sinais isolados, ative a câmera e clique em Reconhecer sinal; execute um sinal completo em 3 segundos. Resultados abaixo do limiar são rejeitados. O modelo ajusta o limiar usando sinalizantes reservados para calibração. A pontuação exibida é uma estimativa do classificador.
- Letras estáticas são opcionais: o coletor administrativo exporta amostras. Use códigos anônimos de pelo menos 3 participantes, salve o JSON em `datasets/letters/letters-export.json`, execute `TREINAR-LETRAS.bat`. J e Z foram excluídos do classificador estático. A área administrativa só aparece para contas com `app_metadata.role=admin`; não utilize `user_metadata` para autorização. O pacote não promove nenhum usuário a administrador.

O modelo analisa mãos e movimento, sem expressão facial e postura corporal; os sinais podem ser ambíguos. Não use o protótipo como único meio de comunicação clínica ou de emergência. Teste e valide com pessoas fluentes em Libras. A câmera mantém as imagens no navegador e envia landmarks à API durante a captura. Não distribua gravações de participantes sem consentimento.

## 4. Banco de dados

O backend foi refeito a partir das rotas do repositório e da estrutura efetivamente consultada no Supabase em 01/12/2026. Preserva `perfis`, `sinais`, `videos_sinais`, `traducoes`, `licoes` e `progresso_aprendizado`. A conversão de `tipo`, `texto_entrada`, `texto_saida` para `tipo_traducao`, `texto_original`, `texto_resultado` evita gravar colunas inexistentes. `tamanho_texto` não existe em `perfis`, por isso essa preferência fica no navegador; idioma e notificações continuam no banco. O dicionário retorna somente sinais e vídeos publicados, com fonte e link reais cadastrados, sem inventar demonstrações. A consulta busca palavras e expressões cadastradas (ex.: Bom dia), oferece catálogo pesquisável e filtro por categoria. É didática, não tradução gramatical.

Nesta versão o banco HAVEN foi atualizado diretamente: 30 sinais e 30 links de demonstração, 12 lições, 9 módulos e 24 exercícios publicados. A coluna `perfis.tema` guarda `light`, `dark` ou `system`; uma política RLS autoriza apenas a inserção das próprias tentativas. Nenhum registro anterior foi removido. O arquivo .env real e os vídeos de treinamento ficam fora do Git. O banco existente deve ter as políticas RLS necessárias e o gatilho de criação de perfil. Não desative RLS para resolver erros.

## 5. Testes e manutenção

A suíte em `tests/` cobre a API com respostas controladas e contratos de inferência. Execute na raiz:

```sh
python -m unittest discover -s tests -v
```

Em 3 de dezembro de 2026, os 17 testes da suíte passaram. A API em execução consultou o Supabase de produção e retornou 30 sinais e 12 lições publicadas. O Chromium verificou carregamento do MediaPipe, ativação, desligamento e liberação do fluxo de vídeo ao sair da tela, em viewport de 390 px, com uma fonte de vídeo de teste.

O modelo foi ajustado com 160 clipes de oito sinalizantes da base MINDS-Libras. Na avaliação, dois desses sinalizantes ficaram fora do treino e da calibração. Foram 29 acertos entre 36 clipes antes da filtragem. Com o limiar de 0,23 e a margem mínima de 0,10, o modelo aceitou 26 clipes, acertou 24 e rejeitou 10. Depois da avaliação, o modelo distribuído foi ajustado com os 160 clipes. A avaliação usa gravações da base e a demonstração presencial ainda depende de validação com webcam.

Para treinar com vídeos locais mais rapidamente, `python scripts/extract_minds_features.py --keyframes` usa o FFmpeg. A extração padrão usa OpenCV. O comando de treino protege o vocabulário atual ao salvar sobre um modelo existente. Use um caminho separado com `--output` para experimentar um subconjunto. O artefato guarda os nomes dos vídeos utilizados. [Revisão da base](https://huggingface.co/datasets/ibmectech/minds-libras-raw/tree/a881a5a4330ec8b00bf6c80618f02fc66345f379)

O projeto é um protótipo acadêmico, não uma versão de produção homologada. Favoritos, feedback e tradução de frases completas continuam como evolução futura.

## 6. Aprendizado interativo e modo escuro

- Acesse Aprendizado, escolha uma lição e clique em **Estudar e fazer atividades**. Abra as demonstrações, revise o conteúdo e responda todas as questões. O backend compara as respostas com o gabarito e salva cada tentativa em `resultados_exercicios`; o progresso em `progresso_aprendizado` é atualizado. Pelo menos 70% de acertos conclui a lição. Lição com atividades não pode mais ser concluída pelo antigo endpoint de marcação manual. Os resultados anteriores são preservados.
- As questões avaliam conceitos e vocabulário, não a execução física de sinais. A pontuação é de prática, não certificação: o banco permite que o usuário escreva suas próprias tentativas e progresso; o gabarito também é acessível na API de dados do Supabase pelas políticas existentes.
- As 20 novas demonstrações usam links externos de LIBRAS.SE (https://libras.se/sinal/). Não foram copiadas nem hospedadas no Storage. As páginas podem variar e devem ser validadas com usuários fluentes em Libras.
- Em Texto para Libras, use a busca do catálogo, categoria ou sugestões de frases. Palavras ausentes são indicadas. A consulta da sequência exige login; o catálogo é público.
- O botão de sol/lua no topo alterna o tema. Em Perfil e configurações, escolha Claro, Escuro ou Seguir sistema. O tema é guardado no navegador e sincronizado no Supabase quando autenticado.
- Substitua os PNGs provisórios com os seus arquivos de `frontend/Logo.png` e `frontend/assets/`. Logo do Squad: `frontend/assets/squad-armagedom.png`.
- O projeto aponta para a base HAVEN existente. Não execute SQL de criação de tabelas novamente; os dados desta versão já estão cadastrados.

## 7. Execução local e deploy

Em Linux ou macOS, execute na raiz com Python 3.12 ou 3.13:

```sh
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python scripts/install_browser_assets.py
cp .env.example .env
uvicorn main:app --host 127.0.0.1 --port 8000
```

Configure em `.env` a chave publishable do projeto Supabase. O instalador do navegador verifica a integridade da versão fixada do MediaPipe e instala o JavaScript e o WASM que o próprio HAVEN serve.

O Blueprint `render.yaml` define um serviço que serve a interface e a API na mesma origem. Informe `SUPABASE_PUBLISHABLE_KEY` no Render. O endereço padrão para redirecionamento de cadastro vem de `RENDER_EXTERNAL_URL`; configure `FRONTEND_URL` se usar um domínio próprio. Cadastre a URL pública com `/?confirmed=1` entre as URLs de redirecionamento permitidas no Supabase.

### E-mail de confirmação

O botão **Reenviar e-mail de confirmação** usa o endereço informado na tela de login. O Supabase envia o link quando há uma confirmação pendente para o endereço.

No Supabase, configure um [provedor SMTP próprio](https://supabase.com/docs/guides/auth/auth-smtp) para enviar a pessoas fora da equipe do projeto. Depois, em **Authentication → Email Templates → Confirm signup**, use o assunto **Confirme seu e-mail no HAVEN** e cole o conteúdo de [confirmation.html](supabase/templates/confirmation.html). Mantenha o marcador `{{ .ConfirmationURL }}` e confira a URL de redirecionamento de produção na lista permitida. O modelo carrega a logo pela URL pública do HAVEN.
