# HAVEN — Plataforma Inteligente de Comunicação e Acessibilidade em Libras

*Every voice deserves to be understood.*

Versão 4.0 — HAVEN Academy, tema claro/escuro e interface futurista consolidada para desenvolvimento local, baseada no repositório `vggochi/Haven` e no último `HAVEN.html` disponível no chat. Frontend HTML/CSS/JS; FastAPI; Supabase Auth/PostgreSQL; reconhecimento temporal de sinais isolados por MediaPipe e Random Forest. Não é tradução gramatical completa de Libras.

## 1. Execute no Windows

1. Extraia o ZIP em uma **nova pasta**, sem apagar o seu projeto original.
2. Execute `INSTALAR.bat` (Python 3.13 e internet necessários).
3. Copie seu `Haven-main/backend/.env` existente para `backend/.env`, ou edite o arquivo gerado usando a URL e a chave **publishable** do seu projeto. Nunca use uma chave secret/service_role. Ajuste `FRONTEND_URL=http://127.0.0.1:8000`. No painel Supabase, confira a lista de Redirect URLs para permitir `http://127.0.0.1:8000/?confirmed=1`. A configuração do painel não foi alterada.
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

O modelo **não está treinado**. Os vídeos MINDS-Libras não foram incluídos porque não estavam disponíveis como arquivos e a licença de distribuição precisa ser confirmada. A base escolhida tem 20 sinais; a versão espelhada está em https://huggingface.co/datasets/ibmectech/minds-libras-raw. Não é necessário baixar a base inteira para validar o fluxo; escolha um conjunto balanceado de classes e participantes com permissão de uso.

- Coloque os vídeos autorizados em `backend/datasets/minds-libras/videos/`. Preserve os nomes originais ou forneça `annotations.csv` com `class,video_id,user_id` e opcionalmente `video_name`. Use pelo menos três sinalizantes, com todas as classes representadas em treino e teste.
- Execute `TREINAR-SINAIS.bat`. Instala as dependências de visão, extrai 32 frames por vídeo e guarda features de duas mãos, avalia por sinalizante e gera `backend/models/words.joblib`. O MediaPipe baixa seu detector oficial na primeira extração. O relatório de acurácia é calculado com os dados realmente processados; não há porcentagem predefinida.
- Abra o endpoint de health de reconhecimento. `models.words.ready: true` indica que o arquivo foi carregado. Vá ao Tradutor, selecione Sinais isolados, ative a câmera e clique em Reconhecer sinal; execute um sinal completo em 3 segundos. Resultados abaixo do limiar são rejeitados. O limiar inicial de 0,60 é heurístico, não probabilidade calibrada de acerto.
- Letras estáticas são opcionais: o coletor administrativo exporta amostras. Use códigos anônimos de pelo menos 3 participantes, salve o JSON em `backend/datasets/letters/letters-export.json`, execute `TREINAR-LETRAS.bat`. J e Z foram excluídos do classificador estático. A área administrativa só aparece para contas com `app_metadata.role=admin`; não utilize `user_metadata` para autorização. O pacote não promove nenhum usuário a administrador.

O modelo analisa mãos e movimento, sem expressão facial e postura corporal; os sinais podem ser ambíguos. Não use o protótipo como único meio de comunicação clínica ou de emergência. Teste e valide com pessoas fluentes em Libras. A câmera mantém as imagens no navegador e envia landmarks à API durante a captura. Não distribua gravações de participantes sem consentimento.

## 4. Banco de dados

O backend foi refeito a partir das rotas do repositório e da estrutura efetivamente consultada no Supabase em 01/12/2026. Preserva `perfis`, `sinais`, `videos_sinais`, `traducoes`, `licoes` e `progresso_aprendizado`. A conversão de `tipo`, `texto_entrada`, `texto_saida` para `tipo_traducao`, `texto_original`, `texto_resultado` evita gravar colunas inexistentes. `tamanho_texto` não existe em `perfis`, por isso essa preferência fica no navegador; idioma e notificações continuam no banco. O dicionário retorna somente sinais e vídeos publicados, com fonte e link reais cadastrados, sem inventar demonstrações. A consulta busca palavras e expressões cadastradas (ex.: Bom dia), oferece catálogo pesquisável e filtro por categoria. É didática, não tradução gramatical.

Nesta versão o banco HAVEN foi atualizado diretamente: 30 sinais e 30 links de demonstração, 12 lições, 9 módulos e 24 exercícios publicados. A coluna `perfis.tema` guarda `light`, `dark` ou `system`; uma política RLS autoriza apenas a inserção das próprias tentativas. Nenhum registro anterior foi removido. Não foram realizados commits no GitHub. O .env real, os vídeos e os modelos não fazem parte do ZIP. O banco existente deve ter as políticas RLS necessárias e o gatilho de criação de perfil. Não desative RLS para resolver erros.

## 5. Testes e manutenção

Os testes locais em `backend/tests/test_api.py` verificam inicialização, página estática, autenticação exigida, validação do payload, reconhecimento sem modelo, integração da API com respostas controladas do Supabase e correspondência das colunas. As respostas controladas são usadas apenas nos testes e nunca no aplicativo. 14 testes automatizados passaram. A sintaxe dos scripts JavaScript foi verificada e os 83 IDs anteriores foram preservados. O banco real foi consultado para confirmar as contagens, a leitura como anon e uma inserção de teste com papel authenticated revertida por ROLLBACK. O navegador de testes foi bloqueado pelo ambiente. Os testes com login real, e-mail, sua webcam, o frontend em execução no Windows e o treinamento com os vídeos permanecem pendentes.

```powershell
cd backend
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

O projeto é um protótipo acadêmico, não uma versão de produção homologada. Favoritos, feedback e tradução de frases completas continuam como evolução futura.

## 6. Aprendizado interativo e modo escuro

- Acesse Aprendizado, escolha uma lição e clique em **Estudar e fazer atividades**. Abra as demonstrações, revise o conteúdo e responda todas as questões. O backend compara as respostas com o gabarito e salva cada tentativa em `resultados_exercicios`; o progresso em `progresso_aprendizado` é atualizado. Pelo menos 70% de acertos conclui a lição. Lição com atividades não pode mais ser concluída pelo antigo endpoint de marcação manual. Os resultados anteriores são preservados.
- As questões avaliam conceitos e vocabulário, não a execução física de sinais. A pontuação é de prática, não certificação: o banco permite que o usuário escreva suas próprias tentativas e progresso; o gabarito também é acessível na API de dados do Supabase pelas políticas existentes.
- As 20 novas demonstrações usam links externos de LIBRAS.SE (https://libras.se/sinal/). Não foram copiadas nem hospedadas no Storage. As páginas podem variar e devem ser validadas com usuários fluentes em Libras.
- Em Texto para Libras, use a busca do catálogo, categoria ou sugestões de frases. Palavras ausentes são indicadas. A consulta da sequência exige login; o catálogo é público.
- O botão de sol/lua no topo alterna o tema. Em Perfil e configurações, escolha Claro, Escuro ou Seguir sistema. O tema é guardado no navegador e sincronizado no Supabase quando autenticado.
- Substitua os PNGs provisórios com os seus arquivos de `frontend/Logo.png` e `frontend/assets/`. Logo do Squad: `frontend/assets/squad-armagedom.png`.
- O projeto aponta para a base HAVEN existente. Não execute SQL de criação de tabelas novamente; os dados desta versão já estão cadastrados.

## HAVEN 5.0 — ativação do reconhecimento

Execute `ATIVAR-RECONHECIMENTO.bat` e escolha treinar os vídeos locais ou baixar uma amostra de 40 vídeos MINDS-Libras (após confirmar as condições de uso). Veja `RECONHECIMENTO-LEIA-ME.txt`. O reconhecimento automático usa uma janela de captura e é rearmado quando as mãos saem do quadro; o modo manual permanece disponível. Não há pesos treinados incluídos. O pipeline e as decisões foram testados com dados controlados, não com webcam ou vídeos reais. O download não pôde ser executado neste ambiente.
