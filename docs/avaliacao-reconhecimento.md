# Avaliação do reconhecimento de Libras do HAVEN

O Extra Trees anterior aprendeu com clipes extraídos por quadros-chave no modo IMAGE do MediaPipe. A câmera entregava uma janela de três segundos em modo VIDEO, independentemente de o sinal ter terminado. Os vetores também carregavam as coordenadas absolutas dos pulsos e a escala. Essa diferença de entrada prejudicava a generalização. Em 80 clipes oficiais de quatro sinalizantes ausentes do treino do artefato anterior, ele aceitou 24 previsões e acertou uma. A ordem das classes vinha corretamente de `classes_`. Os landmarks RGB são enviados sem espelhamento e organizados pela mão indicada pelo MediaPipe. Não houve evidência de inversão sistemática esquerda/direita. [Matriz e amostras da auditoria](auditoria-modelo-anterior.json)

A nova captura aguarda movimento, mantém alguns quadros anteriores ao início e envia o trecho depois de uma pausa. Tanto a captura automática quanto a manual exigem retirar as mãos entre tentativas. A API descarta mãos ausentes ou imóveis, lacunas excessivas de detecção e previsões com pouca separação entre as duas classes mais prováveis. Uma previsão rejeitada não insere palavras no texto. O modo estático exige concordância entre quadros quando há um modelo compatível.

O modelo v2 usa os 21 pontos de até duas mãos. A extração usa o modo VIDEO do MediaPipe e compartilha com a API o recorte, a reamostragem em 32 quadros e a normalização de escala e posição dos pulsos. Os vetores preservam os lados, a orientação, a configuração dos dedos, a separação entre as mãos e o deslocamento temporal. O artefato é servido junto ao backend, sem treinamento no computador de quem usa o site.

## Dados e protocolo

Foram usados os 240 vídeos RGB da primeira repetição, um por classe e sinalizante, da publicação oficial de Guimarães, Almeida, Rezende, Almeida e Toffolo. Foram 160 clipes de oito sinalizantes para treino, 40 clipes de 03 e 04 para calibração e 40 de 07 e 09 para teste. Os vídeos foram decodificados a 10 Hz na avaliação. O artefato distribuído contém o mesmo classificador avaliado, treinado nos 160 clipes. Os 80 clipes de calibração e teste ficaram fora do ajuste do classificador. [MINDS-Libras, CC BY 4.0](https://doi.org/10.5281/zenodo.4322984)

Para testar sinais ausentes do vocabulário, foram usados 30 clipes de seis rótulos do LIBRAS-EQT-UECE, de cinco informantes. Os rótulos foram Sim, Faltar, Energia, Rua, Árvore e Luz. O piso de confiança de 0,46 foi escolhido acima das pontuações dos falsos aceites observados nos informantes 1 a 3. Os 12 clipes dos informantes 4 e 5 foram avaliados com esse piso. O conjunto inteiro foi inicialmente inspecionado em caráter exploratório. Os vídeos dessa base não foram distribuídos nem usados para ajustar as árvores. [LIBRAS-EQT-UECE](https://doi.org/10.5281/zenodo.21398895) · [Licença que acompanha os arquivos, CC BY-NC 4.0](https://zenodo.org/records/21398895/files/LICENSE.txt)

## Resultados

| Classificador | Acurácia em 40 clipes, sem rejeição | Aceites corretos / aceites com o limiar de cada candidato |
|---|---:|---:|
| Extra Trees, vetores v1 | 67,5% | 16/17 no teste |
| Random Forest, vetores v1 | 72,5% | 14/15 no teste |
| Random Forest, vetores v2 | 75,0% | 13/13 no teste |
| Extra Trees v2, limiar final de 0,46 | 85,0% | 11/11 no teste |

O Extra Trees v2 acertou 34 dos 40 clipes pela classe mais provável. Com confiança mínima de 0,46 e margem de 0,10, acertou os 11 aceites e rejeitou 29. A cobertura e a acurácia contando rejeições foram de 27,5%. Precisão, recall e F1 ponderados antes da rejeição foram 88,3%, 85,0% e 84,8%, respectivamente. O arquivo de métricas contém os valores exatos por classe e as duas matrizes de confusão, com linhas para rótulos reais e colunas para saídas. [Métricas e matrizes](metricas-reconhecimento.json)

Sem rejeição, Amarelo, Banheiro, Esquina, Maçã, Ruim e Vontade tiveram um acerto em dois clipes cada. Com a regra final, 12 das 20 classes tiveram zero aceites corretos. A simulação da captura automática a 10 Hz, com os mesmos 40 clipes, acertou quatro e rejeitou 36. O teste com o navegador e MediaPipe reais, usando os vídeos como fonte de câmera, reconheceu Cinco e rejeitou Conhecer. O reteste do piso final em 30 clipes fora do vocabulário gerou zero aceites, inclusive os 12 clipes dos informantes 4 e 5. Esses tamanhos de amostra são insuficientes para estimar a taxa de erro em webcam.

## Vocabulário e escopo

Classes do artefato v2. Acontecer, Aluno, Amarelo, América, Aproveitar, Bala, Banco, Banheiro, Barulho, Cinco, Conhecer, Espelho, Esquina, Filho, Maçã, Medo, Ruim, Sapo, Vacina e Vontade. Cinco é a classe lexical do MINDS-Libras. A presença dessa classe não valida uma faixa de numerais.

O modo de letras permanece indisponível. A base de alfabeto avaliada publicamente cobre imagens de 15 classes estáticas selecionadas de ASL e não documenta uma separação por sinalizante. J e Z exigem uma avaliação temporal própria. A expansão para as outras palavras e numerais permanece pendente de dados adequados e autorização. O dicionário e as lições do Supabase usam um vocabulário independente do classificador. [Base de alfabeto examinada](https://doi.org/10.17632/k4gs3bmx5k.5)

A suíte automatizada cobre os dois slots de mão, ausência e repouso, clipe curto, margem, concordância estática, ordem dos rótulos e invariância geométrica. O Chromium também exercitou captura manual, automática, repetição e troca de modo com dados controlados. A validação presencial ainda precisa incluir sinalizantes e webcams diferentes, condições reais de iluminação e distância, lateralidade e variantes regionais.

## Reprodução no ambiente de treinamento

Extraia a primeira repetição RGB de cada uma das 20 classes de cada sinalizante da base oficial em uma pasta local. A extração usa FFmpeg e as dependências de `requirements-ml.txt`. O Render serve o arquivo de modelo presente no repositório e não executa treinamento.

```sh
python scripts/extract_minds_features.py --dataset /caminho/para/rgb --tracking --repetition 1 --output /tmp/minds-v2.npz
python scripts/train_words.py --features /tmp/minds-v2.npz --output /tmp/words.joblib \
  --report /tmp/minds-avaliacao.json --minimum-confidence 0.46 \
  --dataset-reference https://doi.org/10.5281/zenodo.4322984 \
  --validation-signers Sinalizador03 Sinalizador04 --test-signers Sinalizador07 Sinalizador09
```
