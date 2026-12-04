# Reconhecimento das 20 palavras pela câmera

A versão v3 é o resultado de um segundo treino com gravações reais da base MINDS-Libras. Dois Extra Trees usam os mesmos vetores de mão e têm probabilidades combinadas na proporção de 25% e 75% para a captura automática. O segundo recebeu exemplos adicionais de Aproveitar, Medo e Vacina. Cada modelo foi treinado com vídeos completos e trechos obtidos ao reproduzir a lógica de captura. A câmera aguarda pelo menos 2,5 segundos e encerra após uma pausa no movimento, com limite de 5,8 segundos. O navegador coleta landmarks a cerca de 10 Hz, a mesma cadência da calibração. O botão **Finalizar sinal** permite enviar o trecho assim que houver quadros suficientes. As duas capturas do navegador usam a política da câmera. Chamadas diretas à API sem indicação de captura conservam a política de clipes completos.

| Captura automática simulada com vídeos reais | Versão anterior | Versão v3 |
|---|---:|---:|
| Palavras com pelo menos um acerto | 7 de 20 | 20 de 20 |
| Acertos | 14 de 120 | 64 de 120 |
| Trocas de palavra | 0 | 1 |
| Rejeições | 106 | 55 |

Os 120 clipes correspondem a três repetições de cada palavra, realizadas por dois sinalizantes que ficaram fora do treinamento e da calibração. Na terceira repetição, acrescentada neste trabalho, a versão v3 acertou os 22 clipes que aceitou e rejeitou 18. Em quatro clipes adicionais de Aproveitar dos mesmos sinalizantes, acertou quatro. Dos 12 clipes reservados de sinais fora do vocabulário, nenhum recebeu um rótulo. O limiar da câmera é 0,3275, com margem de 0,15. Os resultados descrevem o conjunto e as condições avaliadas. A taxa de acerto em webcams físicas continua pendente de validação.

Foram 320 gravações no primeiro artefato e 376 no segundo, provenientes do mesmo grupo de oito sinalizantes. O segundo conjunto contém gravações adicionais de três palavras, sem incluir sinalizantes de validação ou teste. Dois outros sinalizantes foram usados na calibração. As listas exatas de treino estão nos campos `source_videos` e `focused_source_videos` do artefato. Os clipes negativos foram usados para calibrar e testar a rejeição, sem ajuste das árvores com esses clipes. [MINDS-Libras, CC BY 4.0](https://doi.org/10.5281/zenodo.4322984) · [LIBRAS-EQT-UECE, base dos sinais fora do vocabulário](https://doi.org/10.5281/zenodo.21398895)

O extrator com `--tracking --landmarks-output` exporta os quadros para `train_camera_words.py`. Use 25 quadros para a espera mínima e 39 para o limite no replay de 10 Hz. `calibrate_camera_ensemble.py` combina os dois artefatos e gera as métricas. A matriz usa rótulos reais nas linhas e saídas nas colunas. [Matrizes e métricas por palavra](metricas-reconhecimento-v3.json)

## Ajuste da janela do navegador

Repetimos a simulação de captura nos mesmos 120 clipes com o modelo e o limiar da câmera v3. Com o limite anterior de 3,9 segundos, 64 clipes foram reconhecidos corretamente. Com o limite de 5,8 segundos, houve **71 acertos, uma troca e 48 rejeições**. Todas as 20 palavras tiveram pelo menos um acerto. Os 12 clipes reservados de sinais fora do vocabulário foram rejeitados. A terceira repetição teve 24 acertos e 16 rejeições. Esse teste mede gravações e não reproduz todas as condições de uma webcam física.
