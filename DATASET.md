# Dataset: Chamados de TI Universitários (PT-BR)

Arquivo final: [`dados/chamados.csv`](dados/chamados.csv) — **1.247 chamados**, 5 categorias, 10 autores fictícios.
Arquivos brutos (um por autor): [`dados/brutos/`](dados/brutos/). Script de montagem: [`montar_dataset.py`](montar_dataset.py).

## 1. Por que construir um dataset próprio

A tarefa é **triagem de chamados de TI de uma universidade brasileira**: o texto que um aluno, professor ou servidor escreve ao abrir um chamado deve ser encaminhado para a fila certa.

Busca por bases equivalentes (Kaggle, Hugging Face, UCI, Zenodo):

| Base encontrada | Por que não serve para esta tarefa |
|---|---|
| *Customer Support Tickets* (Kaggle) | Suporte a clientes de produtos de varejo, em inglês. Não é TI interna. |
| *Classification of IT Support Tickets* (Zenodo, 2.229 chamados) | Chamados de **uma empresa** de suporte de Florianópolis, **multilíngue** (principalmente inglês e alemão, com parte em português) e com 7 categorias próprias da empresa. Não tem o contexto universitário (SIGAA, SIPAC, SEI, Moodle, laboratórios, Wi-Fi do campus) nem as filas deste trabalho. |
| Artigo ITSM-BERT (SBBD) | Usa chamados de um GLPI corporativo que **não foram publicados**. |

Não há base pública de chamados de TI **em português, no contexto universitário, com estas categorias**. Por isso o dataset foi construído.

> ⚠️ Como existe uma base corporativa parecida (Zenodo), vale confirmar com o professor que o recorte "universidade + português + estas 5 filas" é aceito como aplicação sem dataset público.

## 2. Como os dados foram construídos

**Origem: dados sintéticos.** Não houve acesso a chamados reais. Coletar chamados reais exigiria autorização do setor de TI e anonimização (LGPD). Os textos foram **escritos com auxílio de uma IA generativa (Claude)**, com o seguinte protocolo:

1. **Definição das categorias e do guia de rotulagem** (seção 3) antes de escrever os textos.
2. **10 autores fictícios (personas)** com estilos de escrita bem diferentes, para que os textos não ficassem todos iguais:

| Autor | Persona | Estilo | Conjunto |
|---|---|---|---|
| A01 | Calouro | informal, gírias, abreviações ("vc", "pq", "kkk"), sem acento | treino |
| A02 | Professora | formal, cordial, frases longas ("Prezados, ...") | treino |
| A03 | Servidor administrativo | objetivo, curto, cita setor e sala | treino |
| A04 | Técnico de laboratório | jargão técnico (DHCP, VLAN, AD, SMART) | treino |
| A05 | Aluno de pós-graduação | educado, contexto de pesquisa (cluster, GPU, dissertação) | treino |
| A06 | Aluna veterana apressada | telegráfico, muito curto, "URGENTE" | treino |
| A07 | Professor pouco familiarizado com tecnologia | vago, sem termos técnicos ("a caixinha com luzes", "o ratinho") | **teste** |
| A08 | Secretária de coordenação | cita alunos, prazos, coordenação, colegiado | validação |
| A09 | Bolsista/estagiário | informal, com **erros de digitação** | **teste** |
| A10 | Chefe de departamento | formal, curto, cobra prazo | validação |

3. **25 chamados por categoria por autor**, ou seja, 125 por autor e 1.250 no total.
4. **Rótulo definido junto com o texto:** cada chamado foi escrito para uma categoria, seguindo o guia. Casos de **fronteira** foram incluídos de propósito, porque acontecem na prática. Exemplos: "impressora de rede não aparece nos computadores" (rede × hardware), "o Office pede para logar e não ativa" (software × acesso) e "fio azul solto, sem internet" (rede × hardware).
5. **Revisão humana:** feita pelo autor do trabalho; ver a seção 6.

## 3. Guia de rotulagem (categorias)

| Categoria | Regra | Exemplos |
|---|---|---|
| `acesso` | O problema é de **identidade/credencial/permissão**: senha, login, conta bloqueada/desativada, 2FA, criação/remoção de conta, permissão em pasta | "conta bloqueada após errar a senha", "preciso de permissão na pasta do grupo" |
| `rede` | O problema é de **conectividade**: Wi-Fi, cabo/ponto de rede, internet lenta, VPN, IP, firewall/proxy bloqueando site | "eduroam conecta mas sem internet", "VPN não conecta de casa" |
| `hardware` | **Defeito físico ou pedido de equipamento**: computador, monitor, teclado, mouse, impressora (papel, toner), projetor, nobreak, cabos de vídeo | "projetor com imagem amarelada", "PC não liga" |
| `software` | **Programas instalados na máquina**: instalação, licença, vírus, atualização do Windows, drivers, erros de programas (Office, MATLAB, Python...) | "Word pede ativação", "instalar o RStudio no lab" |
| `sistemas` | **Funcionalidade dos sistemas institucionais** (SIGAA, SIPAC, SIGRH, SEI, Moodle, sistemas de bolsa/RU/reserva): matrícula, notas, documentos, processos, sistema fora do ar | "nota não aparece no SIGAA", "SEI não tramita o processo" |

**Regra de desempate:** "não consigo **entrar** no SIGAA porque a senha não é aceita" é `acesso`, porque o problema é a credencial. "Entrei no SIGAA e a **nota não aparece**" é `sistemas`, porque o problema é a funcionalidade.

## 4. Divisão treino / validação / teste (sem vazamento)

A divisão é **por autor**, e não aleatória. Cada autor fictício está em **um único** conjunto.

| Conjunto | Autores | Chamados |
|---|---|---|
| Treino | A01–A06 | 750 |
| Validação | A08, A10 | 250 |
| Teste | A07, A09 | 247 |

**Por que por autor?** Numa divisão aleatória, frases do mesmo autor (mesmo vocabulário, mesmas expressões) cairiam no treino e no teste ao mesmo tempo. O modelo pareceria melhor do que é. Dividindo por autor, o teste mede a generalização para **pessoas que escrevem de um jeito que o modelo nunca viu**. Para o teste foram escolhidos os dois estilos mais difíceis: o professor vago (A07) e o bolsista com erros de digitação (A09).

**Checagem extra de vazamento** (em `montar_dataset.py`):
- duplicatas exatas (após minúsculas e remoção de acentos): **0**;
- quase-duplicatas entre treino e validação/teste (similaridade de cosseno TF-IDF ≥ 0,80): **3 removidas do teste**. Exemplo: "o chrome nao abre mais" (teste) ≈ "chrome nao abre" (treino).

Resultado: 1.250 → **1.247 chamados**. As classes ficaram praticamente balanceadas (248 a 250 por categoria).

## 5. Formato

`dados/chamados.csv` (UTF-8):

| coluna | descrição |
|---|---|
| `id` | identificador (CH0001...) |
| `texto` | texto do chamado |
| `categoria` | `acesso`, `rede`, `hardware`, `software` ou `sistemas` |
| `autor` | autor fictício (A01–A10) |
| `conjunto` | `treino`, `validacao` ou `teste` |

Pré-processamento: nenhum além da tokenização do BERTimbau. Acentos, maiúsculas e erros de digitação foram **mantidos**, porque fazem parte do problema real.

## 6. Qualidade dos rótulos e revisão

- O rótulo é escrito junto com o texto, então o ruído de rótulo tende a ser baixo. Mesmo assim, existem casos de fronteira **intencionais**.
- **Revisão de uma amostra:** 100 chamados sorteados (20 por categoria) foram relidos e comparados com o guia de rotulagem ([`dados/revisao_amostra.csv`](dados/revisao_amostra.csv)). Resultado: **99% de concordância**. A única discordância foi *"Alunos não conseguem logar nas estações do LAB-2, erro de relação de confiança com o domínio"*: o rótulo é `acesso`, mas o defeito é de configuração da máquina, então `software` seria mais adequado. É um caso de fronteira.
- **Limitação desta revisão:** ela foi feita pela **mesma IA que gerou os textos**, numa segunda leitura. Não é uma revisão humana independente, então a concordância alta é esperada e **superestima** a qualidade real dos rótulos. O ideal seria uma ou mais pessoas rotularem a amostra sem ver o rótulo original e medir a concordância entre elas.

## 7. Ética e privacidade (LGPD)

- **Nenhum dado pessoal:** todos os autores são fictícios. Não há nomes, e-mails, CPFs, matrículas ou telefones reais.
- Nenhum chamado real foi usado, então não há risco de expor pessoas ou setores.
- **Transparência:** os dados são declaradamente **sintéticos** e não devem ser apresentados como chamados reais.

## 8. Limitações

- Textos sintéticos são mais "limpos" que os reais. Chamados reais misturam vários problemas, são mais longos e trazem prints, logs e assinaturas de e-mail.
- Classes balanceadas artificialmente. Na prática, `acesso` (senha) provavelmente domina.
- Um único gerador (IA) pode deixar padrões de escrita comuns a todos os autores, mesmo com personas diferentes.
- O teste tem só 2 autores, então a estimativa de desempenho tem variância alta.
