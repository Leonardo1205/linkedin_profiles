## 🔎 Analisador de Aderência (Vaga ↔ Perfis LinkedIn) — Python/Streamlit

Aplicação web que calcula a aderência de candidatos a uma vaga a partir de um dataset (CSV/JSON) com informações dos perfis (nome, URL, habilidades, anos de experiência, escolaridade e texto consolidado). O ranking é explicado e exportável.

## ✨ Funcionalidades

- Formulário da vaga: escolaridade mínima, experiência mínima, obrigatórios, desejáveis e observações.

- Upload de dataset (CSV/JSON) com normalização automática de colunas (name/url/skills/experience_years/education_level/raw_text).

- Pontuação de aderência (0–100) com pesos ajustáveis (obrigatórios, desejáveis, similaridade TF-IDF, experiência, escolaridade).

- Top 5 candidatos com explicação clara (o que bate/falta, anos, escolaridade, % de similaridade).

- Tabela completa ordenada + exportação em CSV.

## 🧱 Tecnologias

- Python 3.10+

- Streamlit (interface web)

- pandas (manipulação de dados)

- scikit-learn (TF-IDF e similaridade do cosseno)

## 🧠 Como a pontuação é calculada

- Obrigatórios: proporção de obrigatórios encontrados (em skills ou no raw_text).

- Desejáveis: proporção de desejáveis encontrados.

- Similaridade: TF-IDF entre o texto da vaga e o raw_text do candidato (cosseno).

- Experiência: 100% se anos ≥ mínimo; caso contrário, fração anos/mínimo.

- Escolaridade: 100% se nível ≥ mínimo; senão, fração nível/mínimo.

## 📦 Instalação

<img width="625" height="419" alt="image" src="https://github.com/user-attachments/assets/1383837c-eaef-45f6-a0b8-c8032471fbb5" />

## ▶️ Como rodar

<img width="251" height="52" alt="image" src="https://github.com/user-attachments/assets/8929ed6c-b634-4dbe-8150-1c0b011028cc" />


