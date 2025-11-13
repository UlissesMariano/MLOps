# 🧠 Projeto de Monitoramento de Modelos - MLOps

Este projeto tem como objetivo o **acompanhamento temporal e monitoramento de modelos de Machine Learning**, permitindo visualização de métricas, detecção de drift e acompanhamento de performance através de dashboards interativos (HTML).

---

## 🚀 Estrutura do Projeto

O projeto inclui:
- Scripts Python para geração e análise de métricas.
- Dashboards HTML para acompanhamento visual.
- Configuração completa do ambiente (via Conda e via pip).
- Integração com Git para versionamento de código e configurações.

---

## ⚙️ Instalação do Ambiente

### 🔹 Opção 1 — Usando **Conda (recomendado)**

#### 🧩 Se você **já tem um ambiente criado** (ex: `mlops2`)

1. Ative o ambiente existente:
   ```bash
   conda activate mlops2

#### Clone o projeto:
git clone https://github.com/seu-usuario/seu-repo.git
cd seu-repo

#### Instale as dependências necessárias dentro do ambiente:
pip install -r requirements.txt


#### (Opcional) Atualize o ambiente conforme o arquivo .yml:
conda env update -f environment.yml --prune

####  🧱 Se você ainda não tem o ambiente criado
Clone o projeto:
git clone https://github.com/seu-usuario/seu-repo.git
cd seu-repo

#### Crie o ambiente Conda a partir do arquivo:
conda env create -f environment.yml

#### Ative o ambiente:
conda activate mlops2

### 🔹 Opção 2 — Usando pip (sem Conda)

#### Clone o projeto:
git clone https://github.com/seu-usuario/seu-repo.git
cd seu-repo

#### Crie e ative o ambiente virtual:
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # Linux/Mac

#### Instale as dependências:
pip install -r requirements.txt


👨‍💻 Autor
Ulisses Mariano
Desenvolvido com foco em monitoramento, análise temporal e MLOps prático.
