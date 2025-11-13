import pandas as pd
import json
from pathlib import Path

# Cria diretórios se não existirem
Path("monitoramento_modelos/dados").mkdir(parents=True, exist_ok=True)
Path("monitoramento_modelos/metadata").mkdir(parents=True, exist_ok=True)

# Lista global para registrar todos os modelos
index_modelos = []

def criar_safras(df, id_modelo, nome_descritivo, target, features=None):
    """Divide o dataset em 3 partes e salva as safras + metadados"""
    base_path = Path(f"monitoramento_modelos/dados/{id_modelo}")
    base_path.mkdir(parents=True, exist_ok=True)

    # Embaralha e divide em 3 partes (referência + 2 validações)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    parte = len(df) // 3
    df_ref = df.iloc[:parte]
    df_val1 = df.iloc[parte: 2*parte]
    df_val2 = df.iloc[2*parte:]

    # Salva os arquivos CSV
    df_ref.to_csv(base_path / "referencia.csv", index=False)
    df_val1.to_csv(base_path / "validacao_1.csv", index=False)
    df_val2.to_csv(base_path / "validacao_2.csv", index=False)

    # Cria o JSON de metadados
    metadata = {
        "id_modelo": id_modelo,
        "nome_modelo": nome_descritivo,
        "tipo_modelo": "classificacao",
        "caminhos": {
            "referencia": f"dados/{id_modelo}/referencia.csv",
            "validacoes": [
                f"dados/{id_modelo}/validacao_1.csv",
                f"dados/{id_modelo}/validacao_2.csv"
            ]
        },
        "target": target,
        "features": features if features else [c for c in df.columns if c != target],
        "metricas_monitoradas": ["accuracy", "precision", "recall", "f1", "roc_auc"],
        "limiares_alerta": {"dataset_drift": 0.1, "f1": 0.75},
        "status": "ativo"
    }

    # Salva metadados
    with open(f"monitoramento_modelos/metadata/{id_modelo}.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

    # Adiciona ao índice geral
    index_modelos.append({
        "id_modelo": id_modelo,
        "nome_modelo": nome_descritivo,
        "tipo_modelo": "classificacao",
        "status": "ativo",
        "caminho_metadata": f"metadata/{id_modelo}.json"
    })

# ----------------------------
# MODELO 1 — FRAUDE E-COMMERCE
# ----------------------------
fraude = pd.read_csv("raw_datasets/Fraud.csv")  # ajuste o nome conforme o arquivo baixado
target_fraude = "Class" if "Class" in fraude.columns else "fraudulent"
criar_safras(
    df=fraude,
    id_modelo="modelo_inv0001",
    nome_descritivo="Detecção de Fraude em E-commerce",
    target=target_fraude
)

# ----------------------------
# MODELO 2 — TITANIC
# ----------------------------
titanic = pd.read_csv("raw_datasets/titanic.csv")
titanic = titanic.dropna(subset=["Survived"])
criar_safras(
    df=titanic,
    id_modelo="modelo_inv0002",
    nome_descritivo="Sobrevivência no Titanic",
    target="Survived"
)

# ----------------------------
# MODELO 3 — DIABETES
# ----------------------------
diabetes = pd.read_csv("raw_datasets/diabetes.csv")
target_diabetes = "Diabetes_012" if "Diabetes_012" in diabetes.columns else "Outcome"
criar_safras(
    df=diabetes,
    id_modelo="modelo_inv0003",
    nome_descritivo="Risco de Diabetes",
    target=target_diabetes
)

# ----------------------------
# INDEX JSON — catálogo geral
# ----------------------------
index_path = Path("monitoramento_modelos/index.json")
with open(index_path, "w", encoding="utf-8") as f:
    json.dump(index_modelos, f, indent=4, ensure_ascii=False)

print("✅ Bases, metadados e index.json criados com sucesso!")
