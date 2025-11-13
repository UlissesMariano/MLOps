import json
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib  # ✅ para salvar o modelo

# ======================================================
# Funções auxiliares
# ======================================================

def carregar_metadata(modelo_id: str):
    """Carrega o JSON de metadados de um modelo."""
    caminho = Path("metadata") / f"{modelo_id}.json"
    with open(caminho, "r", encoding="utf-8") as f:
        return json.load(f)


def tratar_nulos(df: pd.DataFrame) -> pd.DataFrame:
    """Substitui nulos por mediana (numéricos) ou moda (categóricos)."""
    df = df.copy()
    for col in df.columns:
        if df[col].isnull().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                mediana = df[col].median()
                df[col].fillna(mediana, inplace=True)
            else:
                moda = df[col].mode(dropna=True)
                valor = moda[0] if not moda.empty else "desconhecido"
                df[col].fillna(valor, inplace=True)
    return df


def preparar_dados(df: pd.DataFrame, target: str):
    """Separa X e y, tratando variáveis categóricas e nulos."""
    df = df.copy()
    df = tratar_nulos(df)  # ✅ novo passo: tratar nulos antes de separar

    y = df[target]
    X = df.drop(columns=[target])

    # Codificar variáveis categóricas (LabelEncoder simples)
    for col in X.select_dtypes(include=["object", "category"]).columns:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    return X, y


def treinar_modelo(X, y):
    """Treina um modelo RandomForest simples."""
    modelo = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
    modelo.fit(X, y)
    return modelo


def adicionar_decil(df: pd.DataFrame, col_prob: str = "y_pred_proba") -> pd.DataFrame:
    """
    Adiciona coluna de decil baseada na probabilidade prevista.
    Decil 1 = menor probabilidade, Decil 10 = maior probabilidade.
    """
    df = df.copy()
    df["decil"] = pd.qcut(df[col_prob], 10, labels=False, duplicates="drop") + 1
    return df


def gerar_predicoes(modelo, df, target, caminho_saida):
    """Gera predições, adiciona decil e salva nova base."""
    X, y = preparar_dados(df, target)

    y_pred_proba = modelo.predict_proba(X)[:, 1]
    y_pred = modelo.predict(X)

    # Crie um DataFrame com as variáveis tratadas (X) e as predições
    df_pred = pd.DataFrame(X)
    df_pred["y_true"] = y
    df_pred["y_pred"] = y_pred
    df_pred["y_pred_proba"] = y_pred_proba

    # 👉 Adiciona o decil (1 = menor probabilidade, 10 = maior)
    df_pred = adicionar_decil(df_pred, col_prob="y_pred_proba")

    df_pred.to_csv(caminho_saida, index=False, encoding="utf-8")
    print(f"✅ Base salva: {caminho_saida}")


# ======================================================
# Função principal
# ======================================================

def processar_modelo(modelo_id: str):
    """Executa o pipeline completo de treino + scoring."""
    metadata = carregar_metadata(modelo_id)
    target = metadata["target"]
    caminhos = metadata["caminhos"]

    pasta_dados = Path(caminhos["dados_mensais"])
    pasta_modelos = Path("modelos")  # ✅ novo diretório para salvar modelos
    pasta_modelos.mkdir(exist_ok=True)

    # --- Carregar bases
    ref_path = pasta_dados / "referencia.csv"
    val1_path = pasta_dados / "validacao1.csv"
    val2_path = pasta_dados / "validacao2.csv"

    df_ref = pd.read_csv(ref_path)
    df_val1 = pd.read_csv(val1_path)
    df_val2 = pd.read_csv(val2_path)

    print(f"\n🚀 Treinando {metadata['nome_modelo']} ({modelo_id})")

    # --- Treinar modelo
    X_ref, y_ref = preparar_dados(df_ref, target)
    modelo = treinar_modelo(X_ref, y_ref)

    # ✅ Salvar o modelo treinado
    caminho_modelo = pasta_modelos / f"{modelo_id}.pkl"
    joblib.dump(modelo, caminho_modelo)
    print(f"💾 Modelo salvo em: {caminho_modelo}")

    # --- Gerar predições
    gerar_predicoes(modelo, df_ref, target, pasta_dados / "referencia_pred.csv")
    gerar_predicoes(modelo, df_val1, target, pasta_dados / "validacao_1_pred.csv")
    gerar_predicoes(modelo, df_val2, target, pasta_dados / "validacao_2_pred.csv")

    print(f"🏁 Concluído: {modelo_id}\n")


# ======================================================
# Execução principal
# ======================================================

if __name__ == "__main__":
    modelos = [
        "modelo_inv0001",  # Fraude (target: is_fraud)
        "modelo_inv0002",  # Titanic (target: Survived)
        "modelo_inv0003",  # Diabetes (target: diagnosed_diabetes)
    ]

    for mid in modelos:
        processar_modelo(mid)
