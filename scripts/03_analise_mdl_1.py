import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt

# ======================================================
# Funções auxiliares
# ======================================================

def calcular_ks(y_true, y_prob):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return max(tpr - fpr)


def calcular_metricas(df, target_col="y_true", proba_col="y_pred_proba", pred_col="y_pred"):
    """Calcula métricas principais."""
    y_true = df[target_col]
    y_pred = df[pred_col]
    y_prob = df[proba_col]

    return {
        "Precisão": precision_score(y_true, y_pred),
        "Acurácia": accuracy_score(y_true, y_pred),
        "Recall": recall_score(y_true, y_pred),
        "F1_score": f1_score(y_true, y_pred),
        "ROC_AUC": roc_auc_score(y_true, y_prob),
        "KS": calcular_ks(y_true, y_prob)
    }


def gerar_tabela_decil(df, target_col="y_true", proba_col="y_pred_proba"):
    """Gera tabela por decil, com proporção de previstos/total."""
    df = df.copy()
    df["decil"] = pd.qcut(df[proba_col], 10, labels=False, duplicates="drop") + 1

    tab = (
        df.groupby("decil")
        .agg(total=(target_col, "count"),
             y_previsto=(target_col, lambda x: (x == 1).sum()),
             y_real=(target_col, "sum"),
             prob_média=(proba_col, "mean"))
        .reset_index()
    )
    tab["previstos/total"] = tab["y_previsto"] / tab["total"]
    return tab


# ======================================================
# PSI (Population Stability Index)
# ======================================================

def calcular_psi(base_ref, base_val, n_bins=10):
    """
    Calcula PSI (Population Stability Index) para cada coluna numérica.
    PSI > 0.1 sugere leve drift; PSI > 0.25 indica alerta.
    """
    psi_dict = {}

    for col in base_ref.select_dtypes(include=[np.number]).columns:
        if col in ["y_true", "y_pred", "y_pred_proba"]:  # ignora colunas de predição
            continue
        try:
            # criar bins baseados na referência
            bins = np.linspace(base_ref[col].min(), base_ref[col].max(), n_bins + 1)
            ref_perc = np.histogram(base_ref[col], bins=bins)[0] / len(base_ref)
            val_perc = np.histogram(base_val[col], bins=bins)[0] / len(base_val)

            ref_perc = np.where(ref_perc == 0, 0.0001, ref_perc)
            val_perc = np.where(val_perc == 0, 0.0001, val_perc)

            psi = np.sum((val_perc - ref_perc) * np.log(val_perc / ref_perc))
            psi_dict[col] = psi
        except Exception:
            continue

    return pd.DataFrame(list(psi_dict.items()), columns=["variavel", "psi"]).sort_values(by="psi", ascending=False)


# ======================================================
# Função principal
# ======================================================

def gerar_relatorio_titanic():
    modelo_id = "modelo_inv0002"
    pasta = Path("dados") / modelo_id

    arquivos = {
        "mai/25": pasta / "referencia_pred.csv",
        "jun/25": pasta / "validacao_1_pred.csv",
        "jul/25": pasta / "validacao_2_pred.csv",
    }

    metricas_gerais = []
    tabelas_decil = {}
    bases = {}

    for mes, caminho in arquivos.items():
        print(f"\n📊 Processando {mes} ...")
        df = pd.read_csv(caminho)
        bases[mes] = df
        m = calcular_metricas(df)
        m["Safra"] = mes
        metricas_gerais.append(m)
        tabelas_decil[mes] = gerar_tabela_decil(df)

    df_metricas = pd.DataFrame(metricas_gerais).set_index("Safra")

    # ======================================================
    # Gráfico 1 - Decil (última safra)
    # ======================================================
    plt.figure(figsize=(7,4))
    tab_ult = tabelas_decil["jul/25"]
    plt.plot(tab_ult["decil"], tab_ult["previstos/total"], marker='o')
    plt.title("Ordenação - Previstos / Total (Safra Jul/25)")
    plt.xlabel("Decil")
    plt.ylabel("Proporção previstos/total")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # ======================================================
    # Gráfico 2 - Comparação temporal de métricas
    # ======================================================
    plt.figure(figsize=(9,5))
    for col in ["Precisão", "Acurácia", "Recall", "F1_score", "ROC_AUC", "KS"]:
        plt.plot(df_metricas.index, df_metricas[col], marker="o", label=col)
    plt.title("Evolução Temporal das Métricas - Modelo Titanic")
    plt.xlabel("Safra")
    plt.ylabel("Valor da Métrica")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

    # ======================================================
    # Monitoramento de variáveis
    # ======================================================
    print("\n📈 Avaliando estabilidade das variáveis...")

    psi_jun = calcular_psi(bases["mai/25"], bases["jun/25"])
    psi_jul = calcular_psi(bases["mai/25"], bases["jul/25"])

    psi_comparativo = psi_jun.merge(psi_jul, on="variavel", suffixes=("_jun", "_jul"))
    print("\n📊 PSI comparativo:\n", psi_comparativo.round(3))

    # --- Visualização das variáveis com maior drift
    top_vars = psi_jul.sort_values("psi", ascending=False).head(3)["variavel"].tolist()
    for var in top_vars:
        plt.figure(figsize=(6,3))
        plt.hist(bases["mai/25"][var], bins=20, alpha=0.5, label="mai/25")
        plt.hist(bases["jul/25"][var], bins=20, alpha=0.5, label="jul/25")
        plt.title(f"Distribuição de {var} - Drift PSI={psi_jul.loc[psi_jul['variavel']==var,'psi'].values[0]:.3f}")
        plt.legend()
        plt.tight_layout()
        plt.show()

    # ======================================================
    # Resumo final
    # ======================================================
    print("\n📈 Tabela de Métricas por Safra:")
    print(df_metricas.round(3))
    print("\n📊 Exemplo de tabela por decil (última safra):")
    print(tab_ult.round(3))

    print("\n🚨 Variáveis com maior PSI (potencial drift):")
    print(psi_jul.sort_values("psi", ascending=False).head(10).round(3))


# ======================================================
# Execução
# ======================================================

if __name__ == "__main__":
    gerar_relatorio_titanic()
