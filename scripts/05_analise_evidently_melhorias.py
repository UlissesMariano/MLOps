"""
gerar_relatorio_monitoramento.py

Gera relatório multimodelo (abas por modelo) com:
- tabela de decil e curva "Previstos/Total" (ordenacao por faixa)
- tabela de métricas por safra + gráfico temporal
- PSI das colunas (ref vs validações) + histogramas das top variáveis
- relatório Evidently embutido (DataDrift + DatasetSummary)
- salva em reports/monitoramento_modelos_<YYYY>_<MM>.html
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
from io import BytesIO
import base64
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
)
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
from evidently.metrics import DatasetSummaryMetric

# -------------------------
# Config
# -------------------------
BASE_PATH = Path("dados")
REPORTS_DIR = Path("reports")
REPORTS_DIR.mkdir(exist_ok=True)
DATE_REF = datetime.now().strftime("%Y_%m")

MODELOS = {
    "modelo_inv0001": {
        "referencia": BASE_PATH / "modelo_inv0001" / "referencia_pred.csv",
        "validacao_1": BASE_PATH / "modelo_inv0001" / "validacao_1_pred.csv",
        "validacao_2": BASE_PATH / "modelo_inv0001" / "validacao_2_pred.csv",
    },
    "modelo_inv0002": {
        "referencia": BASE_PATH / "modelo_inv0002" / "referencia_pred.csv",
        "validacao_1": BASE_PATH / "modelo_inv0002" / "validacao_1_pred.csv",
        "validacao_2": BASE_PATH / "modelo_inv0002" / "validacao_2_pred.csv",
    },
    "modelo_inv0003": {
        "referencia": BASE_PATH / "modelo_inv0003" / "referencia_pred.csv",
        "validacao_1": BASE_PATH / "modelo_inv0003" / "validacao_1_pred.csv",
        "validacao_2": BASE_PATH / "modelo_inv0003" / "validacao_2_pred.csv",
    },
}

# -------------------------
# Helpers
# -------------------------
def fig_to_base64(fig):
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def safe_roc_auc(y_true, y_score):
    try:
        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return np.nan

def ks_stat(y_true, y_score):
    try:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        return float(max(tpr - fpr))
    except Exception:
        return np.nan

def calcular_metricas(df, target_col="y_true", proba_col="y_pred_proba", pred_col="y_pred"):
    y_true = df[target_col].values
    y_pred = df[pred_col].values
    y_prob = df[proba_col].values
    metrics = {}
    # for binary metrics, handle cases where metric fails
    try:
        metrics["Precisão"] = precision_score(y_true, y_pred)
    except Exception:
        metrics["Precisão"] = np.nan
    try:
        metrics["Acurácia"] = accuracy_score(y_true, y_pred)
    except Exception:
        metrics["Acurácia"] = np.nan
    try:
        metrics["Recall"] = recall_score(y_true, y_pred)
    except Exception:
        metrics["Recall"] = np.nan
    try:
        metrics["F1_score"] = f1_score(y_true, y_pred)
    except Exception:
        metrics["F1_score"] = np.nan
    metrics["ROC_AUC"] = safe_roc_auc(y_true, y_prob)
    metrics["KS"] = ks_stat(y_true, y_prob)
    return metrics

def tabela_decil(df, proba_col="y_pred_proba", target_col="y_true"):
    df = df.copy()
    # decil: 1 = menor probabilidade, 10 = maior prob
    df["decil"] = pd.qcut(df[proba_col], 10, labels=False, duplicates="drop") + 1
    tab = df.groupby("decil").agg(
        total=(target_col, "count"),
        y_previsto=(target_col, lambda x: (x == 1).sum()),
        y_real=(target_col, "sum"),
        prob_media=(proba_col, "mean")
    ).reset_index().sort_values("decil")
    tab["previstos/total"] = tab["y_previsto"] / tab["total"]
    return tab

def calcular_psi_numeric(ref, val, bins=10):
    psi = {}
    for col in ref.select_dtypes(include=[np.number]).columns:
        if col in ["y_true", "y_pred", "y_pred_proba"]:
            continue
        try:
            # bins based on reference
            minv = ref[col].min()
            maxv = ref[col].max()
            if pd.isna(minv) or pd.isna(maxv) or minv == maxv:
                continue
            edges = np.linspace(minv, maxv, bins+1)
            ref_counts = np.histogram(ref[col].fillna(-999999), bins=edges)[0] / len(ref)
            val_counts = np.histogram(val[col].fillna(-999999), bins=edges)[0] / len(val)
            ref_counts = np.where(ref_counts == 0, 1e-6, ref_counts)
            val_counts = np.where(val_counts == 0, 1e-6, val_counts)
            psi_val = np.sum((val_counts - ref_counts) * np.log(val_counts / ref_counts))
            psi[col] = float(psi_val)
        except Exception:
            continue
    psi_df = pd.DataFrame.from_dict(psi, orient="index", columns=["psi"]).reset_index().rename(columns={"index":"variavel"})
    return psi_df.sort_values("psi", ascending=False)

# -------------------------
# Per-model report generator
# -------------------------
def gerar_html_por_modelo(modelo_id, paths: dict):
    # load three safras
    files = [paths["referencia"], paths["validacao_1"], paths["validacao_2"]]
    labels = ["Referência", "Validação 1", "Validação 2"]
    dfs = {}
    for lab, f in zip(labels, files):
        if not f.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {f}")
        dfs[lab] = pd.read_csv(f)

    # metrics per safra
    metricas = {}
    for lab in labels:
        metricas[lab] = calcular_metricas(dfs[lab])

    df_metricas = pd.DataFrame(metricas).T.round(3)

    # decil table and ordering plot for latest safra (Validação 2)
    tab_decil_latest = tabela_decil(dfs["Validação 2"])
    # ordering plot: previstos/total vs decil
    fig_ord, ax = plt.subplots(figsize=(7,4))
    ax.plot(tab_decil_latest["decil"], tab_decil_latest["previstos/total"], marker='o', linewidth=2)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Decil (1 = menor probabilidade)")
    ax.set_ylabel("Previstos / Total")
    ax.set_title(f"Ordenação - Previstos / Total ({modelo_id} - Validação 2)")
    ax.grid(alpha=0.3)
    img_ord_b64 = fig_to_base64(fig_ord)

    # table HTML for decil (latest)
    html_tab_decil = tab_decil_latest.to_html(index=False, float_format="%.3f", classes="deciltable")

    # temporal metrics plot (lines for each metric across 3 safras)
    df_metricas_plot = df_metricas.copy()
    fig_tm, ax2 = plt.subplots(figsize=(8,4))
    for col in df_metricas_plot.columns:
        ax2.plot(df_metricas_plot.index, df_metricas_plot[col], marker='o', label=col)
    ax2.set_title(f"Evolução Temporal das Métricas - {modelo_id}")
    ax2.set_xlabel("Safra")
    ax2.set_ylabel("Valor")
    ax2.legend(loc="best", fontsize="small")
    ax2.grid(alpha=0.3)
    img_tm_b64 = fig_to_base64(fig_tm)

    # PSI comparisons: reference vs validations
    psi_v1 = calcular_psi_numeric(dfs["Referência"], dfs["Validação 1"])
    psi_v2 = calcular_psi_numeric(dfs["Referência"], dfs["Validação 2"])
    psi_merge = psi_v1.merge(psi_v2, on="variavel", how="outer", suffixes=("_v1", "_v2")).fillna(0)
    psi_html = psi_merge.to_html(index=False, float_format="%.4f", classes="psitable")

    # top variables histograms (from psi_v2 top 3)
    top_vars = psi_v2.sort_values("psi", ascending=False).head(3)["variavel"].tolist()
    hist_imgs = []
    for var in top_vars:
        try:
            figh, axh = plt.subplots(figsize=(5,3))
            axh.hist(dfs["Referência"][var].dropna(), bins=20, alpha=0.5, label="Referência")
            axh.hist(dfs["Validação 2"][var].dropna(), bins=20, alpha=0.5, label="Validação 2")
            axh.set_title(f"{var} (PSI={float(psi_v2.loc[psi_v2['variavel']==var,'psi']):.3f})")
            axh.legend()
            hist_imgs.append(fig_to_base64(figh))
        except Exception:
            continue

    # Evidently report (DataDrift + DatasetSummary)
    report = Report(metrics=[DatasetSummaryMetric(), DataDriftPreset()])
    report.run(reference_data=dfs["Referência"], current_data=dfs["Validação 2"])
    evidently_html = report.get_html()

    # build HTML block for model
        # build HTML block for model
    html_block = f"""
    <div style="padding:20px;">
      <h2 style="margin-bottom:10px;">📊 {modelo_id}</h2>

      <h3 style="margin-top:20px;">Resumo Executivo</h3>
      <p><strong>Métricas (Referência / Validação1 / Validação2)</strong></p>
      <div style="margin-bottom:25px;">
        {df_metricas.to_html(classes='metrics_table', float_format='{:,.3f}'.format)}
      </div>

      <!-- BLOCO 1: gráfico de ordenação + tabela decil -->
      <div style="display:flex; gap:30px; justify-content:space-between; align-items:flex-start; margin-bottom:40px;">
        <div style="flex:2; background:#fafafa; border:1px solid #ddd; border-radius:8px; padding:10px;">
          <h3 style="text-align:center;">Ordenação - Previstos / Total (Validação 2)</h3>
          <img src="data:image/png;base64,{img_ord_b64}" style="width:100%; max-width:720px; display:block; margin:auto;">
        </div>
        <div style="flex:1; background:#fafafa; border:1px solid #ddd; border-radius:8px; padding:10px;">
          <h3 style="text-align:center;">Tabela por Decil (Validação 2)</h3>
          {html_tab_decil}
        </div>
      </div>

      <!-- BLOCO 2: gráfico temporal das métricas -->
      <div style="margin-bottom:40px; background:#fafafa; border:1px solid #ddd; border-radius:8px; padding:10px;">
        <h3 style="text-align:center;">Evolução Temporal das Métricas</h3>
        <img src="data:image/png;base64,{img_tm_b64}" style="width:90%; max-width:900px; display:block; margin:auto;">
      </div>

      <!-- BLOCO 3: PSI e histogramas -->
      <div style="display:flex; flex-direction:column; gap:20px; margin-bottom:40px;">
        <div style="background:#fafafa; border:1px solid #ddd; border-radius:8px; padding:10px;">
          <h3 style="text-align:center;">PSI (Ref vs Validações)</h3>
          {psi_html}
        </div>
        <div style="display:flex; gap:10px; justify-content:space-around; flex-wrap:wrap;">
          {"".join([f'<div style=\"flex:1; min-width:250px; max-width:400px; background:#fff; border:1px solid #ccc; border-radius:6px; padding:5px;\"><img src=\"data:image/png;base64,{im}\" style=\"width:100%;\"></div>' for im in hist_imgs])}
        </div>
      </div>

      <!-- BLOCO 4: Evidently -->
      <div style="margin-top:40px;">
        <h3>Relatório Evidently (detalhado)</h3>
        {evidently_html}
      </div>
    </div>
    <hr style="margin:50px 0;">
    """

    return html_block

# -------------------------
# Main: montar HTML com abas
# -------------------------
def main():
    abas = []
    menu = []
    idx = 0
    for modelo_id, paths in MODELOS.items():
        try:
            block = gerar_html_por_modelo(modelo_id, paths)
            tab_id = f"tab{idx}"
            menu.append(f'<button class="tablink" onclick="openTab(event, \'{tab_id}\')">{modelo_id}</button>')
            abas.append(f'<div id="{tab_id}" class="tabcontent">{block}</div>')
            idx += 1
        except Exception as e:
            print(f"Erro gerando relatório para {modelo_id}: {e}")

    if not abas:
        print("Nenhum relatório gerado.")
        return

    menu_html = "\n".join(menu)
    content_html = "\n".join(abas)

    final_html = f"""
    <html>
    <head>
      <meta charset="utf-8">
      <title>Monitoramento Modelos - {DATE_REF}</title>
      <style>
        body {{ font-family: Arial, sans-serif; margin:0; padding:0; background:#fafafa; }}
        .tablink {{ background-color: #555; color: white; float:left; border:none; outline:none;
                    cursor:pointer; padding:10px 16px; font-size:16px; }}
        .tablink:hover {{ background-color:#777; }}
        .tabcontent {{ display:none; padding:20px; background-color:#fff; clear:both; }}
        table {{ border-collapse: collapse; margin:10px 0; width:100%; }}
        th, td {{ border: 1px solid #ddd; padding:6px; text-align:center; }}
        .metrics_table th, .metrics_table td {{ text-align:center; }}
        h2,h3 {{ margin:8px 0; }}
      </style>
    </head>
    <body>
      <h1 style="padding:12px;background:#333;color:#fff;">📈 Monitoramento de Modelos - {DATE_REF}</h1>
      <div>{menu_html}</div>
      {content_html}
      <script>
        function openTab(evt, tabName) {{
          var i, tabcontent, tablinks;
          tabcontent = document.getElementsByClassName("tabcontent");
          for (i = 0; i < tabcontent.length; i++) tabcontent[i].style.display = "none";
          tablinks = document.getElementsByClassName("tablink");
          for (i = 0; i < tablinks.length; i++) tablinks[i].style.backgroundColor = "";
          document.getElementById(tabName).style.display = "block";
          evt.currentTarget.style.backgroundColor = "#444";
        }}
        document.getElementsByClassName("tablink")[0].click();
      </script>
    </body>
    </html>
    """

    out_path = REPORTS_DIR / f"monitoramento_modelos_{DATE_REF}.html"
    out_path.write_text(final_html, encoding="utf-8")
    print(f"Relatório salvo: {out_path.resolve()}")

if __name__ == "__main__":
    main()
