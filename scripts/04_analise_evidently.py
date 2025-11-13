import pandas as pd
from pathlib import Path
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
from evidently.metrics import DatasetSummaryMetric

# ======================================================
# Configuração dos caminhos
# ======================================================
BASE_PATH = Path("dados")

MODELOS = {
    "modelo_inv0001": {
        "referencia": BASE_PATH / "modelo_inv0001" / "referencia_pred.csv",
        "validacao": BASE_PATH / "modelo_inv0001" / "validacao_1_pred.csv",
    },
    "modelo_inv0002": {
        "referencia": BASE_PATH / "modelo_inv0002" / "referencia_pred.csv",
        "validacao": BASE_PATH / "modelo_inv0002" / "validacao_1_pred.csv",
    },
    "modelo_inv0003": {
        "referencia": BASE_PATH / "modelo_inv0003" / "referencia_pred.csv",
        "validacao": BASE_PATH / "modelo_inv0003" / "validacao_1_pred.csv",
    },
}

# ======================================================
# Função para gerar relatório Evidently de cada modelo
# ======================================================
def gerar_dashboard_modelo(nome_modelo, ref_path, val_path):
    print(f"📊 Gerando dashboard Evidently para {nome_modelo}...")

    df_ref = pd.read_csv(ref_path)
    df_val = pd.read_csv(val_path)

    # Relatório com resumo e análise de drift
    report = Report(metrics=[
        DatasetSummaryMetric(),
        DataDriftPreset(),
    ])
    print('aqui foi')
    print('df_ref\n', df_ref.shape, df_ref.head())

    print('-'*80)
    print('df_val\n', df_val.shape, df_val.head())

    report.run(reference_data=df_ref, current_data=df_val)
    print('aqui foi 2')
    html = report.get_html()
    print('aqui foi 3')
    return html

# ======================================================
# Montar HTML final com abas separadas por modelo
# ======================================================
abas_html = []
abas_menu = []

for i, (modelo_id, paths) in enumerate(MODELOS.items()):
    aba_id = f"tab{i}"
    conteudo = gerar_dashboard_modelo(modelo_id, paths["referencia"], paths["validacao"])
    abas_menu.append(f'<button class="tablink" onclick="openTab(event, \'{aba_id}\')">{modelo_id}</button>')
    abas_html.append(f'<div id="{aba_id}" class="tabcontent">{conteudo}</div>')

abas_menu_html = "\n".join(abas_menu)
abas_conteudo_html = "\n".join(abas_html)

html_final = f"""
<html>
<head>
  <meta charset="utf-8">
  <title>Monitoramento Multimodelo - Evidently</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin:0; padding:0; background:#fafafa; }}
    .tablink {{
      background-color: #555; color: white; float:left; border:none;
      outline:none; cursor:pointer; padding:10px 16px; font-size:16px;
    }}
    .tablink:hover {{ background-color:#777; }}
    .tabcontent {{ display:none; padding:20px; background-color:#fff; }}
  </style>
</head>
<body>
  <h2 style="padding:16px; background-color:#333; color:#fff;">📈 Monitoramento de Modelos</h2>
  <div>{abas_menu_html}</div>
  {abas_conteudo_html}
  <script>
    function openTab(evt, tabName) {{
      var i, tabcontent, tablinks;
      tabcontent = document.getElementsByClassName("tabcontent");
      for (i = 0; i < tabcontent.length; i++) {{
        tabcontent[i].style.display = "none";
      }}
      tablinks = document.getElementsByClassName("tablink");
      for (i = 0; i < tablinks.length; i++) {{
        tablinks[i].style.backgroundColor = "";
      }}
      document.getElementById(tabName).style.display = "block";
      evt.currentTarget.style.backgroundColor = "#444";
    }}
    document.getElementsByClassName("tablink")[0].click();
  </script>
</body>
</html>
"""

saida = Path("relatorio_multimodelo.html")
saida.write_text(html_final, encoding="utf-8")
print(f"\n✅ Relatório gerado: {saida.resolve()}")
