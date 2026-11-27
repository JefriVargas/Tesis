import argparse
import csv
import json
from pathlib import Path

parser = argparse.ArgumentParser(description="Genera las tablas LaTeX desde los resultados de Tesis I.")
parser.add_argument("--data", type=Path, default=Path("ampliacion_maximo_viable"))
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
data = args.data
out = args.out
out.mkdir(parents=True, exist_ok=True)
names = {
    "linucb": "LinUCB",
    "epsilon_greedy_contextual": r"$\epsilon$-greedy contextual",
    "thompson_contextual": "Thompson contextual",
    "q_learning": "Q-learning",
    "reglas": "Reglas",
}
short_names = names | {"epsilon_greedy_contextual": r"$\epsilon$-greedy", "thompson_contextual": "Thompson"}
comparisons = {
    "calidad_075": r"$\tau_q=0{,}75$",
    "calidad_085": r"$\tau_q=0{,}85$",
    "fallo_050": r"$r_{\mathrm{fallo}}=-0{,}50$",
    "fallo_150": r"$r_{\mathrm{fallo}}=-1{,}50$",
    "viabilidad_070": r"$\tau_v=0{,}70$",
    "viabilidad_090": r"$\tau_v=0{,}90$",
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def decimal(value):
    return f"{100 * float(value):.2f}".replace("-", "\\textminus{}").replace(".", ",")


def number(value):
    return f"{int(value):,}".replace(",", ".")


def write_table(filename, fmt, header, rows):
    body = [rf"\begin{{tabular}}{{{fmt}}}", r"\toprule",
            " & ".join(header) + r" \\", r"\midrule"]
    body.extend(" & ".join(row) + r" \\" for row in rows)
    body.extend([r"\bottomrule", r"\end{tabular}"])
    (out / filename).write_text("\n".join(body) + "\n", encoding="utf-8")


def interval(row):
    low = decimal(row["limite_inferior_ajustado_6"])
    high = decimal(row["limite_superior_ajustado_6"])
    return f"{low} a {high}"


summary = {(row["experimento"], row["politica"]): row
           for row in read_csv(data / "resultados/resumen.csv")
           if row["estrato"] == row["ejercicio"] == "todos"}

write_table("sesiones.tex", "@{}lrrrrrr@{}",
            ["Política", "Aciertos", "Evaluables", r"\% Acierto", "Inciertos", "Sin opción", r"\% Éxito"],
            [[names[policy], number(row["acierto"]), number(row["evaluables"]),
              decimal(row["acierto_condicional"]), number(row["incierto"]),
              number(row["sin_opcion"]), decimal(row["tasa_exito_ejecucion"])]
             for policy in names for row in [summary["sesiones", policy]]])

write_table("banco.tex", "@{}lrrr@{}", ["Política", "Aciertos", "Evaluables", r"\% Acierto"],
            [[names[policy], number(row["acierto"]), number(row["evaluables"]), decimal(row["acierto_condicional"])]
             for policy in names for row in [summary["banco_comun", policy]]])

contrasts = read_csv(data / "resultados/contrastes.csv")
for experiment, file in [("sesiones", "contrastes.tex"), ("banco_comun", "contrastes-banco.tex")]:
    write_table(file, "@{}llrrr@{}", ["Candidata", "Referente", "Perfiles", "Diferencia", "Intervalo ajustado"],
                [[short_names[row["candidato"]], names[row["referente"]], row["perfiles_emparejados"],
                  decimal(row["diferencia_acierto"]), interval(row)]
                 for row in contrasts if row["experimento"] == experiment])

variants = {(row["variante"], row["referente"]): row
            for row in read_csv(data / "sensibilidad_final/contrastes.csv") if row["candidato"] == "linucb"}
write_table("sensibilidad.tex", "@{}llrrr@{}", ["Variante", "Referente", "Perfiles", "Diferencia", "Intervalo ajustado"],
            [[label if comparator == "q_learning" else "", names[comparator], row["perfiles_emparejados"],
              decimal(row["diferencia_acierto"]), interval(row)]
             for key, label in comparisons.items() for comparator in ["q_learning", "reglas"]
             for row in [variants[key, comparator]]])

manifest = json.loads((data / "resultados/manifiesto.json").read_text(encoding="utf-8"))
write_table("perfiles.tex", "@{}llrrr@{}", ["Perfil", "Limitación", "MCP", "PIP", "DIP"],
            [[row["id"], row["estrato"].split("_")[-1].capitalize(), *(str(value) for value in row["capacidad"])]
             for row in manifest["perfiles"]])

bars = [
    r"\begin{figure}[htbp]",
    r"\centering",
    r"\begin{tikzpicture}[x=.105cm,y=.82cm,font=\small]",
    r"\foreach \x in {0,20,40,60,80}{",
    r"  \draw[gray!25] (\x,.4) -- (\x,5.5);",
    r"  \node[below] at (\x,.4) {\x};",
    r"}",
    r"\node[below] at (40,-.2) {Acierto del mayor nivel viable (\%)};",
]
for y, policy in enumerate(reversed(names), 1):
    value = summary["sesiones", policy]["acierto_condicional"]
    color = "blue!58!black" if policy == "linucb" else "blue!22!gray"
    bars += [
        rf"\node[anchor=east] at (0,{y}) {{{short_names[policy]}}};",
        rf"\fill[{color}] (0,{y-.23}) rectangle ({100 * float(value):.4f},{y+.23});",
        rf"\node[anchor=west] at ({100 * float(value):.4f},{y}) {{{decimal(value)}}};",
    ]
bars += [
    r"\end{tikzpicture}",
    r"\caption{Proporción de aciertos entre decisiones evaluables de cada política en sesiones completas.}",
    r"\label{fig:resultados-poli}",
    r"\end{figure}",
]
(out / "figura-resultados.tex").write_text("\n".join(bars) + "\n", encoding="utf-8")

