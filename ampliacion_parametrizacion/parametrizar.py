"""Objetivos cinemáticos sintéticos; biblioteca estándar, sin GUI ni pacientes."""
from __future__ import annotations

import argparse
from bisect import bisect_right
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

EXERCISES = ('cierre_apertura_mano', 'posicion_mesa', 'puno_gancho', 'puno_recto')
LEVELS = {'40': .4, '60': .6, '80': .8}
SOURCE_KNOTS = (0., .5, 2., 2.7, 4.5, 5.)
PHASE_NAMES = ('reposo_inicial', 'ida', 'mantenimiento', 'retorno', 'reposo_final')
DEFAULT_PHASES = (.5, 1.5, .7, 1.8, .5)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def read_mot(path):
    lines = Path(path).read_text(encoding='utf-8-sig').splitlines()
    end = next(i for i, line in enumerate(lines) if line.strip().lower() == 'endheader')
    header = dict(line.strip().split('=', 1) for line in lines[:end] if '=' in line)
    if header.get('inDegrees', '').lower() != 'yes':
        raise ValueError('Se requieren grados explícitos: ' + str(path))
    names = lines[end + 1].split()
    rows = [list(map(float, line.split())) for line in lines[end + 2:] if line.strip()]
    if names[0] != 'time' or len(set(names)) != len(names) or len(rows) < 2:
        raise ValueError('Tabla inválida')
    if int(header['nRows']) != len(rows) or int(header['nColumns']) != len(names):
        raise ValueError('Dimensiones inconsistentes')
    if any(len(row) != len(names) or not all(math.isfinite(v) for v in row) for row in rows):
        raise ValueError('Valores o columnas inválidos')
    if any(b[0] <= a[0] for a, b in zip(rows, rows[1:])):
        raise ValueError('Tiempo no creciente')
    return names[1:], [r[0] for r in rows], [r[1:] for r in rows]


def model_limits(path):
    root = ET.parse(path).getroot()
    limits = {}
    # Este modelo solo tiene PinJoint/UniversalJoint: coordenadas rotacionales.
    joints = root.findall('.//JointSet/objects/*')
    for joint in joints:
        coords = joint.findall('./coordinates/Coordinate')
        if coords and joint.tag not in ('PinJoint', 'UniversalJoint'):
            raise ValueError('Tipo de articulación no soportado: ' + joint.tag)
        for coord in coords:
            lo, hi = map(float, coord.findtext('range').split())
            if not math.isfinite(lo) or not math.isfinite(hi) or lo >= hi:
                raise ValueError('Límites inválidos')
            name = coord.attrib['name']
            if name in limits:
                raise ValueError('Coordenada repetida')
            limits[name] = (math.degrees(lo), math.degrees(hi))
    if len(limits) != 24:
        raise ValueError('Se esperan las 24 coordenadas del modelo recibido')
    return limits


def check_limits(names, rows, limits):
    if set(names) != set(limits):
        raise ValueError('Coordenadas MOT/modelo distintas')
    for row in rows:
        for name, q in zip(names, row):
            lo, hi = limits[name]
            if not math.isfinite(q) or q < lo - 1e-7 or q > hi + 1e-7:
                raise ValueError(f'{name}={q} fuera de [{lo}, {hi}]; no se recorta silenciosamente')


def interpolate(times, rows, t):
    i = min(max(bisect_right(times, t) - 1, 0), len(times) - 2)
    f = min(1., max(0., (t - times[i]) / (times[i + 1] - times[i])))
    return [a + f * (b - a) for a, b in zip(rows[i], rows[i + 1])]


def nominal(project, exercise):
    if exercise not in EXERCISES:
        raise ValueError('Ejercicio fuera del alcance')
    path = Path(project) / 'ejercicios_fase3' / (exercise + '.mot')
    names, times, rows = read_mot(path)
    if abs(times[0]) > 1e-8 or abs(times[-1] - 5.) > 1e-8:
        raise ValueError('El perfil nominal debe cubrir [0,5] s')
    active = [n for j, n in enumerate(names) if max(r[j] for r in rows) - min(r[j] for r in rows) > 1e-7]
    # La selección procede de variación real del MOT, sin escalar ceros ni posturas fijas.
    for j, n in enumerate(names):
        if n in active and any(r[j] < rows[0][j] - 1e-7 for r in rows):
            raise ValueError('Perfil con excursión negativa: requiere revisión de la referencia')
    return path, names, times, rows, active


def generate(project, exercise, factor=.6, duration=5., phases=DEFAULT_PHASES, hz=100., factors=None):
    if not all(math.isfinite(x) for x in (factor, duration, hz, *phases)):
        raise ValueError('Parámetros no finitos')
    if len(phases) != 5 or any(x <= 0 for x in phases) or duration <= 0 or hz <= 0:
        raise ValueError('Duración, frecuencia y cinco pesos de fase deben ser positivos')
    if not 0 <= factor <= 1:
        raise ValueError('Factor fuera de [0,1] del rango nominal')
    count = round(duration * hz)
    if count < 5 or count > 1_000_000:
        raise ValueError('Número de muestras fuera de [6,1000001]')
    phase_durations = [duration * p / sum(phases) for p in phases]
    if min(phase_durations) < 2 * duration / count:
        raise ValueError('Cada fase requiere al menos dos intervalos de muestreo')
    model = Path(project) / 'mano_rehabilitacion.osim'
    limits = model_limits(model)
    source, names, source_t, source_rows, active = nominal(project, exercise)
    check_limits(names, source_rows, limits)
    factors = dict(factors or {})
    if set(factors) - set(active):
        raise ValueError('Solo se permiten factores por articulación activa: ' + str(set(factors) - set(active)))
    scales = {n: factors.get(n, factor) for n in active}
    if any(not math.isfinite(x) or not 0 <= x <= 1 for x in scales.values()):
        raise ValueError('Factores articulares fuera de [0,1]')
    knots = [0.]
    for d in phase_durations:
        knots.append(knots[-1] + d)
    knots[-1] = duration
    times = [duration * i / count for i in range(count + 1)]
    rows = []
    for t in times:
        i = min(bisect_right(knots, t) - 1, 4)
        u = (t - knots[i]) / (knots[i + 1] - knots[i])
        nominal_t = SOURCE_KNOTS[i] + u * (SOURCE_KNOTS[i + 1] - SOURCE_KNOTS[i])
        q = interpolate(source_t, source_rows, nominal_t)
        rows.append([source_rows[0][j] + scales.get(n, 1.) * (v - source_rows[0][j]) for j, (n, v) in enumerate(zip(names, q))])
    check_limits(names, rows, limits)
    metadata = {
        'schema_version': 1, 'tipo': 'objetivo_cinematico_sintetico', 'ejercicio': exercise,
        'uso_clinico': False, 'ejecucion_paciente': None,
        'advertencia': '40/60/80% son niveles preliminares del rango nominal sintético, no prescripciones clínicas ni capacidad de un paciente.',
        'formula': 'q_obj_j(t)=q_nom_j(0)+alpha_j*(q_nom_j(t_nom(t))-q_nom_j(0)); inactivas conservadas',
        'interpolacion': 'lineal entre muestras nominales; deformación temporal por fases',
        'factor_global': factor, 'factores_activos': scales,
        'duracion_s': duration, 'frecuencia_solicitada_hz': hz, 'frecuencia_efectiva_hz': count / duration,
        'muestras': len(times), 'unidad_articular': 'grados', 'unidad_tiempo': 'segundos',
        'fases': [{'nombre': n, 'inicio_s': knots[i], 'fin_s': knots[i+1]} for i, n in enumerate(PHASE_NAMES)],
        'fuente_fases_s': list(SOURCE_KNOTS),
        'fuente_nominal': {'ruta': str(source.resolve()), 'sha256': sha256(source)},
        'modelo': {'ruta': str(model.resolve()), 'sha256': sha256(model)},
        'generador_sha256': sha256(Path(__file__)),
        'origen_limites_fases': 'scripts/generar_fase2_fase3.py:profile y scripts/generar_ejercicios_adicionales.py:smoothstep',
        'limites_verificados': True,
        'articulaciones': {n: {'activa': n in active, 'base_grados': source_rows[0][j],
            'rom_nominal_grados': max(r[j] for r in source_rows) - min(r[j] for r in source_rows),
            'rom_exportado_grados': max(r[j] for r in rows) - min(r[j] for r in rows),
            'limites_modelo_grados': limits[n]} for j, n in enumerate(names)},
    }
    return names, times, rows, metadata


def write_mot(path, names, times, rows):
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:
        f.write(f'name {Path(path).stem}\nversion=1\nnRows={len(rows)}\nnColumns={len(names)+1}\ninDegrees=yes\nendheader\n')
        f.write('time\t' + '\t'.join(names) + '\n')
        for t, row in zip(times, rows):
            f.write('\t'.join(format(v, '.12g') for v in [t, *row]) + '\n')


def export(project, out, exercises=EXERCISES, levels=LEVELS, **kwargs):
    out = Path(out).resolve()
    project = Path(project).resolve()
    # No se permite exportar sobre directorios originales del proyecto.
    if out.is_relative_to(project) and not out.is_relative_to(project / 'ampliacion_parametrizacion'):
        raise ValueError('Dentro del proyecto, exportar solo en ampliacion_parametrizacion')
    prepared = [(e, level, generate(project, e, factor=factor, **kwargs)) for e in exercises for level, factor in levels.items()]
    out.mkdir(parents=True, exist_ok=False)
    catalog = []
    for e, level, (names, times, rows, meta) in prepared:
        stem = f'{e}_nivel_{level}'
        mot = out / (stem + '.mot')
        write_mot(mot, names, times, rows)
        meta['nivel_preliminar'] = level
        meta['mot_sha256'] = sha256(mot)
        save_json(out / (stem + '.json'), meta)
        catalog.append({'ejercicio': e, 'nivel_preliminar': level, 'mot': mot.name, 'metadatos': stem + '.json'})
    save_json(out / 'catalogo.json', catalog)
    return catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--out', type=Path, required=True, help='Carpeta NUEVA; nunca se sobrescribe')
    parser.add_argument('--exercise', choices=EXERCISES)
    parser.add_argument('--level', choices=LEVELS)
    parser.add_argument('--duration', type=float, default=5.)
    parser.add_argument('--hz', type=float, default=100.)
    parser.add_argument('--phases', type=float, nargs=5, default=DEFAULT_PHASES, metavar='PESO')
    parser.add_argument('--joint-factors', type=Path, help='JSON {coordenada_activa: factor_0_a_1}; sustituye el factor del nivel')
    args = parser.parse_args()
    factors = json.loads(args.joint_factors.read_text(encoding='utf-8')) if args.joint_factors else None
    catalog = export(args.project, args.out, (args.exercise,) if args.exercise else EXERCISES,
        {args.level: LEVELS[args.level]} if args.level else LEVELS,
        duration=args.duration, hz=args.hz, phases=args.phases, factors=factors)
    print(f'Exportados {len(catalog)} objetivos en {args.out.resolve()}')


if __name__ == '__main__':
    main()
