"""Calcula la recompensa experimental después de cada ejecución sintética."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

STAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE.parent / 'ampliacion_parametrizacion'))
from parametrizar import EXERCISES, save_json, sha256

CHALLENGE = {'40': 0., '60': .5, '80': 1.}
ACTIVE_EPS = 1e-7


def load_config(path):
    config = json.loads(path.read_text(encoding='utf-8-sig'))
    if config['schema_version'] != 1:
        raise ValueError('Versión de configuración no soportada')
    threshold, weight, inactive_limit = config_values(config)
    if not 0 <= threshold < 1 or not 0 <= weight <= 1 or inactive_limit <= 0:
        raise ValueError('Umbral, peso del bono o tolerancia de inactivas fuera de rango')
    return config


def config_values(config):
    values = tuple(config[key] for key in ('umbral_calidad_para_bono', 'peso_maximo_bono_nivel', 'rmse_inactiva_para_factor_cero_grados'))
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ValueError('Los parámetros de recompensa deben ser números finitos')
    return values


def nonnegative(value, field):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f'Métrica inválida: {field}')
    return value


def score(joints, level, config):
    if level not in CHALLENGE:
        raise ValueError(f'Nivel no admitido: {level}')
    threshold, weight, inactive_limit = config_values(config)
    active, little, inactive_errors = [], [], []
    coordinates = set()
    for joint in joints:
        name = joint['coordenada']
        if name in coordinates:
            raise ValueError(f'Coordenada repetida: {name}')
        coordinates.add(name)
        expected = nonnegative(joint['rom_objetivo_grados'], 'ROM objetivo')
        observed = nonnegative(joint['rom_ejecutado_grados'], 'ROM ejecutado')
        error = nonnegative(joint['rmse_angular_grados'], 'RMSE angular')
        if expected <= ACTIVE_EPS:
            inactive_errors.append(error)
            continue
        coverage = min(1., observed / expected)
        precision = max(0., 1. - error / expected)
        joint_score = coverage * precision
        active.append(joint_score)
        if name.startswith('menique_'):
            little.append(joint_score)
    if not active:
        raise ValueError('No se puede puntuar un objetivo sin articulaciones activas')
    overall = math.fsum(active) / len(active)
    focal = math.fsum(little) / len(little) if little else None
    inactive_max = max(inactive_errors, default=0.)
    inactive_factor = max(0., 1. - inactive_max / inactive_limit)
    quality = min(overall, focal) * inactive_factor if focal is not None else overall * inactive_factor
    challenge = CHALLENGE[level]
    bonus = weight * challenge * max(0., (quality - threshold) / (1. - threshold))
    return {
        'coordenadas_activas': len(active), 'coordenadas_activas_menique': len(little),
        'calidad_activa_global': overall, 'calidad_activa_menique': focal,
        'rmse_maximo_inactivas_grados': inactive_max, 'factor_inactivas': inactive_factor,
        'calidad': quality, 'desafio_ordinal': challenge, 'bono_nivel': bonus,
        'recompensa': (quality + bonus) / (1. + weight),
    }


def read_verified(folder, name, manifest):
    path = folder / name
    expected = manifest['tablas'][name]
    if sha256(path) != expected['sha256']:
        raise ValueError(f'SHA-256 incompatible: {name}')
    with path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != expected['filas']:
        raise ValueError(f'Cantidad de filas incompatible: {name}')
    return rows


def score_metrics(folder, config):
    manifest = json.loads((folder / 'manifiesto.json').read_text(encoding='utf-8'))
    if manifest['schema_version'] != 1 or manifest['tipo'] != 'metricas_y_contexto_sinteticos':
        raise ValueError('Formato de métricas no soportado')
    repetitions = read_verified(folder, 'metricas_repeticion.csv', manifest)
    joints = defaultdict(list)
    for joint in read_verified(folder, 'metricas_articulares.csv', manifest):
        joints[joint['evento']].append(joint)
    keys = {row['evento'] for row in repetitions}
    if not keys or keys != joints.keys() or len(keys) != len(repetitions):
        raise ValueError('Las métricas articulares y de repetición no coinciden por evento')
    rows = []
    for repetition in repetitions:
        event = repetition['evento']
        exercise = repetition['ejercicio']
        level = repetition['nivel_objetivo']
        if exercise not in EXERCISES:
            raise ValueError(f'Ejercicio no admitido: {exercise}')
        if len(joints[event]) != 24:
            raise ValueError(f'Evento {event}: se esperaban las 24 coordenadas del modelo')
        result = score(joints[event], level, config)
        if result['coordenadas_activas'] != int(repetition['coordenadas_activas']):
            raise ValueError(f'Evento {event}: número de coordenadas activas incompatible')
        rows.append({'evento': event, 'ejercicio': exercise, 'nivel_objetivo': level, **result})
    return rows, manifest


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(project, metrics, config_path, out):
    if out.is_relative_to(project) and not out.is_relative_to(project / STAGE.name):
        raise ValueError(f'Dentro del proyecto, usar una carpeta nueva de {STAGE.name}')
    if out.exists():
        raise FileExistsError(out)
    config = load_config(config_path)
    rows, source = score_metrics(metrics, config)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix='.tmp-') as tmp:
        staged = Path(tmp) / 'r'
        staged.mkdir()
        table = staged / 'recompensa_por_repeticion.csv'
        write_csv(table, rows)
        save_json(staged / 'manifiesto.json', {
            'schema_version': 1, 'tipo': 'recompensa_experimental_sintetica', 'uso_clinico': False,
            'configuracion': {'ruta': str(config_path), 'sha256': sha256(config_path), 'valores': config},
            'origen': {'sha256_manifiesto_metricas': sha256(metrics / 'manifiesto.json'),
                       'ruta_metricas': str(metrics), 'sesion': source['sesion']},
            'resultados': {'archivo': table.name, 'sha256': sha256(table), 'filas': len(rows)},
            'columna_control_sin_bono': 'calidad', 'momento': 'despues_de_la_repeticion',
            'revision_gui': 'pendiente',
        })
        staged.rename(out)
    return len(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=STAGE.parent)
    parser.add_argument('--metrics', type=Path)
    parser.add_argument('--config', type=Path, default=STAGE / 'config_recompensa.json')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    project = args.project.resolve()
    metrics = args.metrics or project / 'ampliacion_metricas_contexto' / 'resultados'
    count = run(project, metrics.resolve(), args.config.resolve(), args.out.resolve())
    print(f'Recompensa calculada para {count} repeticiones en {args.out.resolve()}')
