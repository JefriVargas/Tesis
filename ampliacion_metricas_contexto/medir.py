"""Mide repeticiones sintéticas y construye observaciones previas a cada decisión."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


STAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE.parent / 'ampliacion_parametrizacion'))
from parametrizar import read_mot, save_json, sha256


TIP = 'punta_menique'
ACTIVE_EPS = 1e-7
CONTEXT_FEATURES = (
    'tiempo_sesion_s', 'repeticiones_completadas', 'descanso_desde_ultima_s',
    'hay_repeticion_anterior', 'ultima_cierre_apertura_mano', 'ultima_posicion_mesa',
    'ultima_puno_gancho', 'ultima_puno_recto', 'ultimo_nivel_objetivo_pct_nominal',
    'ultima_fraccion_rom_activo', 'ultimo_rmse_activo_grados',
    'ultima_velocidad_angular_media_activa_grados_s',
    'hay_velocidad_punta_menique_anterior', 'ultima_velocidad_punta_menique_m_s',
)


def speeds(distances, times):
    steps = [b-a for a,b in zip(times, times[1:])]
    return math.fsum(distances) / (times[-1]-times[0]), max(d / dt for d, dt in zip(distances, steps))


def joint_metrics(names, times, target, execution):
    for name, reference, actual in zip(names, zip(*target), zip(*execution)):
        rom_requested = max(reference)-min(reference)
        rom_actual = max(actual)-min(actual)
        active = rom_requested > ACTIVE_EPS
        mean, peak = speeds([abs(b-a) for a,b in zip(actual, actual[1:])], times)
        yield {
            'coordenada': name, 'activa_en_objetivo': active,
            'rom_objetivo_grados': rom_requested, 'rom_ejecutado_grados': rom_actual,
            'fraccion_rom': rom_actual / rom_requested if active else None,
            'rmse_angular_grados': math.sqrt(math.fsum((q-p)**2 for q,p in zip(actual, reference))/len(times)),
            'velocidad_angular_media_abs_grados_s': mean, 'velocidad_angular_pico_abs_grados_s': peak,
        }


def marker_metrics(path, times):
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader)
        rows = [list(map(float, row)) for row in reader]
    columns = header[1:]
    markers = [column.removesuffix('_x_m') for column in columns[::3]]
    expected = [f'{marker}_{axis}_m' for marker in markers for axis in 'xyz']
    if (not markers or len(set(markers)) != len(markers) or header != ['time_s', *expected]
            or len(rows) != len(times)
            or any(len(row) != len(header) or not all(math.isfinite(v) for v in row) or
                   not math.isclose(row[0], time, rel_tol=0., abs_tol=1e-9) for row,time in zip(rows, times))):
        raise ValueError(f'Marcadores o malla temporal inválidos: {path.name}')
    for j, name in enumerate(markers):
        pos = [row[1+3*j:4+3*j] for row in rows]
        distances = [math.dist(a,b) for a,b in zip(pos, pos[1:])]
        mean, peak = speeds(distances, times)
        yield {'marcador': name, 'distancia_m': math.fsum(distances),
               'velocidad_media_m_s': mean, 'velocidad_pico_m_s': peak}


def context_row(event_id, now, completed, rest, last):
    """El evento actual aporta solo su identificador y el instante de decisión."""
    tip_speed = last['velocidad_punta_menique_m_s'] if last else None
    return {
        'evento_referencia': event_id,
        'tiempo_sesion_s': now, 'repeticiones_completadas': completed, 'descanso_desde_ultima_s': rest,
        'hay_repeticion_anterior': int(last is not None),
        **{f'ultima_{e}': int(last is not None and last['ejercicio'] == e) for e in
           ('cierre_apertura_mano', 'posicion_mesa', 'puno_gancho', 'puno_recto')},
        'ultimo_nivel_objetivo_pct_nominal': float(last['nivel_objetivo']) if last else None,
        'ultima_fraccion_rom_activo': last['fraccion_rom_activo'] if last else None,
        'ultimo_rmse_activo_grados': last['rmse_activo_grados'] if last else None,
        'ultima_velocidad_angular_media_activa_grados_s': last['velocidad_angular_media_activa_grados_s'] if last else None,
        'hay_velocidad_punta_menique_anterior': int(tip_speed is not None),
        'ultima_velocidad_punta_menique_m_s': tip_speed,
    }


def verify_file(path, expected_hash):
    value = sha256(path)
    if value != expected_hash:
        raise ValueError(f'SHA-256 distinto del registrado: {path}')
    return value


def local_file(folder, filename):
    path = (folder / filename).resolve()
    if path.parent != folder.resolve():
        raise ValueError(f'Se esperaba un archivo de {folder}: {filename}')
    return path


def measure_event(session_dir, targets, event):
    target_info = event['objetivo']
    target_path = Path(target_info['ruta'])
    if targets:
        target_path = local_file(targets, target_path.name)
    verify_file(target_path, target_info['sha256'])
    executed_info = event['ejecucion_mot']
    exec_path = local_file(session_dir, executed_info['archivo'])
    verify_file(exec_path, executed_info['sha256'])
    names, times, target = read_mot(target_path)
    exec_names, exec_times, execution = read_mot(exec_path)
    if (exec_names != names or exec_times != times or len(times) != event['muestras']
            or not math.isclose(times[-1]-times[0], event['fin_s']-event['inicio_s'], rel_tol=0., abs_tol=1e-8)):
        raise ValueError(f'Alineación temporal o de coordenadas inválida: {exec_path.name}')
    joint = list(joint_metrics(names, times, target, execution))
    active = [q for q in joint if q['activa_en_objetivo']]
    markers = []
    info = event['opensim']
    if info is not None:
        marker_path = local_file(session_dir, info['archivo'])
        verify_file(marker_path, info['sha256'])
        markers = list(marker_metrics(marker_path, times))
        if len(markers) != info['marcadores']:
            raise ValueError(f'Conteo de marcadores inválido: {marker_path.name}')
    tip_speed = next((m['velocidad_media_m_s'] for m in markers if m['marcador'] == TIP), None)
    count = len(active)
    summary = {
        'evento': event['evento'], 'ejercicio': event['ejercicio'], 'nivel_objetivo': event['nivel_objetivo'],
        'inicio_s': event['inicio_s'], 'fin_s': event['fin_s'], 'muestras': len(times),
        'coordenadas_activas': count,
        'fraccion_rom_activo': math.fsum(q['fraccion_rom'] for q in active)/count if count else None,
        'rmse_activo_grados': math.sqrt(math.fsum(q['rmse_angular_grados']**2 for q in active)/count) if count else None,
        'velocidad_angular_media_activa_grados_s': math.fsum(q['velocidad_angular_media_abs_grados_s'] for q in active)/count if count else None,
        'velocidad_punta_menique_m_s': tip_speed,
        'sha256_objetivo_mot': target_info['sha256'], 'sha256_ejecucion_mot': executed_info['sha256'],
        'sha256_marcadores': info['sha256'] if info else None,
    }
    return summary, joint, markers


def analyze(session_path, targets):
    source = json.loads(session_path.read_text(encoding='utf-8'))
    if source['schema_version'] != 1 or source['tipo'] != 'sesion_cinematica_sintetica':
        raise ValueError('Formato de sesión no soportado')
    repetitions, joints, markers, contexts = [], [], [], []
    end = rest = 0.
    for index, event in enumerate(source['eventos'], 1):
        now, stop = event['inicio_s'], event['fin_s']
        if (event['evento'] != index or not math.isfinite(stop) or stop <= now
                or not math.isclose(end, now, rel_tol=0., abs_tol=1e-9)):
            raise ValueError('Eventos fuera de orden, discontinuos o de duración inválida')
        end = stop
        if event['tipo'] == 'descanso':
            rest += stop - now
            continue
        if event['tipo'] != 'repeticion':
            raise ValueError(f'Tipo de evento no soportado: {event["tipo"]}')
        contexts.append(context_row(index, now, len(repetitions), rest, repetitions[-1] if repetitions else None))
        summary, joint, marker = measure_event(session_path.parent, targets, event)
        repetitions.append(summary)
        joints.extend({'evento': index, **item} for item in joint)
        markers.extend({'evento': index, **item} for item in marker)
        rest = 0.
    if not repetitions or not math.isclose(end, source['duracion_s'], rel_tol=0., abs_tol=1e-9):
        raise ValueError('Sesión vacía o duración total incompatible')
    return repetitions, joints, markers, contexts


def write_rows(path, rows):
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(project, session, targets, out):
    if out.is_relative_to(project) and not out.is_relative_to(project / STAGE.name):
        raise ValueError(f'Dentro del proyecto, usar una carpeta nueva de {STAGE.name}')
    if out.exists():
        raise FileExistsError(out)
    repetitions, joints, markers, contexts = analyze(session, targets)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix='.tmp-') as tmp:
        staged = Path(tmp) / 'r'
        staged.mkdir()
        tables = {'metricas_repeticion.csv': repetitions, 'metricas_articulares.csv': joints,
                  'metricas_marcadores.csv': markers, 'contexto_predecision.csv': contexts}
        for name, rows in tables.items():
            if rows:
                write_rows(staged / name, rows)
        save_json(staged / 'manifiesto.json', {
            'schema_version': 1, 'tipo': 'metricas_y_contexto_sinteticos', 'uso_clinico': False,
            'sesion': {'ruta': str(session), 'sha256': sha256(session)},
            'contexto': {'instante': 'antes_de_la_repeticion', 'clave_union': 'evento_referencia',
                         'columnas_vector': CONTEXT_FEATURES, 'datos_faltantes': 'campo vacío'},
            'tablas': {name: {'filas': len(rows), 'sha256': sha256(staged / name) if rows else None}
                       for name, rows in tables.items()}, 'revision_gui': 'pendiente',
        })
        staged.rename(out)
    return len(repetitions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=STAGE.parent)
    parser.add_argument('--session', type=Path)
    parser.add_argument('--targets', type=Path, help='Carpeta de objetivos si cambiaron de ubicación')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    project = args.project.resolve()
    session = args.session or project / 'ampliacion_fatiga_recuperacion' / 'resultados' / 'sesion.json'
    targets = args.targets.resolve() if args.targets else None
    count = run(project, session.resolve(), targets, args.out.resolve())
    print(f'Métricas y contextos para {count} repeticiones en {args.out.resolve()}')
