"""Genera ejecuciones cinemáticas sintéticas con capacidad fija por coordenada."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

# Reutiliza el formato y la comprobación de límites de la etapa anterior.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ampliacion_parametrizacion'))
from parametrizar import check_limits, model_limits, read_mot, save_json, sha256, write_mot

METHOD = 'escala_por_pico_con_capacidad_fija'


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def load_profiles(path, limits):
    content = load_json(path)
    if content['schema_version'] != 1 or not content['perfiles']:
        raise ValueError('Se requiere al menos un perfil con schema_version 1')
    profiles = {}
    for name, profile in content['perfiles'].items():
        if not re.fullmatch(r'[a-z][a-z0-9_-]{0,39}', name):
            raise ValueError(f'Identificador de perfil inválido: {name!r}')
        capacities = profile['capacidad_grados']
        if not isinstance(capacities, dict):
            raise ValueError('capacidad_grados debe ser un objeto')
        for joint, value in capacities.items():
            if joint not in limits:
                raise ValueError(f'Coordenada desconocida: {joint}')
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f'Capacidad inválida para {joint}: {value!r}')
        profiles[name] = capacities
    return profiles


def execute(names, target_rows, capacity):
    """Atenúa el ciclo completo respecto de su postura inicial, sin truncar el pico."""
    starts = target_rows[0]
    peaks = [max(abs(row[j] - q0) for row in target_rows) for j, q0 in enumerate(starts)]
    scales = [min(1., capacity[name] / peak) if peak and name in capacity else 1.
              for name, peak in zip(names, peaks)]
    rows = [[q if scale == 1. else q0 + scale * (q - q0)
             for q, q0, scale in zip(row, starts, scales)] for row in target_rows]
    return rows, scales


def compare(names, target, execution, capacities, scales):
    for name, requested, achieved, scale in zip(names, zip(*target), zip(*execution), scales):
        errors = [a - b for a, b in zip(requested, achieved)]
        yield {
            'coordenada': name, 'capacidad_grados': capacities.get(name),
            'escala_aplicada': scale, 'limitada': scale < 1.,
            'pico_objetivo_grados': max(abs(q - requested[0]) for q in requested),
            'pico_ejecutado_grados': max(abs(q - achieved[0]) for q in achieved),
            'rom_objetivo_grados': max(requested) - min(requested),
            'rom_ejecutado_grados': max(achieved) - min(achieved),
            'rmse_grados': math.sqrt(math.fsum(x*x for x in errors) / len(errors)),
        }


def extract_markers(osim, model, state, mot, output, names, times, rows):
    storage = osim.Storage(str(mot))
    labels = storage.getColumnLabels()
    if (not storage.isInDegrees() or storage.getSize() != len(times)
            or [labels.get(i) for i in range(labels.getSize())] != ['time', *names]):
        raise ValueError(f'Formato incompatible con OpenSim: {mot.name}')
    coords = [model.getCoordinateSet().get(n) for n in names]
    marker_set = model.getMarkerSet()
    markers = [marker_set.get(i) for i in range(marker_set.getSize())]
    if not markers:
        raise ValueError('El modelo no contiene marcadores')
    read_error = state_error = 0.
    with output.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['time_s', *[f'{m.getName()}_{a}_m' for m in markers for a in 'xyz']])
        for index, (t, row) in enumerate(zip(times, rows)):
            vector = storage.getStateVector(index)
            data = vector.getData()
            if abs(vector.getTime() - t) > 1e-9 or data.getSize() != len(row):
                raise ValueError(f'Tiempo o dimensiones incompatibles en {mot.name}, fila {index}')
            values = [data.get(j) for j in range(len(row))]
            if not all(math.isfinite(q) for q in values):
                raise ValueError(f'Lectura no finita: {mot.name}, fila {index}')
            read_error = max(read_error, max(abs(a-b) for a, b in zip(values, row)))
            state.setTime(vector.getTime())
            for coord, q in zip(coords, values):
                coord.setValue(state, math.radians(q), False)
            model.realizePosition(state)
            state_error = max(state_error, max(abs(math.degrees(c.getValue(state))-q) for c, q in zip(coords, values)))
            positions = [marker.getLocationInGround(state) for marker in markers]
            xyz = [position.get(i) for position in positions for i in range(3)]
            if not all(math.isfinite(x) for x in xyz):
                raise ValueError(f'Posición no finita: {mot.name}, fila {index}')
            writer.writerow([t, *xyz])
    if read_error > 1e-9 or state_error > 1e-6:
        raise ValueError(f'Valores incompatibles con OpenSim: {mot.name}')
    return {'marcadores': len(markers), 'error_lectura_grados': read_error,
            'error_estado_grados': state_error, 'archivo': output.name, 'sha256': sha256(output)}


def simulate(project, targets, profiles_path, out, use_opensim):
    if out.is_relative_to(project) and not out.is_relative_to(project / 'ampliacion_ejecucion_simulada'):
        raise ValueError('Dentro del proyecto, usar una carpeta nueva de ampliacion_ejecucion_simulada')
    if out.exists():
        raise FileExistsError(out)
    model_path = project / 'mano_rehabilitacion.osim'
    model_hash = sha256(model_path)
    limits = model_limits(model_path)
    profiles = load_profiles(profiles_path, limits)
    source_hash = sha256(profiles_path)
    target_paths = sorted(targets.glob('*.mot'))
    catalog = load_json(targets / 'catalogo.json')
    if (not target_paths or len(catalog) != len(target_paths)
            or {e['mot'] for e in catalog} != {p.name for p in target_paths}):
        raise ValueError('Los archivos de objetivos deben coincidir con el catálogo')

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix='.tmp-') as temp:
        staged = Path(temp) / 'r'
        staged.mkdir()
        if use_opensim:
            import opensim as osim

            osim.Logger.removeFileSink()
            log_path = staged / 'opensim.log'
            osim.Logger.addFileSink(str(log_path))
        try:
            if use_opensim:
                model = osim.Model(str(model_path))
                model.setUseVisualizer(False)
                state = model.initSystem()
                for name, (lo, hi) in limits.items():
                    c = model.getCoordinateSet().get(name)
                    if abs(math.degrees(c.getRangeMin())-lo) > 1e-7 or abs(math.degrees(c.getRangeMax())-hi) > 1e-7:
                        raise ValueError(f'Límites API/XML incompatibles: {name}')
            index = []
            summaries = []
            for source in target_paths:
                meta = load_json(source.with_suffix('.json'))
                source_mot_hash = sha256(source)
                if (meta['tipo'] != 'objetivo_cinematico_sintetico' or meta['mot_sha256'] != source_mot_hash
                        or meta['modelo']['sha256'] != model_hash):
                    raise ValueError(f'Objetivo o modelo incompatible: {source.name}')
                names, times, target = read_mot(source)
                check_limits(names, target, limits)
                for profile, caps in profiles.items():
                    folder = staged / profile
                    folder.mkdir(exist_ok=True)
                    mot = folder / (source.stem + '_ejecucion.mot')
                    execution, scales = execute(names, target, caps)
                    write_mot(mot, names, times, execution)
                    output_names, output_times, exported = read_mot(mot)
                    if output_names != names or output_times != times:
                        raise ValueError(f'El MOT cambió las coordenadas o la malla temporal: {mot.name}')
                    check_limits(names, exported, limits)
                    stats = list(compare(names, target, exported, caps, scales))
                    for joint in stats:
                        cap = joint['capacidad_grados']
                        if cap is not None and joint['pico_ejecutado_grados'] > cap + 1e-7:
                            raise ValueError(f'Capacidad excedida tras exportar: {joint["coordenada"]}')
                    marker_csv = mot.with_name(mot.stem + '_marcadores.csv')
                    api = extract_markers(osim, model, state, mot, marker_csv, names, times, exported) if use_opensim else None
                    details = {
                        'schema_version': 1, 'tipo': 'ejecucion_cinematica_sintetica', 'uso_clinico': False,
                        'perfil': profile, 'metodo': METHOD, 'ejercicio': meta['ejercicio'],
                        'nivel_objetivo': meta['nivel_preliminar'], 'muestras': len(times),
                        'duracion_s': times[-1]-times[0], 'fases': meta['fases'], 'unidad_articular': 'grados',
                        'objetivo': {'ruta': str(source), 'sha256': source_mot_hash},
                        'perfiles': {'ruta': str(profiles_path), 'sha256': source_hash},
                        'modelo': {'ruta': str(model_path), 'sha256': model_hash},
                        'ejecucion_mot_sha256': sha256(mot), 'opensim': api, 'articulaciones': stats,
                    }
                    save_json(mot.with_suffix('.json'), details)
                    index.append({'perfil': profile, 'objetivo': source.name, 'mot': mot.relative_to(staged).as_posix(),
                                  'metadatos': mot.with_suffix('.json').relative_to(staged).as_posix(),
                                  'muestras': len(times), 'articulaciones_limitadas': sum(s['limitada'] for s in stats),
                                  'opensim': api})
                    summaries.extend({'perfil': profile, 'ejercicio': meta['ejercicio'],
                                      'nivel_objetivo': meta['nivel_preliminar'], **stat} for stat in stats)
            with (staged / 'comparacion_articular.csv').open('x', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
                writer.writeheader()
                writer.writerows(summaries)
            save_json(staged / 'catalogo_ejecuciones.json', {'metodo': METHOD, 'version_opensim': str(osim.GetVersionAndDate()) if use_opensim else None,
                                                            'interprete': sys.executable, 'ejecuciones': index})
        finally:
            if use_opensim:
                osim.Logger.removeFileSink()
        staged.rename(out)
    return index


if __name__ == '__main__':
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=folder.parent)
    parser.add_argument('--targets', type=Path)
    parser.add_argument('--profiles', type=Path, default=folder / 'perfiles_ejemplo.json')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--con-opensim', action='store_true')
    args = parser.parse_args()
    project = args.project.resolve()
    targets = args.targets or project / 'ampliacion_parametrizacion' / 'objetivos_nominales_40_60_80'
    result = simulate(project, targets.resolve(), args.profiles.resolve(), args.out.resolve(), args.con_opensim)
    print(f'{len(result)} ejecuciones sintéticas exportadas a {args.out.resolve()}')
