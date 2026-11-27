"""Simula fatiga y recuperación sintéticas entre repeticiones de OpenSim."""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


STAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE.parent / 'ampliacion_ejecucion_simulada'))
from simular import (check_limits, compare, execute, extract_markers, load_json,
                     load_profiles, model_limits, read_mot, save_json, sha256, write_mot)


def number(value, name, minimum=0., strict=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < minimum or (strict and value == minimum):
        raise ValueError(f'{name}: valor numérico inválido')
    return float(value)


def read_session(path, available):
    config = load_json(path)
    if config['schema_version'] != 1:
        raise ValueError('schema_version debe ser 1')
    config['tasa_fatiga_por_segundo'] = number(config['tasa_fatiga_por_segundo'], 'tasa_fatiga_por_segundo')
    config['perdida_maxima_fraccion'] = number(config['perdida_maxima_fraccion'], 'perdida_maxima_fraccion')
    if config['perdida_maxima_fraccion'] > 1:
        raise ValueError('perdida_maxima_fraccion debe estar entre 0 y 1')
    config['semivida_recuperacion_s'] = number(config['semivida_recuperacion_s'], 'semivida_recuperacion_s', strict=True)
    events = []
    for event in config['eventos']:
        if set(event) == {'descanso_s'}:
            events.append(('descanso', number(event['descanso_s'], 'descanso_s', strict=True)))
        elif set(event) in ({'objetivo'}, {'objetivo', 'repeticiones'}):
            target = event['objetivo']
            count = event.get('repeticiones', 1)
            if not isinstance(target, str) or target not in available:
                raise ValueError(f'Objetivo no incluido en el catálogo: {target!r}')
            if type(count) is not int or count < 1:
                raise ValueError('repeticiones debe ser un entero positivo')
            events.extend(('repeticion', target) for _ in range(count))
        else:
            raise ValueError('Evento inválido: usar objetivo/repeticiones o descanso_s')
    if not any(kind == 'repeticion' for kind, _ in events):
        raise ValueError('La sesión requiere al menos una repetición')
    return config, events


def capacity(rested, fatigue, max_loss):
    return {name: c0 * (1. - max_loss * fatigue[name]) for name, c0 in rested.items()}


def exposure(times, executed, names, rested):
    """Integra la excursión ejecutada relativa a la capacidad descansada."""
    exposure_s = {}
    for name, c0 in rested.items():
        j = names.index(name)
        relative = [abs(q[j] - executed[0][j]) / c0 for q in executed] if c0 else [0.] * len(executed)
        exposure_s[name] = math.fsum((b-a)*(x+y)/2 for a,b,x,y in zip(times, times[1:], relative, relative[1:]))
    return exposure_s


def accumulate(fatigue, exposure_s, rate):
    return {name: f + (1.-f) * (-math.expm1(-rate * exposure_s[name])) for name,f in fatigue.items()}


def recover(fatigue, rest_s, half_life_s):
    remaining = 2. ** (-rest_s / half_life_s)
    return {name: f * remaining for name,f in fatigue.items()}


def load_targets(folder, model_hash, limits):
    paths = {p.name: p for p in folder.glob('*.mot')}
    entries = load_json(folder / 'catalogo.json')
    if not paths or len(entries) != len(paths) or {e['mot'] for e in entries} != set(paths):
        raise ValueError('Objetivos y catálogo incompatibles')
    loaded = {}
    for name, path in paths.items():
        meta = load_json(path.with_suffix('.json'))
        digest = sha256(path)
        if (meta['tipo'] != 'objetivo_cinematico_sintetico' or meta['mot_sha256'] != digest
                or meta['modelo']['sha256'] != model_hash):
            raise ValueError(f'Objetivo o modelo incompatible: {name}')
        columns, times, rows = read_mot(path)
        check_limits(columns, rows, limits)
        loaded[name] = (path, meta, digest, columns, times, rows)
    return loaded


def run(project, targets_path, config_path, profiles_path, out, use_opensim):
    if out.is_relative_to(project) and not out.is_relative_to(project / STAGE.name):
        raise ValueError(f'Dentro del proyecto, usar una carpeta nueva de {STAGE.name}')
    if out.exists():
        raise FileExistsError(out)
    model_path = project / 'mano_rehabilitacion.osim'
    model_hash = sha256(model_path)
    limits = model_limits(model_path)
    targets = load_targets(targets_path, model_hash, limits)
    config, events = read_session(config_path, targets)
    profiles = load_profiles(profiles_path, limits)
    if config['perfil'] not in profiles:
        raise ValueError(f'Perfil desconocido: {config["perfil"]}')
    rested = profiles[config['perfil']]
    rate, max_loss, half_life = (config[key] for key in ('tasa_fatiga_por_segundo', 'perdida_maxima_fraccion', 'semivida_recuperacion_s'))
    fatigue = dict.fromkeys(rested, 0.)
    now = 0.
    timeline = []
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix='.tmp-') as tmp:
        staged = Path(tmp) / 'r'
        staged.mkdir()
        if use_opensim:
            import opensim as osim

            osim.Logger.removeFileSink()
            osim.Logger.addFileSink(str(staged / 'opensim.log'))
        try:
            if use_opensim:
                model = osim.Model(str(model_path))
                model.setUseVisualizer(False)
                state = model.initSystem()
                for name, (lo, hi) in limits.items():
                    coord = model.getCoordinateSet().get(name)
                    if not (math.isclose(math.degrees(coord.getRangeMin()), lo, abs_tol=1e-7)
                            and math.isclose(math.degrees(coord.getRangeMax()), hi, abs_tol=1e-7)):
                        raise ValueError(f'Límites API/XML incompatibles: {name}')
            for index, (kind, value) in enumerate(events, 1):
                caps = capacity(rested, fatigue, max_loss)
                entry = {'evento': index, 'tipo': kind, 'inicio_s': now, 'fatiga_antes': fatigue,
                         'capacidad_antes_grados': caps}
                if kind == 'descanso':
                    now += value
                    next_fatigue = recover(fatigue, value, half_life)
                else:
                    source, meta, digest, names, times, target = targets[value]
                    execution, scales = execute(names, target, caps)
                    mot = staged / f'{index:03}_{source.stem}.mot'
                    write_mot(mot, names, times, execution)
                    out_names, out_times, exported = read_mot(mot)
                    if names != out_names or times != out_times:
                        raise ValueError(f'Malla temporal o coordenadas cambiaron: {mot.name}')
                    check_limits(names, exported, limits)
                    stats = list(compare(names, target, exported, caps, scales))
                    for joint in stats:
                        cap = joint['capacidad_grados']
                        if cap is not None and joint['pico_ejecutado_grados'] > cap + 1e-7:
                            raise ValueError(f'Capacidad excedida: {mot.name}, {joint["coordenada"]}')
                    used = exposure(times, exported, names, rested)
                    next_fatigue = accumulate(fatigue, used, rate)
                    marker_csv = mot.with_name(mot.stem + '_xyz.csv')
                    api = extract_markers(osim, model, state, mot, marker_csv, names, times, exported) if use_opensim else None
                    now += times[-1]-times[0]
                    entry.update({'objetivo': {'ruta': str(source), 'sha256': digest}, 'ejercicio': meta['ejercicio'],
                                  'nivel_objetivo': meta['nivel_preliminar'], 'muestras': len(times),
                                  'fases_relativas_s': meta['fases'], 'exposicion_s': used, 'articulaciones': stats,
                                  'ejecucion_mot': {'archivo': mot.name, 'sha256': sha256(mot)}, 'opensim': api})
                if not math.isfinite(now):
                    raise ValueError('La duración total excede el rango numérico')
                entry.update({'fin_s': now, 'fatiga_despues': next_fatigue,
                              'capacidad_despues_grados': capacity(rested, next_fatigue, max_loss)})
                timeline.append(entry)
                fatigue = next_fatigue
            save_json(staged / 'sesion.json', {
                'schema_version': 1, 'tipo': 'sesion_cinematica_sintetica', 'uso_clinico': False,
                'configuracion': {'ruta': str(config_path), 'sha256': sha256(config_path), 'valores': config},
                'perfiles': {'ruta': str(profiles_path), 'sha256': sha256(profiles_path)},
                'modelo': {'ruta': str(model_path), 'sha256': model_hash}, 'capacidad_descansada_grados': rested,
                'version_opensim': str(osim.GetVersionAndDate()) if use_opensim else None,
                'duracion_s': now, 'revision_gui': 'pendiente', 'eventos': timeline,
            })
            write_timeline(staged / 'evolucion_articular.csv', timeline, rested)
        finally:
            if use_opensim:
                osim.Logger.removeFileSink()
        staged.rename(out)
    return timeline


def write_timeline(path, timeline, rested):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['evento','tipo','inicio_s','fin_s','ejercicio','nivel','coordenada','fatiga_antes','fatiga_despues',
                         'capacidad_antes_grados','capacidad_despues_grados','exposicion_s','pico_objetivo_grados','pico_ejecutado_grados'])
        for event in timeline:
            stats = {row['coordenada']: row for row in event.get('articulaciones', [])}
            for name in rested:
                joint = stats.get(name, {})
                writer.writerow([event['evento'], event['tipo'], event['inicio_s'], event['fin_s'],
                                 event.get('ejercicio'), event.get('nivel_objetivo'), name, event['fatiga_antes'][name],
                                 event['fatiga_despues'][name], event['capacidad_antes_grados'][name],
                                 event['capacidad_despues_grados'][name], event.get('exposicion_s', {}).get(name),
                                 joint.get('pico_objetivo_grados'), joint.get('pico_ejecutado_grados')])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=STAGE.parent)
    parser.add_argument('--targets', type=Path)
    parser.add_argument('--profiles', type=Path)
    parser.add_argument('--config', type=Path, default=STAGE / 'sesion_ejemplo.json')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--con-opensim', action='store_true')
    args = parser.parse_args()
    project = args.project.resolve()
    targets = args.targets or project / 'ampliacion_parametrizacion' / 'objetivos_nominales_40_60_80'
    profiles = args.profiles or project / 'ampliacion_ejecucion_simulada' / 'perfiles_ejemplo.json'
    timeline = run(project, targets.resolve(), args.config.resolve(), profiles.resolve(), args.out.resolve(), args.con_opensim)
    print(f'{len(timeline)} eventos exportados en {args.out.resolve()}')
