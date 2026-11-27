"""Análisis de un parámetro por vez para las sesiones completas."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from pathlib import Path
import tempfile

import numpy as np

from evaluar import (EXERCISES, JOINTS, LEVELS, POLICIES, ROOT, STAGE, Entorno3CC, Politica,
                     Referencia, contrasts, load_json, recompensa, registro_referencia, save_json, write_csv)
from entorno_3cc import COORDENADAS, DEDOS, execute, score
from medir import TIP, joint_metrics
from modelo_3cc import Estado3CC
from referencia import clasificar

VARIANTS = {
    'calidad_075': {'umbral_calidad': .75}, 'calidad_085': {'umbral_calidad': .85},
    'fallo_050': {'recompensa_fallo': -.5}, 'fallo_150': {'recompensa_fallo': -1.5},
}


class EntornoMedicion(Entorno3CC):
    """Conserva el contexto y la calidad, midiendo solo el marcador que se usa."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._coords = {name: self._model.getCoordinateSet().get(name) for name in self._limits}
        self._tip = self._model.getMarkerSet().get(TIP)
        self._affine = {}

    def avanzar(self, state, action, pause):
        params = self._params
        _, _, _, _, times, _ = self._targets[action]
        demands = self._demands[action]
        cache = self._affine.get((action, pause))
        if cache is None:
            cache = {}
            for finger, loads in demands.items():
                segments = [(b-a, (x+y)/2) for a, b, x, y in zip(times, times[1:], loads, loads[1:])]
                segments.append((pause, 0.))
                matrix = np.eye(3)
                for duration, load in segments:
                    if duration <= 0:
                        continue
                    n = int(np.ceil(duration/params.paso_maximo_s))
                    dt = duration/n
                    evolve = np.array([
                        [1-dt*(params.desarrollo+params.fatiga), 0, dt*params.desarrollo*load],
                        [dt*params.fatiga, 1-dt*params.recuperacion, 0],
                        [0, 0, 1],
                    ])
                    matrix = np.linalg.matrix_power(evolve, n) @ matrix
                cache[finger] = (matrix, max(loads), (times[-1]-times[0])+pause)
            self._affine[action, pause] = cache
        output = {}
        for finger, compartments in state.items():
            matrix, peak, duration = cache[finger]
            active_bound = max(compartments.activo, peak)
            if (params.desarrollo != params.relajacion or
                    1-compartments.fatigado-active_bound*(1+params.fatiga*duration) < peak):
                raise ValueError('La recurrencia lineal requiere reserva suficiente')
            active, fatigued, _ = matrix @ [compartments.activo, compartments.fatigado, 1.]
            output[finger] = Estado3CC(1-active-fatigued, active, fatigued)
        return output

    def step_fast(self, action):
        _, meta, _, names, times, target = self._targets[action]
        index = self._completed + 1
        capacity = {j: c * self._compartimentos[COORDENADAS[j]].capacidad_residual
                    if j in COORDENADAS else c for j, c in self._rested.items()}
        rows, _ = execute(names, target, capacity)
        rows, _ = self._variabilidad.aplicar(self._seed, index, names, times, rows, meta, capacity, self._limits)
        joints = list(joint_metrics(names, times, target, rows))
        quality = score(joints, action[1], self._reward)['calidad']
        active = [j for j in joints if j['activa_en_objetivo']]
        state = self._state
        coords = [self._coords[n] for n in names]
        radians = np.deg2rad(rows)
        for coord, value in zip(coords, radians[0]):
            coord.setValue(state, float(value), False)
        variable = np.flatnonzero(np.ptp(radians, axis=0) > 0)
        variable_coords = [coords[j] for j in variable]
        positions = []
        for t, values in zip(times, radians[:, variable]):
            state.setTime(t)
            for coord, value in zip(variable_coords, values):
                coord.setValue(state, float(value), False)
            self._model.realizePosition(state)
            point = self._tip.getLocationInGround(state)
            positions.append((point.get(0), point.get(1), point.get(2)))
        duration = times[-1]-times[0]
        pause = self._pauses.get(index, 0.)
        self._compartimentos = self.avanzar(self._compartimentos, action, pause)
        self._now += duration + pause
        self._last_rest = pause
        self._completed = index
        self._rest_count += int(bool(pause))
        self._last = {'ejercicio': action[0], 'nivel_objetivo': action[1],
                      'fraccion_rom_activo': float(np.mean([j['fraccion_rom'] for j in active])),
                      'rmse_activo_grados': float(np.sqrt(np.mean([j['rmse_angular_grados']**2 for j in active]))),
                      'velocidad_angular_media_activa_grados_s': float(np.mean([j['velocidad_angular_media_abs_grados_s'] for j in active])),
                      'velocidad_punta_menique_m_s': float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()/duration)}
        return quality, (self.observar() if index < self._horizon else None)


class ReferenciaRapida(Referencia):
    def calidades(self, env, action, *, pausing, start=0, stop=None):
        target = self.targets[action]
        state = dict(env._compartimentos)
        values = []
        for i, pause in enumerate(pausing):
            capacity = np.array([env._rested.get(name, np.inf) *
                                 (state[COORDENADAS[name]].capacidad_residual
                                  if name in COORDENADAS else 1.) for name in target['joints']])
            ratio = capacity / target['peak']
            scale = np.minimum(np.minimum(1., ratio)*target['gain'][i, start:stop],
                               np.minimum(target['joint_limit'], ratio))
            error = np.sqrt(np.maximum(0, scale**2*target['squares'][i, start:stop]
                                      - 2*scale*target['cross'][i, start:stop] + target['target_square']))
            quality = (np.minimum(1., scale*target['rom'][i, start:stop]/target['range'])
                       * np.maximum(0, 1.-error/target['range']))
            overall, focal = quality.mean(axis=1), target['focal']
            values.append(np.minimum(overall, quality[:, focal].mean(axis=1)) if focal.any() else overall)
            if i + 1 < len(pausing):
                state = env.avanzar(state, action, pause)
        return np.asarray(values)


def validar(env, ref, seed):
    actions = [(e, l) for e in EXERCISES for l in LEVELS] * 2
    env.reset(semilla_paciente=seed)
    observed = []
    for a in actions:
        bt = env.step(a)
        observed.append((bt['componentes_recompensa']['calidad'], bt['x_t1'], dict(env._compartimentos)))
    env.reset(semilla_paciente=seed)
    error_quality, error_context, error_3cc = 0., 0., 0.
    baseline_ref = Referencia.__new__(Referencia)
    baseline_ref.targets, baseline_ref.config = ref.targets, ref.config
    for i, (a, (quality, context, state)) in enumerate(zip(actions, observed)):
        if i in (0, 7, 15, 23):
            options = {'pausing': [0., 20., 0.], 'start': 0, 'stop': 256}
            error = np.abs(ref.calidades(env, a, **options) - baseline_ref.calidades(env, a, **options)).max()
            if error > 2e-9:
                raise ValueError(f'Calidades contrafactuales incompatibles: {error}')
        q, x = env.step_fast(a)
        error_quality = max(error_quality, abs(q-quality))
        error_context = max(error_context, max(abs(x[k]-context[k]) for k in x if x[k] is not None))
        for finger in DEDOS:
            error_3cc = max(error_3cc, abs(state[finger].fatigado-env._compartimentos[finger].fatigado))
    if error_quality > 1e-8 or error_context > 1e-8 or error_3cc > 1e-10:
        raise ValueError((error_quality, error_context, error_3cc))
    return {'calidad': error_quality, 'contexto': error_context, 'fatiga': error_3cc}


_REF = None


def bloque(job):
    global _REF
    project, out, profile, index, rep, manifest = job
    import opensim
    opensim.Logger.setLevelString('error')
    base = manifest['protocolo']
    options = manifest['politicas']
    pid = profile['id']
    pseed = base['semilla_pacientes'] + 29*index + rep
    seed = base['semilla_politicas'] + 29*index + rep
    offset = (index+rep) % len(EXERCISES)
    order = EXERCISES[offset:] + EXERCISES[:offset]
    with tempfile.TemporaryDirectory() as work:
        profiles = Path(work) / 'perfil.json'
        save_json(profiles, {'schema_version': 1, 'perfiles': {pid: {'capacidad_grados': dict(zip(JOINTS, profile['capacidad']))}}})
        env = EntornoMedicion(project, STAGE/'resultados/pausas.json', perfil=pid, profiles=profiles,
                              semilla_paciente=pseed, config=ROOT/'ampliacion_3cc/cargas_3cc.json',
                              config_variabilidad=ROOT/'ampliacion_3cc/config_variabilidad.json',
                              reward=ROOT/'ampliacion_recompensa/config_recompensa.json')
    if _REF is None:
        _REF = ReferenciaRapida(env, base)
    ref = _REF
    parity = validar(env, ref, pseed) if index == rep == 0 else None
    rows = []
    for label, changes in VARIANTS.items():
        cfg = {**base, **changes}
        ref.config = cfg
        for name in POLICIES:
            policy = Politica(name, seed, options, cfg)
            x = env.reset()
            for i in range(cfg['repeticiones']):
                e = order[i % len(order)]
                action = policy.elegir(e, x)
                result = registro_referencia(ref.evaluar(env, e), action[1])
                q, next_x = env.step_fast(action)
                reward = recompensa(q, action[1], cfg)
                policy.actualizar(x, action, reward, next_x, next_x is None, order[(i+1) % len(order)])
                rows.append({'variante': label, 'experimento': 'sesiones', 'politica': name, 'perfil': pid,
                             'estrato': profile['estrato'], 'semilla_paciente': pseed, 'decision': i+1,
                             'ejercicio': e, 'nivel_ejecutado': action[1], 'calidad_ejecucion': q,
                             'exito_ejecucion': int(q >= cfg['umbral_calidad']),
                             'recompensa_ejecucion': reward, 'maximo_viable': result['maximo_viable'],
                             'clasificacion': result['clasificacion']})
                x = next_x
    save_json(out/'bloques'/f'{pid}_{rep}.json', {'decisiones': rows, 'paridad': parity})
    return pid, rep


def reclasificar(rows, base, eta):
    for row in rows:
        estimates = {level: clasificar(int(row[f'exitos_{level}']), int(row[f'bloques_{level}']), eta) for level in LEVELS}
        maximum = 'sin_opcion'
        for level in reversed(LEVELS):
            state = estimates[level]['estado']
            if state != 'inviable':
                maximum = level if state == 'viable' else 'incierto'
                break
        label = registro_referencia((maximum, estimates), row['nivel_recomendado'])
        yield {k: v for k, v in {**row, **label, 'variante': f'viabilidad_{int(eta*100):03}'}.items()
               if k in ('variante', 'experimento', 'politica', 'perfil', 'estrato', 'semilla_paciente', 'decision',
                        'ejercicio', 'nivel_ejecutado', 'calidad_ejecucion', 'exito_ejecucion',
                        'recompensa_ejecucion', 'maximo_viable', 'clasificacion')}


def run(project, out, workers):
    from evaluar import medidas
    manifest = load_json(STAGE/'resultados/manifiesto.json')
    out.mkdir(exist_ok=False, parents=True)
    (out/'bloques').mkdir()
    jobs = [(project, out, p, i, j, manifest) for i, p in enumerate(manifest['perfiles'])
            for j in range(manifest['protocolo']['realizaciones'])]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for pid, rep in pool.map(bloque, jobs):
            print(pid, rep, flush=True)
    blocks = [load_json(f) for f in sorted((out/'bloques').glob('*.json'))]
    data = defaultdict(list)
    for b in blocks:
        for row in b['decisiones']:
            data[row['variante']].append(row)
    with (STAGE/'resultados/decisiones.csv').open(encoding='utf-8-sig', newline='') as f:
        past = [r for r in csv.DictReader(f) if r['experimento'] == 'sesiones']
    for eta in (.7, .9):
        for row in reclasificar(past, manifest['protocolo'], eta):
            row['exito_ejecucion'] = int(row['exito_ejecucion'])
            row['calidad_ejecucion'] = float(row['calidad_ejecucion'])
            data[row['variante']].append(row)
    summary, comparison = [], []
    for label, rows in data.items():
        assert len(rows) == 11520
        for policy in POLICIES:
            summary.append({'variante': label, 'politica': policy,
                            **medidas([r for r in rows if r['politica'] == policy])})
        comparison.extend({'variante': label, **row} for row in contrasts(rows, manifest['protocolo'])
                          if row['experimento'] == 'sesiones')
    write_csv(out/'decisiones.csv', [r for rows in data.values() for r in rows])
    write_csv(out/'resumen.csv', summary)
    write_csv(out/'contrastes.csv', comparison)
    save_json(out/'manifiesto.json', {'paridad': [b['paridad'] for b in blocks if b['paridad'] is not None],
              'variantes_entrenadas': VARIANTS, 'variantes_reclasificadas': [.7, .9], 'bloques': len(blocks),
              'sha256': {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in out.glob('*.csv')}})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--workers', type=int, default=6)
    args = p.parse_args()
    run(args.project.resolve(), args.out.resolve(), args.workers)
