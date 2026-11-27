"""Evaluación reproducible de niveles con éxito, 3CC y contrafactuales."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parent
for folder in ('ampliacion_3cc', 'ampliacion_politicas'):
    sys.path.insert(0, str(ROOT / folder))

from entorno_3cc import Entorno3CC, load_json, sha256
from parametrizar import EXERCISES, save_json
from politicas import POLICIES, QLearning, bounded, create_policy, discretize
from referencia import LEVELS, Referencia

JOINTS = ('menique_mcp_flexion', 'menique_pip_flexion', 'menique_dip_flexion')
EXPERIMENTS = ('sesiones', 'banco_comun')
MASK = {e: slice(i*len(LEVELS), (i+1)*len(LEVELS)) for i, e in enumerate(EXERCISES)}
ALL_ACTIONS = tuple(product(EXERCISES, LEVELS))


def recompensa(quality, level, cfg):
    return int(level)/max(map(int, LEVELS)) if quality >= cfg['umbral_calidad'] else cfg['recompensa_fallo']


class QAsignado(QLearning):
    def elegir(self, exercise, observation):
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(LEVELS)))
        values = self.table[(exercise, discretize(observation))][MASK[exercise]]
        ties = np.flatnonzero(np.abs(values-np.max(values)) <= 1e-12)
        return int(self.rng.choice(ties))

    def actualizar(self, x, action, reward, next_x, terminal, next_exercise):
        value = bounded(reward, 'recompensa', lower=self.reward_floor, upper=1.)
        if not terminal:
            value += self.discount * np.max(self.table[(next_exercise, discretize(next_x))][MASK[next_exercise]])
        values = self.table[(action[0], discretize(x))]
        i = self.index[action]
        values[i] += self.rate * (value-values[i])


class Politica:
    def __init__(self, name, seed, options, cfg):
        self.name = name
        self.cfg = cfg
        if name in POLICIES[:3]:
            self.bandits = {e: create_policy(name, tuple((e, level) for level in LEVELS), seed+i, options)
                            for i, e in enumerate(EXERCISES)}
            for policy in self.bandits.values():
                policy.reward_floor = min(0., cfg['recompensa_fallo'])
        elif name == 'q_learning':
            self.q = QAsignado(ALL_ACTIONS, seed, options[name])
            self.q.reward_floor = min(0., cfg['recompensa_fallo'])
        else:
            self.level = dict.fromkeys(EXERCISES, 0)
            self.streak = dict.fromkeys(EXERCISES, 0)

    def elegir(self, exercise, x):
        if self.name in POLICIES[:3]:
            return self.bandits[exercise].elegir(x)
        position = self.q.elegir(exercise, x) if self.name == 'q_learning' else self.level[exercise]
        return exercise, LEVELS[position]

    def actualizar(self, x, action, reward, next_x, terminal, next_exercise):
        exercise, level = action
        if self.name in POLICIES[:3]:
            self.bandits[exercise].actualizar(x, action, reward, next_x, terminal)
        elif self.name == 'q_learning':
            self.q.actualizar(x, action, reward, next_x, terminal, next_exercise)
        else:
            i = LEVELS.index(level)
            if self.level[exercise] != i:
                self.streak[exercise] = 0  # Historial observado de otro nivel en el banco común.
            self.level[exercise] = i
            if reward <= 0:
                self.level[exercise] = max(0, i-1)
                self.streak[exercise] = 0
            else:
                self.streak[exercise] += 1
                if self.streak[exercise] == self.cfg['subida_reglas']:
                    self.level[exercise] = min(len(LEVELS)-1, i+1)
                    self.streak[exercise] = 0


def registro_referencia(reference, level):
    maximum, estimates = reference
    if maximum in LEVELS:
        status = ('acierto' if maximum == level else
                  {'viable': 'viable_inferior', 'inviable': 'inviable',
                   'incierto': 'viabilidad_elegida_incierta'}[estimates[level]['estado']])
    else:
        status = maximum
    return {'maximo_viable': maximum, 'clasificacion': status,
            **{f'{field}_{key}': val for key, est in estimates.items() for field, val in est.items()}}


def verificar_referencia(ref, env):
    """Compara cada acción y varias repeticiones con el simulador sin optimizar."""
    cfg = ref.config
    differences = []
    env.reset()
    rested = dict(env._compartimentos)
    for _ in range(6):
        env.step(('posicion_mesa', '80'))
    fatigued = dict(env._compartimentos)
    for action in ALL_ACTIONS:
        for j, initial in ((0, rested), (17, fatigued)):
            env.reset()
            env._compartimentos = dict(initial)
            expected = ref.calidades(env, action, pausing=[0., 0., 20.][:cfg['longitud_bloque']],
                                     start=j, stop=j+1).ravel()
            seed = cfg['semilla_contrafactual'] + j
            env.reset(semilla_paciente=seed)
            env._compartimentos = dict(initial)
            original = [env.step(action)['componentes_recompensa']['calidad'] for _ in expected]
            env.reset()
            difference = np.abs(expected - original).max()
            if difference > 3e-8 or np.any((expected >= cfg['umbral_calidad']) != (np.asarray(original) >= cfg['umbral_calidad'])):
                raise ValueError(f'Contrafactual incompatible {action}, semilla {seed}: {difference}')
            differences.append(float(difference))
    return max(differences)


_REF = None


def simulate(job):
    global _REF
    project, out, protocol, profile, index, repeat, cfg, options, validate = job
    import opensim
    opensim.Logger.setLevelString('error')
    t0 = perf_counter()
    scenario, stratum = profile['id'], profile['estrato']
    pseed = cfg['semilla_pacientes'] + 29*index + repeat
    seed = cfg['semilla_politicas'] + 29*index + repeat
    offset = (index + repeat) % len(EXERCISES)
    order = EXERCISES[offset:] + EXERCISES[:offset]
    with TemporaryDirectory(prefix='maximo-viable-') as work:
        profiles = Path(work) / 'perfil.json'
        save_json(profiles, {'schema_version': 1, 'perfiles': {
            scenario: {'capacidad_grados': dict(zip(JOINTS, profile['capacidad']))}}})
        env = Entorno3CC(project, protocol, perfil=scenario, profiles=profiles, semilla_paciente=pseed,
                         config=ROOT / 'ampliacion_3cc/cargas_3cc.json',
                         config_variabilidad=ROOT / 'ampliacion_3cc/config_variabilidad.json',
                         reward=ROOT / 'ampliacion_recompensa/config_recompensa.json')
    x = env.reset()
    if _REF is None:
        _REF = Referencia(env, cfg)
    parity = verificar_referencia(_REF, env) if validate else None
    rows, joints = [], []
    rnd = Random(seed + 500000)
    bank = [rnd.choice(LEVELS) for _ in range(cfg['repeticiones'])]
    common = {'perfil': scenario, 'estrato': stratum, 'semilla_paciente': pseed, 'semilla_politica': seed}
    for mode in EXPERIMENTS:
        groups = [(kind,) for kind in POLICIES] if mode == 'sesiones' else [POLICIES]
        for group in groups:
            x = env.reset()
            policies = {kind: Politica(kind, seed, options, cfg) for kind in group}
            for i in range(cfg['repeticiones']):
                exercise = order[i % len(order)]
                next_exercise = order[(i+1) % len(order)]
                choices = {kind: policy.elegir(exercise, x) for kind, policy in policies.items()}
                oracle = _REF.evaluar(env, exercise)
                executed = (exercise, bank[i]) if mode == 'banco_comun' else next(iter(choices.values()))
                step = env.step(executed, incluir_articulaciones=True)
                info = step['desempeno_posterior']
                quality_info = step['componentes_recompensa']
                quality = quality_info['calidad']
                reward = recompensa(quality, executed[1], cfg)
                next_x, terminal = step['x_t1'], step['terminal']
                max_fatigue = max(data['fatigado'] for data in step['diagnostico_3cc']['compartimentos_despues_pausa'].values())
                obs = {**common, 'experimento': mode, 'decision': i+1, 'ejercicio': exercise,
                       'nivel_ejecutado': executed[1], 'calidad_ejecucion': quality,
                       'exito_ejecucion': int(quality >= cfg['umbral_calidad']),
                       'recompensa_ejecucion': reward, 'calidad_global': quality_info['calidad_activa_global'],
                       'calidad_menique': quality_info['calidad_activa_menique'],
                       'factor_inactivas': quality_info['factor_inactivas'],
                       'fraccion_rom_activo': info['fraccion_rom_activo'],
                       'rmse_activo_grados': info['rmse_activo_grados'],
                       'velocidad_angular_media_activa_grados_s': info['velocidad_angular_media_activa_grados_s'],
                       'velocidad_punta_menique_m_s': info['velocidad_punta_menique_m_s'],
                       'pausa_posterior_s': step['pausa_antes_siguiente_s'],
                       'sha256_mot': info['sha256_ejecucion_mot'], 'sha256_marcadores': info['sha256_marcadores'],
                       'fatiga_maxima_despues_pausa_solo_auditoria': max_fatigue}
                for kind, policy in policies.items():
                    action = choices[kind]
                    rows.append({**obs, 'politica': kind, 'nivel_recomendado': action[1],
                                 **registro_referencia(oracle, action[1])})
                    policy.actualizar(x, executed, reward, next_x, terminal, next_exercise)
                for joint in step['metricas_articulares']:
                    joints.append({**common, 'experimento': mode, 'politica': group[0] if mode == 'sesiones' else 'trayectoria_comun',
                                   'decision': i+1, 'ejercicio': exercise, 'nivel_ejecutado': executed[1], **joint})
                x = next_x
    checkpoint = out / 'bloques' / f'{scenario}_{repeat}.json'
    save_json(checkpoint, {'decisiones': rows, 'articulaciones': joints, 'error_paridad': parity,
                           'version_opensim': opensim.GetVersionAndDate(), 'segundos': perf_counter()-t0})
    return checkpoint.name


def medidas(rows):
    evaluated = [row for row in rows if row['maximo_viable'] in LEVELS]
    accuracy = (sum(row['clasificacion'] == 'acierto' for row in evaluated)/len(evaluated)
                if evaluated else None)
    return {'decisiones': len(rows), 'evaluables': len(evaluated), 'acierto_condicional': accuracy,
            **{name: sum(r['clasificacion'] == name for r in rows) for name in
               ('acierto', 'viable_inferior', 'inviable', 'viabilidad_elegida_incierta', 'incierto', 'sin_opcion')},
            'tasa_exito_ejecucion': mean(row['exito_ejecucion'] for row in rows),
            'calidad_media_ejecucion': mean(row['calidad_ejecucion'] for row in rows),
            'nivel_ejecutado_medio': mean(int(row['nivel_ejecutado']) for row in rows),
            'amplitud_nominal_ejecutada_media_con_exito': mean(int(row['nivel_ejecutado']) * row['exito_ejecucion'] for row in rows)}


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        for stratum, exercise in product(('todos', row['estrato']), ('todos', row['ejercicio'])):
            groups[row['experimento'], row['politica'], stratum, exercise].append(row)
    return [{'experimento': mode, 'politica': kind, 'estrato': stratum, 'ejercicio': exercise,
             **medidas(group)} for (mode, kind, stratum, exercise), group in groups.items()]


def contrasts(rows, cfg):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['experimento'], row['politica'], row['estrato'], row['perfil']].append(row)
    scores = {key: medidas(group)['acierto_condicional'] for key, group in grouped.items()}
    output = []
    for mode in EXPERIMENTS:
        for candidate, baseline in product(POLICIES[:3], POLICIES[3:]):
            strata = defaultdict(list)
            for m, kind, stratum, profile in scores:
                if (m, kind) == (mode, candidate):
                    a, b = scores[m, kind, stratum, profile], scores[m, baseline, stratum, profile]
                    if a is not None and b is not None:
                        strata[stratum].append(a-b)
            values = [value for group in strata.values() for value in group]
            lo = hi = None
            if values and all(len(group) > 1 for group in strata.values()):
                rng = Random(cfg['semilla_remuestreo'])
                draws = [mean(v for group in strata.values() for v in rng.choices(group, k=len(group)))
                         for _ in range(cfg['bootstrap'])]
                lo, hi = np.quantile(draws, [.05/12, 1-.05/12])
            output.append({'experimento': mode, 'candidato': candidate, 'referente': baseline,
                           'perfiles_emparejados': len(values), 'diferencia_acierto': mean(values) if values else None,
                           'limite_inferior_ajustado_6': lo, 'limite_superior_ajustado_6': hi})
    return output


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(project, out, pilot, workers):
    cfg = load_json(STAGE / 'protocolo.json')
    history = load_json(ROOT / 'ampliacion_evaluacion_ampliada/diseno_ampliado.json')
    options = load_json(ROOT / 'ampliacion_analisis_nivel40_3cc/resultados/diseno_congelado.json')['configuracion_politicas']
    profiles = history['escenarios']
    if pilot:
        cfg = {**cfg, 'repeticiones': 24, 'realizaciones': 1,
               'semilla_pacientes': cfg['semilla_pacientes'] + 10000}
        profiles = [{'id': f'piloto_{i}', 'estrato': p['estrato'], 'capacidad': [v+.5 for v in p['capacidad']]}
                    for i, p in enumerate(profiles[::4], 1)]
    out.mkdir(parents=True, exist_ok=False)
    (out / 'bloques').mkdir()
    protocol = out / 'pausas.json'
    save_json(protocol, {'schema_version': 1, 'horizonte_repeticiones': cfg['repeticiones'],
                         'pausas_despues_de_repeticion_s': {str(i): 20 for i in range(3, cfg['repeticiones'], 4)}})
    inputs = [Path(__file__), STAGE / 'referencia.py', STAGE / 'protocolo.json', protocol,
              ROOT / 'ampliacion_3cc/entorno_3cc.py', ROOT / 'ampliacion_3cc/modelo_3cc.py',
              ROOT / 'ampliacion_3cc/variabilidad_motora.py', ROOT / 'ampliacion_3cc/cargas_3cc.json',
              ROOT / 'ampliacion_3cc/config_variabilidad.json', ROOT / 'ampliacion_politicas/politicas.py',
              ROOT / 'ampliacion_recompensa/recompensa.py', ROOT / 'ampliacion_recompensa/config_recompensa.json',
              ROOT / 'ampliacion_metricas_contexto/medir.py', ROOT / 'ampliacion_ejecucion_simulada/simular.py',
              ROOT / 'ampliacion_parametrizacion/parametrizar.py', project / 'mano_rehabilitacion.osim']
    inputs.extend(sorted(p for p in (project / 'ampliacion_parametrizacion/objetivos_nominales_40_60_80').iterdir() if p.is_file()))
    manifest = {'sintetico': True, 'piloto': pilot, 'protocolo': cfg, 'politicas': options,
                'perfiles': [{k: p[k] for k in ('id', 'estrato', 'capacidad')} for p in profiles],
                'sha256_insumos': {str(p): sha256(p) for p in inputs}, 'python': sys.version.split()[0],
                'numpy': np.__version__}
    save_json(out / 'diseno_congelado.json', manifest)
    jobs = [(project, out, protocol, p, i, j, cfg, options, i == j == 0)
            for i, p in enumerate(profiles) for j in range(cfg['realizaciones'])]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        for name in pool.map(simulate, jobs):
            print(f'Completado {name}', flush=True)
    rows, joints, blocks = [], [], []
    for file in sorted((out / 'bloques').glob('*.json')):
        data = load_json(file)
        rows.extend(data['decisiones'])
        joints.extend(data['articulaciones'])
        blocks.append({key: data[key] for key in ('error_paridad', 'version_opensim', 'segundos')})
    tables = {'decisiones.csv': rows, 'metricas_articulares.csv': joints,
              'resumen.csv': summarize(rows), 'contrastes.csv': contrasts(rows, cfg)}
    for name, data in tables.items():
        write_csv(out / name, data)
    save_json(out / 'manifiesto.json', {**manifest, 'bloques': blocks,
              'tablas': {name: {'filas': len(data), 'sha256': sha256(out / name)} for name, data in tables.items()}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    run(args.project.resolve(), args.out.resolve(), args.pilot, args.workers)
