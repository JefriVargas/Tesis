"""Entorno de la tesis con la dinámica 3CC y el mismo contrato de observación."""
from dataclasses import asdict
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from modelo_3cc import Estado3CC, Parametros3CC
from variabilidad_motora import VariabilidadMotora, validar_semilla

STAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE.parent / 'ampliacion_entorno'))
from entorno import read_protocol
from medir import CONTEXT_FEATURES, context_row, measure_event
from parametrizar import EXERCISES, LEVELS, check_limits, model_limits, read_mot, sha256, write_mot
from recompensa import load_config, score
from simular import execute, extract_markers, load_json, load_profiles
from simular_sesion import load_targets, number

DEDOS = ('indice', 'medio', 'anular', 'menique')
COORDENADAS = {f'{dedo}_{articulacion}_flexion': dedo for dedo in DEDOS
              for articulacion in ('mcp', 'pip', 'dip')}


def perfil_demanda(objetivo, pico_relativo):
    """Carga del movimiento solicitado como fracción del potencial de fuerza de referencia."""
    _, meta, _, names, _, rows = objetivo
    active = {dedo: [] for dedo in DEDOS}
    for j, name in enumerate(names):
        joint = meta['articulaciones'][name]
        if name in COORDENADAS and joint['activa']:
            rom = number(joint['rom_nominal_grados'], f'ROM nominal de {name}', strict=True)
            active[COORDENADAS[name]].append((j, rows[0][j], rom))
    return {
        dedo: tuple(pico_relativo * min(1., max((abs(row[j] - q0) / rom for j, q0, rom in joints), default=0.))
                    for row in rows)
        for dedo, joints in active.items()
    }


class Entorno3CC:
    def __init__(self, project, protocol, *, perfil='menique_limitado_sintetico', profiles=None,
                 config=None, reward=None, use_opensim=True, semilla_paciente=None, config_variabilidad=None):
        project = Path(project).resolve()
        protocol = Path(protocol).resolve()
        profiles = Path(profiles or project / 'ampliacion_ejecucion_simulada/perfiles_ejemplo.json').resolve()
        config = Path(config or STAGE / 'cargas_3cc.json').resolve()
        reward = Path(reward or project / 'ampliacion_recompensa/config_recompensa.json').resolve()
        model_path = project / 'mano_rehabilitacion.osim'
        model_hash = sha256(model_path)
        self._limits = model_limits(model_path)
        self._horizon, self._pauses = read_protocol(protocol)
        self._reward = load_config(reward)

        dynamics = load_json(config)
        if dynamics['schema_version'] != 1 or dynamics['modelo'] != '3CC':
            raise ValueError('Configuración 3CC incompatible')
        self._params = Parametros3CC(**dynamics['parametros_s_inv'], paso_maximo_s=dynamics['paso_maximo_s'])
        force_ref = number(dynamics['referencia_fdp_n'], 'potencial de fuerza FDP', strict=True)
        forces = dynamics['fuerza_referencia_por_ejercicio_n']
        if set(forces) != set(EXERCISES):
            raise ValueError('Se requiere una fuerza de referencia para cada ejercicio')
        peaks = {name: number(force, name, strict=True) / force_ref for name, force in forces.items()}
        if max(peaks.values()) > 1.:
            raise ValueError('Una fuerza por ejercicio excede el potencial de referencia del FDP')

        root = project / 'ampliacion_parametrizacion/objetivos_nominales_40_60_80'
        targets = load_targets(root, model_hash, self._limits)
        self._targets = {}
        self._demands = {}
        for target in targets.values():
            _, meta, *_ = target
            action = (meta['ejercicio'], meta['nivel_preliminar'])
            if action in self._targets or action not in self.acciones:
                raise ValueError(f'Acción duplicada o fuera del catálogo: {action}')
            self._targets[action] = target
            self._demands[action] = perfil_demanda(target, peaks[action[0]])
        if set(self._targets) != set(self.acciones):
            raise ValueError('El catálogo debe contener las doce acciones canónicas')

        # Para un dedo sin límite explícito, el máximo nominal define su ROM descansado sintético.
        self._rested = {name: max(target[1]['articulaciones'][name]['rom_nominal_grados']
                                  for target in self._targets.values()) for name in COORDENADAS}
        self._rested.update(load_profiles(profiles, self._limits)[perfil])

        self._osim = None
        if use_opensim:
            import opensim

            self._osim = opensim
            opensim.Logger.removeFileSink()
            self._model = opensim.Model(str(model_path))
            self._model.setUseVisualizer(False)
            self._state = self._model.initSystem()
            for name, (lo, hi) in self._limits.items():
                coord = self._model.getCoordinateSet().get(name)
                if (abs(math.degrees(coord.getRangeMin()) - lo) > 1e-7
                        or abs(math.degrees(coord.getRangeMax()) - hi) > 1e-7):
                    raise ValueError(f'Límites API/XML incompatibles: {name}')

        self._provenance = {'modelo_fatiga': '3CC', 'tipo': 'entorno_cinematico_sintetico', 'uso_clinico': False,
                            'perfil_sintetico': perfil, 'capacidad_descansada_grados': dict(self._rested),
                            'referencia_fdp_n': force_ref, 'fuerza_referencia_por_ejercicio_n': forces,
                            'parametros_3cc': asdict(self._params),
                            'opensim': str(self._osim.GetVersionAndDate()) if self._osim else None,
                            'archivos': {name: {'ruta': str(path), 'sha256': sha256(path)} for name, path in
                                         {'modelo': model_path, 'protocolo': protocol, 'cargas_3cc': config,
                                          'perfiles': profiles, 'recompensa': reward,
                                          'integrador_3cc': STAGE / 'modelo_3cc.py', 'entorno_3cc': Path(__file__)}.items()}}
        self._meta_hashes = {action: sha256(target[0].with_suffix('.json')) for action, target in self._targets.items()}
        self._variabilidad = None
        self._seed = self._default_seed = semilla_paciente
        if semilla_paciente is None and config_variabilidad is not None:
            raise ValueError('Para configurar la variabilidad se requiere semilla_paciente')
        if semilla_paciente is not None:
            validar_semilla(semilla_paciente)
            path = Path(config_variabilidad or STAGE / 'config_variabilidad.json').resolve()
            data = load_json(path)
            if data['schema_version'] != 1:
                raise ValueError('Configuración de variabilidad incompatible')
            self._variabilidad = VariabilidadMotora(**data['parametros'])
            for name, file in {'config_variabilidad': path, 'variabilidad_motora': STAGE / 'variabilidad_motora.py'}.items():
                self._provenance['archivos'][name] = {'ruta': str(file), 'sha256': sha256(file)}
        self._started = False

    @property
    def acciones(self):
        return tuple((exercise, level) for exercise in EXERCISES for level in LEVELS)

    def manifiesto(self):
        manifest = {**self._provenance, 'horizonte_repeticiones': self._horizon, 'columnas_observacion': CONTEXT_FEATURES,
                'pausas_despues_de_repeticion_s': dict(self._pauses),
                'acciones': [{'ejercicio': action[0], 'nivel': action[1], 'mot': target[0].name, 'sha256': target[2],
                              'metadatos_sha256': self._meta_hashes[action],
                              'pico_demanda_relativa_por_dedo': {dedo: max(values) for dedo, values in
                                                                self._demands[action].items()}}
                             for action, target in sorted(self._targets.items())]}
        if self._variabilidad is not None:
            manifest['variabilidad_motora'] = {'semilla_paciente': self._seed, 'parametros': asdict(self._variabilidad)}
        return manifest

    def reset(self, *, semilla_paciente=None):
        seed = self._default_seed if semilla_paciente is None else semilla_paciente
        if semilla_paciente is not None:
            if self._variabilidad is None:
                raise ValueError('Habilitar variabilidad con semilla_paciente al crear el entorno')
            validar_semilla(seed)
        self._seed = seed
        self._compartimentos = dict.fromkeys(DEDOS, Estado3CC())
        self._now = self._last_rest = 0.
        self._completed = self._rest_count = 0
        self._last = None
        self._started = True
        return self.observar()

    def observar(self):
        if not self._started or self._completed >= self._horizon:
            raise RuntimeError('Llamar reset() para empezar un episodio')
        row = context_row(self._completed + self._rest_count + 1, self._now,
                          self._completed, self._last_rest, self._last)
        return {name: row[name] for name in CONTEXT_FEATURES}

    def step(self, action, *, incluir_articulaciones=False):
        previous = self.observar()
        if not isinstance(action, (tuple, list)) or len(action) != 2 or not all(isinstance(v, str) for v in action):
            raise ValueError('La acción debe ser (ejercicio, nivel) con ambos valores de texto')
        action = tuple(action)
        if action not in self._targets:
            raise ValueError(f'Acción fuera del catálogo: {action}')
        source, meta, digest, names, times, rows = self._targets[action]
        next_index = self._completed + 1
        event_id = next_index + self._rest_count
        end = self._now + (times[-1] - times[0])
        pause = self._pauses.get(next_index, 0.)
        if not math.isfinite(end + pause):
            raise ValueError('Tiempo acumulado fuera de rango')

        capacity = {name: c0 * self._compartimentos[COORDENADAS[name]].capacidad_residual
                    if name in COORDENADAS else c0 for name, c0 in self._rested.items()}
        execution, _ = execute(names, rows, capacity)
        variability = None
        if self._variabilidad is not None:
            execution, variability = self._variabilidad.aplicar(self._seed, next_index, names, times, execution,
                                                              meta, capacity, self._limits)
        with TemporaryDirectory(prefix='opensim-3cc-') as work:
            folder = Path(work)
            mot = folder / f'{event_id:03}_{source.stem}.mot'
            write_mot(mot, names, times, execution)
            labels, exported_times, exported = read_mot(mot)
            if labels != names or exported_times != times:
                raise ValueError('Coordenadas o malla temporal cambiaron en la exportación')
            check_limits(names, exported, self._limits)
            for j, name in enumerate(names):
                if name in capacity and max(abs(row[j] - exported[0][j]) for row in exported) > capacity[name] + 1e-7:
                    raise ValueError(f'Capacidad excedida: {name}')
            markers = extract_markers(self._osim, self._model, self._state, mot,
                                      mot.with_suffix('.xyz.csv'), names, times, exported) if self._osim else None
            event = {'evento': event_id, 'ejercicio': meta['ejercicio'], 'nivel_objetivo': meta['nivel_preliminar'],
                     'inicio_s': self._now, 'fin_s': end, 'muestras': len(times),
                     'objetivo': {'ruta': str(source), 'sha256': digest},
                     'ejecucion_mot': {'archivo': mot.name, 'sha256': sha256(mot)}, 'opensim': markers}
            summary, joints, _ = measure_event(folder, None, event)
            reward = score(joints, action[1], self._reward)
            if variability is not None:
                for joint in joints:
                    name = joint['coordenada']
                    if name in variability['articulaciones']:
                        variability['articulaciones'][name]['rom_ejecutado_grados'] = joint['rom_ejecutado_grados']

        at_end = {}
        for dedo, loads in self._demands[action].items():
            state = self._compartimentos[dedo]
            for a, b, x, y in zip(times, times[1:], loads, loads[1:]):
                state = self._params.avanzar(state, (x + y) / 2., b - a)
            at_end[dedo] = state
        after_pause = {dedo: self._params.avanzar(state, 0., pause) for dedo, state in at_end.items()}
        diagnostics = {'capacidad_inicio_grados': capacity,
                       'compartimentos_inicio': {dedo: asdict(state) for dedo, state in self._compartimentos.items()},
                       'compartimentos_fin_repeticion': {dedo: asdict(state) for dedo, state in at_end.items()},
                       'compartimentos_despues_pausa': {dedo: asdict(state) for dedo, state in after_pause.items()}}
        extra = {'diagnostico_variabilidad': variability} if variability is not None else {}
        if incluir_articulaciones:
            extra['metricas_articulares'] = joints

        self._compartimentos, self._last = after_pause, summary
        self._completed, self._now, self._last_rest = next_index, end + pause, pause
        self._rest_count += int(bool(pause))
        terminal = next_index == self._horizon
        return {'decision': next_index, 'evento': event_id, 'x_t': previous,
                'a_t': {'ejercicio': action[0], 'nivel': action[1]}, 'r_t': reward['recompensa'],
                'x_t1': None if terminal else self.observar(), 'terminal': terminal,
                'pausa_antes_siguiente_s': pause, 'desempeno_posterior': summary,
                'componentes_recompensa': reward, 'diagnostico_3cc': diagnostics, **extra}
