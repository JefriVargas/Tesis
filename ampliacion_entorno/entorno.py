"""Entorno secuencial de decisión para los ejercicios cinemáticos sintéticos."""
from __future__ import annotations

import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

STAGE = Path(__file__).resolve().parent
for folder in ('ampliacion_parametrizacion', 'ampliacion_ejecucion_simulada',
               'ampliacion_fatiga_recuperacion', 'ampliacion_metricas_contexto', 'ampliacion_recompensa'):
    sys.path.insert(0, str(STAGE.parent / folder))

from parametrizar import EXERCISES, LEVELS, check_limits, model_limits, read_mot, sha256, write_mot
from simular import execute, extract_markers, load_json, load_profiles
from simular_sesion import accumulate, capacity, exposure, load_targets, number, recover
from medir import CONTEXT_FEATURES, context_row, measure_event
from recompensa import load_config, score


def read_protocol(path):
    config = load_json(path)
    horizon = config['horizonte_repeticiones']
    if config['schema_version'] != 1 or type(horizon) is not int or horizon < 1:
        raise ValueError('Protocolo inválido: se requiere versión 1 y horizonte entero positivo')
    pauses = {}
    for key, value in config['pausas_despues_de_repeticion_s'].items():
        index = int(key)
        if str(index) != key or not 1 <= index < horizon:
            raise ValueError(f'Pausa fuera de las decisiones intermedias: {key}')
        pauses[index] = number(value, 'duración de pausa', strict=True)
    return horizon, pauses


class Entorno:
    """Expose observables; keep per-coordinate fatigue and capacity inside the simulator."""

    def __init__(self, project, protocol, dynamics=None, profiles=None, reward=None, use_opensim=True):
        project = Path(project).resolve()
        dynamics = Path(dynamics or project / 'ampliacion_fatiga_recuperacion' / 'sesion_ejemplo.json').resolve()
        profiles = Path(profiles or project / 'ampliacion_ejecucion_simulada' / 'perfiles_ejemplo.json').resolve()
        reward = Path(reward or project / 'ampliacion_recompensa' / 'config_recompensa.json').resolve()
        protocol = Path(protocol).resolve()
        model_path = project / 'mano_rehabilitacion.osim'
        self._limits = model_limits(model_path)
        target_dir = project / 'ampliacion_parametrizacion' / 'objetivos_nominales_40_60_80'
        targets = load_targets(target_dir, sha256(model_path), self._limits)
        self._actions = {}
        for entry in targets.values():
            _, meta, _, _, _, _ = entry
            key = (meta['ejercicio'], meta['nivel_preliminar'])
            if key in self._actions:
                raise ValueError(f'Acción duplicada: {key}')
            self._actions[key] = entry
        if set(self._actions) != {(exercise, level) for exercise in EXERCISES for level in LEVELS}:
            raise ValueError('El catálogo debe contener las doce acciones canónicas')
        self._horizon, self._pauses = read_protocol(protocol)
        dyn = load_json(dynamics)
        if dyn['schema_version'] != 1:
            raise ValueError('Dinámica no soportada')
        self._profile = dyn['perfil']
        self._rested = load_profiles(profiles, self._limits)[self._profile]
        self._rate = number(dyn['tasa_fatiga_por_segundo'], 'tasa de fatiga')
        self._max_loss = number(dyn['perdida_maxima_fraccion'], 'pérdida máxima')
        self._half_life = number(dyn['semivida_recuperacion_s'], 'semivida', strict=True)
        if self._max_loss > 1:
            raise ValueError('La fracción máxima de pérdida debe estar entre 0 y 1')
        self._reward = load_config(reward)
        self._osim = None
        if use_opensim:
            import opensim

            self._osim = opensim
            # El proyecto contiene un opensim.log original que se conserva.
            opensim.Logger.removeFileSink()
            self._model = opensim.Model(str(model_path))
            self._model.setUseVisualizer(False)
            self._model_state = self._model.initSystem()
            for name, (lo, hi) in self._limits.items():
                coord = self._model.getCoordinateSet().get(name)
                if (abs(math.degrees(coord.getRangeMin())-lo) > 1e-7
                        or abs(math.degrees(coord.getRangeMax())-hi) > 1e-7):
                    raise ValueError(f'Límites API/XML incompatibles: {name}')
        self._provenance = {
            'archivos': {name: {'ruta': str(path), 'sha256': sha256(path)} for name, path in
                         {'modelo': model_path, 'protocolo': protocol, 'dinamica': dynamics,
                          'perfiles': profiles, 'recompensa': reward}.items()},
            'perfil_sintetico': self._profile,
            'opensim': str(self._osim.GetVersionAndDate()) if self._osim else None,
        }
        self._started = False

    @property
    def acciones(self):
        """Twelve allowed (exercise, level) identifiers in stable order."""
        return tuple((exercise, level) for exercise in EXERCISES for level in LEVELS)

    def manifiesto(self):
        return {
            'schema_version': 1, 'tipo': 'entorno_cinematico_sintetico', 'uso_clinico': False,
            'horizonte_repeticiones': self._horizon,
            'pausas_despues_de_repeticion_s': dict(self._pauses),
            'columnas_observacion': CONTEXT_FEATURES,
            'acciones': [{'ejercicio': a[0], 'nivel': a[1], 'mot': self._actions[a][0].name,
                          'sha256': self._actions[a][2]} for a in self.acciones],
            **self._provenance, 'revision_gui': 'pendiente',
        }

    def reset(self):
        self._fatigue = dict.fromkeys(self._rested, 0.)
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

    def step(self, action):
        x_t = self.observar()
        if not isinstance(action, (tuple, list)) or len(action) != 2 or not all(isinstance(v, str) for v in action):
            raise ValueError('La acción debe ser (ejercicio, nivel), con ambos valores de texto')
        action = tuple(action)
        if action not in self._actions:
            raise ValueError(f'Acción fuera del catálogo: {action}')
        source, meta, digest, names, times, rows = self._actions[action]
        next_index = self._completed + 1
        event_id = next_index + self._rest_count
        cap = capacity(self._rested, self._fatigue, self._max_loss)
        execution, _ = execute(names, rows, cap)
        end = self._now + (times[-1]-times[0])
        with TemporaryDirectory(prefix='opensim-ensayo-') as work:
            folder = Path(work)
            mot = folder / f'{event_id:03}_{source.stem}.mot'
            write_mot(mot, names, times, execution)
            labels, t, exported = read_mot(mot)
            if labels != names or t != times:
                raise ValueError('Coordenadas o malla temporal cambiaron en la exportación')
            check_limits(names, exported, self._limits)
            for j, name in enumerate(names):
                if name in cap and max(abs(row[j]-exported[0][j]) for row in exported) > cap[name]+1e-7:
                    raise ValueError(f'Capacidad excedida: {name}')
            markers = extract_markers(self._osim, self._model, self._model_state, mot,
                                      mot.with_name(mot.stem + '_xyz.csv'), names, times, exported) if self._osim else None
            event = {'evento': event_id, 'ejercicio': meta['ejercicio'], 'nivel_objetivo': meta['nivel_preliminar'],
                     'inicio_s': self._now, 'fin_s': end, 'muestras': len(times),
                     'objetivo': {'ruta': str(source), 'sha256': digest},
                     'ejecucion_mot': {'archivo': mot.name, 'sha256': sha256(mot)}, 'opensim': markers}
            summary, joints, _ = measure_event(folder, None, event)
            result = score(joints, action[1], self._reward)
        used = exposure(times, exported, names, self._rested)
        fatigue = accumulate(self._fatigue, used, self._rate)
        rest = self._pauses.get(next_index, 0.)
        if rest:
            fatigue = recover(fatigue, rest, self._half_life)
        if not math.isfinite(end + rest):
            raise ValueError('Tiempo acumulado fuera de rango')
        terminal = next_index == self._horizon
        # Publica el nuevo estado solo después de verificar la ejecución y la recompensa.
        self._fatigue, self._last = fatigue, summary
        self._completed, self._now, self._last_rest = next_index, end + rest, rest
        self._rest_count += int(bool(rest))
        return {'decision': next_index, 'evento': event_id, 'x_t': x_t,
                'a_t': {'ejercicio': action[0], 'nivel': action[1]}, 'r_t': result['recompensa'],
                'x_t1': None if terminal else self.observar(), 'terminal': terminal,
                'pausa_antes_siguiente_s': rest, 'desempeno_posterior': summary, 'componentes_recompensa': result}
