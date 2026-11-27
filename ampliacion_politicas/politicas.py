"""Cinco políticas con el mismo contrato de observación y aprendizaje en línea."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict, deque
import json
import math
from pathlib import Path
import sys

import numpy as np

STAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE.parent / 'ampliacion_entorno'))
from entorno import CONTEXT_FEATURES

POLICIES = ('epsilon_greedy_contextual', 'linucb', 'thompson_contextual', 'q_learning', 'reglas')


def load_configuration(path):
    config = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if config['schema_version'] != 1 or not set(config['escalas_observacion']).issubset(CONTEXT_FEATURES):
        raise ValueError('Configuración o columnas de observación incompatibles')
    for key, value in config['escalas_observacion'].items():
        bounded(value, key, lower=0., strict_lower=True)
    return config


def bounded(value, field, lower=0., upper=math.inf, strict_lower=False):
    if (type(value) not in (int, float) or not math.isfinite(value) or not lower <= value <= upper
            or (strict_lower and value == lower)):
        raise ValueError(f'{field}: valor fuera de rango')
    return value


def encode(observation, scales):
    """Fixed units and zero-fill; availability already has its own indicators."""
    features = [1.]
    for key in CONTEXT_FEATURES:
        value = observation[key]
        if value is None:
            features.append(0.)
            continue
        ratio = bounded(value, key) / scales.get(key, 1.)
        features.append(min(1., ratio))
    return np.asarray(features, dtype=float)


class Policy:
    def __init__(self, actions, seed):
        self.actions = tuple(actions)
        self.index = {action: i for i, action in enumerate(self.actions)}
        if not self.actions or len(self.index) != len(self.actions):
            raise ValueError('El catálogo requiere acciones únicas')
        self.rng = np.random.default_rng(seed)

    def best(self, values):
        ties = np.flatnonzero(np.abs(values-np.max(values)) <= 1e-12)
        return self.actions[int(self.rng.choice(ties))]

    def random_action(self):
        return self.actions[int(self.rng.integers(len(self.actions)))]


class LinearBandit(Policy):
    reward_floor = 0.

    def __init__(self, kind, actions, seed, options, scales):
        super().__init__(actions, seed)
        regularization = bounded(options['regularizacion'], 'regularización', strict_lower=True)
        self.kind, self.scales = kind, dict(scales)
        dimension = 1 + len(CONTEXT_FEATURES)
        self.matrices = np.repeat((regularization*np.eye(dimension))[None, :, :], len(self.actions), axis=0)
        self.targets = np.zeros((len(self.actions), dimension))
        if kind == 'epsilon_greedy_contextual':
            self.epsilon = bounded(options['epsilon'], 'epsilon', upper=1.)
        elif kind == 'linucb':
            self.alpha = bounded(options['alpha'], 'alpha')
        else:
            self.variance = bounded(options['varianza'], 'varianza', strict_lower=True)

    def moments(self, observation):
        x = encode(observation, self.scales)
        solved = np.linalg.solve(self.matrices, np.broadcast_to(x, self.targets.shape)[..., None])[..., 0]
        means = np.einsum('ij,ij->i', solved, self.targets)
        variances = np.maximum(0., solved @ x)
        return means, variances

    def elegir(self, observation):
        if self.kind == 'epsilon_greedy_contextual' and self.rng.random() < self.epsilon:
            return self.random_action()
        mean, variance = self.moments(observation)
        if self.kind == 'linucb':
            mean = mean + self.alpha*np.sqrt(variance)
        elif self.kind == 'thompson_contextual':
            # Marginal exacta de x·theta al muestrear un posterior gaussiano independiente por acción.
            mean = self.rng.normal(mean, np.sqrt(self.variance*variance))
        return self.best(mean)

    def actualizar(self, observation, action, reward, next_observation, terminal):
        reward = bounded(reward, 'recompensa', lower=self.reward_floor, upper=1.)
        i = self.index[action]
        x = encode(observation, self.scales)
        self.matrices[i] += np.outer(x, x)
        self.targets[i] += reward*x


def discretize(observation):
    def cell(name, cutpoints):
        value = observation[name]
        return -1 if value is None else bisect_right(cutpoints, bounded(value, name))

    return (
        *(observation[key] for key in CONTEXT_FEATURES[4:8]),
        cell('ultimo_nivel_objetivo_pct_nominal', (50., 70.)),
        cell('ultima_fraccion_rom_activo', (.65, .85)),
        cell('ultimo_rmse_activo_grados', (3., 8.)),
        cell('ultima_velocidad_angular_media_activa_grados_s', (8., 15.)),
        cell('ultima_velocidad_punta_menique_m_s', (.025, .075)),
        cell('descanso_desde_ultima_s', (1.,)),
        cell('tiempo_sesion_s', (40., 100.)),
        cell('repeticiones_completadas', (1.,)),
    )


class QLearning(Policy):
    def __init__(self, actions, seed, options):
        super().__init__(actions, seed)
        self.epsilon = bounded(options['epsilon'], 'epsilon', upper=1.)
        self.rate = bounded(options['tasa'], 'tasa', upper=1., strict_lower=True)
        self.discount = bounded(options['descuento'], 'descuento', upper=1.)
        self.table = defaultdict(lambda: np.zeros(len(self.actions)))

    def elegir(self, observation):
        if self.rng.random() < self.epsilon:
            return self.random_action()
        return self.best(self.table[discretize(observation)])

    def actualizar(self, observation, action, reward, next_observation, terminal):
        value = bounded(reward, 'recompensa', upper=1.)
        if not terminal:
            value += self.discount*np.max(self.table[discretize(next_observation)])
        values = self.table[discretize(observation)]
        i = self.index[action]
        values[i] += self.rate*(value-values[i])


class Rules(Policy):
    """Fixed exercise order and independent amplitude history per exercise."""
    def __init__(self, actions, seed, options):
        super().__init__(actions, seed)
        self.up = bounded(options['subir'], 'umbral de subida', upper=1.)
        self.down = bounded(options['bajar'], 'umbral de bajada', upper=self.up)
        self.window = options['ventana']
        if type(self.window) is not int or self.window < 1 or self.down >= self.up:
            raise ValueError('Ventana o umbrales de reglas inválidos')
        self.exercises = tuple(dict.fromkeys(exercise for exercise,_ in self.actions))
        self.levels = {exercise: sorted((level for e,level in self.actions if e == exercise), key=float)
                       for exercise in self.exercises}
        self.positions = {exercise: levels.index(options['nivel_inicial']) for exercise,levels in self.levels.items()}
        self.history = {exercise: deque(maxlen=self.window) for exercise in self.exercises}
        self.cursor = 0

    def elegir(self, observation):
        exercise = self.exercises[self.cursor]
        return exercise, self.levels[exercise][self.positions[exercise]]

    def actualizar(self, observation, action, reward, next_observation, terminal):
        reward = bounded(reward, 'recompensa', upper=1.)
        if action != self.elegir(observation):
            raise ValueError('La acción observada no corresponde al turno de la regla')
        exercise, _ = action
        history = self.history[exercise]
        history.append(reward)
        if len(history) == self.window:
            mean = math.fsum(history) / self.window
            direction = int(mean > self.up) - int(mean < self.down)
            previous = self.positions[exercise]
            self.positions[exercise] = min(len(self.levels[exercise])-1, max(0, previous+direction))
            if self.positions[exercise] != previous:
                history.clear()
        self.cursor = (self.cursor+1) % len(self.exercises)


def create_policy(name, actions, seed, config):
    if name in POLICIES[:3]:
        return LinearBandit(name, actions, seed, config[name], config['escalas_observacion'])
    if name == 'q_learning':
        return QLearning(actions, seed, config[name])
    if name == 'reglas':
        return Rules(actions, seed, config[name])
    raise ValueError(f'Política desconocida: {name}')
