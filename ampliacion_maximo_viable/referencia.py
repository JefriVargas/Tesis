"""Referencia contrafactual. Esta interfaz se usa únicamente en la evaluación."""
from math import sqrt
from statistics import NormalDist

import numpy as np

from entorno_3cc import COORDENADAS, DEDOS

LEVELS = ('40', '60', '80')


def clasificar(exitos, n, eta, looks=2):
    # Wilson bilateral, ajuste por tres niveles y por el número de consultas.
    z = NormalDist().inv_cdf(1 - .05 / (2 * len(LEVELS) * looks))
    p = exitos / n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n)) / denominator
    width = z * sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
    low, high = max(0., center-width), min(1., center+width)
    label = 'viable' if low >= eta else 'inviable' if high < eta else 'incierto'
    return {'exitos': int(exitos), 'bloques': n, 'p': p, 'inferior': low, 'superior': high, 'estado': label}


class Referencia:
    def __init__(self, env, config):
        self.config = config
        self.targets = {}
        # Para un mismo bloque, todos los niveles y estados usan los mismos sorteos.
        seed = config['semilla_contrafactual']
        n = config['bloques_maximos']
        k = config['longitud_bloque']
        draws = [[env._variabilidad.sorteos(seed + i, step + 1, env._limits)
                  for i in range(n)] for step in range(k)]
        warps = {}
        for action, (_, meta, _, names, times, rows) in env._targets.items():
            target = np.asarray(rows)
            excursion = target - target[0]
            active = np.ptp(target, axis=0) > 1e-7
            if not np.array_equal(active, [meta['articulaciones'][name]['activa'] for name in names]):
                raise ValueError(f'Máscara activa incompatible: {action}')
            target = target[:, active]
            if not np.all(excursion[:, ~active] == 0):
                raise ValueError(f'Coordenada inactiva variable: {action}')
            excursion = excursion[:, active]
            joints = [name for name, enabled in zip(names, active) if enabled]
            base = target[0]
            above = np.max(excursion, axis=0)
            below = -np.min(excursion, axis=0)
            peak = np.maximum(above, below)
            limits = np.asarray([env._limits[name] for name in joints])
            cap_upper = np.divide(np.maximum(0, limits[:, 1]-base), above,
                                  out=np.full_like(above, np.inf), where=above > 0)
            cap_lower = np.divide(np.maximum(0, base-limits[:, 0]), below,
                                  out=np.full_like(below, np.inf), where=below > 0)
            gain, rom, squares, cross = [], [], [], []
            t = np.asarray(times)
            phases = tuple((p['nombre'], p['inicio_s'], p['fin_s']) for p in meta['fases']
                           if p['nombre'] in ('ida', 'retorno'))
            warp_key = (tuple(times), phases)
            if warp_key not in warps:
                warps[warp_key] = []
                for repetitions in draws:
                    elapsed = np.broadcast_to(t, (n, len(t))).copy()
                    for name, first, last in phases:
                        selected = (t > first) & (t < last)
                        u = (t[selected] - first) / (last-first)
                        shift = np.array([phase[name] for _, phase in repetitions])
                        elapsed[:, selected] += (last-first) * shift[:, None] * 16. * u**2 * (1-u)**2
                    warps[warp_key].append(elapsed)
            for repetitions, warped_times in zip(draws, warps[warp_key]):
                latent = np.array([[sample[name] for name in joints] for sample, _ in repetitions])
                gains = 1 + env._variabilidad.sigma_amplitud_relativa * np.clip(latent, -3, 3)
                interpolated = np.stack([np.interp(warped_times, t, q) for q in excursion.T], axis=-1)
                gain.append(gains)
                rom.append(np.ptp(interpolated, axis=1))
                squares.append(np.mean(interpolated**2, axis=1))
                cross.append(np.mean(interpolated*excursion, axis=1))
            self.targets[action] = {
                'joints': joints, 'focal': np.asarray([name.startswith('menique_') for name in joints]),
                'peak': peak, 'range': np.ptp(target, axis=0),
                'joint_limit': np.minimum(cap_upper, cap_lower),
                'gain': np.asarray(gain), 'rom': np.asarray(rom), 'squares': np.asarray(squares),
                'cross': np.asarray(cross), 'target_square': np.mean(excursion**2, axis=0)
            }

    def calidades(self, env, action, *, pausing, start=0, stop=None):
        target = self.targets[action]
        state = dict(env._compartimentos)
        _, _, _, _, times, _ = env._targets[action]
        demand = env._demands[action]
        values = []
        for i, pause in enumerate(pausing):
            capacity = np.array([env._rested.get(name, np.inf) *
                                 (state[COORDENADAS[name]].capacidad_residual
                                  if name in COORDENADAS else 1.) for name in target['joints']])
            ratio = capacity / target['peak']
            scale = np.minimum(1., ratio)
            scale = np.minimum(scale*target['gain'][i, start:stop], np.minimum(target['joint_limit'], ratio))
            error = np.sqrt(np.maximum(0, scale**2*target['squares'][i, start:stop]
                                      - 2*scale*target['cross'][i, start:stop] + target['target_square']))
            quality = (np.minimum(1., scale*target['rom'][i, start:stop]/target['range'])
                       * np.maximum(0, 1.-error/target['range']))
            overall = quality.mean(axis=1)
            focal = target['focal']
            values.append(np.minimum(overall, quality[:, focal].mean(axis=1)) if focal.any() else overall)
            if i + 1 < len(pausing):
                for finger in DEDOS:
                    s = state[finger]
                    loads = demand[finger]
                    for a, b, x, y in zip(times, times[1:], loads, loads[1:]):
                        s = env._params.avanzar(s, (x+y)/2, b-a)
                    state[finger] = env._params.avanzar(s, 0., pause)
        return np.asarray(values)

    def evaluar(self, env, exercise):
        cfg = self.config
        initial, maximum = cfg['bloques_iniciales'], cfg['bloques_maximos']
        # Continúa el patrón periódico incluso al consultar el estado de la última decisión.
        pausing = [20. if (env._completed + 1 + i) % 4 == 3 else 0.
                   for i in range(cfg['longitud_bloque'])]
        results = {}
        for level in LEVELS:
            action = (exercise, level)
            values = self.calidades(env, action, pausing=pausing, stop=initial)
            successes = (values >= cfg['umbral_calidad']).all(axis=0).sum()
            estimate = clasificar(successes, initial, cfg['umbral_viabilidad'], 1 if initial == maximum else 2)
            if estimate['estado'] == 'incierto' and initial < maximum:
                extra = self.calidades(env, action, pausing=pausing, start=initial, stop=maximum)
                successes += (extra >= cfg['umbral_calidad']).all(axis=0).sum()
                estimate = clasificar(successes, maximum, cfg['umbral_viabilidad'])
            results[level] = estimate
        for level in reversed(LEVELS):
            if results[level]['estado'] == 'viable':
                return level, results
            if results[level]['estado'] == 'incierto':
                return 'incierto', results
        return 'sin_opcion', results
